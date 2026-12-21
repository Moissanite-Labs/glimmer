"""Private staging only, with one creation and one folder upload after evaluation."""
import hashlib
import json
import math
from pathlib import Path
import shutil

from cathedral import budget, matrix_shapes, policy, quality, require, LEGACY_ARMS, MATCHED_ARMS
from load_cathedral import digest, FORMAT, INDEX
from hub_check import REPO, REV, TARGET
import vision_smoke as vision

FILES = ("config.json", "generation_config.json", "processor_config.json", "chat_template.jinja",
         "tokenizer.json", "tokenizer_config.json", "LICENSE", "USAGE_POLICY.md")
N = 16384


def prepare(root):
    from huggingface_hub import hf_hub_download

    root.mkdir()
    for filename in FILES:
        path = hf_hub_download(REPO, filename, revision=REV)
        shutil.copyfile(path, root / filename)
    for name in ("cathedral.py", "load_cathedral.py"):
        shutil.copyfile(Path(__file__).with_name(name), root / name)
    (root / "NOTICE_UPSTREAM_LICENSE.txt").write_text(
        f"Quantised derivative of {REPO} at {REV}. See LICENSE and USAGE_POLICY.md.\n")
    (root / "README.md").write_text(f"""---
base_model: {REPO}
base_model_relation: quantized
license: apache-2.0
library_name: custom
pipeline_tag: image-text-to-text
---
# SiliGlimmer 1.5 private evaluation checkpoint

This checkpoint stores mixed four-bit and five-bit weights with BF16 exceptions.
The supplied Python loader expands them to BF16 for inference. Allow at least
60 GB for the parameters alone. See receipt.json for both OCR checks, energy
measurements and parameter digests. See layer_stats.json for all 52 layers
and cathedral_manifest.json for the shard inventory.

Download the entire repository with `hf download {TARGET} --local-dir muse`.
Check the download with `sha256sum -c SHA256SUMS`. Review the Python files, then run from that directory with PyTorch 2.12.1,
torchvision 0.27.1, Transformers 5.24.0, Pillow 13.0.0, Jinja2 3.1.6,
Accelerate 1.11.0 and safetensors 0.8.0.

```python
from load_cathedral import load
model, processor = load(".")
prompt = [dict(role="user", content=[dict(type="text", text="What is a prism?")])]
batch = processor.apply_chat_template(prompt, add_generation_prompt=True,
    tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
out = model.generate(**batch, do_sample=False, max_new_tokens=256)
print(processor.tokenizer.decode(out[0, batch.input_ids.size(1):]))
```

### Energy Efficiency & Power Profile

Pending controlled rerun. The receipt normalises the entire measured pipeline
by the held-out token count. It does not measure steady-state decoding.
Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).
""")


def summarize(scores, gauges):
    """One vote per tensor for wins, one vote per input channel for gauge use."""
    require(scores and scores.keys() == gauges.keys(), "missing gauge records")
    channels = active = 0
    layers = set()
    for name, errors in scores.items():
        quality(errors)
        g = gauges[name]
        n, count = g["channels"], g["nonzero_channels"]
        require(type(n) is int and type(count) is int and n > 0 and 0 <= count <= n
                and g["is_identity_gauge"] is (count == 0)
                and g["nonzero_gauge_frac"] == count/n, "invalid gauge counts")
        channels += n
        active += count
        if count:
            layers.add(name.split(".")[3])

    arms = MATCHED_ARMS if "pc_refined" in next(iter(scores.values())) else LEGACY_ARMS
    require(all(set(row) == set(arms) for row in scores.values()), "mixed control panels")
    totals = {k: math.fsum(row[k] for row in scores.values())
              for k in arms}
    comparisons = {}
    for key in arms[1:]:
        def ratio(name):
            row = scores[name]
            if row[key] == 0:
                return math.inf if row["dyadic"] else 1.
            return row["dyadic"]/row[key]
        worst = max(scores, key=ratio)
        value = ratio(worst)
        comparisons[key] = dict(win_rate=sum(r["dyadic"] < r[key] for r in scores.values())/len(scores),
                                worst_ratio=value if math.isfinite(value) else "infinite",
                                worst_matrix=worst)
    return dict(matrices=len(scores), totals=totals, mean={k: v/len(scores) for k, v in totals.items()},
                comparisons=comparisons, active_layers=len(layers), nonzero_gauge_frac=active/channels)


def model_quality(scores, gauges):
    shapes, _ = matrix_shapes()
    widths = {n: shape[1] for n, shape in shapes.items() if policy(n)[1]}
    require(scores.keys() == gauges.keys() == widths.keys(), "incomplete held panel")
    require(all(gauges[n]["channels"] == width for n, width in widths.items()), "wrong gauge width")
    summary = summarize(scores, gauges)
    # Require at least 1% of channel slots and coverage of at least 10% of layers.
    require(summary["nonzero_gauge_frac"] >= .01 and summary["active_layers"] >= math.ceil(.10 * 52),
            f"vacuous model gauge {summary}")
    total = summary["totals"]
    # Historical panels retain their descriptive aggregates. Only matched
    # comparisons can decide a new staging gate.
    if "pc_refined" in total:
        require(total["dyadic"] < total["pc_refined"] and total["dyadic"] <= total["sq_refined"],
                f"aggregate held regression {summary}")
    return summary


def gates(receipt):
    layout = budget()
    # JSON object names are strings. Compare both layouts in their wire form,
    # preserving the original receipt and its numeric aggregate.
    require(json.loads(json.dumps(receipt["layout"])) == json.loads(json.dumps(layout))
            and receipt["reload_exact"] is True, "round trip")
    require(receipt["held_tokens"] == N and -1e-6 <= receipt["mean_forward_kl"] <= 0.07, "KL")
    rows = receipt.get("ocr_cases", [])
    require(type(rows) is list and len(rows) == 12 and all(type(r) is dict for r in rows), "OCR cases")
    metrics = vision.paired_gate([r.get("bf16_parsed") for r in rows],
                                 [r.get("quant_parsed") for r in rows])
    require(all(receipt.get(key) == value for key, value in metrics.items()), "OCR metrics")
    receipt["aggregate"] = model_quality(receipt["held"], receipt["gauges"])
    power = receipt["power"]
    for key in ("nvml_avg_power_w", "energy_j_per_tok", "energy_tok_per_j", "energy_wh_run",
                "gpu_temp_c", "joules_zoh"):
        require(0 < power[key] < math.inf, "missing telemetry")
    require(power["samples"] >= 2 and 95 <= power["sample_hz"] < math.inf and power["throttle_mask"] >= 0
            and power["unknown_bits"] >= 0, "invalid telemetry")


def stage(api, root, receipt):
    gates(receipt)
    require("pc_refined" in receipt["aggregate"]["totals"], "matched controls required for staging")
    layout = receipt["layout"]
    index = json.loads((root / INDEX).read_text())
    shards = set(index["weight_map"].values())
    require(shards and index["metadata"]["total_size"] == layout["bytes"], "incomplete index")
    require(shards == {p.name for p in root.glob("*.safetensors")}, "shard inventory")
    size = sum((root / name).stat().st_size for name in shards)
    require(layout["bytes"] <= size and size * 8 <= 4.5 * layout["parameters"], "on-disk weight budget")
    expected = {*FILES, "power.jsonl", INDEX, "quantization_config.json", "load_cathedral.py",
                "cathedral.py", "NOTICE_UPSTREAM_LICENSE.txt", "README.md", *shards}
    require({p.name for p in root.iterdir()} == expected, "unexpected staging contents")
    require(all(p.is_file() and not p.is_symlink() and p.stat().st_size for p in root.iterdir()),
            "invalid staging file")
    config = json.loads((root / "config.json").read_text())
    require(config.get("model_type") == "muse_glimmer", "wrong model config")
    layers = receipt["layer_stats"]
    require(len(layers) == 52 and {r["layer_id"] for r in layers} == set(range(52)), "layer stats")
    (root / "layer_stats.json").write_text(json.dumps(layers, allow_nan=False, indent=2))
    hashes = {p.name: digest(p) for p in sorted(root.iterdir())}
    gate_hashes = {name: digest(Path(__file__).with_name(name)) for name in
                   ("evaluate_cathedral.py", "stage_cathedral.py", "vision_smoke.py", "hub_check.py")}
    manifest = dict(gate_script_sha256=gate_hashes, format=FORMAT, base=REPO, revision=REV, source_commit=receipt["source_commit"],
                    index=INDEX, layout=layout, weight_file_bytes=size, weight_file_bpw=8*size/layout["parameters"],
                    shards={name: hashes[name] for name in sorted(shards)})
    (root / "cathedral_manifest.json").write_text(json.dumps(manifest, allow_nan=False, indent=2))
    hashes["cathedral_manifest.json"] = digest(root / "cathedral_manifest.json")
    # Keep the prior verification filename and expose the power fields at
    # the top level for release tooling. Both files cover the same payload.
    report = dict(receipt, **manifest, file_sha256=hashes)
    report.update(receipt["power"])
    encoded = json.dumps(report, allow_nan=False, indent=2)
    for name in ("receipt.json", "verification.json"):
        (root / name).write_text(encoded)
        hashes[name] = digest(root / name)
    (root / "SHA256SUMS").write_text("".join(f"{h}  {name}\n" for name, h in hashes.items()))
    hashes["SHA256SUMS"] = digest(root / "SHA256SUMS")
    api.create_repo(TARGET, repo_type="model", private=True, exist_ok=False)
    before = api.model_info(TARGET, timeout=120)
    require(before.private is True and before.sha, "destination is not private")
    result = api.upload_folder(repo_id=TARGET, repo_type="model", folder_path=str(root),
                               parent_commit=before.sha, commit_message="Stage evaluated Muse checkpoint")
    after = api.model_info(TARGET, files_metadata=True, timeout=120)
    require(after.private is True and after.sha == result.oid, "unexpected staging revision")
    remote = {f.rfilename: f for f in after.siblings}
    require(remote.keys() - {".gitattributes"} == hashes.keys(), "upload inventory mismatch")
    for name, sha256 in hashes.items():
        p, f = root / name, remote[name]
        require(f.size == p.stat().st_size, "upload size mismatch")
        if f.lfs:
            require(f.lfs.sha256 == sha256, f"upload digest mismatch {name}")
        else:
            # Regular Hub files carry Git object IDs, including the blob header.
            blob = hashlib.sha1(f"blob {f.size}\0".encode(), usedforsecurity=False)
            with p.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 << 20), b""):
                    blob.update(chunk)
            require(f.blob_id == blob.hexdigest(), f"upload blob mismatch {name}")
    return result.oid
