"""Private staging only, with one creation and one upload after evaluation."""
import json
import math
from pathlib import Path
import shutil

from cathedral import budget, quality, require, policy
from load_cathedral import digest, FORMAT, INDEX
from hub_check import REPO, REV, TARGET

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
60 GB for the parameters alone. See verification.json for the measured scope.

Download the entire repository with `hf download {TARGET} --local-dir muse`.
Review the Python files, then run from that directory with PyTorch 2.12.1,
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


def gates(receipt):
    layout = budget()
    require(receipt["layout"] == layout and receipt["reload_exact"] is True, "round trip")
    require(receipt["held_tokens"] == N and -1e-6 <= receipt["mean_forward_kl"] <= 0.07, "KL")
    require(receipt["ocr_exact"] == 12, "OCR")
    index = Path(__file__).resolve().parents[1] / "models/bf16/model.safetensors.index.json"
    names = {n for n in json.loads(index.read_text())["weight_map"] if policy(n)[1]}
    require(receipt["held"].keys() == names, "incomplete held panel")
    for scores in receipt["held"].values():
        quality(scores)
        require(all(scores["dyadic"] < scores[k] for k in ("pc", "sq", "sq_search")), "held tie or loss")
    power = receipt["power"]
    for key in ("nvml_avg_power_w", "energy_j_per_tok", "energy_tok_per_j", "energy_wh_run",
                "gpu_temp_c", "joules_zoh"):
        require(0 < power[key] < math.inf, "missing telemetry")
    require(power["samples"] >= 2 and power["sample_hz"] >= 95 and power["throttle_mask"] >= 0
            and power["unknown_bits"] >= 0, "invalid telemetry")


def stage(api, root, receipt):
    gates(receipt)
    layout = receipt["layout"]
    index = json.loads((root / INDEX).read_text())
    shards = set(index["weight_map"].values())
    require(shards and index["metadata"]["total_size"] == layout["bytes"], "incomplete index")
    size = sum(p.stat().st_size for p in root.glob("*.safetensors"))
    require(layout["bytes"] <= size and size * 8 <= 4.5 * layout["parameters"], "on-disk weight budget")
    expected = {*FILES, "power.jsonl", INDEX, "quantization_config.json", "load_cathedral.py",
                "cathedral.py", "NOTICE_UPSTREAM_LICENSE.txt", "README.md", *shards}
    require({p.name for p in root.iterdir()} == expected, "unexpected staging contents")
    require(all(p.is_file() and not p.is_symlink() and p.stat().st_size for p in root.iterdir()),
            "invalid staging file")
    receipt["weight_file_bytes"] = size
    hashes = {p.name: digest(p) for p in sorted(root.iterdir())}
    (root / "verification.json").write_text(json.dumps(
        dict(receipt, file_sha256=hashes, format=FORMAT, base=REPO, revision=REV),
        allow_nan=False, indent=2))
    hashes["verification.json"] = digest(root / "verification.json")
    (root / "SHA256SUMS").write_text("".join(f"{h}  {name}\n" for name, h in hashes.items()))
    hashes["SHA256SUMS"] = digest(root / "SHA256SUMS")
    api.create_repo(TARGET, repo_type="model", private=True, exist_ok=False)
    before = api.model_info(TARGET)
    require(before.private is True and before.sha, "destination is not private")
    result = api.upload_folder(repo_id=TARGET, repo_type="model", folder_path=str(root),
                               parent_commit=before.sha, commit_message="Stage evaluated Muse checkpoint")
    after = api.model_info(TARGET, files_metadata=True)
    require(after.private is True and after.sha == result.oid, "unexpected staging revision")
    remote = {f.rfilename: f for f in after.siblings}
    for p in root.iterdir():
        f = remote[p.name]
        require(f.size == p.stat().st_size, "upload size mismatch")
        if f.lfs:
            require(f.lfs.sha256 == hashes[p.name], "upload digest mismatch")
    return result.oid
