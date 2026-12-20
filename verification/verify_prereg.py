#!/usr/bin/env python3
"""Independent integrity and disjointness checks for the frozen preregistration."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import re
import sys

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "eval" / "data"


def require(condition: bool, code: str, message: str) -> None:
    if not condition:
        raise RuntimeError(f"{code}: {message}")


def strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        require(key not in result, "DUPLICATE_JSON_KEY", key)
        result[key] = value
    return result


def load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=strict_object)


def load_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line, object_pairs_hook=strict_object) for line in path.read_text(encoding="utf-8").splitlines() if line]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def norm(text: str) -> str:
    return " ".join(text.split()).casefold()


def verify(manifest_path: Path, *, allow_post_quant: bool = False) -> dict[str, object]:
    manifest = load_json(manifest_path)
    require(isinstance(manifest, dict), "MANIFEST_TYPE", "Manifest must be an object")
    require(manifest.get("status") == "FROZEN_BEFORE_QUANTIZATION", "STATUS", "Unexpected status")
    quant_empty = not any((ROOT / "quant").iterdir())
    post_quant = allow_post_quant and not quant_empty
    prequant_receipt_sha256 = None
    if not quant_empty:
        require(allow_post_quant, "QUANT_BEFORE_PREREG", "Quantization directory is not empty")
        receipt_path = ROOT / "verification" / "prereg_verification_receipt.json"
        receipt = load_json(receipt_path)
        require(isinstance(receipt, dict), "PREREG_RECEIPT_TYPE", "Receipt must be an object")
        require(receipt.get("status") == "PASS", "PREREG_RECEIPT_STATUS", "Pre-quant receipt did not pass")
        payload = receipt.get("payload")
        require(isinstance(payload, dict), "PREREG_RECEIPT_PAYLOAD", "Receipt payload must be an object")
        require(payload.get("status") == "PASS", "PREREG_RECEIPT_PAYLOAD_STATUS", "Receipt payload did not pass")
        require(payload.get("quantization_directory_empty") is True, "PREREG_RECEIPT_QUANT", "Receipt does not prove an empty quant directory")
        prequant_receipt_sha256 = digest(receipt_path)

    records = manifest["files"]
    require(isinstance(records, list), "FILES_TYPE", "files must be a list")
    declared: dict[str, dict[str, object]] = {}
    for record in records:
        path = record["path"]
        require(path not in declared, "DUPLICATE_FILE", path)
        declared[path] = record
    actual = {
        path.relative_to(ROOT).as_posix(): path
        for path in DATA.rglob("*")
        if path.is_file() and ".cache" not in path.parts
    }
    require(set(declared) == set(actual), "FILE_SET", f"Declared {len(declared)}, actual {len(actual)}")
    for relative, path in actual.items():
        record = declared[relative]
        require(path.stat().st_size == record["bytes"], "FILE_SIZE", relative)
        require(digest(path) == record["sha256"], "FILE_SHA256", relative)

    cal_wiki = load_jsonl(DATA / "calibration" / "wikitext.jsonl")
    cal_python = load_json(DATA / "calibration" / "python_manifest.json")
    cal_tools = load_jsonl(DATA / "calibration" / "tool_traces.jsonl")
    cal_images = load_jsonl(DATA / "calibration" / "images.jsonl")
    held_python_sources = load_json(DATA / "heldout" / "python_tokens.json")["sources"]
    held_tools = load_jsonl(DATA / "heldout" / "tool_traces.jsonl")
    held_prompts = load_jsonl(DATA / "heldout" / "prompts.jsonl")
    held_images = load_jsonl(DATA / "heldout" / "images.jsonl")
    held_wiki = load_json(DATA / "heldout" / "wikitext_tokens.json")
    held_python = load_json(DATA / "heldout" / "python_tokens.json")

    require(len(cal_wiki) == 16, "CAL_WIKI_COUNT", str(len(cal_wiki)))
    require(len(cal_python) == 16, "CAL_PYTHON_COUNT", str(len(cal_python)))
    require(len(cal_tools) == 16, "CAL_TOOL_COUNT", str(len(cal_tools)))
    require(len(cal_images) == 16, "CAL_IMAGE_COUNT", str(len(cal_images)))
    require(len(held_tools) == 12, "HELD_TOOL_COUNT", str(len(held_tools)))
    require(len(held_prompts) == 12, "HELD_PROMPT_COUNT", str(len(held_prompts)))
    require(len(held_images) == 4, "HELD_IMAGE_COUNT", str(len(held_images)))
    require(len(held_wiki["token_ids"]) == 32768 == held_wiki["token_count"], "HELD_WIKI_TOKENS", "Expected 32768")
    require(len(held_python["token_ids"]) == 8192 == held_python["token_count"], "HELD_PYTHON_TOKENS", "Expected 8192")
    require(manifest["held_out"]["wikitext_test_tokens"] == 32768, "PREREG_WIKI_TOKENS", "Manifest changed")
    require(manifest["held_out"]["python_tokens"] == 8192, "PREREG_PYTHON_TOKENS", "Manifest changed")

    for target in (65536, 131072):
        needle = load_json(DATA / "heldout" / f"needle_{target}.json")
        require(len(needle["token_ids"]) == target == needle["token_count"], "NEEDLE_TOKENS", str(target))
        require(0 <= needle["needle_start_token"] < needle["needle_end_token"] <= target, "NEEDLE_SPAN", str(target))

    test_rows = pq.read_table(DATA / "source" / "wikitext" / "wikitext-2-raw-v1" / "test-00000-of-00001.parquet").column("text").to_pylist()
    cal_norms = {norm(row["text"]) for row in cal_wiki}
    held_norms = {norm(test_rows[row["source_row"]]) for row in held_wiki["source_rows"]}
    wiki_overlap = len(cal_norms & held_norms)
    cal_python_hashes = {row["sha256"] for row in cal_python}
    held_python_hashes = {row["sha256"] for row in held_python_sources}
    python_overlap = len(cal_python_hashes & held_python_hashes)
    tool_overlap = len({row["id"] for row in cal_tools} & {row["id"] for row in held_tools})
    image_overlap = len({row["id"] for row in cal_images} & {row["id"] for row in held_images})
    measured_overlap = {
        "wikitext_overlap": wiki_overlap,
        "python_overlap": python_overlap,
        "tool_trace_overlap": tool_overlap,
        "image_overlap": image_overlap,
    }
    measured_overlap["total"] = sum(measured_overlap.values())
    require(measured_overlap["total"] == 0, "OVERLAP", json.dumps(measured_overlap, sort_keys=True))
    require(manifest["cal_eval_overlap"] == measured_overlap, "OVERLAP_MANIFEST", "Declared overlap differs from measured overlap")

    for repo in manifest["model_repositories"].values():
        require(re.fullmatch(r"[0-9a-f]{40}", repo["revision"]) is not None, "MODEL_PIN", str(repo))
    script = ROOT / manifest["verification_script"]["path"]
    require(digest(script) == manifest["verification_script"]["file_sha256"], "VERIFIER_SHA256", str(script))
    allocation = manifest["tier1_allocation"]
    require(allocation["decision"] == "Keep 6.51 bpw", "TIER1_DECISION", "Unexpected owner decision")
    require(allocation["critical_layer_count"] == 17, "TIER1_COUNT", "Expected 17 unique layers")
    require(len(allocation["critical_layers"]) == len(set(allocation["critical_layers"])) == 17, "TIER1_UNIQUE", "Layer list is not 17 unique values")
    require(allocation["critical_layers"].count(51) == 1, "TIER1_LAYER_51", "Layer 51 must appear once")
    require(49 in allocation["critical_layers"], "TIER1_LAYER_49", "DFlash layer 49 is missing")
    require(allocation["quantization_axis"] == -1, "TIER1_AXIS", "Quantization must use the input axis")
    require(allocation["total_bits_exact"] == "193846362112", "TIER1_BITS", "Bit total changed")
    require(allocation["effective_bpw_exact"] == "189303088/29078737", "TIER1_BPW", "Bitrate changed")

    report = {
        "status": "PASS",
        "files_checked": len(actual),
        "calibration_counts": [len(cal_wiki), len(cal_python), len(cal_tools), len(cal_images)],
        "held_out_counts": [len(held_prompts), len(held_images)],
        "held_out_tokens": [len(held_wiki["token_ids"]), len(held_python["token_ids"])],
        "needle_tokens": [65536, 131072],
        "cal_eval_overlap": measured_overlap,
        "quantization_directory_empty": True,
        "tier1_allocation": {
            "critical_layer_count": allocation["critical_layer_count"],
            "critical_layers": allocation["critical_layers"],
            "quantization_axis": allocation["quantization_axis"],
            "total_bits_exact": allocation["total_bits_exact"],
        },
    }
    if post_quant:
        report["quantization_directory_empty"] = False
        report["post_quant_mode"] = True
        report["prequant_receipt_sha256"] = prequant_receipt_sha256
    return report


def main() -> None:
    args = sys.argv[1:]
    allow_post_quant = "--post-quant" in args
    args = [arg for arg in args if arg != "--post-quant"]
    try:
        require(len(args) <= 1, "ARGS", "Expected at most one manifest path")
        require(all(not arg.startswith("--") for arg in args), "ARGS", "Unknown option")
        manifest_path = Path(args[0]) if args else ROOT / "prereg_muse_glimmer_15_m1max.json"
        report = verify(manifest_path, allow_post_quant=allow_post_quant)
    except Exception as error:
        sys.stderr.write(f"FAIL: {error}\n")
        raise SystemExit(1) from error
    encoded = json.dumps(report, indent=2, sort_keys=True)
    print(encoded)
    print(f"PAYLOAD_SHA256={hashlib.sha256(encoded.encode('utf-8')).hexdigest()}")


if __name__ == "__main__":
    main()
