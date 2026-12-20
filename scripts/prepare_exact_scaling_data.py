#!/usr/bin/env python3
"""Create the frozen fresh calibration set for exact-scaling Tier 1.

This script does not run a model and does not read eval/data/heldout. Parent
held-out disjointness is checked against pinned parent records, deterministic
parent generators, and the source WikiText test rows. The independent prereg
verifier later recomputes the actual held-out file hashes and overlap from
bytes. Source test rows are read only to exclude their normalized text.

The caller must supply the current plan SHA-256 with --plan-sha256. This avoids
putting a self-referential file hash inside the plan. Every integrity check and
all overlap checks finish before the new data root is created. All writes are
exclusive. No existing file is modified.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from io import BytesIO
import hashlib
import json
from pathlib import Path
import re

import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = ROOT / "prereg_exact_scaling_plan_v2.json"
DEFAULT_DATA_MANIFEST = ROOT / "prereg_exact_scaling_data_v2.json"
EXPECTED_DATA_ROOT = ROOT / "eval" / "exact-scaling-calibration"
PARENT_PATH = ROOT / "prereg_muse_glimmer_15_m1max.json"
TOKENIZER_PATH = ROOT / "models" / "bf16" / "tokenizer.json"
HELD_PREFIX = "eval/data/heldout/"
OVERLAP_KEYS = (
    "wikitext_norms",
    "wikitext_source_rows",
    "python_paths",
    "python_hashes",
    "tool_ids",
    "tool_normalized_content",
    "image_ids",
    "image_hashes",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=strict_object)


def load_jsonl(path: Path) -> list[dict[str, object]]:
    rows = [
        json.loads(line, object_pairs_hook=strict_object)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    require(all(isinstance(row, dict) for row in rows), f"non-object JSONL row in {path}")
    return rows


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record_for(path: Path, relative: str | None = None) -> dict[str, object]:
    rel = relative or path.relative_to(ROOT).as_posix()
    return {"path": rel, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def record_for_bytes(relative: str, payload: bytes) -> dict[str, object]:
    return {"path": relative, "bytes": len(payload), "sha256": sha256_bytes(payload)}


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def jsonl_bytes(rows: list[dict[str, object]]) -> bytes:
    return "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in rows
    ).encode("utf-8")


def norm(text: str) -> str:
    return " ".join(text.split()).casefold()


def require_relative(record: dict[str, object]) -> str:
    relative = record.get("path")
    require(isinstance(relative, str) and relative, "file record has no path")
    path = Path(relative)
    require(not path.is_absolute() and ".." not in path.parts, f"unsafe path: {relative}")
    require((ROOT / path).resolve().is_relative_to(ROOT.resolve()), f"path escapes root: {relative}")
    return relative


def verify_file_record(path: Path, record: dict[str, object]) -> None:
    relative = require_relative(record)
    require(path == ROOT / relative, f"record path mismatch: {relative}")
    require(path.is_file(), f"missing parent file: {relative}")
    require(path.stat().st_size == record.get("bytes"), f"parent byte count changed: {relative}")
    require(sha256_file(path) == record.get("sha256"), f"parent SHA-256 changed: {relative}")


def verify_plan_and_parents(plan_path: Path, expected_plan_sha256: str) -> dict[str, object]:
    require(re.fullmatch(r"[0-9a-f]{64}", expected_plan_sha256) is not None,
            "--plan-sha256 must be 64 lowercase hexadecimal characters")
    plan_bytes = plan_path.read_bytes()
    actual_plan_sha256 = sha256_bytes(plan_bytes)
    require(actual_plan_sha256 == expected_plan_sha256,
            f"plan SHA-256 mismatch: expected {expected_plan_sha256}, got {actual_plan_sha256}")
    plan = load_json(plan_path)
    require(isinstance(plan, dict), "plan must be a JSON object")
    require(plan.get("schema") == "muse-glimmer-15-exact-scaling-plan-v2", "unexpected plan schema")
    require(plan.get("status") == "FROZEN_BEFORE_DATA", "plan is not FROZEN_BEFORE_DATA")
    require(plan.get("local_only") is True, "plan is not local-only")
    require(plan.get("paid_cloud_runs_allowed") is False, "plan allows paid cloud runs")
    require(plan.get("publish_or_upload_authorized") is False, "plan allows publication or upload")
    require(plan.get("custom_metal_before_tier1") is False, "plan allows custom Metal before Tier 1")

    for script in plan.get("script_files", []):
        require(isinstance(script, dict), "invalid script pin")
        verify_file_record(ROOT / require_relative(script), script)

    parent_pin = plan.get("parent_preregistration")
    require(isinstance(parent_pin, dict), "missing parent preregistration pin")
    parent_relative = require_relative(parent_pin)
    require(parent_relative == PARENT_PATH.relative_to(ROOT).as_posix(), "unexpected parent path")
    verify_file_record(PARENT_PATH, parent_pin)
    parent = load_json(PARENT_PATH)
    require(isinstance(parent, dict), "parent preregistration must be an object")

    for key in (
        "model_repositories",
        "tokenizer_sha256",
        "upstream_commits",
        "tier1_allocation",
        "publish_gates",
        "memory_safety",
        "held_out",
    ):
        require(plan.get(key) == parent.get(key), f"plan {key} differs from parent")

    parent_data_files = parent.get("files")
    require(isinstance(parent_data_files, list), "parent files must be a list")
    require(plan.get("parent_data_files") == parent_data_files,
            "plan parent_data_files differs from the parent manifest")
    seen: set[str] = set()
    deferred_heldout: list[str] = []
    verified_from_bytes = 0
    for record in parent_data_files:
        require(isinstance(record, dict), "invalid parent data file record")
        relative = require_relative(record)
        require(relative not in seen, f"duplicate parent file record: {relative}")
        seen.add(relative)
        if relative.startswith(HELD_PREFIX):
            # The no-held-out-read rule takes precedence during preparation.
            # The independent verifier recomputes these records from bytes later.
            deferred_heldout.append(relative)
            continue
        verify_file_record(ROOT / relative, record)
        verified_from_bytes += 1

    for collection in ("parent_source_files", "evidence"):
        records = plan.get(collection)
        require(isinstance(records, list) and records, f"missing {collection}")
        for record in records:
            require(isinstance(record, dict), f"invalid {collection} record")
            relative = require_relative(record)
            require(not relative.startswith(HELD_PREFIX), f"held-out path in {collection}")
            verify_file_record(ROOT / relative, record)

    tokenizer_sha256 = sha256_file(TOKENIZER_PATH)
    require(tokenizer_sha256 == plan.get("tokenizer_sha256"), "live tokenizer hash differs from plan")
    require(tokenizer_sha256 == parent.get("tokenizer_sha256"), "live tokenizer hash differs from parent")
    return {
        "plan": plan,
        "parent": parent,
        "plan_sha256": actual_plan_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "parent_data_files_verified_from_bytes": verified_from_bytes,
        "deferred_heldout_paths": deferred_heldout,
    }


def prepare_wikitext(tokenizer: Tokenizer) -> tuple[list[dict[str, object]], bytes, dict[str, int], int]:
    source = ROOT / "eval" / "data" / "source" / "wikitext" / "wikitext-2-raw-v1"
    validation = pq.read_table(source / "validation-00000-of-00001.parquet").column("text").to_pylist()
    test = pq.read_table(source / "test-00000-of-00001.parquet").column("text").to_pylist()
    parent_cal = load_jsonl(ROOT / "eval" / "data" / "calibration" / "wikitext.jsonl")
    require(len(parent_cal) == 16, "parent calibration does not have 16 WikiText rows")
    parent_norms = {norm(str(row["text"])) for row in parent_cal}
    parent_rows = {int(row["source_row"]) for row in parent_cal}
    require(len(parent_rows) == 16, "parent calibration source rows are not unique")

    # This is source data, not eval/data/heldout. Excluding every source test
    # norm is stronger than excluding only rows used by the parent held-out set.
    held_test_norms = {norm(text) for text in test if norm(text)}
    start = max(parent_rows) + 1
    fresh: list[dict[str, object]] = []
    fresh_norms: set[str] = set()
    fresh_rows: set[int] = set()
    for row_index in range(start, len(validation)):
        text = validation[row_index]
        require(isinstance(text, str), f"non-string WikiText validation row {row_index}")
        cleaned = norm(text)
        if len(cleaned) < 80 or cleaned in fresh_norms:
            continue
        if cleaned in parent_norms or cleaned in held_test_norms:
            continue
        token_count = len(tokenizer.encode(text).ids)
        if token_count < 24:
            continue
        fresh.append({"source_row": row_index, "text": text, "tokens": token_count})
        fresh_norms.add(cleaned)
        fresh_rows.add(row_index)
        if len(fresh) == 16:
            break
    require(len(fresh) == 16, f"could not create 16 fresh WikiText passages; got {len(fresh)}")
    require(not (fresh_rows & parent_rows), "fresh and parent calibration source rows overlap")
    require(all(row > max(parent_rows) for row in fresh_rows), "fresh rows are not after parent calibration")
    require(not (fresh_norms & parent_norms), "fresh and parent calibration WikiText norms overlap")
    require(not (fresh_norms & held_test_norms), "fresh and source test WikiText norms overlap")
    overlap_cal = {
        "wikitext_norms": len(fresh_norms & parent_norms),
        "wikitext_source_rows": len(fresh_rows & parent_rows),
    }
    overlap_held = {
        "wikitext_norms": len(fresh_norms & held_test_norms),
        "wikitext_source_rows": 0,  # Namespaced splits: validation:<row> versus test:<row>.
    }
    total_tokens = sum(int(row["tokens"]) for row in fresh)
    return fresh, jsonl_bytes(fresh), {"cal": overlap_cal, "held": overlap_held}, total_tokens


def siliquant_files() -> list[Path]:
    source_root = ROOT / "siliquant"
    files = sorted(
        (path for path in source_root.rglob("*.py") if ".git" not in path.parts),
        key=lambda path: path.relative_to(source_root).as_posix(),
    )
    require(len(files) >= 48,
            f"siliquant has fewer than 48 Python files: found {len(files)}")
    return files


def prepare_python(parent: dict[str, object]) -> tuple[dict[str, bytes], dict[str, dict[str, int]]]:
    source_root = ROOT / "siliquant"
    files = siliquant_files()
    selected = files[32:48]
    parent_cal_sources = files[:16]
    parent_held_sources = files[16:32]
    require(len(selected) == 16, "fresh Python slice does not contain 16 files")

    def source_record(path: Path) -> dict[str, object]:
        payload = path.read_bytes()
        return {
            "source_path": path.relative_to(source_root).as_posix(),
            "bytes": len(payload),
            "sha256": sha256_bytes(payload),
            "payload": payload,
        }

    cal_records = [source_record(path) for path in parent_cal_sources]
    held_records = [source_record(path) for path in parent_held_sources]
    fresh_records = [source_record(path) for path in selected]
    cal_paths = {str(row["source_path"]) for row in cal_records}
    held_paths = {str(row["source_path"]) for row in held_records}
    fresh_paths = {str(row["source_path"]) for row in fresh_records}
    cal_hashes = {str(row["sha256"]) for row in cal_records}
    held_hashes = {str(row["sha256"]) for row in held_records}
    fresh_hashes = {str(row["sha256"]) for row in fresh_records}
    require(len(fresh_paths) == len(fresh_hashes) == 16, "fresh Python paths or hashes are not unique")
    require(not (fresh_paths & cal_paths) and not (fresh_paths & held_paths), "Python source paths overlap")
    require(not (fresh_hashes & cal_hashes) and not (fresh_hashes & held_hashes), "Python file hashes overlap")

    actual_cal_manifest = load_json(ROOT / "eval" / "data" / "calibration" / "python_manifest.json")
    require(isinstance(actual_cal_manifest, list) and len(actual_cal_manifest) == 16,
            "parent Python calibration manifest must contain 16 records")
    for actual, expected in zip(actual_cal_manifest, cal_records):
        require(actual.get("source_path") == expected["source_path"], "parent calibration Python path changed")
        require(actual.get("sha256") == expected["sha256"], "parent calibration Python hash changed")

    parent_files = parent.get("files")
    require(isinstance(parent_files, list), "parent files must be a list")
    held_frozen = sorted(
        (record for record in parent_files
         if isinstance(record, dict)
         and str(record.get("path", "")).startswith("eval/data/heldout/python_sources/")
         and str(record.get("path", "")).endswith(".py")),
        key=lambda record: str(record["path"]),
    )
    require(len(held_frozen) == 16, "parent manifest does not pin 16 held-out Python files")
    for frozen, source in zip(held_frozen, held_records):
        require(frozen.get("sha256") == source["sha256"],
                f"pinned held-out Python hash differs from source: {source['source_path']}")

    payloads: dict[str, bytes] = {}
    manifest: list[dict[str, object]] = []
    for local_index, (source, record) in enumerate(zip(selected, fresh_records)):
        relative = f"eval/exact-scaling-calibration/python/{local_index:02d}__{source.name}"
        payload = bytes(record["payload"])
        payloads[relative] = payload
        manifest.append({
            "source_index": 32 + local_index,
            "source_path": record["source_path"],
            "frozen_path": relative,
            "bytes": len(payload),
            "sha256": sha256_bytes(payload),
        })
    manifest_relative = "eval/exact-scaling-calibration/python_manifest.json"
    payloads[manifest_relative] = json_bytes(manifest)
    overlap = {
        "cal": {
            "python_paths": len(fresh_paths & cal_paths),
            "python_hashes": len(fresh_hashes & cal_hashes),
        },
        "held": {
            "python_paths": len(fresh_paths & held_paths),
            "python_hashes": len(fresh_hashes & held_hashes),
        },
    }
    return payloads, overlap


def make_parent_trace(split: str, index: int) -> dict[str, object]:
    """Byte-value equivalent of prepare_prereg.py's deterministic trace generator."""
    cities = ["Athens", "Bruges", "Cusco", "Daegu", "Espoo", "Florence"]
    city = cities[index % len(cities)]
    value = 41 + index * 3
    trace_id = f"{split}-tool-{index:02d}"
    call_id = f"call-{trace_id}"
    user = f"Synthetic task {trace_id}: use the weather tool for {city}, then report the temperature in Celsius."
    return {
        "id": trace_id,
        "tools": [{
            "type": "function",
            "function": {
                "name": "synthetic_weather",
                "description": "Return a deterministic fictional temperature for a city.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }],
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {"name": "synthetic_weather", "arguments": json.dumps({"city": city})},
            }]},
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({"city": city, "celsius": value, "fictional": True})},
            {"role": "assistant", "content": f"The fictional temperature in {city} is {value} C."},
        ],
    }


def without_trace_ids(value: object) -> object:
    if isinstance(value, dict):
        return {
            key: without_trace_ids(item)
            for key, item in value.items()
            if key not in {"id", "tool_call_id", "split", "index"}
        }
    if isinstance(value, list):
        return [without_trace_ids(item) for item in value]
    return value


def trace_content_norm(row: dict[str, object]) -> str:
    canonical = json.dumps(
        without_trace_ids(row), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return norm(canonical)


def make_fresh_trace(index: int) -> dict[str, object]:
    cities = ["Gdansk", "Hobart", "Innsbruck", "Jeju", "Kotor", "Lulea"]
    city = cities[(index - 100) % len(cities)]
    value = 700 + index * 11
    trace_id = f"exact-scaling-tool-{index}"
    call_id = f"call-exact-scaling-{index}"
    return {
        "id": trace_id,
        "split": "exact-scaling",
        "index": index,
        "tools": [{
            "type": "function",
            "function": {
                "name": "synthetic_archive_weather",
                "description": "Return a new deterministic fictional archive temperature.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }],
        "messages": [
            {"role": "user", "content": f"Exact scaling synthetic task {index}: use the archive weather tool for {city}, then report the temperature in Celsius."},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {"name": "synthetic_archive_weather", "arguments": json.dumps({"city": city})},
            }]},
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({"city": city, "celsius": value, "fictional": True, "track": "exact-scaling"})},
            {"role": "assistant", "content": f"The new fictional archive temperature in {city} is {value} C."},
        ],
    }


def prepare_traces() -> tuple[bytes, dict[str, dict[str, int]]]:
    actual_cal = load_jsonl(ROOT / "eval" / "data" / "calibration" / "tool_traces.jsonl")
    generated_cal = [make_parent_trace("cal", index) for index in range(16)]
    require(actual_cal == generated_cal, "parent calibration traces differ from the pinned generator")
    generated_held = [make_parent_trace("held", index) for index in range(12)]
    fresh = [make_fresh_trace(index) for index in range(100, 116)]
    require([row["index"] for row in fresh] == list(range(100, 116)), "fresh trace indices changed")
    require(all(row["split"] == "exact-scaling" for row in fresh), "fresh trace split changed")

    cal_ids = {str(row["id"]) for row in actual_cal}
    held_ids = {str(row["id"]) for row in generated_held}
    fresh_ids = {str(row["id"]) for row in fresh}
    cal_norms = {trace_content_norm(row) for row in actual_cal}
    held_norms = {trace_content_norm(row) for row in generated_held}
    fresh_norms = {trace_content_norm(row) for row in fresh}
    require(len(fresh_ids) == len(fresh_norms) == 16, "fresh trace IDs or content are not unique")
    require(not (fresh_ids & cal_ids) and not (fresh_ids & held_ids), "tool trace IDs overlap")
    require(not (fresh_norms & cal_norms) and not (fresh_norms & held_norms),
            "normalized tool trace content overlaps")
    overlap = {
        "cal": {
            "tool_ids": len(fresh_ids & cal_ids),
            "tool_normalized_content": len(fresh_norms & cal_norms),
        },
        "held": {
            "tool_ids": len(fresh_ids & held_ids),
            "tool_normalized_content": len(fresh_norms & held_norms),
        },
    }
    return jsonl_bytes(fresh), overlap


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidate = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
    if candidate.exists():
        return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default(size=size)


def make_image(size: tuple[int, int], lines: list[str], bars: list[int] | None = None) -> bytes:
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((8, 8, size[0] - 9, size[1] - 9), outline="black", width=3)
    y = 30
    for line in lines:
        draw.text((30, y), line, fill="black", font=font(28))
        y += 48
    if bars:
        base = size[1] - 45
        for index, value in enumerate(bars):
            x = 45 + index * 85
            draw.rectangle((x, base - value * 5, x + 55, base), fill="black")
    output = BytesIO()
    image.save(output, format="PNG", optimize=False)
    return output.getvalue()


def prepare_images(parent: dict[str, object]) -> tuple[dict[str, bytes], dict[str, dict[str, int]]]:
    cal_records = load_jsonl(ROOT / "eval" / "data" / "calibration" / "images.jsonl")
    require(len(cal_records) == 16, "parent calibration must have 16 image records")
    cal_ids = {str(row["id"]) for row in cal_records}
    cal_hashes = {
        sha256_file(ROOT / str(row["path"])) for row in cal_records
    }
    held_ids = {f"held-image-{index:02d}" for index in range(4)}
    parent_files = parent.get("files")
    require(isinstance(parent_files, list), "parent files must be a list")
    held_image_records = sorted(
        (record for record in parent_files
         if isinstance(record, dict)
         and str(record.get("path", "")).startswith("eval/data/heldout/images/")
         and str(record.get("path", "")).endswith(".png")),
        key=lambda record: str(record["path"]),
    )
    require(len(held_image_records) == 4, "parent manifest does not pin four held-out images")
    held_hashes = {str(record["sha256"]) for record in held_image_records}

    payloads: dict[str, bytes] = {}
    records: list[dict[str, object]] = []
    fresh_ids: set[str] = set()
    fresh_hashes: set[str] = set()
    fresh_codes: set[str] = set()
    fresh_values: set[tuple[int, ...]] = set()
    for index in range(100, 116):
        local_index = index - 100
        image_id = f"exact-scaling-image-{index}"
        relative = f"eval/exact-scaling-calibration/images/exact-{index}.png"
        record: dict[str, object] = {
            "id": image_id,
            "split": "exact-scaling",
            "index": index,
            "path": relative,
        }
        if local_index % 2 == 0:
            code = f"MG15-EXACT-{index}-{9000 + index * 13}"
            size = (640, 360)
            payload = make_image(size, ["OCR EXACT SCALING", code, f"Synthetic text probe {index}"])
            record.update({"kind": "ocr", "expected": code, "code": code})
            fresh_codes.add(code)
        else:
            base = [11 + index, 17 + 2 * index, 23 + 3 * index, 29 + 4 * index]
            shift = local_index % 4
            values = base[shift:] + base[:shift]
            size = (640, 480)
            payload = make_image(
                size,
                [f"CHART EXACT SCALING {index}", "A  B  C  D"],
                values,
            )
            expected = "ABCD"[values.index(max(values))]
            record.update({"kind": "chart", "expected": expected, "values": values})
            fresh_values.add(tuple(values))
        digest = sha256_bytes(payload)
        require(image_id not in fresh_ids and digest not in fresh_hashes,
                "fresh image IDs or hashes are not unique")
        fresh_ids.add(image_id)
        fresh_hashes.add(digest)
        payloads[relative] = payload
        record.update({"width": size[0], "height": size[1], "sha256": digest})
        records.append(record)

    require(len(fresh_codes) == 8 and len(fresh_values) == 8, "new image codes or values are not unique")
    require(not (fresh_ids & cal_ids) and not (fresh_ids & held_ids), "image IDs overlap")
    require(not (fresh_hashes & cal_hashes) and not (fresh_hashes & held_hashes), "image hashes overlap")
    payloads["eval/exact-scaling-calibration/images.jsonl"] = jsonl_bytes(records)
    overlap = {
        "cal": {"image_ids": len(fresh_ids & cal_ids), "image_hashes": len(fresh_hashes & cal_hashes)},
        "held": {"image_ids": len(fresh_ids & held_ids), "image_hashes": len(fresh_hashes & held_hashes)},
    }
    return payloads, overlap


def combine_overlap(parts: list[dict[str, dict[str, int]]]) -> dict[str, object]:
    combined: dict[str, object] = {}
    for side in ("cal", "held"):
        values = {key: 0 for key in OVERLAP_KEYS}
        for part in parts:
            for key, value in part[side].items():
                values[key] += int(value)
        values["total"] = sum(values.values())
        require(values["total"] == 0, f"overlap against parent {side}: {values}")
        combined[f"against_parent_{'calibration' if side == 'cal' else 'heldout'}"] = values
    return combined


def write_exclusive(path: Path, payload: bytes) -> None:
    require(not path.exists(), f"refusing to overwrite {path}")
    with path.open("xb") as handle:
        handle.write(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--plan-sha256", required=True,
                        help="current SHA-256 of the plan file; required to avoid a self-hash cycle")
    parser.add_argument("--data-manifest", type=Path, default=DEFAULT_DATA_MANIFEST)
    args = parser.parse_args()
    try:
        require(args.plan.resolve() == DEFAULT_PLAN.resolve(), "--plan must name the frozen v2 plan")
        require(args.data_manifest.resolve() == DEFAULT_DATA_MANIFEST.resolve(),
                "--data-manifest must name prereg_exact_scaling_data_v2.json")
        require(not EXPECTED_DATA_ROOT.exists(), f"refusing to overwrite data root {EXPECTED_DATA_ROOT}")
        require(not args.data_manifest.exists(), f"refusing to overwrite data manifest {args.data_manifest}")
        require(args.plan.is_file(), f"plan does not exist: {args.plan}")

        integrity = verify_plan_and_parents(args.plan, args.plan_sha256)
        plan = integrity["plan"]
        parent = integrity["parent"]
        require(isinstance(plan, dict) and isinstance(parent, dict), "invalid plan or parent")
        fresh_root = plan.get("fresh_calibration", {}).get("root")
        require(fresh_root == EXPECTED_DATA_ROOT.relative_to(ROOT).as_posix(),
                "plan fresh calibration root changed")
        tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

        # Build and verify every payload before creating anything.
        wiki_rows, wiki_payload, wiki_overlap, total_tokens = prepare_wikitext(tokenizer)
        python_payloads, python_overlap = prepare_python(parent)
        trace_payload, trace_overlap = prepare_traces()
        image_payloads, image_overlap = prepare_images(parent)
        payloads: dict[str, bytes] = {
            "eval/exact-scaling-calibration/wikitext.jsonl": wiki_payload,
            "eval/exact-scaling-calibration/tool_traces.jsonl": trace_payload,
        }
        payloads.update(python_payloads)
        payloads.update(image_payloads)
        require(len(payloads) == 36, f"expected 36 new calibration files, got {len(payloads)}")
        require(len(wiki_rows) == 16, "WikiText count changed")
        overlap = combine_overlap([wiki_overlap, python_overlap, trace_overlap, image_overlap])
        files = [record_for_bytes(relative, payloads[relative]) for relative in sorted(payloads)]

        require(not EXPECTED_DATA_ROOT.exists(), "data root appeared during preparation")
        require(not args.data_manifest.exists(), "data manifest appeared during preparation")
        require(sha256_file(args.plan) == integrity["plan_sha256"], "plan changed during preparation")
        EXPECTED_DATA_ROOT.mkdir(parents=True, exist_ok=False)
        for relative in sorted(payloads):
            destination = ROOT / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            write_exclusive(destination, payloads[relative])

        manifest = {
            "schema": "muse-glimmer-15-exact-scaling-data-v2",
            "status": "FROZEN_BEFORE_MODEL_OUTPUTS",
            "plan_path": args.plan.relative_to(ROOT).as_posix(),
            "plan_sha256": integrity["plan_sha256"],
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "local_only": True,
            "paid_cloud_runs_allowed": False,
            "publish_or_upload_authorized": False,
            "data_root": EXPECTED_DATA_ROOT.relative_to(ROOT).as_posix(),
            "tokenizer_path": TOKENIZER_PATH.relative_to(ROOT).as_posix(),
            "tokenizer_sha256": integrity["tokenizer_sha256"],
            "calibration": {
                "wikitext_validation_passages": 16,
                "python_files": 16,
                "multi_turn_tool_traces": 16,
                "synthetic_ocr_chart_images": 16,
            },
            "total_wikitext_tokens": total_tokens,
            "files": files,
            "measured_overlap": overlap,
            "parent_integrity": {
                "parent_preregistration_sha256": sha256_file(PARENT_PATH),
                "parent_data_files_verified_from_bytes": integrity["parent_data_files_verified_from_bytes"],
                "parent_data_files_matched_to_pinned_records_without_read": len(integrity["deferred_heldout_paths"]),
                "deferred_heldout_paths": integrity["deferred_heldout_paths"],
                "deferred_to": "verification/verify_exact_scaling_prereg.py",
            },
            "held_out_policy": {
                "eval_data_heldout_files_read": False,
                "held_out_model_inputs_read": False,
                "source_test_rows_read_only_for_normalized_text_exclusion": True,
                "final_quality_eval_path": "eval/data/heldout",
            },
            "model_outputs_generated": False,
        }
        require(sha256_file(args.plan) == integrity["plan_sha256"], "plan changed before manifest write")
        write_exclusive(args.data_manifest, json_bytes(manifest))
        print(json.dumps({
            "status": manifest["status"],
            "data_root": manifest["data_root"],
            "data_manifest": args.data_manifest.relative_to(ROOT).as_posix(),
            "plan_sha256": manifest["plan_sha256"],
            "files_created": len(files),
            "calibration": manifest["calibration"],
            "total_wikitext_tokens": total_tokens,
            "measured_overlap": overlap,
            "deferred_heldout_hash_checks": len(integrity["deferred_heldout_paths"]),
        }, indent=2, sort_keys=True))
    except Exception as error:
        raise SystemExit(f"FAIL: {type(error).__name__}: {error}") from error


if __name__ == "__main__":
    main()
