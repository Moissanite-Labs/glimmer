#!/usr/bin/env python3
"""Freeze disjoint calibration and held-out inputs before quantization."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import random
import shutil

import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "eval" / "data"
CAL = DATA / "calibration"
HELD = DATA / "heldout"
SEED = 20261220
EOS_TOKEN_ID = 200001

MODEL_REPOS = {
    "bf16": ("meta-models/Muse-Glimmer-1.5-30B", "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"),
    "assistant_bf16": ("meta-models/Muse-Glimmer-1.5-30B-assistant", "f8417c127ef82fd30337acd210ea2a89c9f9f65c"),
    "gguf": ("meta-models/Muse-Glimmer-1.5-30B-GGUF", "916bf4e6737f6e99751310a7d4c569f21da516aa"),
    "int4": ("meta-models/Muse-Glimmer-1.5-30B-INT4", "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"),
    "assistant_int4": ("meta-models/Muse-Glimmer-1.5-30B-INT4-assistant", "1966a87abdb368b106ae19d1382667ecf6d0b928"),
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    path.write_text(payload, encoding="utf-8")


def norm(text: str) -> str:
    return " ".join(text.split()).casefold()


def copy_source(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def prepare_wikitext(tokenizer: Tokenizer) -> dict[str, int]:
    source = DATA / "source" / "wikitext" / "wikitext-2-raw-v1"
    validation = pq.read_table(source / "validation-00000-of-00001.parquet").column("text").to_pylist()
    test = pq.read_table(source / "test-00000-of-00001.parquet").column("text").to_pylist()

    calibration: list[dict[str, object]] = []
    calibration_norms: set[str] = set()
    for row_index, text in enumerate(validation):
        cleaned = norm(text)
        if len(cleaned) < 80 or cleaned in calibration_norms:
            continue
        token_count = len(tokenizer.encode(text).ids)
        if token_count < 24:
            continue
        calibration.append({"source_row": row_index, "text": text, "tokens": token_count})
        calibration_norms.add(cleaned)
        if len(calibration) == 16:
            break
    require(len(calibration) == 16, "Could not freeze 16 WikiText validation passages")
    write_jsonl(CAL / "wikitext.jsonl", calibration)

    held_ids: list[int] = []
    held_rows: list[dict[str, object]] = []
    held_norms: set[str] = set()
    for row_index, text in enumerate(test):
        cleaned = norm(text)
        if not cleaned or cleaned in calibration_norms or cleaned in held_norms:
            continue
        ids = tokenizer.encode(text).ids + [EOS_TOKEN_ID]
        start = len(held_ids)
        held_ids.extend(ids)
        held_rows.append({"source_row": row_index, "start": start, "end": len(held_ids)})
        held_norms.add(cleaned)
        if len(held_ids) >= 32768:
            break
    require(len(held_ids) >= 32768, "WikiText test split did not yield 32768 tokens")
    held_ids = held_ids[:32768]
    decoded = tokenizer.decode(held_ids, skip_special_tokens=False)
    write_json(HELD / "wikitext_tokens.json", {
        "token_count": len(held_ids),
        "token_ids": held_ids,
        "source_rows": held_rows,
        "tokenization": "Each nonempty raw test row is encoded and followed by EOS 200001; rows are concatenated and truncated to 32768 tokens.",
        "decoded_text_sha256": sha256_bytes(decoded.encode("utf-8")),
        "decoded_roundtrip_exact": tokenizer.encode(decoded).ids == held_ids,
    })
    (HELD / "wikitext.txt").write_text(decoded, encoding="utf-8")
    overlap = len(calibration_norms & held_norms)
    require(overlap == 0, "WikiText calibration and held-out passages overlap")
    return {"wikitext_overlap": overlap}


def prepare_python(tokenizer: Tokenizer) -> dict[str, int]:
    source_root = ROOT / "siliquant"
    files = sorted(
        (path for path in source_root.rglob("*.py") if ".git" not in path.parts),
        key=lambda path: path.relative_to(source_root).as_posix(),
    )
    require(len(files) >= 32, "siliquant has fewer than 32 Python files")
    selected = files[:32]
    calibration = selected[:16]
    heldout = selected[16:]

    calibration_records: list[dict[str, object]] = []
    for index, source in enumerate(calibration):
        relative = source.relative_to(source_root).as_posix()
        destination = CAL / "python" / f"{index:02d}__{source.name}"
        copy_source(source, destination)
        calibration_records.append({
            "source_path": relative,
            "frozen_path": destination.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(source),
        })
    write_json(CAL / "python_manifest.json", calibration_records)

    held_records: list[dict[str, object]] = []
    held_ids: list[int] = []
    held_hashes: set[str] = set()
    for index, source in enumerate(heldout):
        relative = source.relative_to(source_root).as_posix()
        destination = HELD / "python_sources" / f"{index:02d}__{source.name}"
        copy_source(source, destination)
        digest = sha256_file(source)
        held_hashes.add(digest)
        ids = tokenizer.encode(source.read_text(encoding="utf-8")).ids + [EOS_TOKEN_ID]
        start = len(held_ids)
        held_ids.extend(ids)
        held_records.append({
            "source_path": relative,
            "frozen_path": destination.relative_to(ROOT).as_posix(),
            "sha256": digest,
            "start": start,
            "end": len(held_ids),
        })
    require(len(held_ids) >= 8192, "Held-out Python files did not yield 8192 tokens")
    held_ids = held_ids[:8192]
    write_json(HELD / "python_tokens.json", {
        "token_count": len(held_ids),
        "token_ids": held_ids,
        "sources": held_records,
        "tokenization": "Each file is encoded and followed by EOS 200001; files are concatenated in sorted order and truncated to 8192 tokens.",
    })
    calibration_hashes = {record["sha256"] for record in calibration_records}
    overlap = len(calibration_hashes & held_hashes)
    require(overlap == 0, "Python calibration and held-out files overlap")
    return {"python_overlap": overlap}


def make_trace(split: str, index: int) -> dict[str, object]:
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


def prepare_traces() -> dict[str, int]:
    calibration = [make_trace("cal", index) for index in range(16)]
    heldout = [make_trace("held", index) for index in range(12)]
    write_jsonl(CAL / "tool_traces.jsonl", calibration)
    write_jsonl(HELD / "tool_traces.jsonl", heldout)
    prompts = [{
        "id": trace["id"],
        "tools": trace["tools"],
        "messages": [trace["messages"][0]],
        "expected_final_contains": trace["messages"][-1]["content"],
    } for trace in heldout]
    write_jsonl(HELD / "prompts.jsonl", prompts)
    cal_ids = {trace["id"] for trace in calibration}
    held_ids = {trace["id"] for trace in heldout}
    overlap = len(cal_ids & held_ids)
    require(overlap == 0, "Tool trace IDs overlap")
    return {"tool_trace_overlap": overlap}


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidate = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
    if candidate.exists():
        return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default(size=size)


def save_image(path: Path, size: tuple[int, int], lines: list[str], bars: list[int] | None = None) -> None:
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
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=False)


def prepare_images() -> dict[str, int]:
    calibration_records: list[dict[str, object]] = []
    for index in range(16):
        path = CAL / "images" / f"cal-{index:02d}.png"
        if index % 2 == 0:
            code = f"MG15-CAL-{index:02d}-{1000 + index}"
            save_image(path, (640, 360), ["OCR CALIBRATION", code, "Synthetic text probe"])
            expected = code
            kind = "ocr"
        else:
            values = [4 + index, 9 + index, 6 + index, 12 + index]
            save_image(path, (640, 360), [f"CHART CALIBRATION {index:02d}", "A  B  C  D"], values)
            expected = "D"
            kind = "chart"
        calibration_records.append({"id": f"cal-image-{index:02d}", "kind": kind, "path": path.relative_to(ROOT).as_posix(), "expected": expected})
    write_jsonl(CAL / "images.jsonl", calibration_records)

    held_specs = [
        ("text", (640, 360), ["HELD OUT TEXT", "MG15-7429", "Read this code exactly."], None, "MG15-7429"),
        ("layout", (800, 500), ["TITLE", "LEFT  |  RIGHT", "Reading order probe"], None, "TITLE LEFT RIGHT"),
        ("chart", (640, 480), ["HELD OUT CHART", "A  B  C  D"], [13, 27, 19, 32], "D"),
        ("wide", (1024, 256), ["WIDE ASPECT PROBE 8851"], None, "WIDE ASPECT PROBE 8851"),
    ]
    held_records: list[dict[str, object]] = []
    for index, (kind, size, lines, bars, expected) in enumerate(held_specs):
        path = HELD / "images" / f"held-{index:02d}-{kind}.png"
        save_image(path, size, lines, bars)
        held_records.append({"id": f"held-image-{index:02d}", "kind": kind, "path": path.relative_to(ROOT).as_posix(), "expected": expected, "width": size[0], "height": size[1]})
    write_jsonl(HELD / "images.jsonl", held_records)
    cal_ids = {record["id"] for record in calibration_records}
    held_ids = {record["id"] for record in held_records}
    overlap = len(cal_ids & held_ids)
    require(overlap == 0, "Image probe IDs overlap")
    return {"image_overlap": overlap}


def prepare_needle(tokenizer: Tokenizer, target: int, code: str) -> None:
    needle = f"The hidden archive phrase is {code}."
    question = "What is the hidden archive phrase? Answer with the code only."
    needle_ids = tokenizer.encode("\n" + needle + "\n").ids
    question_ids = tokenizer.encode("\n" + question).ids
    body_target = target - len(needle_ids) - len(question_ids)
    require(body_target > 1024, "Needle target is too small")
    body: list[int] = []
    index = 0
    while len(body) < body_target:
        sentence = f"Archive record {index} contains a calm synthetic sentence about clouds, rivers, and empty railway stations.\n"
        body.extend(tokenizer.encode(sentence).ids)
        index += 1
    insertion = (body_target * 3) // 4
    ids = body[:insertion] + needle_ids + body[insertion:body_target] + question_ids
    require(len(ids) == target, f"Needle token count is {len(ids)}, expected {target}")
    write_json(HELD / f"needle_{target}.json", {
        "token_count": target,
        "token_ids": ids,
        "needle": needle,
        "question": question,
        "expected_answer": code,
        "needle_start_token": insertion,
        "needle_end_token": insertion + len(needle_ids),
    })


def prepare_needles_and_dflash(tokenizer: Tokenizer) -> None:
    prepare_needle(tokenizer, 65536, "N64-QUARTZ-531")
    prepare_needle(tokenizer, 131072, "N128-COBALT-907")
    write_json(HELD / "dflash_parity.json", {
        "prompt": "Implement a zero-copy ring buffer in C11 with explicit overflow guards. Return only the code.",
        "temperature": 0.0,
        "max_tokens": 128,
        "draft_tokens": 15,
        "required_prefix_match": True,
        "minimum_speedup": 1.8,
    })


def file_records() -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for path in sorted(DATA.rglob("*")):
        if not path.is_file() or ".cache" in path.parts:
            continue
        records.append({
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return records


def main() -> None:
    require(not any((ROOT / "quant").iterdir()), "Quantization outputs already exist; refusing to preregister after quantization")
    tokenizer = Tokenizer.from_file(str(ROOT / "models" / "bf16" / "tokenizer.json"))
    overlap = {}
    overlap.update(prepare_wikitext(tokenizer))
    overlap.update(prepare_python(tokenizer))
    overlap.update(prepare_traces())
    overlap.update(prepare_images())
    prepare_needles_and_dflash(tokenizer)
    overlap["total"] = sum(overlap.values())
    require(overlap["total"] == 0, f"Calibration and held-out overlap is {overlap}")

    verification_script = ROOT / "verification" / "verify_muse_glimmer_15_plan.py"
    manifest = {
        "schema": "muse-glimmer-15-prereg-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "FROZEN_BEFORE_QUANTIZATION",
        "local_only": True,
        "paid_cloud_runs_allowed": False,
        "random_seed": SEED,
        "model_repositories": {name: {"repo": value[0], "revision": value[1]} for name, value in MODEL_REPOS.items()},
        "upstream_commits": {
            "mlx_vlm_pr_3022": "fe418e09cfbade5e3629ef0c4b3961571c6c8ebf",
            "siliquant": "016bb3bc4645019b4ada8e19ed3ce3a0ec8b88ef",
            "wikitext": "b08601e04326c79dfdd32d625aee71d232d685c3",
            "llama_server_build": "11146",
            "llama_server_commit": "7fe450e19",
        },
        "verification_script": {
            "path": verification_script.relative_to(ROOT).as_posix(),
            "file_sha256": sha256_file(verification_script),
            "expected_payload_sha256": "c643726f2b5fcd7cf1e0abd8836b2466b689e77b0f43f719f28ed500513a24ed",
        },
        "tokenizer_sha256": sha256_file(ROOT / "models" / "bf16" / "tokenizer.json"),
        "calibration": {
            "wikitext_validation_passages": 16,
            "python_files": 16,
            "multi_turn_tool_traces": 16,
            "synthetic_ocr_chart_images": 16,
        },
        "held_out": {
            "wikitext_test_tokens": 32768,
            "python_tokens": 8192,
            "reasoning_tool_prompts": 12,
            "image_probes": 4,
            "needle_context_tokens": [65536, 131072],
            "dflash_greedy_prefix_check": True,
        },
        "cal_eval_overlap": overlap,
        "publish_gates": {
            "G0_integrity": "100% SHA256SUMS match; cold reload; zero meta tensors; zero NaN/Inf",
            "G1_tier1_kld_vs_local_tier2_q8": 0.0055,
            "G1_tier3b_kld_vs_local_tier2_q8": 0.0150,
            "G2_tier1_top1_agreement_min": 0.97,
            "G2_tier3b_top1_agreement_min": 0.945,
            "G3_vision_exact_probes": "4/4",
            "G4_long_context_needle": "64K and 128K must both pass",
            "G5_dflash": "Exact greedy prefix match up to BF16 tie and speedup >= 1.8x",
            "G6_telemetry_tag": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
        },
        "memory_safety": {
            "unified_memory_bytes": 68719476736,
            "quantization_peak_ram_max_bytes": 8589934592,
            "streaming": "O(1 layer)",
            "serving_wired_limit_mb_planned": 53248,
            "serving_wired_limit_mb_current": 0,
            "sudo_sysctl_applied": False,
        },
        "files": file_records(),
    }
    write_json(ROOT / "prereg_muse_glimmer_15_m1max.json", manifest)
    print(json.dumps({
        "status": manifest["status"],
        "files_hashed": len(manifest["files"]),
        "cal_eval_overlap": overlap,
        "manifest": str(ROOT / "prereg_muse_glimmer_15_m1max.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
