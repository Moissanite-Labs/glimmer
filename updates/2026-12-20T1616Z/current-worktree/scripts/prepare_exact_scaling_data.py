#!/usr/bin/env python3
"""Create the frozen fresh calibration set for exact-scaling Tier 1.

This script does not run a model. Parent held-out files are read only for
SHA-256 integrity checks and metadata-only disjointness checks. No held-out
prompt is parsed as a model input or used for arm selection. The independent
prereg verifier recomputes actual held-out file hashes and overlap from bytes.
Source test rows are read only to exclude their normalized text.

The caller must supply the current plan SHA-256 with --plan-sha256. This avoids
putting a self-referential file hash inside the plan. Every integrity check,
including every supporting_script_files pin of the frozen gauge harness, and all
overlap checks finish before the new data root is created. All writes are
exclusive. No existing file is modified.

Publication is a journaled two-name transaction, not an atomic one: true
simultaneous atomic rename of the data root and the top-level manifest is
impossible. A journal pins the plan SHA-256 and every staged file hash before
the root rename, and the next invocation authenticates the plan hash and every
staged/final file hash before completing the manifest link or rolling back, so
a kill between the two renames recovers safely instead of leaving partial
output that a rerun refuses.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata as importlib_metadata
import json
import os
import shutil
import struct
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path, PurePosixPath
import re
import zlib

import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = ROOT / "prereg_exact_scaling_plan_v2.json"
DEFAULT_DATA_MANIFEST = ROOT / "prereg_exact_scaling_data_v2.json"
EXPECTED_DATA_ROOT = ROOT / "eval" / "exact-scaling-calibration"
PARENT_PATH = ROOT / "prereg_muse_glimmer_15_m1max.json"
TOKENIZER_PATH = ROOT / "models" / "bf16" / "tokenizer.json"
HELD_PREFIX = "eval/data/heldout/"
HELD_OUT_FILE_COUNT = 29
EXPECTED_SCRIPT_PATHS = {
    "scripts/prepare_exact_scaling_data.py",
    "verification/verify_exact_scaling_prereg.py",
    "scripts/verify_exact_scaling_arm_selection.py",
}
EXPECTED_SUPPORTING_PATHS = {"scripts/verify_muse_gauges_live.py"}
EXPECTED_TENSOR_SHAPES = {
    "input_layernorm.weight": (6656,),
    "post_attention_layernorm.weight": (6656,),
    "pre_feedforward_layernorm.weight": (6656,),
    "post_feedforward_layernorm.weight": (6656,),
    "self_attn.q_proj.weight": (4096, 6656),
    "self_attn.k_proj.weight": (256, 6656),
    "self_attn.v_proj.weight": (256, 6656),
    "self_attn.gate_proj.weight": (4096, 6656),
    "self_attn.o_proj.weight": (6656, 4096),
    "mlp.gate_proj.weight": (19968, 6656),
    "mlp.up_proj.weight": (19968, 6656),
    "mlp.down_proj.weight": (6656, 19968),
}
STAGING_PREFIX = ".exact-scaling-staging-"
JOURNAL_NAME = "publish_journal.json"
JOURNAL_SCHEMA = "muse-glimmer-15-exact-scaling-publish-journal-v1"
PARENT_KEYS = (
    "model_repositories",
    "tokenizer_sha256",
    "upstream_commits",
    "tier1_allocation",
    "publish_gates",
    "memory_safety",
    "held_out",
)
OVERLAP_KEYS = (
    "wikitext_norms",
    "wikitext_exact_text_hashes",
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


def is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def require_sha256(value: object, label: str) -> str:
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
            f"{label} must be 64 lowercase hexadecimal characters")
    return str(value)


def strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_json_constant(value: str) -> object:
    require(False, f"non-standard JSON constant: {value}")
    return None


def load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=strict_object,
                      parse_constant=reject_json_constant)


def load_jsonl(path: Path) -> list[dict[str, object]]:
    rows = [
        json.loads(line, object_pairs_hook=strict_object, parse_constant=reject_json_constant)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    require(all(isinstance(row, dict) for row in rows), f"non-object JSONL row in {path}")
    return rows


def load_metadata_prefix(path: Path) -> tuple[str, int]:
    """Read metadata lines through token_count, stopping before token_ids."""
    prefix = bytearray()
    token_count: int | None = None
    with path.open("rb") as handle:
        for line in handle:
            if line.startswith(b'  "token_count":'):
                raw = line.split(b":", 1)[1].strip()
                require(raw.endswith(b","), f"invalid token_count line: {path}")
                token_count = int(raw[:-1])
                break
            prefix.extend(line)
    require(token_count is not None and token_count > 0,
            f"token_count marker missing: {path}")
    require(b'"token_ids"' not in prefix,
            f"token_ids reached in metadata prefix: {path}")
    return prefix.decode("utf-8"), int(token_count)


def load_metadata_array(path: Path, key: str) -> list[dict[str, object]]:
    """Parse only one flat metadata array before the held-out token arrays."""
    text, _token_count = load_metadata_prefix(path)
    matches = list(re.finditer(rf'"{re.escape(key)}"\s*:\s*\[', text))
    require(len(matches) == 1, f"expected one {key} array: {path}")
    index = matches[0].end()
    decoder = json.JSONDecoder(object_pairs_hook=strict_object,
                               parse_constant=reject_json_constant)
    rows: list[dict[str, object]] = []
    while True:
        while index < len(text) and (text[index].isspace() or text[index] == ","):
            index += 1
        require(index < len(text), f"unterminated {key} array: {path}")
        if text[index] == "]":
            index += 1
            break
        row, index = decoder.raw_decode(text, index)
        require(isinstance(row, dict), f"non-object {key} row: {path}")
        rows.append(row)
    require(text[index:].strip() in ("", ","),
            f"unexpected data after {key} array: {path}")
    require(rows, f"empty {key} array: {path}")
    return rows


def scan_json_string_token(text: str, index: int) -> tuple[str, int]:
    """Decode the JSON string token starting at text[index] == '"'.

    Returns (decoded value, index just past the closing quote). Token
    boundaries are found by skipping escape pairs; json.loads then validates
    and decodes the exact token, so every valid JSON escape (including
    \\uXXXX) is accepted and malformed tokens fail closed.
    """
    require(index < len(text) and text[index] == '"', "expected a JSON string token")
    cursor = index + 1
    while True:
        require(cursor < len(text), "unterminated JSON string token in metadata")
        char = text[cursor]
        if char == '"':
            token = text[index:cursor + 1]
            try:
                value = json.loads(token)
            except json.JSONDecodeError as error:
                raise RuntimeError(
                    f"malformed JSON string token in metadata: {token!r}") from error
            require(isinstance(value, str), "JSON string token did not decode to a string")
            return value, cursor + 1
        cursor += 2 if char == "\\" else 1


def metadata_string_values(line: bytes, key: str, top_level_only: bool) -> list[str]:
    """Return every decoded JSON string value of `key` in one metadata line.

    The line is scanned token by token and string interiors are skipped, so
    key-like text inside messages, prompts, or expected answers is never
    parsed; only real "key": "value" string fields are collected, each
    decoded from its exact JSON token with json.loads. When top_level_only is
    true, only direct members of the top-level object are collected, which
    keeps nested tool_call ids out of the singleton id field. A non-string
    value for the key fails closed.
    """
    try:
        text = line.decode("utf-8")
    except UnicodeDecodeError as error:
        raise RuntimeError("metadata line is not UTF-8") from error
    values: list[str] = []
    index = 0
    depth = 0
    while index < len(text):
        char = text[index]
        if char == '"':
            token, after = scan_json_string_token(text, index)
            cursor = after
            while cursor < len(text) and text[cursor] in " \t\r\n":
                cursor += 1
            if (token == key and cursor < len(text) and text[cursor] == ":"
                    and (not top_level_only or depth == 1)):
                cursor += 1
                while cursor < len(text) and text[cursor] in " \t\r\n":
                    cursor += 1
                require(cursor < len(text) and text[cursor] == '"',
                        f"metadata field {key} is not a JSON string")
                value, index = scan_json_string_token(text, cursor)
                values.append(value)
                continue
            index = after
            continue
        if char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
            require(depth >= 0, "unbalanced brackets in metadata line")
        index += 1
    require(depth == 0, "unbalanced brackets in metadata line")
    return values


def load_image_metadata(path: Path) -> list[dict[str, object]]:
    """Extract only image ID and path, never expected answers or other fields."""
    rows: list[dict[str, object]] = []
    with path.open("rb") as handle:
        for line in handle:
            if not line.strip():
                continue
            ids = metadata_string_values(line, "id", top_level_only=True)
            paths = metadata_string_values(line, "path", top_level_only=True)
            require(len(ids) == 1, f"expected exactly one top-level id string: {path}")
            require(len(paths) == 1, f"expected exactly one top-level path string: {path}")
            rows.append({"id": ids[0], "path": paths[0]})
    require(rows, f"empty image metadata: {path}")
    return rows


def load_tool_metadata(path: Path) -> list[dict[str, object]]:
    """Extract only tool IDs and function names, never messages or prompts."""
    rows: list[dict[str, object]] = []
    with path.open("rb") as handle:
        for line in handle:
            if not line.strip():
                continue
            ids = metadata_string_values(line, "id", top_level_only=True)
            require(len(ids) == 1, f"expected exactly one top-level id string: {path}")
            names = sorted(set(metadata_string_values(line, "name", top_level_only=False)))
            require(names, f"tool function name missing: {path}")
            rows.append({"id": ids[0], "tool_names": names})
    require(rows, f"empty tool metadata: {path}")
    return rows


def function_names(value: object) -> set[str]:
    """Collect every function/name field from an allowed fresh or calibration row."""
    names: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "name" and isinstance(item, str) and item:
                names.add(item)
            else:
                names.update(function_names(item))
    elif isinstance(value, list):
        for item in value:
            names.update(function_names(item))
    return names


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
    """Return a canonical repo-relative POSIX path or fail closed."""
    relative = record.get("path")
    require(isinstance(relative, str) and bool(relative), "file record has no path")
    require("\x00" not in relative and "\\" not in relative, f"unsafe path: {relative}")
    require(re.match(r"^[A-Za-z]:", relative) is None, f"unsafe drive path: {relative}")
    path = PurePosixPath(relative)
    require(not path.is_absolute(), f"absolute path is forbidden: {relative}")
    require(".." not in path.parts and "." not in path.parts,
            f"parent or current path component is forbidden: {relative}")
    require(path.as_posix() == relative, f"non-canonical path: {relative}")
    require((ROOT / path).resolve().is_relative_to(ROOT.resolve()), f"path escapes root: {relative}")
    return relative


def verify_file_record(path: Path, record: dict[str, object]) -> None:
    relative = require_relative(record)
    require(path == ROOT / relative, f"record path mismatch: {relative}")
    expected_bytes = record.get("bytes")
    require(is_int(expected_bytes) and int(expected_bytes) >= 0,
            f"invalid byte count for {relative}")
    expected_sha256 = require_sha256(record.get("sha256"), f"SHA-256 for {relative}")
    require(path.is_file(), f"missing parent file: {relative}")
    require(path.stat().st_size == int(expected_bytes), f"parent byte count changed: {relative}")
    require(sha256_file(path) == expected_sha256, f"parent SHA-256 changed: {relative}")


def verify_supporting_script_pins(plan: dict[str, object]) -> set[str]:
    """Verify every supporting harness pin before any data is created.

    The exact expected supporting path set is required, duplicate and unsafe
    paths are rejected, and any change to the supporting harness bytes fails.
    """
    value = plan.get("supporting_script_files")
    require(isinstance(value, list) and bool(value),
            "plan must pin supporting_script_files")
    seen: set[str] = set()
    for record in value:
        require(isinstance(record, dict), "invalid supporting script pin")
        relative = require_relative(record)
        require(relative not in seen, f"duplicate supporting script pin: {relative}")
        seen.add(relative)
        verify_file_record(ROOT / relative, record)
    require(seen == EXPECTED_SUPPORTING_PATHS,
            f"supporting script pin set differs: {sorted(seen)}")
    return seen


def verify_model_integrity(plan: dict[str, object]) -> int:
    integrity = plan.get("model_integrity")
    require(isinstance(integrity, dict), "missing model_integrity")
    require(set(integrity) == {
        "calibration_receipt", "embed_full_key_sha256", "model_config", "model_index",
        "tokenizer", "layer_tensor_sha256_source",
    }, "model_integrity keys differ")
    require(integrity.get("layer_tensor_sha256_source")
            == "receipts/calibrate-layers0-3-text.json#/layers/0..3/tensors",
            "layer tensor pin source differs")
    expected = {
        "calibration_receipt": "receipts/calibrate-layers0-3-text.json",
        "model_config": "models/bf16/config.json",
        "model_index": "models/bf16/model.safetensors.index.json",
        "tokenizer": "models/bf16/tokenizer.json",
    }
    for key, expected_relative in expected.items():
        record = integrity.get(key)
        require(isinstance(record, dict), f"missing model pin: {key}")
        verify_file_record(ROOT / expected_relative, record)
        require(require_relative(record) == expected_relative,
                f"unexpected {key} path")
    embed_sha = require_sha256(integrity.get("embed_full_key_sha256"), "embed hash")
    calibration = load_json(ROOT / expected["calibration_receipt"])
    require(isinstance(calibration, dict) and isinstance(calibration.get("embed"), dict),
            "invalid calibration receipt")
    require(calibration["embed"].get("full_key_sha256") == embed_sha,
            "calibration embed hash differs")
    repositories = plan.get("model_repositories")
    require(isinstance(repositories, dict) and isinstance(repositories.get("bf16"), dict),
            "missing BF16 repository pin")
    model = calibration.get("model")
    require(isinstance(model, dict)
            and model.get("repository") == repositories["bf16"].get("repo")
            and model.get("revision") == repositories["bf16"].get("revision")
            and re.fullmatch(r"[0-9a-f]{40}", str(model.get("revision"))) is not None,
            "calibration model repository/revision differs")
    model_index = load_json(ROOT / expected["model_index"])
    require(isinstance(model_index, dict) and isinstance(model_index.get("weight_map"), dict),
            "invalid model index")
    weight_map = model_index["weight_map"]
    require(all(isinstance(key, str) and isinstance(value, str)
                for key, value in weight_map.items()), "invalid model index weight map")
    layers = calibration.get("layers")
    require(isinstance(layers, list) and len(layers) == 4
            and all(isinstance(layer, dict) for layer in layers)
            and [layer.get("layer") for layer in layers] == [0, 1, 2, 3],
            "calibration layers differ")
    tensor_count = 0
    for layer in layers:
        layer_index = int(layer["layer"])
        records = layer.get("tensors")
        require(isinstance(records, list) and len(records) == 12,
                f"layer {layer_index} tensor pin count differs")
        seen: set[str] = set()
        prefix = f"model.language_model.layers.{layer_index}."
        for record in records:
            require(isinstance(record, dict) and set(record) == {
                "dtype", "independent_reread_exact", "relative_key", "sha256", "shape",
                "source_key", "source_shard", "strict_loaded",
            }, "tensor pin keys differ")
            relative = record.get("relative_key")
            require(isinstance(relative, str) and relative in EXPECTED_TENSOR_SHAPES
                    and relative not in seen, "tensor relative key differs")
            seen.add(relative)
            require(record.get("source_key") == prefix + relative
                    and record.get("shape") == list(EXPECTED_TENSOR_SHAPES[relative])
                    and record.get("dtype") == "bfloat16"
                    and record.get("strict_loaded") is True
                    and record.get("independent_reread_exact") is True,
                    f"tensor geometry/provenance differs: {layer_index}/{relative}")
            require_sha256(record.get("sha256"), "tensor SHA-256")
            shard = record.get("source_shard")
            require(isinstance(shard, str) and shard == Path(shard).name
                    and shard.endswith(".safetensors")
                    and weight_map.get(prefix + relative) == shard,
                    f"tensor shard/index differs: {layer_index}/{relative}")
            tensor_count += 1
        require(seen == set(EXPECTED_TENSOR_SHAPES), "layer tensor pin set differs")
    require(tensor_count == 48, "layer tensor total differs")
    embed_key = "model.language_model.embed_tokens.weight"
    require(calibration["embed"].get("source_key") == embed_key
            and weight_map.get(embed_key) == calibration["embed"].get("source_shard"),
            "embed index placement differs")
    return len(expected)


def verify_runtime_dependencies(plan: dict[str, object]) -> int:
    """Independently verify all installed mlx_vlm source and provenance pins."""
    runtime = plan.get("runtime_dependencies")
    require(isinstance(runtime, dict) and set(runtime) == {"mlx_vlm"},
            "runtime_dependencies must contain exactly mlx_vlm")
    dependency = runtime["mlx_vlm"]
    require(isinstance(dependency, dict) and set(dependency) == {
        "distribution", "version", "package", "purelib", "upstream_commit", "files",
    }, "runtime dependency keys differ")
    require(dependency.get("distribution") == "mlx-vlm"
            and dependency.get("package") == "mlx_vlm"
            and isinstance(dependency.get("version"), str) and dependency["version"],
            "runtime distribution differs")
    upstream = plan.get("upstream_commits")
    require(isinstance(upstream, dict)
            and dependency.get("upstream_commit") == upstream.get("mlx_vlm_pr_3022")
            and re.fullmatch(r"[0-9a-f]{40}", str(dependency.get("upstream_commit"))) is not None,
            "runtime upstream commit differs")
    purelib = Path(sysconfig.get_path("purelib")).resolve()
    require(isinstance(dependency.get("purelib"), str)
            and Path(dependency["purelib"]).resolve() == purelib,
            "runtime purelib differs")
    records = dependency.get("files")
    require(isinstance(records, list) and len(records) >= 1900,
            "runtime source pin list is incomplete")
    seen: set[str] = set()
    for record in records:
        require(isinstance(record, dict) and set(record) == {"path", "bytes", "sha256"},
                "runtime file pin keys differ")
        relative = require_relative(record)
        require(relative not in seen, f"duplicate runtime pin: {relative}")
        seen.add(relative)
        path = purelib / PurePosixPath(relative)
        require(path.is_file() and not path.is_symlink(), f"missing runtime file: {relative}")
        byte_count = record.get("bytes")
        require(is_int(byte_count) and int(byte_count) >= 0
                and path.stat().st_size == int(byte_count),
                f"runtime byte count differs: {relative}")
        require(sha256_file(path) == require_sha256(record.get("sha256"), "runtime SHA-256"),
                f"runtime source hash differs: {relative}")
    pinned_package = {relative for relative in seen if relative.startswith("mlx_vlm/")}
    actual_package = {
        path.relative_to(purelib).as_posix()
        for path in (purelib / "mlx_vlm").rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    require(pinned_package == actual_package, "installed mlx_vlm file set differs")
    dist_info = f"mlx_vlm-{dependency['version']}.dist-info"
    required = {f"{dist_info}/{name}" for name in ("METADATA", "direct_url.json", "RECORD")}
    require(required <= seen, "runtime dist-info pins are missing")
    direct_url = load_json(purelib / dist_info / "direct_url.json")
    require(isinstance(direct_url, dict) and isinstance(direct_url.get("vcs_info"), dict)
            and direct_url["vcs_info"].get("commit_id") == dependency["upstream_commit"]
            and direct_url["vcs_info"].get("requested_revision") == dependency["upstream_commit"],
            "installed mlx_vlm commit provenance differs")
    require(importlib_metadata.version("mlx-vlm") == dependency["version"],
            "installed mlx-vlm version differs")
    return len(seen)


def verify_siliquant_checkout(plan: dict[str, object]) -> str:
    external = plan.get("external_dependencies")
    require(isinstance(external, dict), "missing external_dependencies")
    checkout = external.get("siliquant_checkout")
    require(isinstance(checkout, dict) and checkout.get("tracked_in_this_repository") is False,
            "invalid siliquant checkout pin")
    upstream = plan.get("upstream_commits")
    require(isinstance(upstream, dict), "missing upstream_commits")
    expected = checkout.get("revision")
    require(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{40}", expected) is not None
            and upstream.get("siliquant") == expected,
            "invalid siliquant revision pin")
    checkout_root = ROOT / "siliquant"
    revision = subprocess.run(
        ["git", "-C", str(checkout_root), "rev-parse", "HEAD"],
        text=True, capture_output=True, timeout=30, check=False,
    )
    require(revision.returncode == 0 and revision.stdout.strip() == expected,
            f"siliquant checkout revision mismatch: {revision.stderr.strip()}")
    status = subprocess.run(
        ["git", "-C", str(checkout_root), "status", "--porcelain=v1"],
        text=True, capture_output=True, timeout=30, check=False,
    )
    require(status.returncode == 0 and not status.stdout.strip(),
            f"siliquant checkout is not clean: {status.stdout.strip()}")
    return expected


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

    scripts = plan.get("script_files")
    require(isinstance(scripts, list) and len(scripts) == 3,
            "plan must pin exactly three exact-scaling scripts")
    actual_script_paths = set()
    for script in scripts:
        require(isinstance(script, dict), "invalid script pin")
        relative = require_relative(script)
        require(relative not in actual_script_paths, f"duplicate script pin: {relative}")
        actual_script_paths.add(relative)
        verify_file_record(ROOT / relative, script)
    require(actual_script_paths == EXPECTED_SCRIPT_PATHS,
            f"script pin set differs: {sorted(actual_script_paths)}")

    supporting_paths = verify_supporting_script_pins(plan)
    require(not (supporting_paths & actual_script_paths),
            "supporting script pins duplicate required script pins")
    model_integrity_files_verified = verify_model_integrity(plan)
    runtime_dependency_files_verified = verify_runtime_dependencies(plan)
    siliquant_revision = verify_siliquant_checkout(plan)

    parent_pin = plan.get("parent_preregistration")
    require(isinstance(parent_pin, dict), "missing parent preregistration pin")
    parent_relative = require_relative(parent_pin)
    require(parent_relative == PARENT_PATH.relative_to(ROOT).as_posix(), "unexpected parent path")
    verify_file_record(PARENT_PATH, parent_pin)
    parent = load_json(PARENT_PATH)
    require(isinstance(parent, dict), "parent preregistration must be an object")
    require(is_int(plan.get("random_seed")) and is_int(parent.get("random_seed"))
            and plan.get("random_seed") == parent.get("random_seed"),
            "plan and parent random_seed must be equal integers")

    for key in PARENT_KEYS:
        require(key in plan and key in parent, f"missing parent key: {key}")
        require(plan[key] == parent[key], f"plan {key} differs from parent")

    parent_data_files = parent.get("files")
    require(isinstance(parent_data_files, list), "parent files must be a list")
    require(plan.get("parent_data_files") == parent_data_files,
            "plan parent_data_files differs from the parent manifest")
    seen: set[str] = set()
    verified_from_bytes = 0
    heldout_verified_from_bytes = 0
    for record in parent_data_files:
        require(isinstance(record, dict), "invalid parent data file record")
        relative = require_relative(record)
        require(relative not in seen, f"duplicate parent file record: {relative}")
        seen.add(relative)
        # Hash-only integrity reads are allowed for parent held-out files.
        # verify_file_record reads bytes only for SHA-256 and never parses prompts.
        verify_file_record(ROOT / relative, record)
        verified_from_bytes += 1
        if relative.startswith(HELD_PREFIX):
            heldout_verified_from_bytes += 1
    require(heldout_verified_from_bytes == HELD_OUT_FILE_COUNT,
            f"expected {HELD_OUT_FILE_COUNT} held-out files verified from bytes, "
            f"got {heldout_verified_from_bytes}")

    for collection in ("parent_source_files", "evidence"):
        records = plan.get(collection)
        require(isinstance(records, list) and records, f"missing {collection}")
        seen_collection: set[str] = set()
        for record in records:
            require(isinstance(record, dict), f"invalid {collection} record")
            relative = require_relative(record)
            require(relative not in seen_collection,
                    f"duplicate {collection} record: {relative}")
            seen_collection.add(relative)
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
        "script_files_verified": len(actual_script_paths),
        "supporting_script_files_verified": len(supporting_paths),
        "model_integrity_files_verified": model_integrity_files_verified,
        "runtime_dependency_files_verified": runtime_dependency_files_verified,
        "siliquant_revision": siliquant_revision,
        "parent_data_files_verified_from_bytes": verified_from_bytes,
        "parent_heldout_files_verified_from_bytes": heldout_verified_from_bytes,
    }


def prepare_wikitext(tokenizer: Tokenizer) -> tuple[list[dict[str, object]], bytes, dict[str, int], int]:
    source = ROOT / "eval" / "data" / "source" / "wikitext" / "wikitext-2-raw-v1"
    validation = pq.read_table(source / "validation-00000-of-00001.parquet").column("text").to_pylist()
    test = pq.read_table(source / "test-00000-of-00001.parquet").column("text").to_pylist()
    parent_cal = load_jsonl(ROOT / "eval" / "data" / "calibration" / "wikitext.jsonl")
    require(len(parent_cal) == 16, "parent calibration does not have 16 WikiText rows")
    require(all(isinstance(row.get("text"), str) and is_int(row.get("source_row"))
                for row in parent_cal), "invalid parent WikiText row")
    parent_norms = {norm(str(row["text"])) for row in parent_cal}
    parent_rows = {int(row["source_row"]) for row in parent_cal}
    parent_exact_hashes = {sha256_bytes(str(row["text"]).encode("utf-8")) for row in parent_cal}
    require(len(parent_rows) == 16, "parent calibration source rows are not unique")

    # Raw source test rows are used only for exclusion. Held-out token files are
    # read through metadata-only helpers, never through their token arrays.
    all_test_norms = {norm(text) for text in test if norm(text)}
    all_test_exact_hashes = {sha256_bytes(text.encode("utf-8")) for text in test}
    held_metadata = load_metadata_array(
        ROOT / "eval" / "data" / "heldout" / "wikitext_tokens.json", "source_rows"
    )
    require(all(is_int(row.get("source_row")) for row in held_metadata),
            "invalid held-out WikiText source_row metadata")
    held_source_rows = {int(row["source_row"]) for row in held_metadata}
    require(len(held_source_rows) == len(held_metadata) and held_source_rows,
            "held-out WikiText source rows are empty or duplicated")
    require(all(0 <= row < len(test) for row in held_source_rows),
            "held-out WikiText source row is outside the source test split")
    held_test_norms = {norm(test[row]) for row in held_source_rows if norm(test[row])}
    held_exact_hashes = {sha256_bytes(test[row].encode("utf-8")) for row in held_source_rows}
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
        if cleaned in parent_norms or cleaned in all_test_norms:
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
    fresh_exact_hashes = {sha256_bytes(str(row["text"]).encode("utf-8")) for row in fresh}
    require(not (fresh_rows & parent_rows), "fresh and parent calibration source rows overlap")
    require(all(row > max(parent_rows) for row in fresh_rows), "fresh rows are not after parent calibration")
    require(not (fresh_norms & parent_norms), "fresh and parent calibration WikiText norms overlap")
    require(not (fresh_norms & all_test_norms), "fresh and source test WikiText norms overlap")
    require(not (fresh_exact_hashes & parent_exact_hashes),
            "fresh and parent calibration exact WikiText hashes overlap")
    require(not (fresh_exact_hashes & all_test_exact_hashes),
            "fresh and source test exact WikiText hashes overlap")
    overlap_cal = {
        "wikitext_norms": len(fresh_norms & parent_norms),
        "wikitext_exact_text_hashes": len(fresh_exact_hashes & parent_exact_hashes),
    }
    overlap_held = {
        "wikitext_norms": len(fresh_norms & held_test_norms),
        "wikitext_exact_text_hashes": len(fresh_exact_hashes & held_exact_hashes),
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
    parent_cal_sources = files[:16]
    parent_held_sources = files[16:32]
    # Select the first 16 deterministic files after the parent slices whose
    # content is new to both parent splits and unique within the fresh split.
    # A fixed slice is unsafe because duplicate source files exist in the repo.
    blocked_hashes = {
        sha256_file(path) for path in parent_cal_sources + parent_held_sources
    }
    require(len(blocked_hashes) == 32, "parent Python source hashes are not unique")
    selected: list[Path] = []
    selected_hashes: set[str] = set()
    for path in files[32:]:
        digest = sha256_file(path)
        if digest in blocked_hashes or digest in selected_hashes:
            continue
        selected.append(path)
        selected_hashes.add(digest)
        if len(selected) == 16:
            break
    require(len(selected) == 16, "could not select 16 unique fresh Python files")
    source_indices = {path: index for index, path in enumerate(files)}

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
    held_metadata_sources = load_metadata_array(
        ROOT / "eval" / "data" / "heldout" / "python_tokens.json", "sources"
    )
    require(len(held_metadata_sources) == 16,
            "held-out Python metadata must contain 16 source records")
    for frozen, source, metadata in zip(held_frozen, held_records, held_metadata_sources):
        require(frozen.get("sha256") == source["sha256"] == metadata.get("sha256"),
                f"pinned held-out Python hash differs from source: {source['source_path']}")
        require(metadata.get("source_path") == source["source_path"],
                f"held-out Python metadata path differs: {source['source_path']}")
    # Use the actual held-out metadata for disjointness, not just the generator.
    held_paths = {str(row["source_path"]) for row in held_metadata_sources}
    held_hashes = {str(row["sha256"]) for row in held_metadata_sources}
    require(not (fresh_paths & held_paths), "Python source paths overlap actual held-out metadata")
    require(not (fresh_hashes & held_hashes), "Python file hashes overlap actual held-out metadata")

    payloads: dict[str, bytes] = {}
    manifest: list[dict[str, object]] = []
    for local_index, (source, record) in enumerate(zip(selected, fresh_records)):
        relative = f"eval/exact-scaling-calibration/python/{local_index:02d}__{source.name}"
        payload = bytes(record["payload"])
        payloads[relative] = payload
        manifest.append({
            "source_index": source_indices[source],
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
    held_metadata = load_tool_metadata(ROOT / "eval" / "data" / "heldout" / "tool_traces.jsonl")
    held_ids = {str(row["id"]) for row in held_metadata}
    generated_held_ids = {str(row["id"]) for row in generated_held}
    require(len(held_ids) == len(held_metadata) == 12 and held_ids == generated_held_ids,
            "held-out tool IDs differ from the pinned generator")
    held_names = {name for row in held_metadata for name in row["tool_names"]}
    generated_held_names = function_names(generated_held)
    require(held_names == generated_held_names and held_names,
            "held-out tool names differ from the pinned generator")
    fresh = [make_fresh_trace(index) for index in range(100, 116)]
    require([row["index"] for row in fresh] == list(range(100, 116)), "fresh trace indices changed")
    require(all(row["split"] == "exact-scaling" for row in fresh), "fresh trace split changed")

    cal_ids = {str(row["id"]) for row in actual_cal}
    fresh_ids = {str(row["id"]) for row in fresh}
    cal_norms = {trace_content_norm(row) for row in actual_cal}
    fresh_norms = {trace_content_norm(row) for row in fresh}
    fresh_names = function_names(fresh)
    require(len(fresh_ids) == len(fresh_norms) == 16, "fresh trace IDs or content are not unique")
    require(fresh_names and fresh_names.isdisjoint(held_names),
            "fresh and held-out tool function names are not disjoint")
    require(not (fresh_ids & cal_ids) and not (fresh_ids & held_ids), "tool trace IDs overlap")
    require(not (fresh_norms & cal_norms), "normalized tool trace content overlaps calibration")
    # Full normalized rows contain function names. Disjoint name sets prove that
    # no fresh and held-out full normalized rows can be equal without reading
    # any held-out message or prompt content.
    held_normalized_overlap = 0
    overlap = {
        "cal": {
            "tool_ids": len(fresh_ids & cal_ids),
            "tool_normalized_content": len(fresh_norms & cal_norms),
        },
        "held": {
            "tool_ids": len(fresh_ids & held_ids),
            "tool_normalized_content": held_normalized_overlap,
        },
    }
    return jsonl_bytes(fresh), overlap


GLYPH_SCALE = 4
GLYPH_ADVANCE = 6 * GLYPH_SCALE
GLYPHS: dict[str, tuple[str, ...]] = {
    " ": (".....", ".....", ".....", ".....", ".....", ".....", "....."),
    "-": (".....", ".....", ".....", "#####", ".....", ".....", "....."),
    "A": (".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "B": ("####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."),
    "C": (".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."),
    "D": ("####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."),
    "E": ("#####", "#....", "#....", "####.", "#....", "#....", "#####"),
    "G": (".###.", "#...#", "#....", "#.###", "#...#", "#...#", ".###."),
    "H": ("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "I": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "#####"),
    "L": ("#....", "#....", "#....", "#....", "#....", "#....", "#####"),
    "M": ("#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"),
    "N": ("#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#", "#...#"),
    "O": (".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "R": ("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    "S": (".####", "#....", "#....", ".###.", "....#", "....#", "####."),
    "T": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "X": ("#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"),
    "0": (".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."),
    "1": ("..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "2": (".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"),
    "3": ("#####", "...#.", "..#..", "...#.", "....#", "#...#", ".###."),
    "4": ("...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."),
    "5": ("#####", "#....", "####.", "....#", "....#", "#...#", ".###."),
    "6": ("..##.", ".#...", "#....", "####.", "#...#", "#...#", ".###."),
    "7": ("#####", "....#", "...#.", "..#..", "..#..", "..#..", "..#.."),
    "8": (".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."),
    "9": (".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."),
    "b": ("#....", "#....", "####.", "#...#", "#...#", "#...#", "####."),
    "c": (".....", ".....", ".###.", "#....", "#....", "#....", ".###."),
    "e": (".....", ".....", ".###.", "#...#", "#####", "#....", ".###."),
    "h": ("#....", "#....", "####.", "#...#", "#...#", "#...#", "#...#"),
    "i": ("..#..", ".....", ".##..", "..#..", "..#..", "..#..", ".###."),
    "n": (".....", ".....", "####.", "#...#", "#...#", "#...#", "#...#"),
    "o": (".....", ".....", ".###.", "#...#", "#...#", "#...#", ".###."),
    "p": (".....", ".....", "####.", "#...#", "#...#", "####.", "#...."),
    "r": (".....", ".....", "#.##.", "##..#", "#....", "#....", "#...."),
    "t": (".#...", ".#...", "####.", ".#...", ".#...", ".#...", "..##."),
    "x": (".....", ".....", "#...#", ".#.#.", "..#..", ".#.#.", "#...#"),
    "y": (".....", "#...#", "#...#", "#...#", ".####", "....#", ".###."),
}


def fill_rect(pixels: bytearray, width: int, height: int,
              x: int, y: int, rect_width: int, rect_height: int) -> None:
    """Fill an axis-aligned black rectangle; fail closed outside the canvas."""
    require(rect_width > 0 and rect_height > 0, "rectangle must be nonempty")
    require(0 <= x and 0 <= y and x + rect_width <= width and y + rect_height <= height,
            "rectangle leaves the canvas")
    row = b"\x00\x00\x00" * rect_width
    for row_index in range(y, y + rect_height):
        start = (row_index * width + x) * 3
        pixels[start:start + rect_width * 3] = row


def draw_rect_outline(pixels: bytearray, width: int, height: int,
                      x0: int, y0: int, x1: int, y1: int, thickness: int) -> None:
    """Draw a black rectangle outline of the given inward thickness."""
    require(0 <= x0 <= x1 < width and 0 <= y0 <= y1 < height,
            "outline leaves the canvas")
    require(thickness > 0 and x1 - x0 + 1 >= 2 * thickness and y1 - y0 + 1 >= 2 * thickness,
            "outline thickness exceeds the rectangle")
    fill_rect(pixels, width, height, x0, y0, x1 - x0 + 1, thickness)
    fill_rect(pixels, width, height, x0, y1 - thickness + 1, x1 - x0 + 1, thickness)
    fill_rect(pixels, width, height, x0, y0 + thickness, thickness, y1 - y0 + 1 - 2 * thickness)
    fill_rect(pixels, width, height, x1 - thickness + 1, y0 + thickness,
              thickness, y1 - y0 + 1 - 2 * thickness)


def draw_text(pixels: bytearray, width: int, height: int,
              x: int, y: int, text: str) -> None:
    """Render text with the fixed 5x7 bitmap glyphs at a fixed integer scale."""
    cursor = x
    for char in text:
        glyph = GLYPHS.get(char)
        require(glyph is not None, f"no deterministic glyph for character: {char!r}")
        require(len(glyph) == 7 and all(len(row) == 5 for row in glyph),
                f"invalid glyph geometry for character: {char!r}")
        for row_index, row in enumerate(glyph):
            for column_index, cell in enumerate(row):
                if cell == "#":
                    fill_rect(pixels, width, height,
                              cursor + column_index * GLYPH_SCALE,
                              y + row_index * GLYPH_SCALE,
                              GLYPH_SCALE, GLYPH_SCALE)
        cursor += GLYPH_ADVANCE


def zlib_stored_blocks(payload: bytes) -> bytes:
    """Return a zlib stream made only of fixed, uncompressed DEFLATE blocks."""
    require(bool(payload), "zlib stored-block payload must not be empty")
    output = bytearray(b"\x78\x01")
    offset = 0
    while offset < len(payload):
        block = payload[offset:offset + 65535]
        offset += len(block)
        final = offset == len(payload)
        output.append(1 if final else 0)
        length = len(block)
        output.extend(struct.pack("<HH", length, length ^ 0xFFFF))
        output.extend(block)
    output.extend(struct.pack(">I", zlib.adler32(payload) & 0xFFFFFFFF))
    return bytes(output)


def encode_png(width: int, height: int, pixels: bytearray) -> bytes:
    """Encode RGB pixels as a deterministic PNG using only the stdlib.

    Every scanline uses filter type 0 and the zlib stream contains fixed
    uncompressed DEFLATE blocks. Chunk CRCs and Adler-32 are specified
    checksums, so system fonts, Pillow, and zlib versions cannot change bytes.
    """
    require(len(pixels) == width * height * 3, "pixel buffer size differs from geometry")
    stride = width * 3
    scanlines = bytearray()
    for row_index in range(height):
        scanlines.append(0)
        scanlines.extend(pixels[row_index * stride:(row_index + 1) * stride])
    compressed = zlib_stored_blocks(bytes(scanlines))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (struct.pack(">I", len(payload)) + tag + payload
                + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", compressed) + chunk(b"IEND", b""))


def make_image(size: tuple[int, int], lines: list[str], bars: list[int] | None = None) -> bytes:
    """Render one synthetic probe image deterministically with the stdlib only."""
    width, height = size
    require(width > 0 and height > 0, "image size must be positive")
    pixels = bytearray(b"\xff" * (width * height * 3))
    draw_rect_outline(pixels, width, height, 8, 8, width - 9, height - 9, 3)
    y = 30
    for line in lines:
        draw_text(pixels, width, height, 30, y, line)
        y += 48
    if bars:
        require(len(bars) == 4 and all(value > 0 for value in bars),
                "chart bars must contain four positive values")
        base = height - 45
        top_margin = 30
        scale = min(5.0, (base - top_margin) / max(bars))
        for index, value in enumerate(bars):
            x = 45 + index * 85
            bar_height = max(1, int(round(value * scale)))
            top = base - bar_height
            require(top >= top_margin and base < height,
                    "chart bar geometry leaves the canvas")
            fill_rect(pixels, width, height, x, top, 56, base - top + 1)
    return encode_png(width, height, pixels)


def prepare_images(parent: dict[str, object]) -> tuple[dict[str, bytes], dict[str, dict[str, int]]]:
    cal_records = load_jsonl(ROOT / "eval" / "data" / "calibration" / "images.jsonl")
    require(len(cal_records) == 16, "parent calibration must have 16 image records")
    cal_ids = {str(row["id"]) for row in cal_records}
    cal_hashes: set[str] = set()
    for row in cal_records:
        cal_relative = require_relative(row)
        cal_hashes.add(sha256_file(ROOT / cal_relative))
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
    held_metadata = load_image_metadata(ROOT / "eval" / "data" / "heldout" / "images.jsonl")
    require(len(held_metadata) == 4, "held-out image metadata must contain four records")
    held_ids = {str(row["id"]) for row in held_metadata}
    held_hashes: set[str] = set()
    for row in held_metadata:
        held_relative = require_relative(row)
        held_hashes.add(sha256_file(ROOT / held_relative))
    require(held_hashes == {str(record["sha256"]) for record in held_image_records},
            "held-out image bytes differ from parent pins")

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


def build_publish_journal(payloads: dict[str, bytes], manifest_payload: bytes,
                          plan_sha256: str, root_relative: str,
                          manifest_relative: str) -> dict[str, object]:
    """Build the journal that authenticates a staged two-name publication."""
    return {
        "schema": JOURNAL_SCHEMA,
        "plan_sha256": plan_sha256,
        "data_root": root_relative,
        "data_manifest": manifest_relative,
        "manifest_sha256": sha256_bytes(manifest_payload),
        "files": {
            relative: {"bytes": len(payloads[relative]),
                       "sha256": sha256_bytes(payloads[relative])}
            for relative in sorted(payloads)
        },
    }


def authenticate_staging(staging: Path, plan_path: Path, plan_sha256: str,
                         data_manifest: Path) -> tuple[str, Path]:
    """Phase 1 of recovery: authenticate one staging directory, change nothing.

    Returns (action, staged_manifest_path) where action is one of
    "rollback" (root not yet renamed), "complete_manifest_link" (root
    renamed, manifest missing), or "clean_completed" (both names published).
    Every hash is verified here, before any mutation, so stale staging is
    never cleaned up or completed without authentication.
    """
    journal_path = staging / JOURNAL_NAME
    require(journal_path.is_file(), f"staged publication has no journal: {staging}")
    journal = load_json(journal_path)
    require(isinstance(journal, dict), "publish journal must be an object")
    require(set(journal) == {"schema", "plan_sha256", "data_root", "data_manifest",
                             "manifest_sha256", "files"},
            "publish journal keys differ")
    require(journal.get("schema") == JOURNAL_SCHEMA, "unexpected publish journal schema")
    journal_plan_sha256 = require_sha256(journal.get("plan_sha256"), "journal plan SHA-256")
    require(sha256_file(plan_path) == journal_plan_sha256 == plan_sha256,
            "staged publication plan SHA-256 does not match the current plan")
    root_relative = require_relative({"path": journal.get("data_root")})
    require(root_relative == EXPECTED_DATA_ROOT.relative_to(ROOT).as_posix(),
            "staged publication data root differs")
    manifest_relative = require_relative({"path": journal.get("data_manifest")})
    require((ROOT / manifest_relative).resolve() == data_manifest.resolve(),
            "staged publication data manifest differs")
    manifest_sha256 = require_sha256(journal.get("manifest_sha256"),
                                     "journal manifest SHA-256")
    files = journal.get("files")
    require(isinstance(files, dict) and files, "publish journal files must be nonempty")
    expected: dict[str, tuple[int, str]] = {}
    for relative, record in files.items():
        require(isinstance(relative, str) and isinstance(record, dict)
                and set(record) == {"bytes", "sha256"},
                "invalid publish journal file record")
        canonical = require_relative({"path": relative})
        require(canonical == relative, f"non-canonical journal path: {relative}")
        require(relative.startswith(root_relative + "/"),
                f"journal file outside the data root: {relative}")
        byte_count = record.get("bytes")
        require(is_int(byte_count) and int(byte_count) >= 0,
                f"invalid journal byte count: {relative}")
        expected[relative] = (int(byte_count),
                              require_sha256(record.get("sha256"), f"journal SHA-256 for {relative}"))

    staged_manifest = staging / manifest_relative
    require(staged_manifest.is_file(), f"staged manifest is missing: {staging}")
    require(sha256_file(staged_manifest) == manifest_sha256,
            "staged manifest hash differs from the journal")

    root_exists = EXPECTED_DATA_ROOT.exists()
    manifest_exists = data_manifest.exists()
    require(root_exists or not manifest_exists,
            "staged publication state is inconsistent: manifest without data root")

    # Every journal file must exist in exactly one location with matching bytes.
    for relative, (byte_count, digest) in expected.items():
        staged_copy = staging / relative
        final_copy = ROOT / relative
        staged_present = staged_copy.is_file()
        final_present = final_copy.is_file()
        require(staged_present != final_present,
                f"journal file must exist in exactly one location: {relative}")
        location = final_copy if final_present else staged_copy
        require(not location.is_symlink(), f"symlink in staged publication: {relative}")
        require(location.stat().st_size == byte_count
                and sha256_file(location) == digest,
                f"staged publication file hash differs: {relative}")

    # No unexpected files may hide in the staging directory or the data root.
    for path in staging.rglob("*"):
        require(not path.is_symlink(), f"symlink in staged publication: {path}")
        if path.is_file():
            relative = path.relative_to(staging).as_posix()
            require(relative in (JOURNAL_NAME, manifest_relative) or relative in expected,
                    f"unexpected file in staged publication: {relative}")
    if root_exists:
        for path in EXPECTED_DATA_ROOT.rglob("*"):
            require(not path.is_symlink(), f"symlink in staged publication: {path}")
            if path.is_file():
                relative = path.relative_to(ROOT).as_posix()
                require(relative in expected,
                        f"unexpected file in published data root: {relative}")
    if manifest_exists:
        require(sha256_file(data_manifest) == manifest_sha256,
                "published manifest hash differs from the journal")

    if root_exists and manifest_exists:
        return "clean_completed", staged_manifest
    if root_exists:
        return "complete_manifest_link", staged_manifest
    return "rollback", staged_manifest


def recover_staged_publications(plan_path: Path, plan_sha256: str,
                                data_manifest: Path) -> dict[str, list[str]]:
    """Recover stale staged publications after a kill between the two renames.

    True simultaneous atomic rename of the data root and the manifest is
    impossible, so the transaction is journaled instead of claimed atomic.
    Phase 1 authenticates every staging directory (plan hash plus every
    staged/final file hash) before anything is modified; phase 2 then either
    completes the manifest link, rolls back unrenamed staging, or cleans up
    staging left after a completed link. Any authentication failure raises
    before any mutation, failing closed with all bytes left in place.
    """
    require_sha256(plan_sha256, "--plan-sha256")
    eval_root = ROOT / "eval"
    require(eval_root.is_dir(), "eval root is missing")
    stale = sorted(path for path in eval_root.glob(STAGING_PREFIX + "*") if path.is_dir())
    authenticated = [
        (staging, *authenticate_staging(staging, plan_path, plan_sha256, data_manifest))
        for staging in stale
    ]
    actions: dict[str, list[str]] = {
        "rolled_back": [], "completed_manifest_link": [], "cleaned_completed": [],
    }
    for staging, action, staged_manifest in authenticated:
        label = staging.name
        if action == "complete_manifest_link":
            require(not data_manifest.exists(),
                    "data manifest appeared before recovery link")
            os.link(staged_manifest, data_manifest)
            shutil.rmtree(staging)
            actions["completed_manifest_link"].append(label)
        elif action == "clean_completed":
            shutil.rmtree(staging)
            actions["cleaned_completed"].append(label)
        else:
            shutil.rmtree(staging)
            actions["rolled_back"].append(label)
    return actions


def verify_recovered_publication(payloads: dict[str, bytes], manifest_payload: bytes,
                                 data_manifest: Path) -> None:
    """Fail-closed check that a recovered publication matches this call's intent."""
    require(EXPECTED_DATA_ROOT.is_dir(), "recovered data root is missing")
    require(data_manifest.is_file(), "recovered data manifest is missing")
    on_disk = load_json(data_manifest)
    intended = json.loads(manifest_payload.decode("utf-8"),
                          object_pairs_hook=strict_object,
                          parse_constant=reject_json_constant)
    require(isinstance(on_disk, dict) and isinstance(intended, dict),
            "recovered manifest must be an object")
    require(set(on_disk) == set(intended), "recovered manifest keys differ")
    for key in intended:
        if key == "created_utc":
            require(isinstance(on_disk[key], str) and bool(on_disk[key])
                    and isinstance(intended[key], str) and bool(intended[key]),
                    "recovered manifest created_utc is invalid")
        else:
            require(on_disk[key] == intended[key],
                    f"recovered manifest field differs: {key}")
    actual: dict[str, Path] = {}
    for path in EXPECTED_DATA_ROOT.rglob("*"):
        require(not path.is_symlink(), f"symlink in recovered data root: {path}")
        if path.is_file():
            actual[path.relative_to(ROOT).as_posix()] = path
    require(set(actual) == set(payloads), "recovered data root file set differs")
    for relative, path in actual.items():
        payload = payloads[relative]
        require(path.stat().st_size == len(payload)
                and sha256_file(path) == sha256_bytes(payload),
                f"recovered file bytes differ: {relative}")


def publish_data(payloads: dict[str, bytes], manifest_payload: bytes,
                 plan_path: Path, plan_sha256: str, data_manifest: Path) -> int:
    """Stage every byte, journal the plan, then publish two names with recovery.

    This is a journaled recoverable transaction, not an atomic rename: the
    data root and the top-level manifest cannot be renamed simultaneously.
    The journal pins the plan SHA-256 and every staged file hash before the
    root rename, and the next invocation authenticates the plan hash and
    every staged/final file hash before completing the manifest link or
    rolling back. All writes remain exclusive; no existing file is modified.
    """
    require(len(payloads) == 36, f"expected 36 payloads, got {len(payloads)}")
    recovery = recover_staged_publications(plan_path, plan_sha256, data_manifest)
    if EXPECTED_DATA_ROOT.exists() or data_manifest.exists():
        require(EXPECTED_DATA_ROOT.is_dir() and data_manifest.is_file(),
                "refusing to overwrite incomplete existing output")
        require(bool(recovery["completed_manifest_link"] or recovery["cleaned_completed"]),
                "refusing to overwrite existing output without an authenticated staged journal")
        verify_recovered_publication(payloads, manifest_payload, data_manifest)
        return len(payloads)
    require(sha256_file(plan_path) == plan_sha256, "plan changed before staging")
    eval_root = ROOT / "eval"
    require(eval_root.is_dir(), "eval root is missing")
    root_relative = EXPECTED_DATA_ROOT.relative_to(ROOT).as_posix()
    manifest_relative = data_manifest.relative_to(ROOT).as_posix()
    staging = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=eval_root))
    staged_root = staging / root_relative
    staged_manifest = staging / manifest_relative
    root_published = False
    manifest_published = False
    try:
        for relative in sorted(payloads):
            require_relative({"path": relative})
            require(relative.startswith(root_relative + "/"),
                    f"payload outside fresh root: {relative}")
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            write_exclusive(destination, payloads[relative])
        write_exclusive(staged_manifest, manifest_payload)
        journal = build_publish_journal(payloads, manifest_payload, plan_sha256,
                                        root_relative, manifest_relative)
        write_exclusive(staging / JOURNAL_NAME, json_bytes(journal))
        for relative, payload in payloads.items():
            require((staging / relative).read_bytes() == payload,
                    f"staged payload differs: {relative}")
        require(sha256_file(staged_manifest) == sha256_bytes(manifest_payload),
                "staged manifest differs")
        require(not EXPECTED_DATA_ROOT.exists() and not data_manifest.exists(),
                "final output appeared during staging")
        require(sha256_file(plan_path) == plan_sha256, "plan changed during staging")
        staged_root.rename(EXPECTED_DATA_ROOT)
        root_published = True
        require(not data_manifest.exists(), "data manifest appeared before link")
        os.link(staged_manifest, data_manifest)
        manifest_published = True
        return len(payloads)
    except Exception:
        if root_published and not manifest_published and EXPECTED_DATA_ROOT.exists():
            EXPECTED_DATA_ROOT.rename(staged_root)
            root_published = False
        raise
    finally:
        if not root_published or manifest_published:
            shutil.rmtree(staging, ignore_errors=True)


def write_failure_receipt(args: argparse.Namespace, error: Exception) -> Path:
    timestamp = datetime.now(timezone.utc)
    path = ROOT / "receipts" / (
        "exact-scaling-data-preparation-failure-"
        + timestamp.strftime("%Y%m%dT%H%M%S.%fZ") + ".json"
    )
    staging = [
        candidate.relative_to(ROOT).as_posix()
        for candidate in sorted((ROOT / "eval").glob(".exact-scaling-staging-*"))
    ]
    payload = {
        "schema": "muse-glimmer-15-exact-scaling-data-preparation-failure-v1",
        "status": "FAIL_DATA_PREPARATION",
        "created_utc": timestamp.isoformat(),
        "plan_path": args.plan.relative_to(ROOT).as_posix(),
        "plan_sha256": args.plan_sha256,
        "error": f"{type(error).__name__}: {error}",
        "data_root_exists": EXPECTED_DATA_ROOT.exists(),
        "data_manifest_exists": args.data_manifest.exists(),
        "staging_directories": staging,
        "recovery": "Staged publication is journaled and recoverable, not atomic: the next invocation authenticates the plan hash and every staged/final file hash before completing the manifest link or rolling back. If data_root_exists is true, preserve it for manual inspection and do not delete it blindly.",
    }
    write_exclusive(path, json_bytes(payload))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--plan-sha256", required=True,
                        help="current SHA-256 of the plan file; required to avoid a self-hash cycle")
    parser.add_argument("--data-manifest", type=Path, default=DEFAULT_DATA_MANIFEST)
    args = parser.parse_args()
    published = False
    try:
        require(args.plan.resolve() == DEFAULT_PLAN.resolve(), "--plan must name the frozen v2 plan")
        require(args.data_manifest.resolve() == DEFAULT_DATA_MANIFEST.resolve(),
                "--data-manifest must name prereg_exact_scaling_data_v2.json")
        require(args.plan.is_file(), f"plan does not exist: {args.plan}")
        eval_root = ROOT / "eval"
        require(eval_root.is_dir(), "eval root is missing")
        staged = any(path.is_dir() for path in eval_root.glob(STAGING_PREFIX + "*"))
        if not staged:
            require(not EXPECTED_DATA_ROOT.exists(),
                    f"refusing to overwrite data root {EXPECTED_DATA_ROOT}")
            require(not args.data_manifest.exists(),
                    f"refusing to overwrite data manifest {args.data_manifest}")
        # When staging directories exist, a previous invocation may have been
        # killed between the two publication renames; publish_data
        # authenticates the journal and every staged/final file hash before
        # completing the manifest link or rolling back.

        integrity = verify_plan_and_parents(args.plan, args.plan_sha256)
        plan = integrity["plan"]
        parent = integrity["parent"]
        require(isinstance(plan, dict) and isinstance(parent, dict), "invalid plan or parent")
        fresh_root = plan.get("fresh_calibration", {}).get("root")
        require(fresh_root == EXPECTED_DATA_ROOT.relative_to(ROOT).as_posix(),
                "plan fresh calibration root changed")
        tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

        # Build and verify every payload and the manifest before staging writes.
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
                "script_files_verified": integrity["script_files_verified"],
                "supporting_script_files_verified": integrity["supporting_script_files_verified"],
                "model_integrity_files_verified": integrity["model_integrity_files_verified"],
                "runtime_dependency_files_verified": integrity["runtime_dependency_files_verified"],
                "siliquant_checkout_revision": integrity["siliquant_revision"],
                "parent_data_files_verified_from_bytes": integrity["parent_data_files_verified_from_bytes"],
                "parent_heldout_files_verified_from_bytes": integrity["parent_heldout_files_verified_from_bytes"],
                "held_out_integrity_read": "SHA-256 integrity plus metadata-only disjointness reads; no token arrays, messages, or expected answers parsed",
                "independent_verifier": "verification/verify_exact_scaling_prereg.py",
            },
            "held_out_policy": {
                "eval_data_heldout_files_hashed_only": True,
                "eval_data_heldout_prompt_contents_parsed_as_model_inputs": False,
                "held_out_model_inputs_read": False,
                "held_out_used_for_arm_selection": False,
                "metadata_only_disjointness_reads": True,
                "source_test_rows_read_only_for_normalized_text_exclusion": True,
                "final_quality_eval_path": "eval/data/heldout",
            },
            "model_outputs_generated": False,
        }
        manifest_payload = json_bytes(manifest)
        require(sha256_file(args.plan) == integrity["plan_sha256"],
                "plan changed before manifest publish")
        recovered = EXPECTED_DATA_ROOT.exists() or args.data_manifest.exists()
        publish_data(payloads, manifest_payload, args.plan,
                     integrity["plan_sha256"], args.data_manifest)
        published = True
        print(json.dumps({
            "status": manifest["status"],
            "data_root": manifest["data_root"],
            "data_manifest": args.data_manifest.relative_to(ROOT).as_posix(),
            "plan_sha256": manifest["plan_sha256"],
            "files_created": len(files),
            "calibration": manifest["calibration"],
            "total_wikitext_tokens": total_tokens,
            "measured_overlap": overlap,
            "parent_heldout_hash_checks": integrity["parent_heldout_files_verified_from_bytes"],
            "supporting_script_files_verified": integrity["supporting_script_files_verified"],
            "model_integrity_files_verified": integrity["model_integrity_files_verified"],
            "runtime_dependency_files_verified": integrity["runtime_dependency_files_verified"],
            "siliquant_checkout_revision": integrity["siliquant_revision"],
            "staged_publish": True,
            "recovered_staged_publication": recovered,
        }, indent=2, sort_keys=True))
    except Exception as error:
        if not published:
            try:
                receipt = write_failure_receipt(args, error)
                print(f"FAIL_RECEIPT={receipt}", file=sys.stderr)
            except Exception as receipt_error:
                print(f"FAIL_RECEIPT_ERROR={type(receipt_error).__name__}: {receipt_error}",
                      file=sys.stderr)
        raise SystemExit(f"FAIL: {type(error).__name__}: {error}") from error


if __name__ == "__main__":
    main()
