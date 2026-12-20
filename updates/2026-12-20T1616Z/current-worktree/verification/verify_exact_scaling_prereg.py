#!/usr/bin/env python3
"""Fail-closed verification for the exact-scaling v2 plan and fresh data.

Stdlib plus pyarrow and tokenizers. No model or MLX modules are imported.
Parent held-out files are hashed as bytes. Data mode reads only explicitly
allowed metadata before token arrays and extracts only IDs, paths, hashes,
and tool names. Prompts, messages, expected answers, needles, DFlash contents,
and held-out token IDs are never parsed or used as model inputs. Fresh
WikiText selection and token counts are replayed from the source parquets.
Critical overlap and disjointness is recomputed from pinned bytes, never
trusted from declared zero totals.

Stdout is one deterministic JSON measurement object. Optional receipts add
environment and timestamps and are always written exclusively. Receipt-
producing plan/data/self-test runs require --mode-label I-B, I-O-B, or
I-B-Werror, stored at receipt top level outside the compared measurement
and validated against environment.sys_flags and sys_warnoptions. Compare
mode requires three distinct receipts carrying exactly those three
distinct labels with valid flags, correct schemas, and PASS measurements.
--plan-sha256 is mandatory for plan, data, and compare modes (self-test may
omit it), so a plan/data PASS can never be produced with
plan_sha256_argument_checked=false.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata as importlib_metadata
import json
from pathlib import Path, PurePosixPath
import platform
import re
import subprocess
import sys
import sysconfig
import tempfile

import pyarrow
import pyarrow.parquet as pq
import tokenizers
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = ROOT / "prereg_exact_scaling_plan_v2.json"
DEFAULT_DATA_MANIFEST = ROOT / "prereg_exact_scaling_data_v2.json"
PARENT_PATH = ROOT / "prereg_muse_glimmer_15_m1max.json"
TOKENIZER_PATH = ROOT / "models" / "bf16" / "tokenizer.json"
FRESH_ROOT = ROOT / "eval" / "exact-scaling-calibration"
FRESH_ROOT_REL = "eval/exact-scaling-calibration"
HELD_PREFIX = "eval/data/heldout/"

PLAN_SCHEMA = "muse-glimmer-15-exact-scaling-plan-v2"
DATA_SCHEMA = "muse-glimmer-15-exact-scaling-data-v2"
MEASUREMENT_SCHEMA = "muse-glimmer-15-exact-scaling-verifier-measurement-v2"
RECEIPT_SCHEMA = "muse-glimmer-15-exact-scaling-verifier-receipt-v2"

SCRIPT_PATHS = {
    "scripts/prepare_exact_scaling_data.py",
    "verification/verify_exact_scaling_prereg.py",
    "scripts/verify_exact_scaling_arm_selection.py",
}
SUPPORTING_SCRIPT_PATHS = {"scripts/verify_muse_gauges_live.py"}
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
HELD_OUT_FILE_COUNT = 29
EXPECTED_FRESH_FILES = 36
MODE_LABELS = ("I-B", "I-O-B", "I-B-Werror")
MODE_LABEL_FLAGS = {
    "I-B": {"isolated": 1, "optimize": 0, "dont_write_bytecode": 1, "error_warnings": False},
    "I-O-B": {"isolated": 1, "optimize": 1, "dont_write_bytecode": 1, "error_warnings": False},
    "I-B-Werror": {"isolated": 1, "optimize": 0, "dont_write_bytecode": 1, "error_warnings": True},
}
COMMON_MODE_FLAGS = {
    "isolated": 1, "ignore_environment": 1, "no_user_site": 1, "no_site": 0,
    "safe_path": 1, "debug": 0, "inspect": 0, "interactive": 0,
    "dont_write_bytecode": 1, "verbose": 0, "bytes_warning": 0,
    "quiet": 0, "dev_mode": 0,
}
RECEIPT_KEYS = {"schema", "status", "mode_label", "measurement", "environment", "details"}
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
OVERLAP_SIDES = ("against_parent_calibration", "against_parent_heldout")
CALIBRATION_KEYS = {
    "wikitext_validation_passages": 16,
    "python_files": 16,
    "multi_turn_tool_traces": 16,
    "synthetic_ocr_chart_images": 16,
}
HEX256 = re.compile(r"[0-9a-f]{64}")

BASE_MEASUREMENT_KEYS = {
    "schema", "mode", "status", "plan_sha256", "parent_preregistration_sha256",
    "tokenizer_sha256", "script_files_verified", "supporting_script_files_verified",
    "model_integrity_files_verified", "runtime_dependency_files_verified",
    "arm_selection_semantics_verified", "parent_source_files_verified",
    "evidence_files_verified", "parent_files_hashed",
    "held_out_files_hashed_only", "held_out_prompt_contents_parsed_as_model_inputs",
    "held_out_used_for_arm_selection",
}
MEASUREMENT_KEYS = {
    "plan": BASE_MEASUREMENT_KEYS | {
        "fresh_data_root_absent", "data_manifest_absent", "plan_sha256_argument_checked",
    },
    "data": BASE_MEASUREMENT_KEYS | {
        "plan_sha256_argument_checked", "data_manifest_sha256", "model_outputs_generated",
        "fresh_files_verified", "calibration_counts", "fresh_wikitext_token_metadata_total",
        "measured_overlap", "held_out_metadata_disjointness_only",
        "held_out_prompts_needles_dflash_contents_parsed",
        "held_out_token_ids_used_as_model_inputs",
        "fresh_wikitext_selection_replayed", "held_wikitext_mapping_reconstructed",
        "held_wikitext_decoded_sha256", "held_python_ranges_verified",
        "held_out_token_ids_parsed", "siliquant_checkout_verified",
    },
    "self-test": {"schema", "mode", "status", "tests", "project_data_reads", "project_writes"},
}
DATA_MANIFEST_KEYS = {
    "schema", "status", "plan_path", "plan_sha256", "created_utc", "local_only",
    "paid_cloud_runs_allowed", "publish_or_upload_authorized", "data_root",
    "tokenizer_path", "tokenizer_sha256", "calibration", "total_wikitext_tokens",
    "files", "measured_overlap", "parent_integrity", "held_out_policy",
    "model_outputs_generated",
}


def require(condition: bool, message: str) -> None:
    """Raise on failure; unlike assert, this remains active under python -O."""
    if not condition:
        raise RuntimeError(message)


def is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def require_sha256(value: object, label: str) -> str:
    require(isinstance(value, str) and HEX256.fullmatch(value) is not None,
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


def parse_json_bytes(payload: bytes, label: str = "JSON") -> object:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise RuntimeError(f"{label} is not UTF-8") from error
    return json.loads(
        text,
        object_pairs_hook=strict_object,
        parse_constant=reject_json_constant,
    )


def load_json(path: Path) -> object:
    return parse_json_bytes(path.read_bytes(), str(path))


def load_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line:
            continue
        row = parse_json_bytes(line.encode("utf-8"), f"{path}:{line_number}")
        require(isinstance(row, dict), f"non-object JSONL row: {path}:{line_number}")
        rows.append(row)
    return rows


def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def pretty_json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def hash_file(path: Path) -> tuple[int, str]:
    """Read file bytes only for size and SHA-256; never parse the content."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def safe_relative(value: object) -> str:
    """Return a canonical repo-relative POSIX path or fail closed."""
    require(isinstance(value, str) and bool(value), "path must be a nonempty string")
    require("\x00" not in value and "\\" not in value, f"unsafe path: {value}")
    require(re.match(r"^[A-Za-z]:", value) is None, f"unsafe drive path: {value}")
    path = PurePosixPath(value)
    require(not path.is_absolute(), f"absolute path is forbidden: {value}")
    require(".." not in path.parts and "." not in path.parts,
            f"parent or current path component is forbidden: {value}")
    require(path.as_posix() == value, f"non-canonical path: {value}")
    resolved = (ROOT / path).resolve()
    require(resolved.is_relative_to(ROOT.resolve()), f"path escapes repo: {value}")
    return value


def project_path(path: Path) -> Path:
    resolved = path.resolve()
    require(resolved.is_relative_to(ROOT.resolve()), f"CLI project path escapes repo: {path}")
    return resolved


def relative_to_root(path: Path) -> str:
    return project_path(path).relative_to(ROOT.resolve()).as_posix()


def verify_file_record(record: object) -> tuple[str, dict[str, object]]:
    require(isinstance(record, dict), "file pin must be an object")
    relative = safe_relative(record.get("path"))
    expected_bytes = record.get("bytes")
    require(is_int(expected_bytes) and int(expected_bytes) >= 0,
            f"invalid byte count for {relative}")
    expected_sha256 = require_sha256(record.get("sha256"), f"SHA-256 for {relative}")
    path = (ROOT / PurePosixPath(relative)).resolve()
    require(path.is_file(), f"missing file: {relative}")
    actual_bytes, actual_sha256 = hash_file(path)
    require(actual_bytes == expected_bytes, f"byte count changed: {relative}")
    require(actual_sha256 == expected_sha256, f"SHA-256 changed: {relative}")
    return relative, {"bytes": actual_bytes, "sha256": actual_sha256}


def entry_sha256(entry: object) -> str:
    """Extract a SHA-256 from a verified file record or a bare hash string."""
    if isinstance(entry, dict):
        return require_sha256(entry.get("sha256"), "file record SHA-256")
    return require_sha256(entry, "file hash")


def require_no_duplicate_paths(paths: list[str], label: str) -> None:
    seen: set[str] = set()
    for relative in paths:
        require(relative not in seen, f"duplicate {label} path: {relative}")
        seen.add(relative)


def require_pin_set(verified: dict[str, object], expected: set[str], label: str) -> None:
    require(set(verified) == expected, f"{label} paths differ: {sorted(verified)}")


def verify_pin_list(value: object, label: str) -> dict[str, dict[str, object]]:
    require(isinstance(value, list), f"{label} must be a list")
    verified: dict[str, dict[str, object]] = {}
    paths: list[str] = []
    for record in value:
        relative, actual = verify_file_record(record)
        paths.append(relative)
        verified[relative] = actual
    require_no_duplicate_paths(paths, label)
    return verified


def verify_supporting_scripts(
    plan: dict[str, object],
    scripts: dict[str, dict[str, object]],
) -> dict[str, dict[str, object]]:
    """Verify every supporting harness pin; fail if the harness changed.

    The key must be present and non-empty, the exact expected supporting
    path set is required, duplicate and unsafe paths are rejected, and any
    byte change to a supporting file fails the hash check.
    """
    value = plan.get("supporting_script_files")
    require(isinstance(value, list) and bool(value),
            "plan must pin supporting_script_files")
    supporting = verify_pin_list(value, "supporting_script_files")
    require_pin_set(supporting, SUPPORTING_SCRIPT_PATHS, "supporting_script_files")
    require(not (set(supporting) & set(scripts)),
            "supporting_script_files duplicates a required script pin")
    return supporting


def verify_plan_semantics(plan: dict[str, object]) -> None:
    """Recompute the owner-frozen experimental rules from the plan bytes."""
    require(plan.get("pareto_drq_allowed") is False, "plan allows Pareto or DRQ")
    require(plan.get("full_tier1_build_allowed") is False, "plan allows a full Tier 1 build")
    require(plan.get("model_outputs_before_fresh_data_manifest") is False,
            "plan allows model outputs before the fresh data manifest")
    owner = plan.get("owner_rulings")
    require(isinstance(owner, dict), "missing owner_rulings")
    require(owner.get("selection_metric")
            == "LAYER_OUTPUT_MSE_AGAINST_COMMON_ORIGINAL_BF16_OUTPUT",
            "owner selection metric differs")
    require(owner.get("relative_tie_threshold") == 1e-12,
            "owner relative tie threshold differs")
    require(owner.get("relative_tie_formula")
            == "abs(a-b) <= 1e-12 * max(1, abs(a), abs(b))",
            "owner relative tie formula differs")
    require(owner.get("tie_preference") == ["no_gauge", "floor", "ceil"],
            "owner tie preference differs")

    arm = plan.get("arm_selection")
    require(isinstance(arm, dict), "missing arm_selection")
    require(arm.get("scope")
            == "FRESH_ARM_SELECTION_LAYERS_0_AND_3_ONLY_NOT_A_TIER1_BUILD",
            "arm-selection scope differs")
    require(arm.get("layers") == [0, 3], "arm-selection layers differ")
    require(arm.get("candidate_arms") == ["no_gauge", "floor", "ceil"],
            "candidate arms differ")
    require(arm.get("tie_preference") == ["no_gauge", "floor", "ceil"],
            "arm tie preference differs")
    require(arm.get("input_source") == "eval/exact-scaling-calibration/wikitext.jsonl only",
            "arm input source differs")
    require(arm.get("input_passages") == 16, "arm input passage count differs")
    gauge = arm.get("gauge_rule")
    require(isinstance(gauge, dict), "missing gauge_rule")
    require(gauge.get("floor") == "2**clip(floor(log2(d)), -4, +4)",
            "floor gauge rule differs")
    require(gauge.get("ceil") == "2**clip(ceil(log2(d)), -4, +4)",
            "ceil gauge rule differs")
    for key in ("full_g1_included", "u128_included", "online_fwht_included"):
        require(gauge.get(key) is False, f"gauge rule {key} must be false")
    parity = arm.get("parity")
    require(isinstance(parity, dict), "missing parity rules")
    require(parity.get("references") == ["original BF16 forward", "original FP32 forward"],
            "parity references differ")
    require(parity.get("bf16_max_abs_threshold") == 0.02,
            "BF16 parity threshold differs")
    require(parity.get("fp32_max_abs_threshold") == 0.0001,
            "FP32 parity threshold differs")
    require(parity.get("quantized_bf16_max_abs_threshold") == 0.02,
            "quantized BF16 parity threshold differs")
    require(parity.get("no_gauge_required_exactly_zero") is True
            and parity.get("bitexact_storage_required") is True,
            "exact no-gauge or BF16 storage rule differs")
    quantization = arm.get("quantization")
    require(isinstance(quantization, dict), "missing quantization rules")
    require(quantization.get("library") == "MLX mx.quantize and mx.dequantize",
            "quantization library differs")
    require(quantization.get("bits") == 6 and quantization.get("group_size") == 64
            and quantization.get("mode") == "affine" and quantization.get("axis") == -1
            and quantization.get("input_dtype") == "BF16"
            and quantization.get("same_settings_for_every_arm") is True,
            "quantization settings differ")
    require(quantization.get("targets") == [
        "self_attn.o_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"
    ], "quantization targets differ")
    metric = arm.get("selection_metric")
    require(isinstance(metric, dict), "missing selection_metric")
    require(metric.get("error")
            == "FP64 squared error of quantized layer output versus original unquantized no-gauge BF16 layer output",
            "selection error metric differs")
    require(metric.get("reference") == "The same original BF16 output for every arm at each layer",
            "selection reference differs")
    require(metric.get("denominator")
            == "2 * total_tokens * 6656 across both layers; total_tokens * 6656 per layer",
            "selection denominator differs")
    require(metric.get("metric") == "global_squared_error_fp64 / (2 * total_tokens * 6656)",
            "selection metric formula differs")
    require(metric.get("weight_tensor_mse")
            == "Diagnostic only; never used for arm selection",
            "weight MSE is not diagnostic only")
    require(metric.get("relative_tie_threshold") == 1e-12
            and metric.get("relative_tie_formula")
            == "abs(a-b) <= 1e-12 * max(1, abs(a), abs(b))"
            and metric.get("tie_break") == "Compute the numeric minimum among eligible arms, include every arm satisfying relative_tie(value, minimum), then choose candidate_arms order within that set.",
            "selection relative tie rule differs")
    controls = arm.get("controls")
    require(isinstance(controls, dict), "missing controls")
    require(controls.get("global_controls_must_pass") is True
            and controls.get("any_required_check_failure_halts_run") is True
            and controls.get("noop_bf16_exactly_zero") is True
            and controls.get("floor_and_ceil_d_v_and_d_mlp_nonidentity") is True
            and controls.get("bitexact_storage_all_transformed_tensors") is True
            and controls.get("arbitrary_d_combined_bf16_must_exceed") == 0.02
            and controls.get("wrong_geometry_bf16_must_exceed") == 0.02,
            "global control rules differ")
    sequence = arm.get("execution_sequence")
    require(isinstance(sequence, list) and len(sequence) == 6
            and all(isinstance(step, str) and bool(step) for step in sequence),
            "execution sequence must contain six nonempty steps")
    require("before any quantization" in sequence[1]
            and "both layers 0 and 3" in sequence[1],
            "Phase 1 does not cover both layers before quantization")
    require("Phase 2" in sequence[3] and "one DecoderLayer at a time" in sequence[3],
            "Phase 2 one-layer rule differs")
    require("ANY failed required check" in str(arm.get("failure_rule")),
            "arm failure rule differs")
    memory = arm.get("memory")
    require(isinstance(memory, dict)
            and memory.get("streaming") == "O(1 layer)"
            and memory.get("max_resident_decoder_layers") == 1
            and memory.get("peak_rss_max_bytes") == 8589934592
            and memory.get("peak_rss_scope")
            == "DARWIN_RUSAGE_SELF_HIGH_WATER_MARK; not a direct Metal unified-memory measurement"
            and memory.get("full_model_instantiated") is False,
            "memory rules differ")
    output = arm.get("output")
    require(isinstance(output, dict)
            and output.get("three_isolated_modes_required") is True
            and output.get("mode_labels") == list(MODE_LABELS)
            and output.get("pass_status") == "PASS_ARM_SELECTION_ONLY_NOT_TIER1_BUILD"
            and output.get("failure_receipt_schema")
            == "muse-glimmer-15-exact-scaling-arm-selection-failure-v2"
            and output.get("exact_measurement_keys_required") is True
            and output.get("compare_measurement_objects") is True
            and output.get("compare_requires_distinct_receipt_paths") is True
            and output.get("compare_pass_receipts_only") is True
            and output.get("compare_requires_empty_failed_required_checks") is True
            and output.get("compare_rebinds_current_plan_data_prereg_and_git_head") is True
            and output.get("compare_recomputes_metrics_and_selected_arm") is True
            and output.get("atomic_exclusive_receipt_publication") is True
            and output.get("log_written_before_receipt") is True
            and output.get("exclusive_writes") is True,
            "output comparison rules differ")
    integrity = plan.get("generated_input_integrity")
    require(isinstance(integrity, dict)
            and integrity.get("data_manifest_and_prereg_receipt_git_tracked_clean_required") is True
            and integrity.get("prereg_mode_receipts_git_tracked_clean_required") is True
            and integrity.get("plan_and_scripts_git_tracked_clean_required") is True
            and integrity.get("record_git_head") is True
            and integrity.get("runtime_source_pins_verified_before_import") is True
            and integrity.get("live_model_tensor_sha256_required") is True
            and integrity.get("prereg_receipt_schema") == RECEIPT_SCHEMA,
            "generated input integrity rules differ")
    fresh = plan.get("fresh_calibration")
    require(isinstance(fresh, dict)
            and fresh.get("root") == FRESH_ROOT_REL
            and fresh.get("data_manifest") == "prereg_exact_scaling_data_v2.json"
            and fresh.get("expected_files") == EXPECTED_FRESH_FILES
            and fresh.get("calibration") == CALIBRATION_KEYS
            and fresh.get("wikitext_selection_independent_replay_required") is True
            and fresh.get("wikitext_tokenizer_reencode_required") is True
            and fresh.get("overlap_metric_keys") == list(OVERLAP_KEYS)
            and fresh.get("image_generation")
            == "Fixed 5x7 bitmap glyphs and RGB scanlines with filter 0; PNG zlib streams use fixed uncompressed DEFLATE blocks so system fonts, Pillow, and zlib versions cannot change bytes.",
            "fresh calibration rules differ")
    publication = fresh.get("publication")
    require(isinstance(publication, dict)
            and publication.get("staged_directory_required") is True
            and publication.get("rollback_on_partial_failure") is True
            and publication.get("journaled_crash_recovery_required") is True
            and publication.get("atomic_two_name_rename_claimed") is False
            and publication.get("failure_receipt_required") is True
            and publication.get("direct_writes_to_frozen_root_allowed") is False,
            "fresh publication rules differ")
    overlap_rules = fresh.get("overlap_rules")
    require(isinstance(overlap_rules, dict) and set(overlap_rules) == {
        "wikitext_exact_text_hashes", "held_out_wikitext_mapping",
        "held_out_python_mapping", "tool_normalized_content",
    } and all(isinstance(value, str) and bool(value) for value in overlap_rules.values()),
            "fresh overlap rules differ")
    held_out = fresh.get("held_out_policy")
    require(isinstance(held_out, dict)
            and held_out.get("parent_files_hashed_only") is True
            and held_out.get("metadata_only_disjointness_reads") is True
            and held_out.get("held_out_token_ids_parsed") is False
            and held_out.get("held_out_tool_messages_parsed") is False
            and held_out.get("held_out_image_expected_answers_parsed") is False
            and held_out.get("held_out_actual_wikitext_read") == "SHA-256 only"
            and held_out.get("prompt_contents_parsed_as_model_inputs") is False
            and held_out.get("held_out_used_for_arm_selection") is False,
            "fresh held-out policy differs")
    external = plan.get("external_dependencies")
    require(isinstance(external, dict), "missing external_dependencies")
    checkout = external.get("siliquant_checkout")
    upstream = plan.get("upstream_commits")
    require(isinstance(upstream, dict), "missing upstream_commits")
    revision = checkout.get("revision") if isinstance(checkout, dict) else None
    require(isinstance(checkout, dict)
            and checkout.get("tracked_in_this_repository") is False
            and checkout.get("live_revision_and_clean_status_required") is True
            and isinstance(revision, str)
            and re.fullmatch(r"[0-9a-f]{40}", revision) is not None
            and upstream.get("siliquant") == revision,
            "external siliquant pin differs")


def verify_model_integrity(plan: dict[str, object]) -> int:
    """Verify model files, revision declaration, index, and all 48 tensor pins."""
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
    for key, relative_expected in expected.items():
        relative, _ = verify_file_record(integrity.get(key))
        require(relative == relative_expected, f"unexpected {key} path: {relative}")
    embed_sha = require_sha256(integrity.get("embed_full_key_sha256"),
                               "model embed full-key SHA-256")
    calibration = load_json(ROOT / expected["calibration_receipt"])
    require(isinstance(calibration, dict) and isinstance(calibration.get("embed"), dict),
            "calibration receipt embed record is missing")
    require(calibration["embed"].get("full_key_sha256") == embed_sha,
            "calibration embed hash differs from model_integrity")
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
    """Independently hash every installed mlx_vlm source and provenance file."""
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
        relative = safe_relative(record.get("path"))
        require(relative not in seen, f"duplicate runtime pin: {relative}")
        seen.add(relative)
        path = purelib / PurePosixPath(relative)
        require(path.is_file() and not path.is_symlink(), f"missing runtime file: {relative}")
        byte_count, digest = hash_file(path)
        require(byte_count == record.get("bytes") and is_int(record.get("bytes"))
                and int(byte_count) >= 0, f"runtime byte count differs: {relative}")
        require(digest == require_sha256(record.get("sha256"), "runtime SHA-256"),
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


def verify_plan(plan_path: Path, expected_plan_sha256: str) -> dict[str, object]:
    path = project_path(plan_path)
    require(path.is_file(), f"plan does not exist: {path}")
    payload = path.read_bytes()
    actual_plan_sha256 = sha256_bytes(payload)
    expected = require_sha256(expected_plan_sha256, "--plan-sha256")
    require(actual_plan_sha256 == expected,
            f"plan SHA-256 mismatch: expected {expected}, got {actual_plan_sha256}")
    plan = parse_json_bytes(payload, "plan")
    require(isinstance(plan, dict), "plan must be an object")
    require(plan.get("schema") == PLAN_SCHEMA, "unexpected plan schema")
    require(plan.get("status") == "FROZEN_BEFORE_DATA", "plan is not FROZEN_BEFORE_DATA")
    require(plan.get("local_only") is True, "plan local_only must be true")
    require(plan.get("paid_cloud_runs_allowed") is False,
            "plan paid_cloud_runs_allowed must be false")
    require(plan.get("publish_or_upload_authorized") is False,
            "plan publish_or_upload_authorized must be false")
    require(plan.get("custom_metal_before_tier1") is False,
            "plan custom_metal_before_tier1 must be false")
    verify_plan_semantics(plan)
    siliquant_revision = verify_siliquant_checkout(plan)

    scripts_value = plan.get("script_files")
    require(isinstance(scripts_value, list) and len(scripts_value) == 3,
            "plan must contain exactly three script_files pins")
    scripts = verify_pin_list(scripts_value, "script_files")
    require_pin_set(scripts, SCRIPT_PATHS, "script_files")
    supporting = verify_supporting_scripts(plan, scripts)

    optional_counts: dict[str, int] = {}
    collection_hashes: dict[str, dict[str, str]] = {}
    for collection in ("parent_source_files", "evidence"):
        value = plan.get(collection)
        require(isinstance(value, list) and bool(value), f"missing {collection}")
        records = verify_pin_list(value, collection)
        for relative in records:
            require(not relative.startswith(HELD_PREFIX), f"held-out path in {collection}")
        collection_hashes[collection] = {
            relative: str(actual["sha256"]) for relative, actual in records.items()
        }
        optional_counts[collection] = len(records)

    required_receipts = plan.get("required_receipts")
    require(isinstance(required_receipts, dict) and bool(required_receipts),
            "missing required_receipts")
    require("prereg_verification" in required_receipts,
            "missing prereg_verification receipt path")
    for label, value in required_receipts.items():
        require(isinstance(label, str) and bool(label), "invalid required_receipts key")
        safe_relative(value)

    parent_pin = plan.get("parent_preregistration")
    require(isinstance(parent_pin, dict), "parent_preregistration must be an object")
    parent_relative, parent_actual = verify_file_record(parent_pin)
    require(parent_relative == PARENT_PATH.relative_to(ROOT).as_posix(),
            "unexpected parent_preregistration path")
    parent = load_json(PARENT_PATH)
    require(isinstance(parent, dict), "parent preregistration must be an object")
    require(is_int(plan.get("random_seed")) and is_int(parent.get("random_seed"))
            and plan.get("random_seed") == parent.get("random_seed"),
            "plan and parent random_seed must be equal integers")
    for key in PARENT_KEYS:
        require(key in plan and key in parent, f"missing parent key: {key}")
        require(plan[key] == parent[key], f"plan {key} differs from parent")

    parent_files = parent.get("files")
    require(isinstance(parent_files, list), "parent files must be a list")
    require(plan.get("parent_data_files") == parent_files,
            "parent_data_files must exactly equal parent files")
    parent_hashes: dict[str, str] = {}
    held_out_count = 0
    for record in parent_files:
        relative, actual = verify_file_record(record)
        require(relative not in parent_hashes, f"duplicate parent file: {relative}")
        parent_hashes[relative] = str(actual["sha256"])
        if relative.startswith(HELD_PREFIX):
            # This is a byte-only hash. No held-out JSON or JSONL is parsed here.
            held_out_count += 1
    require(held_out_count == HELD_OUT_FILE_COUNT,
            f"expected {HELD_OUT_FILE_COUNT} held-out files hashed only, got {held_out_count}")

    tokenizer_bytes, tokenizer_sha256 = hash_file(TOKENIZER_PATH)
    require(tokenizer_bytes > 0, "tokenizer is empty")
    require(tokenizer_sha256 == plan["tokenizer_sha256"],
            "live tokenizer hash differs from plan")
    require(tokenizer_sha256 == parent["tokenizer_sha256"],
            "live tokenizer hash differs from parent")
    model_integrity_files_verified = verify_model_integrity(plan)
    runtime_dependency_files_verified = verify_runtime_dependencies(plan)
    return {
        "plan": plan,
        "parent": parent,
        "plan_path": relative_to_root(path),
        "plan_sha256": actual_plan_sha256,
        "parent_preregistration_sha256": str(parent_actual["sha256"]),
        "parent_hashes": parent_hashes,
        "parent_source_hashes": collection_hashes["parent_source_files"],
        "parent_files_hashed": len(parent_hashes),
        "held_out_files_hashed_only": held_out_count,
        "tokenizer_sha256": tokenizer_sha256,
        "script_files_verified": len(scripts),
        "supporting_script_files_verified": len(supporting),
        "model_integrity_files_verified": model_integrity_files_verified,
        "runtime_dependency_files_verified": runtime_dependency_files_verified,
        "siliquant_revision": siliquant_revision,
        "arm_selection_semantics_verified": True,
        "parent_source_files_verified": optional_counts["parent_source_files"],
        "evidence_files_verified": optional_counts["evidence"],
    }


def plan_measurement(context: dict[str, object], mode: str) -> dict[str, object]:
    return {
        "schema": MEASUREMENT_SCHEMA,
        "mode": mode,
        "status": "PASS",
        "plan_sha256": context["plan_sha256"],
        "parent_preregistration_sha256": context["parent_preregistration_sha256"],
        "tokenizer_sha256": context["tokenizer_sha256"],
        "script_files_verified": context["script_files_verified"],
        "supporting_script_files_verified": context["supporting_script_files_verified"],
        "model_integrity_files_verified": context["model_integrity_files_verified"],
        "runtime_dependency_files_verified": context["runtime_dependency_files_verified"],
        "arm_selection_semantics_verified": context["arm_selection_semantics_verified"],
        "parent_source_files_verified": context["parent_source_files_verified"],
        "evidence_files_verified": context["evidence_files_verified"],
        "parent_files_hashed": context["parent_files_hashed"],
        "held_out_files_hashed_only": context["held_out_files_hashed_only"],
        "held_out_prompt_contents_parsed_as_model_inputs": False,
        "held_out_used_for_arm_selection": False,
    }


def run_plan(args: argparse.Namespace) -> tuple[dict[str, object], dict[str, object]]:
    context = verify_plan(args.plan, args.plan_sha256)
    data_manifest = project_path(args.data_manifest)
    require(not FRESH_ROOT.exists(), "fresh data root must be absent in plan mode")
    require(not data_manifest.exists(), "data manifest must be absent in plan mode")
    measurement = plan_measurement(context, "plan")
    measurement.update({
        "fresh_data_root_absent": True,
        "data_manifest_absent": True,
        "plan_sha256_argument_checked": args.plan_sha256 is not None,
    })
    details = {
        "plan_path": context["plan_path"],
        "plan_sha256": context["plan_sha256"],
        "data_manifest_path": relative_to_root(data_manifest),
    }
    return measurement, details


def metadata_rows(value: object, label: str, count: int | None = None) -> list[dict[str, object]]:
    require(isinstance(value, list), f"{label} must be a list")
    require(all(isinstance(row, dict) for row in value), f"{label} must contain objects")
    rows = list(value)
    if count is not None:
        require(len(rows) == count, f"{label} must contain {count} rows, got {len(rows)}")
    return rows


def source_row(row: dict[str, object], label: str) -> int:
    value = row.get("source_row")
    require(is_int(value) and int(value) >= 0, f"invalid source_row in {label}")
    return int(value)


def norm(text: str) -> str:
    return " ".join(text.split()).casefold()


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


def metadata_sha256(row: dict[str, object], label: str) -> str:
    return require_sha256(row.get("sha256"), label)


def metadata_path(row: dict[str, object], key: str, label: str) -> str:
    require(key in row, f"missing {key} in {label}")
    return safe_relative(row.get(key))


def metadata_prefix_before_token_count(path: Path) -> tuple[str, int]:
    """Read through token_count only; never read the following token_ids array."""
    lines: list[bytes] = []
    token_count: int | None = None
    with path.open("rb") as handle:
        for line in handle:
            if line.startswith(b'  "token_count":'):
                raw = line.split(b":", 1)[1].strip()
                require(raw.endswith(b","), f"invalid token_count line: {path}")
                token_count = int(raw[:-1])
                break
            lines.append(line)
    require(token_count is not None and token_count > 0,
            f"token_count marker missing: {path}")
    prefix = b"".join(lines)
    require(b'"token_ids"' not in prefix,
            f"token_ids reached in metadata prefix: {path}")
    return prefix.decode("utf-8"), int(token_count)


def metadata_array_before_token_count(path: Path, key: str) -> list[dict[str, object]]:
    """Independently parse flat metadata objects without loading token arrays."""
    text, _token_count = metadata_prefix_before_token_count(path)
    matches = list(re.finditer(rf'"{re.escape(key)}"\s*:\s*\[', text))
    require(len(matches) == 1, f"expected one {key} array: {path}")
    start = matches[0].end()
    end = text.find("]", start)
    require(end >= 0, f"unterminated {key} array: {path}")
    body = text[start:end]
    object_pattern = re.compile(r"\{[^{}]*\}", re.DOTALL)
    objects = list(object_pattern.finditer(body))
    residual = object_pattern.sub("", body)
    require(not residual.strip(" \t\r\n,"),
            f"unexpected content in {key} metadata array: {path}")
    require(objects, f"empty {key} metadata array: {path}")
    rows = [parse_json_bytes(match.group(0).encode("utf-8"),
                             f"{path}:{key}:{index}")
            for index, match in enumerate(objects)]
    require(all(isinstance(row, dict) for row in rows),
            f"non-object {key} metadata row: {path}")
    require(text[end + 1:].strip() in ("", ","),
            f"unexpected data after {key} array: {path}")
    return rows


def scan_metadata_string(text: str, index: int) -> tuple[str, int]:
    """Decode one JSON string token starting at text[index] == '"'.

    Independent of the producer's scanner: escape pairs are skipped to find
    the token boundary, then json.loads validates and decodes the exact
    token, so valid JSON escapes (including \\uXXXX) are accepted and
    malformed tokens fail closed.
    """
    require(index < len(text) and text[index] == '"', "metadata string token expected")
    cursor = index + 1
    while cursor < len(text):
        char = text[cursor]
        if char == '"':
            token = text[index:cursor + 1]
            try:
                value = json.loads(token)
            except json.JSONDecodeError as error:
                raise RuntimeError(f"malformed metadata string token: {token!r}") from error
            require(isinstance(value, str), "metadata string token is not a string")
            return value, cursor + 1
        cursor += 2 if char == "\\" else 1
    raise RuntimeError("unterminated metadata string token")


def metadata_field_values(line: bytes, key: str, top_level_only: bool) -> list[str]:
    """Collect every decoded JSON string value of `key` in one metadata line.

    String interiors are skipped token by token, so key-like text inside
    messages, prompts, or expected answers is never parsed; only real
    "key": "value" string fields are collected and decoded with json.loads.
    With top_level_only, only direct members of the top-level object count,
    which keeps nested tool_call ids out of the singleton id. Non-string
    values for the key fail closed.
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
            token, after = scan_metadata_string(text, index)
            cursor = after
            while cursor < len(text) and text[cursor] in " \t\r\n":
                cursor += 1
            if (token == key and cursor < len(text) and text[cursor] == ":"
                    and (not top_level_only or depth == 1)):
                cursor += 1
                while cursor < len(text) and text[cursor] in " \t\r\n":
                    cursor += 1
                require(cursor < len(text) and text[cursor] == '"',
                        f"metadata field {key} is not a string")
                value, index = scan_metadata_string(text, cursor)
                values.append(value)
                continue
            index = after
            continue
        if char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
            require(depth >= 0, "unbalanced metadata brackets")
        index += 1
    require(depth == 0, "unbalanced metadata brackets")
    return values


def image_metadata_only(path: Path) -> list[dict[str, object]]:
    """Extract only image ID and path, never expected answers or other fields."""
    rows: list[dict[str, object]] = []
    with path.open("rb") as handle:
        for line in handle:
            if line.strip():
                ids = metadata_field_values(line, "id", top_level_only=True)
                paths = metadata_field_values(line, "path", top_level_only=True)
                require(len(ids) == 1, f"expected exactly one top-level image id: {path}")
                require(len(paths) == 1, f"expected exactly one top-level image path: {path}")
                rows.append({"id": ids[0], "path": paths[0]})
    require(rows, f"empty image metadata: {path}")
    return rows


def tool_metadata_only(path: Path) -> list[dict[str, object]]:
    """Extract only tool IDs and function names, never messages or prompts."""
    rows: list[dict[str, object]] = []
    with path.open("rb") as handle:
        for line in handle:
            if not line.strip():
                continue
            ids = metadata_field_values(line, "id", top_level_only=True)
            require(len(ids) == 1, f"expected exactly one top-level tool id: {path}")
            names = sorted(set(metadata_field_values(line, "name", top_level_only=False)))
            require(names, f"tool function name missing: {path}")
            rows.append({"id": ids[0], "tool_names": names})
    require(rows, f"empty tool metadata: {path}")
    return rows


def function_names_from_value(value: object) -> set[str]:
    names: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "name" and isinstance(item, str) and item:
                names.add(item)
            else:
                names.update(function_names_from_value(item))
    elif isinstance(value, list):
        for item in value:
            names.update(function_names_from_value(item))
    return names


def require_zero_overlap(overlap: object) -> None:
    require(isinstance(overlap, dict), "overlap must be an object")
    require(set(overlap) == set(OVERLAP_SIDES), "overlap sides differ")
    for side in OVERLAP_SIDES:
        values = overlap[side]
        require(isinstance(values, dict), f"{side} must be an object")
        require(set(values) == set(OVERLAP_KEYS) | {"total"}, f"{side} keys differ")
        for key in OVERLAP_KEYS:
            require(is_int(values[key]) and int(values[key]) >= 0,
                    f"invalid overlap count: {side}/{key}")
        require(is_int(values["total"]) and int(values["total"]) >= 0
                and values["total"] == sum(int(values[key]) for key in OVERLAP_KEYS),
                f"invalid overlap total: {side}")
        require(values["total"] == 0, f"overlap must be zero: {side}: {values}")


def finish_overlap(cal: dict[str, int], held: dict[str, int]) -> dict[str, object]:
    require(set(cal) == set(OVERLAP_KEYS) and set(held) == set(OVERLAP_KEYS),
            "overlap metric keys differ")
    result: dict[str, object] = {}
    for side, values in zip(OVERLAP_SIDES, (cal, held)):
        copied = {key: int(values[key]) for key in OVERLAP_KEYS}
        copied["total"] = sum(copied.values())
        result[side] = copied
    require_zero_overlap(result)
    return result


def verify_fresh_files(data: dict[str, object]) -> dict[str, dict[str, object]]:
    require(FRESH_ROOT.is_dir(), "fresh data root is missing")
    for path in FRESH_ROOT.rglob("*"):
        require(not path.is_symlink(), f"symlink in fresh data root: {path}")
    actual_paths = {
        path.relative_to(ROOT).as_posix(): path
        for path in FRESH_ROOT.rglob("*") if path.is_file()
    }
    records = data.get("files")
    require(isinstance(records, list) and len(records) == EXPECTED_FRESH_FILES,
            f"data manifest must declare exactly {EXPECTED_FRESH_FILES} files")
    declared: dict[str, dict[str, object]] = {}
    for record in records:
        relative, actual = verify_file_record(record)
        require(relative.startswith(FRESH_ROOT_REL + "/"),
                f"declared file is outside fresh root: {relative}")
        require(relative not in declared, f"duplicate fresh file: {relative}")
        declared[relative] = actual
    require(set(declared) == set(actual_paths),
            "declared fresh file set differs from on-disk set")
    require(len(actual_paths) == EXPECTED_FRESH_FILES,
            f"on-disk fresh file count is not {EXPECTED_FRESH_FILES}")

    core = {
        f"{FRESH_ROOT_REL}/wikitext.jsonl",
        f"{FRESH_ROOT_REL}/python_manifest.json",
        f"{FRESH_ROOT_REL}/tool_traces.jsonl",
        f"{FRESH_ROOT_REL}/images.jsonl",
    }
    python_files = {
        relative for relative in declared
        if relative.startswith(f"{FRESH_ROOT_REL}/python/") and relative.endswith(".py")
    }
    image_files = {
        relative for relative in declared
        if relative.startswith(f"{FRESH_ROOT_REL}/images/") and relative.endswith(".png")
    }
    require(len(python_files) == 16, "fresh Python file count is not 16")
    require(len(image_files) == 16, "fresh image file count is not 16")
    require(set(declared) == core | python_files | image_files,
            "fresh file set has missing or unexpected file types")
    return declared


def python_paths_hashes_from_bytes(
    rows: list[dict[str, object]],
    label: str,
    frozen_hashes: dict[str, object],
    source_hashes: dict[str, str],
) -> tuple[set[str], set[str]]:
    """Recompute Python paths and hashes from pinned bytes, not declarations.

    Every metadata row must agree with the hash-verified frozen copy and with
    the pinned siliquant source bytes; otherwise verification fails closed.
    The metadata files themselves are hash-pinned parent files.
    """
    paths: set[str] = set()
    hashes: set[str] = set()
    for row in rows:
        source_path = metadata_path(row, "source_path", label)
        declared = metadata_sha256(row, f"{label} SHA-256")
        frozen = metadata_path(row, "frozen_path", label)
        require(frozen in frozen_hashes,
                f"{label} frozen file was not hash-verified: {frozen}")
        byte_hash = entry_sha256(frozen_hashes[frozen])
        require(byte_hash == declared,
                f"{label} metadata hash differs from verified bytes: {frozen}")
        source_pin = "siliquant/" + source_path
        require(source_pin in source_hashes,
                f"{label} source file is not pinned: {source_pin}")
        require(source_hashes[source_pin] == byte_hash,
                f"{label} source bytes differ from the frozen copy: {source_path}")
        paths.add(source_path)
        hashes.add(byte_hash)
    return paths, hashes


def recompute_overlap(
    fresh_hashes: dict[str, dict[str, object]],
    parent_hashes: dict[str, str],
    source_hashes: dict[str, str],
    parent: dict[str, object],
    tokenizer: Tokenizer,
) -> tuple[dict[str, object], dict[str, int], int, dict[str, object]]:
    cal: dict[str, int] = {key: 0 for key in OVERLAP_KEYS}
    held: dict[str, int] = {key: 0 for key in OVERLAP_KEYS}
    source = (ROOT / "eval" / "data" / "source" / "wikitext" / "wikitext-2-raw-v1")
    validation = pq.read_table(
        source / "validation-00000-of-00001.parquet").column("text").to_pylist()
    test = pq.read_table(
        source / "test-00000-of-00001.parquet").column("text").to_pylist()
    fresh_wiki = load_jsonl(FRESH_ROOT / "wikitext.jsonl")
    parent_wiki = load_jsonl(ROOT / "eval" / "data" / "calibration" / "wikitext.jsonl")
    require(len(fresh_wiki) == len(parent_wiki) == 16,
            "WikiText calibration count is not 16")
    require(all(set(row) == {"source_row", "text", "tokens"} for row in fresh_wiki),
            "fresh WikiText row keys differ")
    parent_norms: set[str] = set()
    parent_rows: set[int] = set()
    parent_exact_hashes: set[str] = set()
    for row in parent_wiki:
        text = row.get("text")
        require(isinstance(text, str), "invalid parent WikiText text")
        parent_norms.add(norm(text))
        parent_rows.add(source_row(row, "parent WikiText"))
        parent_exact_hashes.add(sha256_bytes(text.encode("utf-8")))
    require(len(parent_rows) == 16, "parent WikiText source rows are not unique")
    all_test_norms = {norm(text) for text in test if norm(text)}

    # Independently replay the registered fresh selection from raw source rows.
    expected: list[dict[str, object]] = []
    expected_norms: set[str] = set()
    for row_index in range(max(parent_rows) + 1, len(validation)):
        text = validation[row_index]
        require(isinstance(text, str), f"non-string validation row {row_index}")
        cleaned = norm(text)
        if len(cleaned) < 80 or cleaned in expected_norms:
            continue
        if cleaned in parent_norms or cleaned in all_test_norms:
            continue
        ids = tokenizer.encode(text).ids
        if len(ids) < 24:
            continue
        expected.append({"source_row": row_index, "text": text, "tokens": len(ids)})
        expected_norms.add(cleaned)
        if len(expected) == 16:
            break
    require(len(expected) == 16, "independent WikiText selection did not yield 16 rows")
    require(fresh_wiki == expected, "fresh WikiText rows differ from independent selection replay")

    fresh_wiki_norms: set[str] = set()
    fresh_wiki_rows: set[int] = set()
    fresh_exact_hashes: set[str] = set()
    fresh_token_total = 0
    for row in fresh_wiki:
        text = row["text"]
        row_index = source_row(row, "fresh WikiText")
        require(0 <= row_index < len(validation) and text == validation[row_index],
                "fresh WikiText source mapping differs")
        ids = tokenizer.encode(text).ids
        require(len(ids) == row.get("tokens"), "fresh WikiText re-encoded token count differs")
        fresh_token_total += len(ids)
        fresh_wiki_norms.add(norm(text))
        fresh_wiki_rows.add(row_index)
        fresh_exact_hashes.add(sha256_bytes(text.encode("utf-8")))
    require(len(fresh_wiki_norms) == len(fresh_wiki_rows) == len(fresh_exact_hashes) == 16,
            "fresh WikiText norms, rows, or hashes are not unique")
    require(not (fresh_wiki_norms & all_test_norms),
            "fresh WikiText overlaps the complete source test split")
    cal["wikitext_norms"] = len(fresh_wiki_norms & parent_norms)
    cal["wikitext_exact_text_hashes"] = len(fresh_exact_hashes & parent_exact_hashes)

    # Reconstruct the held-out WikiText mapping without reading held token IDs.
    wiki_metadata_path = ROOT / "eval" / "data" / "heldout" / "wikitext_tokens.json"
    wiki_prefix, wiki_token_count = metadata_prefix_before_token_count(wiki_metadata_path)
    held_out = parent.get("held_out")
    require(isinstance(held_out, dict), "parent held_out config missing")
    require(wiki_token_count == held_out.get("wikitext_test_tokens"),
            "held-out WikiText token_count differs from parent plan")
    held_wiki_metadata = metadata_array_before_token_count(wiki_metadata_path, "source_rows")
    generated_ids: list[int] = []
    held_wiki_norms: set[str] = set()
    held_exact_hashes: set[str] = set()
    expected_start = 0
    reached_token_count = False
    for index, row in enumerate(held_wiki_metadata):
        require(expected_start < wiki_token_count,
                "held-out WikiText metadata continues after token_count")
        row_index = source_row(row, "held-out WikiText")
        start = row.get("start")
        end = row.get("end")
        require(is_int(start) and is_int(end) and int(start) == expected_start
                and int(end) > int(start), "held-out WikiText ranges are not contiguous")
        require(0 <= row_index < len(test), "held-out WikiText source row is out of range")
        text = test[row_index]
        require(isinstance(text, str), "invalid source test WikiText row")
        cleaned = norm(text)
        require(cleaned and cleaned not in parent_norms and cleaned not in held_wiki_norms,
                "held-out WikiText generator rules differ")
        ids = tokenizer.encode(text).ids + [200001]
        require(int(end) - int(start) == len(ids),
                "held-out WikiText token range length differs")
        generated_ids.extend(ids)
        held_wiki_norms.add(cleaned)
        held_exact_hashes.add(sha256_bytes(text.encode("utf-8")))
        expected_start = int(end)
        if expected_start >= wiki_token_count:
            require(index == len(held_wiki_metadata) - 1,
                    "held-out WikiText rows continue after reaching token_count")
            reached_token_count = True
            break
    require(reached_token_count and len(generated_ids) >= wiki_token_count,
            "held-out WikiText mapping did not reach token_count")
    generated_ids = generated_ids[:wiki_token_count]
    decoded = tokenizer.decode(generated_ids, skip_special_tokens=False)
    decoded_sha256 = sha256_bytes(decoded.encode("utf-8"))
    decoded_hash_matches = re.findall(
        r'"decoded_text_sha256"\s*:\s*"([0-9a-f]{64})"', wiki_prefix
    )
    require(len(decoded_hash_matches) == 1 and decoded_hash_matches[0] == decoded_sha256,
            "held-out WikiText decoded hash metadata differs")
    roundtrip_matches = re.findall(
        r'"decoded_roundtrip_exact"\s*:\s*(true|false)', wiki_prefix
    )
    require(len(roundtrip_matches) == 1, "held-out WikiText roundtrip metadata missing")
    computed_roundtrip = tokenizer.encode(decoded).ids == generated_ids
    require((roundtrip_matches[0] == "true") == computed_roundtrip,
            "held-out WikiText roundtrip metadata differs")
    held_text_path = ROOT / "eval" / "data" / "heldout" / "wikitext.txt"
    require(hash_file(held_text_path)[1] == decoded_sha256,
            "held-out WikiText actual text hash differs from reconstructed mapping")
    held["wikitext_norms"] = len(fresh_wiki_norms & held_wiki_norms)
    held["wikitext_exact_text_hashes"] = len(fresh_exact_hashes & held_exact_hashes)

    # Python source and frozen-copy hashes are recomputed from pinned bytes.
    fresh_python = metadata_rows(load_json(FRESH_ROOT / "python_manifest.json"),
                                 "fresh Python manifest", 16)
    parent_python = metadata_rows(
        load_json(ROOT / "eval" / "data" / "calibration" / "python_manifest.json"),
        "parent Python manifest", 16)
    python_metadata_path = ROOT / "eval" / "data" / "heldout" / "python_tokens.json"
    _python_prefix, python_token_count = metadata_prefix_before_token_count(python_metadata_path)
    require(python_token_count == held_out.get("python_tokens"),
            "held-out Python token_count differs from parent plan")
    held_python = metadata_array_before_token_count(python_metadata_path, "sources")
    require(len(held_python) == 16, "held-out Python sources must contain 16 records")
    expected_start = 0
    for row in held_python:
        start = row.get("start")
        end = row.get("end")
        require(is_int(start) and is_int(end) and int(start) == expected_start
                and int(end) > int(start), "held-out Python ranges are not contiguous")
        expected_start = int(end)
    require(expected_start >= python_token_count,
            "held-out Python mapping did not reach token_count after all source files")

    fresh_python_paths, fresh_python_hashes = python_paths_hashes_from_bytes(
        fresh_python, "fresh Python", fresh_hashes, source_hashes)
    parent_python_paths, parent_python_hashes = python_paths_hashes_from_bytes(
        parent_python, "parent Python", parent_hashes, source_hashes)
    held_python_paths, held_python_hashes = python_paths_hashes_from_bytes(
        held_python, "held-out Python", parent_hashes, source_hashes)
    require(len(fresh_python_paths) == len(fresh_python_hashes) == 16,
            "fresh Python paths or hashes are not unique")
    for row in fresh_python:
        frozen = metadata_path(row, "frozen_path", "fresh Python")
        declared_bytes = row.get("bytes")
        require(is_int(declared_bytes)
                and int(declared_bytes) == int(fresh_hashes[frozen]["bytes"]),
                f"fresh Python manifest byte count differs: {frozen}")
    cal["python_paths"] = len(fresh_python_paths & parent_python_paths)
    cal["python_hashes"] = len(fresh_python_hashes & parent_python_hashes)
    held["python_paths"] = len(fresh_python_paths & held_python_paths)
    held["python_hashes"] = len(fresh_python_hashes & held_python_hashes)

    # Tool messages are read only for fresh and parent calibration rows. Held-out
    # rows expose only IDs and function names through the metadata-only reader.
    fresh_tools = load_jsonl(FRESH_ROOT / "tool_traces.jsonl")
    parent_tools = load_jsonl(ROOT / "eval" / "data" / "calibration" / "tool_traces.jsonl")
    held_tools = tool_metadata_only(ROOT / "eval" / "data" / "heldout" / "tool_traces.jsonl")
    require(len(fresh_tools) == 16 and len(parent_tools) == 16 and len(held_tools) == 12,
            "tool trace counts differ")
    require([row.get("index") for row in fresh_tools] == list(range(100, 116)),
            "fresh tool indices must be 100..115")
    require(all(row.get("split") == "exact-scaling" for row in fresh_tools),
            "fresh tool split must be exact-scaling")

    def tool_ids_norms(rows: list[dict[str, object]]) -> tuple[set[str], set[str]]:
        ids: set[str] = set()
        norms: set[str] = set()
        for row in rows:
            trace_id = row.get("id")
            require(isinstance(trace_id, str) and bool(trace_id), "tool trace ID must be nonempty")
            ids.add(str(trace_id))
            norms.add(trace_content_norm(row))
        return ids, norms

    fresh_tool_ids, fresh_tool_norms = tool_ids_norms(fresh_tools)
    parent_tool_ids, parent_tool_norms = tool_ids_norms(parent_tools)
    held_tool_ids = {str(row["id"]) for row in held_tools}
    require(len(fresh_tool_ids) == 16 and len(held_tool_ids) == 12,
            "tool IDs are not unique")
    fresh_tool_names = function_names_from_value(fresh_tools)
    parent_tool_names = function_names_from_value(parent_tools)
    held_tool_names = {name for row in held_tools for name in row["tool_names"]}
    require(fresh_tool_names == {"synthetic_archive_weather"},
            "fresh tool function names differ")
    require(parent_tool_names == held_tool_names == {"synthetic_weather"},
            "parent and held-out tool function names differ")
    require(fresh_tool_names.isdisjoint(held_tool_names),
            "fresh and held-out tool function names overlap")
    cal["tool_ids"] = len(fresh_tool_ids & parent_tool_ids)
    cal["tool_normalized_content"] = len(fresh_tool_norms & parent_tool_norms)
    held["tool_ids"] = len(fresh_tool_ids & held_tool_ids)
    held["tool_normalized_content"] = 0

    # Image answers are not returned by the held-out metadata-only reader.
    fresh_images = load_jsonl(FRESH_ROOT / "images.jsonl")
    parent_images = load_jsonl(ROOT / "eval" / "data" / "calibration" / "images.jsonl")
    held_images = image_metadata_only(ROOT / "eval" / "data" / "heldout" / "images.jsonl")
    require(len(fresh_images) == 16 and len(parent_images) == 16 and len(held_images) == 4,
            "image metadata counts differ")
    require([row.get("index") for row in fresh_images] == list(range(100, 116)),
            "fresh image indices must be 100..115")
    require(all(row.get("split") == "exact-scaling" for row in fresh_images),
            "fresh image split must be exact-scaling")

    def image_ids_hashes(
        rows: list[dict[str, object]],
        hashes: dict[str, object],
        label: str,
    ) -> tuple[set[str], set[str]]:
        ids: set[str] = set()
        digests: set[str] = set()
        for row in rows:
            image_id = row.get("id")
            require(isinstance(image_id, str) and bool(image_id), f"invalid {label} image ID")
            ids.add(str(image_id))
            relative = metadata_path(row, "path", label)
            require(relative in hashes, f"{label} image path was not hash-verified: {relative}")
            digest = entry_sha256(hashes[relative])
            if "sha256" in row:
                require(metadata_sha256(row, f"{label} image") == digest,
                        f"{label} image metadata hash differs: {relative}")
            digests.add(digest)
        return ids, digests

    fresh_image_ids, fresh_image_hashes = image_ids_hashes(fresh_images, fresh_hashes, "fresh")
    parent_image_ids, parent_image_hashes = image_ids_hashes(parent_images, parent_hashes, "parent")
    held_image_ids, held_image_hashes = image_ids_hashes(held_images, parent_hashes, "held-out")
    require(len(fresh_image_ids) == len(fresh_image_hashes) == 16,
            "fresh image IDs or hashes are not unique")
    cal["image_ids"] = len(fresh_image_ids & parent_image_ids)
    cal["image_hashes"] = len(fresh_image_hashes & parent_image_hashes)
    held["image_ids"] = len(fresh_image_ids & held_image_ids)
    held["image_hashes"] = len(fresh_image_hashes & held_image_hashes)

    overlap = finish_overlap(cal, held)
    counts = {
        "wikitext_validation_passages": len(fresh_wiki),
        "python_files": len(fresh_python),
        "multi_turn_tool_traces": len(fresh_tools),
        "synthetic_ocr_chart_images": len(fresh_images),
    }
    evidence = {
        "fresh_wikitext_selection_replayed": True,
        "held_wikitext_mapping_reconstructed": True,
        "held_wikitext_decoded_sha256": decoded_sha256,
        "held_python_ranges_verified": True,
        "held_out_token_ids_parsed": False,
    }
    return overlap, counts, fresh_token_total, evidence


def run_data(args: argparse.Namespace) -> tuple[dict[str, object], dict[str, object]]:
    context = verify_plan(args.plan, args.plan_sha256)
    data_path = project_path(args.data_manifest)
    require(data_path.is_file(), f"data manifest does not exist: {data_path}")
    payload = data_path.read_bytes()
    data_sha256 = sha256_bytes(payload)
    data = parse_json_bytes(payload, "data manifest")
    require(isinstance(data, dict), "data manifest must be an object")
    require(set(data) == DATA_MANIFEST_KEYS, "data manifest keys differ")
    require(data.get("schema") == DATA_SCHEMA, "unexpected data manifest schema")
    require(data.get("status") == "FROZEN_BEFORE_MODEL_OUTPUTS",
            "data manifest is not FROZEN_BEFORE_MODEL_OUTPUTS")
    require(data.get("model_outputs_generated") is False,
            "data manifest model_outputs_generated must be false")
    require(data.get("local_only") is True, "data manifest local_only must be true")
    require(data.get("paid_cloud_runs_allowed") is False,
            "data manifest paid_cloud_runs_allowed must be false")
    require(data.get("publish_or_upload_authorized") is False,
            "data manifest publish_or_upload_authorized must be false")
    require(isinstance(data.get("created_utc"), str) and bool(data["created_utc"]),
            "data manifest created_utc must be a nonempty string")
    require(safe_relative(data.get("plan_path")) == context["plan_path"],
            "data manifest plan_path differs from the verified plan")
    require(data.get("plan_sha256") == context["plan_sha256"],
            "data manifest plan_sha256 differs from the verified plan")
    require(safe_relative(data.get("data_root")) == FRESH_ROOT_REL,
            "data manifest data_root differs")
    require(safe_relative(data.get("tokenizer_path"))
            == TOKENIZER_PATH.relative_to(ROOT).as_posix(),
            "data manifest tokenizer_path differs")
    require(data.get("tokenizer_sha256") == context["tokenizer_sha256"],
            "data manifest tokenizer hash differs")
    require(data.get("calibration") == CALIBRATION_KEYS,
            "data manifest calibration counts differ")
    require(is_int(data.get("total_wikitext_tokens")),
            "data manifest total_wikitext_tokens must be an integer")

    parent_integrity = data.get("parent_integrity")
    require(isinstance(parent_integrity, dict), "data manifest parent_integrity must be an object")
    require(parent_integrity.get("parent_preregistration_sha256")
            == context["parent_preregistration_sha256"],
            "data manifest parent preregistration hash differs")
    require(parent_integrity.get("script_files_verified") == len(SCRIPT_PATHS),
            "data manifest script_files_verified differs")
    require(parent_integrity.get("supporting_script_files_verified")
            == len(SUPPORTING_SCRIPT_PATHS),
            "data manifest supporting_script_files_verified differs")
    require(parent_integrity.get("model_integrity_files_verified") == 4,
            "data manifest model_integrity_files_verified differs")
    require(parent_integrity.get("runtime_dependency_files_verified")
            == context["runtime_dependency_files_verified"],
            "data manifest runtime_dependency_files_verified differs")
    require(parent_integrity.get("siliquant_checkout_revision") == context["siliquant_revision"],
            "data manifest siliquant_checkout_revision differs")
    require(parent_integrity.get("parent_data_files_verified_from_bytes")
            == context["parent_files_hashed"],
            "data manifest parent_data_files_verified_from_bytes differs")
    require(parent_integrity.get("parent_heldout_files_verified_from_bytes")
            == context["held_out_files_hashed_only"],
            "data manifest parent_heldout_files_verified_from_bytes differs")
    require(parent_integrity.get("held_out_integrity_read")
            == "SHA-256 integrity plus metadata-only disjointness reads; no token arrays, messages, or expected answers parsed",
            "data manifest held_out_integrity_read differs")
    require(parent_integrity.get("independent_verifier")
            == "verification/verify_exact_scaling_prereg.py",
            "data manifest independent_verifier differs")

    held_out_policy = data.get("held_out_policy")
    require(isinstance(held_out_policy, dict), "data manifest held_out_policy must be an object")
    require(held_out_policy.get("eval_data_heldout_files_hashed_only") is True,
            "data manifest held-out hash-only policy differs")
    require(held_out_policy.get("eval_data_heldout_prompt_contents_parsed_as_model_inputs") is False,
            "data manifest held-out prompt policy differs")
    require(held_out_policy.get("held_out_model_inputs_read") is False,
            "data manifest held-out model-input policy differs")
    require(held_out_policy.get("held_out_used_for_arm_selection") is False,
            "data manifest held-out arm-selection policy differs")
    require(held_out_policy.get("metadata_only_disjointness_reads") is True,
            "data manifest metadata-only disjointness policy differs")

    fresh_hashes = verify_fresh_files(data)
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    overlap, counts, fresh_token_total, replay_evidence = recompute_overlap(
        fresh_hashes, context["parent_hashes"], context["parent_source_hashes"],
        context["parent"], tokenizer)
    require(data.get("measured_overlap") == overlap,
            "data manifest measured_overlap differs from recomputed overlap")
    require(counts == CALIBRATION_KEYS, "recomputed calibration counts differ")
    require(int(data["total_wikitext_tokens"]) == fresh_token_total,
            "data manifest total_wikitext_tokens differs from recomputed total")

    measurement = plan_measurement(context, "data")
    measurement.update({
        "plan_sha256_argument_checked": args.plan_sha256 is not None,
        "data_manifest_sha256": data_sha256,
        "model_outputs_generated": False,
        "fresh_files_verified": len(fresh_hashes),
        "calibration_counts": counts,
        "fresh_wikitext_token_metadata_total": fresh_token_total,
        "measured_overlap": overlap,
        "held_out_metadata_disjointness_only": True,
        "held_out_prompts_needles_dflash_contents_parsed": False,
        "held_out_token_ids_used_as_model_inputs": False,
        **replay_evidence,
        "siliquant_checkout_verified": True,
    })
    details = {
        "plan_path": context["plan_path"],
        "plan_sha256": context["plan_sha256"],
        "data_manifest_path": relative_to_root(data_path),
        "data_manifest_sha256": data_sha256,
    }
    return measurement, details


def expect_runtime_error(operation: object, expected_message: str) -> None:
    require(callable(operation), "self-test operation must be callable")
    try:
        operation()
    except RuntimeError as error:
        require(expected_message in str(error),
                f"self-test error {error} does not contain {expected_message}")
        return
    raise RuntimeError(f"self-test operation did not fail: {expected_message}")


def run_self_test() -> dict[str, object]:
    """Deterministic tests with no project writes and no project data reads."""
    expect_runtime_error(lambda: require(False, "self-test require"), "self-test require")
    require(True, "self-test require true")
    expect_runtime_error(
        lambda: parse_json_bytes(b'{"a": 1, "a": 2}', "self-test"),
        "duplicate JSON key",
    )
    expect_runtime_error(
        lambda: parse_json_bytes(b'{"a": NaN}', "self-test"),
        "non-standard JSON constant",
    )

    require(safe_relative("eval/data/file.json") == "eval/data/file.json",
            "safe path was rejected")
    rejected_paths = ("../escape", "/absolute", "a/../../escape", "a\\b", "./a")
    for value in rejected_paths:
        expect_runtime_error(lambda value=value: safe_relative(value), "path")

    bad_cal = {key: 0 for key in OVERLAP_KEYS}
    bad_cal["tool_ids"] = 1
    bad_cal["total"] = 1
    zero_held = {key: 0 for key in OVERLAP_KEYS}
    zero_held["total"] = 0
    bad_overlap = {
        "against_parent_calibration": bad_cal,
        "against_parent_heldout": zero_held,
    }
    expect_runtime_error(lambda: require_zero_overlap(bad_overlap), "overlap must be zero")

    temporary_path: Path | None = None
    with tempfile.TemporaryDirectory(prefix="exact-scaling-verifier-") as temporary:
        temporary_path = Path(temporary) / "receipt.json"
        require(not temporary_path.resolve().is_relative_to(ROOT.resolve()),
                "self-test temporary path is inside the repo")
        write_bytes_exclusive(temporary_path, b"first")
        expect_runtime_error(
            lambda: write_bytes_exclusive(temporary_path, b"second"),
            "refusing to overwrite",
        )
        require(temporary_path.read_bytes() == b"first",
                "exclusive write changed the first payload")
    require(temporary_path is not None and not temporary_path.exists(),
            "self-test temporary directory was not cleaned")

    def synthetic_environment(label: str) -> dict[str, object]:
        expected = MODE_LABEL_FLAGS[label]
        return {
            "sys_flags": {**{key: int(value) for key, value in COMMON_MODE_FLAGS.items()},
                          "optimize": int(expected["optimize"])},
            "sys_warnoptions": ["error"] if expected["error_warnings"] else [],
        }

    def synthetic_comparison_measurement() -> dict[str, object]:
        return {
            "schema": MEASUREMENT_SCHEMA,
            "mode": "self-test",
            "status": "PASS",
            "tests": {"synthetic_receipt": True},
            "project_data_reads": 0,
            "project_writes": 0,
        }

    def synthetic_receipt(label: str) -> dict[str, object]:
        return {
            "schema": RECEIPT_SCHEMA,
            "status": "PASS",
            "mode_label": label,
            "measurement": synthetic_comparison_measurement(),
            "environment": synthetic_environment(label),
            "details": {},
        }

    for label in MODE_LABELS:
        require(validate_mode_label(label, synthetic_environment(label)) == label,
                f"valid mode label rejected: {label}")
    wrong_environment = synthetic_environment("I-B")
    wrong_environment["sys_flags"]["optimize"] = 1
    expect_runtime_error(
        lambda: validate_mode_label("I-B", wrong_environment), "contradicts sys_flags"
    )
    wrong_site = synthetic_environment("I-B")
    wrong_site["sys_flags"]["no_site"] = 1
    expect_runtime_error(
        lambda: validate_mode_label("I-B", wrong_site), "no_site"
    )
    with tempfile.TemporaryDirectory(prefix="exact-scaling-metadata-") as temporary:
        root = Path(temporary)
        metadata = root / "metadata.json"
        metadata.write_text(
            '{\n  "sources": [\n    {"source_path": "a.py"}\n  ],\n'
            '  "token_count": 1,\n  "token_ids": [99]\n}\n',
            encoding="utf-8",
        )
        prefix, token_count = metadata_prefix_before_token_count(metadata)
        require(token_count == 1 and "token_ids" not in prefix
                and len(prefix.encode("utf-8")) < metadata.stat().st_size,
                "metadata prefix did not stop before token_ids")
        rows = metadata_array_before_token_count(metadata, "sources")
        require(rows == [{"source_path": "a.py"}], "metadata array replay differs")
        duplicate = root / "duplicate.json"
        duplicate.write_text(
            '{\n  "sources": [{"source_path": "a.py", "source_path": "b.py"}],\n'
            '  "token_count": 1,\n  "token_ids": [99]\n}\n',
            encoding="utf-8",
        )
        expect_runtime_error(
            lambda: metadata_array_before_token_count(duplicate, "sources"),
            "duplicate JSON key",
        )
        missing = root / "missing.json"
        missing.write_text('{"sources": []}\n', encoding="utf-8")
        expect_runtime_error(
            lambda: metadata_prefix_before_token_count(missing), "token_count marker missing"
        )
        image = root / "image.jsonl"
        image.write_text(
            '{"expected": "secret", "id": "image-0", "path": "images/0.png"}\n',
            encoding="utf-8",
        )
        require(image_metadata_only(image) == [{"id": "image-0", "path": "images/0.png"}],
                "image answer was returned")
        tool = root / "tool.jsonl"
        tool.write_text(
            '{"id": "held-tool-00", "messages": [{"content": "secret"}], '
            '"tools": [{"function": {"name": "synthetic_weather"}}]}\n',
            encoding="utf-8",
        )
        require(tool_metadata_only(tool) == [
            {"id": "held-tool-00", "tool_names": ["synthetic_weather"]}
        ], "tool message was returned")
        escaped = root / "escaped.jsonl"
        escaped.write_text(
            '{"id": "held\\u002dtool\\u002d00", "messages": [{"content": "secret"}], '
            '"tools": [{"function": {"name": "synthetic\\u005fweather"}}]}\n',
            encoding="utf-8",
        )
        require(tool_metadata_only(escaped) == [
            {"id": "held-tool-00", "tool_names": ["synthetic_weather"]}
        ], "escaped metadata string was not decoded")
        escaped_image = root / "escaped_image.jsonl"
        escaped_image.write_text(
            '{"expected": "secret", "id": "image\\u002d0", '
            '"path": "images\\/0.png"}\n',
            encoding="utf-8",
        )
        require(image_metadata_only(escaped_image) == [
            {"id": "image-0", "path": "images/0.png"}
        ], "escaped image metadata was not decoded")
        decoy = root / "decoy.jsonl"
        decoy.write_text(
            '{"id": "image-0", "path": "images/0.png", '
            '"expected": "text mentioning \\"path\\": \\"evil.png\\" and '
            '\\"id\\": \\"fake\\" inside a string"}\n',
            encoding="utf-8",
        )
        require(image_metadata_only(decoy) == [{"id": "image-0", "path": "images/0.png"}],
                "key-like text inside a string value was parsed")
        duplicate_id = root / "duplicate_id.jsonl"
        duplicate_id.write_text(
            '{"id": "image-0", "id": "image-1", "path": "images/0.png"}\n',
            encoding="utf-8",
        )
        expect_runtime_error(lambda: image_metadata_only(duplicate_id),
                             "exactly one top-level image id")
        nonstring_id = root / "nonstring_id.jsonl"
        nonstring_id.write_text('{"id": 7, "path": "images/0.png"}\n', encoding="utf-8")
        expect_runtime_error(lambda: image_metadata_only(nonstring_id),
                             "is not a string")
        malformed_escape = root / "malformed_escape.jsonl"
        malformed_escape.write_text(
            '{"id": "image-0", "path": "images/0.png", "note": "bad\\u00zz"}\n',
            encoding="utf-8",
        )
        expect_runtime_error(lambda: image_metadata_only(malformed_escape),
                             "malformed")
    expect_runtime_error(
        lambda: validate_receipt({"schema": RECEIPT_SCHEMA, "status": "PASS"}),
        "receipt keys differ",
    )

    with tempfile.TemporaryDirectory(prefix="exact-scaling-compare-") as temporary:
        root = Path(temporary)
        require(not root.resolve().is_relative_to(ROOT.resolve()),
                "compare self-test temporary path is inside the repo")
        paths = []
        for index, label in enumerate(MODE_LABELS):
            path = root / f"receipt-{index}.json"
            write_bytes_exclusive(path, pretty_json_bytes(synthetic_receipt(label)))
            paths.append(path)
        compared, details = run_compare(argparse.Namespace(compare=paths))
        require(compared["status"] == "PASS" and compared["receipt_count"] == 3,
                "valid three-mode comparison failed")
        require(set(details["compare_mode_labels"]) == set(MODE_LABELS),
                "comparison mode labels differ")
        require(set(details) == {
            "compare_receipt_sha256", "compare_receipt_paths", "compare_mode_labels"
        } and len(details["compare_receipt_paths"]) == 3,
            "comparison receipt path evidence differs")
        expect_runtime_error(
            lambda: run_compare(argparse.Namespace(compare=[paths[0], paths[0], paths[1]])),
            "distinct paths",
        )
        wrong_label = synthetic_receipt("I-B")
        wrong_label["environment"] = synthetic_environment("I-O-B")
        wrong_path = root / "wrong-label.json"
        write_bytes_exclusive(wrong_path, pretty_json_bytes(wrong_label))
        expect_runtime_error(
            lambda: run_compare(argparse.Namespace(
                compare=[wrong_path, paths[1], paths[2]])),
            "contradicts sys_flags",
        )
        failed = synthetic_receipt("I-B")
        failed["status"] = "FAIL_RUN_ERROR"
        failed_path = root / "failed.json"
        write_bytes_exclusive(failed_path, pretty_json_bytes(failed))
        expect_runtime_error(
            lambda: run_compare(argparse.Namespace(
                compare=[failed_path, paths[1], paths[2]])),
            "status is not PASS",
        )

    return {
        "schema": MEASUREMENT_SCHEMA,
        "mode": "self-test",
        "status": "PASS",
        "tests": {
            "duplicate_json_rejected": True,
            "exclusive_write_preserved_first_payload": True,
            "nonstandard_json_constant_rejected": True,
            "overlap_must_fail": True,
            "require_false_raised": True,
            "safe_path_accepted": 1,
            "safe_paths_rejected": len(rejected_paths),
            "temporary_directory_cleaned": True,
            "temporary_directory_outside_repo": True,
            "valid_mode_labels_accepted": len(MODE_LABELS),
            "wrong_mode_flags_rejected": True,
            "unexpected_no_site_rejected": True,
            "metadata_prefix_stops_before_token_ids": True,
            "duplicate_metadata_rejected": True,
            "missing_token_count_rejected": True,
            "image_answer_not_returned": True,
            "tool_message_not_returned": True,
            "escaped_metadata_strings_decoded": True,
            "string_interior_keys_not_parsed": True,
            "duplicate_singleton_id_rejected": True,
            "nonstring_singleton_id_rejected": True,
            "malformed_escape_rejected": True,
            "minimal_pass_receipt_rejected": True,
            "three_mode_compare_accepted": True,
            "repeated_compare_path_rejected": True,
            "false_mode_label_rejected": True,
            "failure_receipt_compare_rejected": True,
        },
        "project_data_reads": 0,
        "project_writes": 0,
    }


def validate_mode_label(label: object, environment: dict[str, object]) -> str:
    """Validate a receipt mode label against its recorded environment flags."""
    require(isinstance(label, str) and label in MODE_LABEL_FLAGS,
            f"invalid mode label: {label}")
    expected = MODE_LABEL_FLAGS[str(label)]
    flags = environment.get("sys_flags")
    require(isinstance(flags, dict), "receipt environment has no sys_flags object")
    expected_flags = {**COMMON_MODE_FLAGS, **{key: expected[key] for key in
                      ("isolated", "optimize", "dont_write_bytecode")}}
    for key, expected_value in expected_flags.items():
        value = flags.get(key)
        require(isinstance(value, (int, bool)) and int(value) == expected_value,
                f"mode label {label} contradicts sys_flags.{key}={value!r}")
    warnoptions = environment.get("sys_warnoptions")
    require(isinstance(warnoptions, list)
            and all(isinstance(option, str) for option in warnoptions),
            "receipt environment has invalid sys_warnoptions")
    expected_warnings = ["error"] if expected["error_warnings"] else []
    require(warnoptions == expected_warnings,
            f"mode label {label} contradicts sys_warnoptions={warnoptions}")
    return str(label)


def validate_measurement(measurement: dict[str, object]) -> str:
    """Validate a compared measurement against its exact per-mode schema."""
    require(measurement.get("schema") == MEASUREMENT_SCHEMA,
            "unexpected measurement schema")
    require(measurement.get("status") == "PASS", "measurement status is not PASS")
    mode = measurement.get("mode")
    require(mode in MEASUREMENT_KEYS, f"invalid measurement mode: {mode}")
    require(set(measurement) == MEASUREMENT_KEYS[str(mode)],
            f"{mode} measurement keys differ")
    if mode in ("plan", "data"):
        require_sha256(measurement.get("plan_sha256"), "measurement plan_sha256")
        require_sha256(measurement.get("parent_preregistration_sha256"),
                       "measurement parent_preregistration_sha256")
        require_sha256(measurement.get("tokenizer_sha256"), "measurement tokenizer_sha256")
        require(measurement.get("plan_sha256_argument_checked") is True,
                "measurement plan SHA-256 was not externally checked")
        require(measurement.get("script_files_verified") == len(SCRIPT_PATHS),
                "measurement script_files_verified differs")
        require(measurement.get("supporting_script_files_verified")
                == len(SUPPORTING_SCRIPT_PATHS),
                "measurement supporting_script_files_verified differs")
        require(measurement.get("model_integrity_files_verified") == 4,
                "measurement model_integrity_files_verified differs")
        require(is_int(measurement.get("runtime_dependency_files_verified"))
                and int(measurement["runtime_dependency_files_verified"]) >= 1900,
                "measurement runtime_dependency_files_verified differs")
        require(measurement.get("arm_selection_semantics_verified") is True,
                "measurement arm-selection semantics were not verified")
        for key in ("parent_source_files_verified", "evidence_files_verified",
                    "parent_files_hashed"):
            value = measurement.get(key)
            require(is_int(value) and int(value) > 0, f"measurement {key} is not positive")
        require(measurement.get("held_out_files_hashed_only") == HELD_OUT_FILE_COUNT,
                "measurement held_out_files_hashed_only differs")
        require(measurement.get("held_out_prompt_contents_parsed_as_model_inputs") is False,
                "measurement held-out prompt policy differs")
        require(measurement.get("held_out_used_for_arm_selection") is False,
                "measurement held-out arm-selection policy differs")
    if mode == "plan":
        require(measurement.get("fresh_data_root_absent") is True,
                "plan measurement fresh_data_root_absent is not true")
        require(measurement.get("data_manifest_absent") is True,
                "plan measurement data_manifest_absent is not true")
    if mode == "data":
        require_sha256(measurement.get("data_manifest_sha256"),
                       "measurement data_manifest_sha256")
        require(measurement.get("model_outputs_generated") is False,
                "data measurement model_outputs_generated is not false")
        require(measurement.get("fresh_files_verified") == EXPECTED_FRESH_FILES,
                "measurement fresh_files_verified differs")
        require(measurement.get("calibration_counts") == CALIBRATION_KEYS,
                "measurement calibration_counts differ")
        total = measurement.get("fresh_wikitext_token_metadata_total")
        require(is_int(total) and int(total) > 0,
                "measurement fresh_wikitext_token_metadata_total is not positive")
        require_zero_overlap(measurement.get("measured_overlap"))
        require(measurement.get("held_out_metadata_disjointness_only") is True,
                "data measurement held_out_metadata_disjointness_only is not true")
        require(measurement.get("held_out_prompts_needles_dflash_contents_parsed") is False,
                "data measurement held-out content policy differs")
        require(measurement.get("held_out_token_ids_used_as_model_inputs") is False,
                "data measurement held-out token-id policy differs")
        require(measurement.get("fresh_wikitext_selection_replayed") is True
                and measurement.get("held_wikitext_mapping_reconstructed") is True
                and measurement.get("held_python_ranges_verified") is True
                and measurement.get("held_out_token_ids_parsed") is False
                and measurement.get("siliquant_checkout_verified") is True,
                "data measurement replay evidence differs")
        require_sha256(measurement.get("held_wikitext_decoded_sha256"),
                       "measurement held-out WikiText decoded hash")
    if mode == "self-test":
        tests = measurement.get("tests")
        require(isinstance(tests, dict) and bool(tests),
                "self-test measurement tests must be a nonempty object")
        require(measurement.get("project_data_reads") == 0
                and is_int(measurement.get("project_data_reads")),
                "self-test measurement project_data_reads is not zero")
        require(measurement.get("project_writes") == 0
                and is_int(measurement.get("project_writes")),
                "self-test measurement project_writes is not zero")
    return str(mode)


def validate_receipt(receipt: object) -> tuple[dict[str, object], str]:
    """Validate one compare input receipt; fail closed on any defect."""
    require(isinstance(receipt, dict), "compare receipt must be an object")
    require(set(receipt) == RECEIPT_KEYS, "compare receipt keys differ")
    require(receipt.get("schema") == RECEIPT_SCHEMA, "unexpected compare receipt schema")
    require(receipt.get("status") == "PASS", "compare receipt status is not PASS")
    environment = receipt.get("environment")
    require(isinstance(environment, dict), "compare receipt environment must be an object")
    require(isinstance(receipt.get("details"), dict),
            "compare receipt details must be an object")
    mode_label = validate_mode_label(receipt.get("mode_label"), environment)
    measurement = receipt.get("measurement")
    require(isinstance(measurement, dict), "compare receipt measurement must be an object")
    validate_measurement(measurement)
    return measurement, mode_label


def run_compare(args: argparse.Namespace) -> tuple[dict[str, object], dict[str, object]]:
    require(args.compare is not None and len(args.compare) == 3,
            "compare mode requires --compare R1 R2 R3")
    paths = [path.resolve() for path in args.compare]
    require(len(set(paths)) == 3, "compare receipts must be three distinct paths")
    measurements: list[dict[str, object]] = []
    receipt_hashes: list[str] = []
    receipt_paths: list[str] = []
    mode_labels: list[str] = []
    for path in paths:
        require(path.is_file(), f"compare receipt does not exist: {path}")
        receipt_hashes.append(hash_file(path)[1])
        receipt_paths.append(
            path.relative_to(ROOT.resolve()).as_posix()
            if path.is_relative_to(ROOT.resolve()) else str(path)
        )
        measurement, mode_label = validate_receipt(load_json(path))
        measurements.append(measurement)
        mode_labels.append(mode_label)
    require(len(set(mode_labels)) == 3 and set(mode_labels) == set(MODE_LABELS),
            "compare receipts must carry exactly the three distinct mode labels: "
            + ", ".join(MODE_LABELS))
    require(measurements[0] == measurements[1] == measurements[2],
            "compare measurement objects differ")
    measurement_mode = validate_measurement(measurements[0])
    if measurement_mode in ("plan", "data"):
        receipts_root = (ROOT / "receipts").resolve()
        require(all(path.parent == receipts_root and path.suffix == ".json"
                    and not path.is_symlink() for path in paths),
                "plan and data compare receipts must be real JSON files directly inside receipts/")
        require(args.plan_sha256 is not None,
                "plan and data comparison requires --plan-sha256")
        if measurement_mode == "plan":
            current_measurement, _current_details = run_plan(args)
        else:
            current_measurement, _current_details = run_data(args)
        require(current_measurement == measurements[0],
                "compare receipts do not match the currently recomputed frozen context")
    measurement_digest = sha256_bytes(canonical_json_bytes(measurements[0]))
    measurement: dict[str, object] = {
        "schema": MEASUREMENT_SCHEMA,
        "mode": "compare",
        "status": "PASS",
        "receipt_count": 3,
        "measurement_mode": measurement_mode,
        "measurement_sha256": measurement_digest,
        "measurements_identical": True,
        "informational_environment_and_timestamps_ignored": True,
    }
    if measurement_mode in ("plan", "data"):
        measurement["plan_sha256"] = measurements[0]["plan_sha256"]
    if measurement_mode == "data":
        measurement["data_manifest_sha256"] = measurements[0]["data_manifest_sha256"]
    details = {
        "compare_receipt_sha256": receipt_hashes,
        "compare_receipt_paths": receipt_paths,
        "compare_mode_labels": mode_labels,
    }
    return measurement, details


def write_bytes_exclusive(path: Path, payload: bytes) -> None:
    require(not path.exists(), f"refusing to overwrite {path}")
    require(path.parent.is_dir(), f"output parent directory does not exist: {path.parent}")
    with path.open("xb") as handle:
        handle.write(payload)


def environment_record() -> dict[str, object]:
    flags = {
        key: getattr(sys.flags, key)
        for key in dir(sys.flags)
        if not key.startswith("_") and isinstance(getattr(sys.flags, key), (int, bool))
    }
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "pyarrow": pyarrow.__version__,
        "tokenizers": tokenizers.__version__,
        "python": sys.version.split()[0],
        "sys_flags": flags,
        "sys_warnoptions": list(sys.warnoptions),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("auto", "plan", "data", "self-test", "compare"),
                        default="auto")
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--plan-sha256", default=None)
    parser.add_argument("--data-manifest", type=Path, default=DEFAULT_DATA_MANIFEST)
    parser.add_argument("--receipt", type=Path, default=None)
    parser.add_argument("--compare", type=Path, nargs=3, default=None, metavar=("R1", "R2", "R3"))
    parser.add_argument("--output", type=Path, default=None,
                        help="exclusive full-receipt output for compare mode")
    parser.add_argument("--mode-label", choices=MODE_LABELS, default=None,
                        help="isolated Python mode; required whenever a receipt is written")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        if args.plan_sha256 is not None:
            require_sha256(args.plan_sha256, "--plan-sha256")
        if args.mode == "compare":
            require(args.compare is not None, "compare mode requires --compare R1 R2 R3")
        else:
            require(args.compare is None, "--compare is only valid in compare mode")
            require(args.output is None, "--output is only valid in compare mode")
        output_paths = [path for path in (args.receipt, args.output) if path is not None]
        require(len({path.resolve() for path in output_paths}) == len(output_paths),
                "receipt and output paths must be distinct")
        for path in output_paths:
            require(not path.exists(), f"refusing to overwrite {path}")
            require(path.parent.is_dir(), f"output parent directory does not exist: {path.parent}")
        active_environment: dict[str, object] | None = None
        if output_paths:
            require(args.mode_label is not None,
                    "--mode-label is required whenever a receipt is written")
            active_environment = environment_record()
            validate_mode_label(args.mode_label, active_environment)
        else:
            require(args.mode_label is None,
                    "--mode-label is only valid when a receipt is written")

        selected_mode = args.mode
        if selected_mode == "auto":
            selected_mode = "data" if project_path(args.data_manifest).exists() else "plan"
        if selected_mode in ("plan", "data", "compare"):
            require(args.plan_sha256 is not None,
                    "--plan-sha256 is required for plan, data, and compare modes")
        if selected_mode == "plan":
            measurement, details = run_plan(args)
        elif selected_mode == "data":
            measurement, details = run_data(args)
        elif selected_mode == "self-test":
            for path in output_paths:
                require(not path.resolve().is_relative_to(ROOT.resolve()),
                        "self-test outputs must be outside the repo")
            measurement, details = run_self_test(), {}
        else:
            measurement, details = run_compare(args)

        if output_paths:
            require(active_environment is not None and args.mode_label is not None,
                    "receipt environment was not authenticated")
            receipt = {
                "schema": RECEIPT_SCHEMA,
                "status": "PASS",
                "mode_label": args.mode_label,
                "measurement": measurement,
                "environment": active_environment,
                "details": details,
            }
            payload = pretty_json_bytes(receipt)
            for path in output_paths:
                write_bytes_exclusive(path, payload)
        sys.stdout.buffer.write(pretty_json_bytes(measurement))
    except Exception as error:
        sys.stderr.write(f"FAIL: {type(error).__name__}: {error}\n")
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
