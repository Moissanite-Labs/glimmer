#!/usr/bin/env python3
"""Frozen fresh-calibration exact-scaling arm selection for Muse Glimmer 1.5.

Run mode is intentionally gated behind a frozen v2 plan, its external SHA-256,
the fresh data manifest, and a passing independent prereg receipt. It compares
no_gauge, floor, and ceil on fresh WikiText passages at layers 0 and 3. Full G1,
U128, online FWHT, Pareto, DRQ, custom Metal, Tier 1 builds, cloud runs, and
publish/upload are not performed.

Each candidate uses the same MLX affine 6-bit, group-size-64 BF16 quantization
on self_attn.o_proj.weight, mlp.up_proj.weight, and mlp.down_proj.weight.
Selection error is FP64 squared error of quantized layer output against the
same original unquantized no-gauge BF16 output for every arm. The denominator
is total_tokens * 6656 per layer and 2 * total_tokens * 6656 across layers 0
and 3. Weight-tensor MSE is diagnostic only. Relative ties within 1e-12 prefer
no_gauge, then floor, then ceil. All unquantized parity and controls on both
layers finish before any quantization. Any failed required check stops with no
selected arm and a failure status.

Held-out evaluation inputs are never parsed as model inputs; parent held-out
files are hashed only. The only parent files read here are hash-pinned
integrity inputs and the non-held-out calibration receipt. Fresh calibration
is the only model-input source. One DecoderLayer is resident at a time and
Darwin peak RSS must remain below 8,589,934,592 bytes.

Modes:
  --mode self-test  (pure deterministic checks; no model weights)
  --mode run        (requires --plan-sha256, --mode-label, --receipt, and --log)
  --mode compare    (requires --compare R1 R2 R3 with distinct labeled PASS receipts)

Run under python3 -I -B, python3 -I -O -B, and python3 -I -B -W error. Mode
labels are checked against actual sys flags and warning options. There are no
bare asserts on validation paths. Logs are written before exclusive receipts.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import importlib.util
from importlib import metadata as importlib_metadata
import inspect
import json
import os
import platform
import re
import subprocess
import sys
import sysconfig
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
# Do not prepend SCRIPT_DIR to sys.path: shadow packages must never win over
# the pinned purelib distributions. The helper is loaded from its exact path.

# Heavy/runtime modules are deliberately imported only by bootstrap_runtime(),
# after the frozen plan, helper, siliquant, and mlx_vlm source pins verify.
mx = None
np = None
torch = None
tokenizers = None
Tokenizer = None
V = None

DEFAULT_PLAN = ROOT / "prereg_exact_scaling_plan_v2.json"
DEFAULT_DATA_MANIFEST = ROOT / "prereg_exact_scaling_data_v2.json"
DEFAULT_PREREG_RECEIPT = ROOT / "receipts" / "exact-scaling-prereg-verification.json"
PLAN_SCHEMA = "muse-glimmer-15-exact-scaling-plan-v2"
DATA_SCHEMA = "muse-glimmer-15-exact-scaling-data-v2"
RECEIPT_SCHEMA = "muse-glimmer-15-exact-scaling-arm-selection-v2"
FAILURE_RECEIPT_SCHEMA = "muse-glimmer-15-exact-scaling-arm-selection-failure-v2"
ARM_PASS_STATUS = "PASS_ARM_SELECTION_ONLY_NOT_TIER1_BUILD"
PREREG_RECEIPT_SCHEMA = "muse-glimmer-15-exact-scaling-verifier-receipt-v2"
PREREG_MEASUREMENT_SCHEMA = "muse-glimmer-15-exact-scaling-verifier-measurement-v2"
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
RELATIVE_TIE = 1e-12
TIE_FORMULA = "abs(a-b) <= 1e-12 * max(1, abs(a), abs(b))"
ARMS = ("no_gauge", "floor", "ceil")
TARGET_RELS = (
    "self_attn.o_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)
TRANSFORMED_RELS = (
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)
EXPECTED_SCRIPT_PATHS = {
    "scripts/prepare_exact_scaling_data.py",
    "verification/verify_exact_scaling_prereg.py",
    "scripts/verify_exact_scaling_arm_selection.py",
}
EXPECTED_SUPPORTING_PATHS = {"scripts/verify_muse_gauges_live.py"}
RUNTIME_PACKAGES = ("mlx_vlm", "mlx", "numpy", "torch", "tokenizers", "safetensors")
RUNTIME_DISTRIBUTIONS = {
    "mlx_vlm": "mlx-vlm", "mlx": "mlx", "numpy": "numpy", "torch": "torch",
    "tokenizers": "tokenizers", "safetensors": "safetensors",
}
BYTECODE_CACHE_POLICY = "new empty sys.pycache_prefix before imports; -B prevents writes; existing pyc files are ignored"
PYTHON_STARTUP_TRUST = "Python interpreter and site initialization before this script are trusted; no claim against a malicious interpreter or startup .pth"
ARM_MODE_RECEIPT_PATHS = {
    label: f"receipts/exact-scaling-arm-{label}.json" for label in MODE_LABELS
}
ARM_MODE_LOG_PATHS = {
    label: f"receipts/exact-scaling-arm-{label}.log" for label in MODE_LABELS
}
ARM_COMPARE_RECEIPT_PATH = "receipts/exact-scaling-arm-verification.json"
EXP_CLIP = 4
BITS = 6
GROUP_SIZE = 64
HIDDEN_SIZE = 6656
BF16_THRESHOLD = 0.02
FP32_THRESHOLD = 0.0001
ARBITRARY_CONTROL_MIN = 0.02
PEAK_LIMIT = 8589934592
PEAK_RSS_SCOPE = "DARWIN_RUSAGE_SELF_HIGH_WATER_MARK; not a direct Metal unified-memory measurement"

LOG_LINES: list[str] = []
PYCACHE_TEMP: tempfile.TemporaryDirectory | None = None


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def log(message: str) -> None:
    line = str(message)
    LOG_LINES.append(line)
    print(line, file=sys.stderr, flush=True)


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
    return json.loads(text, object_pairs_hook=strict_object,
                      parse_constant=reject_json_constant)


def load_json(path: Path) -> object:
    return parse_json_bytes(path.read_bytes(), str(path))


def load_jsonl(path: Path) -> list[dict[str, object]]:
    rows = [json.loads(line, object_pairs_hook=strict_object,
                       parse_constant=reject_json_constant)
            for line in path.read_text(encoding="utf-8").splitlines() if line]
    require(all(isinstance(row, dict) for row in rows), f"non-object JSONL row: {path}")
    return rows


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                       allow_nan=False) + "\n").encode("utf-8")


def write_exclusive(path: Path, payload: bytes) -> None:
    """Atomically publish a complete new file without overwriting an existing path."""
    require(not path.exists(), f"refusing to overwrite {path}")
    require(path.parent.is_dir(), f"output parent directory does not exist: {path.parent}")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as error:
            raise RuntimeError(f"refusing to overwrite {path}") from error
    finally:
        temporary.unlink(missing_ok=True)


def require_repository_output(path: Path, suffix: str) -> Path:
    """Confine canonical receipts/logs to direct children of the repo receipts dir."""
    resolved = path.resolve()
    receipts = (ROOT / "receipts").resolve()
    require(resolved.parent == receipts and resolved.suffix == suffix
            and not path.is_symlink(),
            f"output must be a non-symlink {suffix} directly inside {receipts}: {path}")
    return resolved


def relative_record(path: Path) -> dict[str, object]:
    relative = path.relative_to(ROOT).as_posix()
    return {"path": relative, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def require_sha256(value: object, label: str = "SHA-256") -> str:
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
            f"{label} must be 64 lowercase hexadecimal characters")
    return str(value)


def require_safe_path(value: object) -> str:
    require(isinstance(value, str) and bool(value), "path must be a nonempty string")
    require("\x00" not in value and "\\" not in value, f"unsafe path: {value}")
    require(re.match(r"^[A-Za-z]:", value) is None, f"unsafe drive path: {value}")
    path = PurePosixPath(value)
    require(not path.is_absolute(), f"absolute path is forbidden: {value}")
    require(".." not in path.parts and "." not in path.parts,
            f"parent or current path component is forbidden: {value}")
    require(path.as_posix() == value, f"non-canonical path: {value}")
    require((ROOT / path).resolve().is_relative_to(ROOT.resolve()),
            f"path escapes root: {value}")
    return str(value)


def require_relative(record: dict[str, object]) -> str:
    require(isinstance(record, dict), "file record must be an object")
    return require_safe_path(record.get("path"))


def verify_record(record: dict[str, object]) -> str:
    relative = require_relative(record)
    path = ROOT / PurePosixPath(relative)
    expected_bytes = record.get("bytes")
    require(is_int(expected_bytes) and int(expected_bytes) >= 0,
            f"invalid byte count: {relative}")
    expected_sha = require_sha256(record.get("sha256"), f"SHA-256 for {relative}")
    require(path.is_file() and not path.is_symlink(), f"missing or symlinked pinned file: {relative}")
    require(path.stat().st_size == int(expected_bytes), f"byte count changed: {relative}")
    require(sha256_file(path) == expected_sha, f"SHA-256 changed: {relative}")
    return relative


def verify_record_list(value: object, label: str) -> dict[str, dict[str, object]]:
    require(isinstance(value, list) and bool(value), f"missing or empty {label}")
    verified: dict[str, dict[str, object]] = {}
    for record in value:
        require(isinstance(record, dict), f"invalid {label} record")
        relative = verify_record(record)
        require(relative not in verified, f"duplicate {label} path: {relative}")
        verified[relative] = record
    return verified


def floor_ceil_convert(d_f64: np.ndarray) -> dict[str, object]:
    require(bool(np.isfinite(d_f64).all()) and bool((d_f64 > 0).all()),
            "gauge d must be finite and positive")
    log2d = np.log2(d_f64)
    result: dict[str, object] = {
        "n_d_lt_1": int((d_f64 < 1).sum()),
        "n_d_eq_1": int((d_f64 == 1).sum()),
        "n_d_gt_1": int((d_f64 > 1).sum()),
    }
    for name, operation in (("floor", np.floor), ("ceil", np.ceil)):
        raw = operation(log2d)
        exponent = np.clip(raw, -EXP_CLIP, EXP_CLIP)
        values = np.exp2(exponent)
        result[name] = {
            "d_p2_f64": values,
            "d_p2_f32": values.astype(np.float32),
            "n_nonidentity": int((values != 1.0).sum()),
            "n_channels": int(values.size),
            "n_exponent_clipped_lo": int((raw < -EXP_CLIP).sum()),
            "n_exponent_clipped_hi": int((raw > EXP_CLIP).sum()),
            "exponents": sorted({int(value) for value in exponent.tolist()}),
        }
    return result


def identity_transform(relative: str, array: np.ndarray) -> np.ndarray:
    return array


def make_arm_transform(arm: str, d_v: dict, d_mlp: dict, converted_v: dict,
                       converted_mlp: dict):
    if arm == "no_gauge":
        return identity_transform
    require(arm in ("floor", "ceil"), f"unknown arm: {arm}")
    params = {
        "d_v": {**d_v, "d_f32": converted_v[arm]["d_p2_f32"]},
        "d_mlp": {**d_mlp, "d_f32": converted_mlp[arm]["d_p2_f32"]},
    }
    return V.make_transform("all_combined", params, None)


def make_wrong_geometry_transform(d_v: dict, d_mlp: dict, converted_v: dict,
                                  converted_mlp: dict):
    base = make_arm_transform("floor", d_v, d_mlp, converted_v, converted_mlp)
    variant_d = converted_v["floor"]["d_p2_f32"]
    wrong_scale = np.ones(V.Q_DIM, dtype=np.float32)
    for channel in range(V.KV_DIM):
        for column in V.dv_o_column_indices(channel):
            wrong_scale[column] *= variant_d[channel]

    def transform(relative: str, array: np.ndarray) -> np.ndarray:
        if relative == "self_attn.o_proj.weight":
            return array * wrong_scale[None, :]
        return base(relative, array)

    return transform


def build_layer0_inputs(text_config, all_ids: list[list[int]], embed_rows_np: np.ndarray,
                        unique_ids: list[int]) -> list[mx.array]:
    embed_norm = V.RMSNormNoScale(text_config.rms_norm_eps)
    position = {token: index for index, token in enumerate(unique_ids)}
    embed_rows_mlx = mx.array(embed_rows_np).astype(mx.bfloat16)
    mx.eval(embed_rows_mlx)
    hidden: list[mx.array] = []
    for ids in all_ids:
        x_ids = mx.array([position[token] for token in ids])[None, :]
        hidden.append(embed_norm(embed_rows_mlx[x_ids]))
    mx.eval(*hidden)
    for hidden_row, ids in zip(hidden, all_ids):
        require(tuple(hidden_row.shape) == (1, len(ids), HIDDEN_SIZE), "hidden shape mismatch")
        require(hidden_row.dtype == mx.bfloat16, "hidden dtype mismatch")
    del embed_rows_mlx, embed_norm
    V.release_mlx_memory()
    return hidden


def arm_record(max_abs: float, per_passage: list[float], reference: str) -> dict[str, object]:
    return {
        "max_abs_diff": max_abs,
        "per_passage_max_abs_diff": per_passage,
        "compared_against": reference,
    }


def bitexact_check(relative: str, array: np.ndarray) -> dict[str, object]:
    values = np.ascontiguousarray(array, dtype=np.float32)
    require(bool(np.isfinite(values).all()), f"non-finite transformed tensor: {relative}")
    flat = values.reshape(-1)
    bf = torch.from_numpy(values).to(torch.bfloat16)
    back = np.ascontiguousarray(bf.to(torch.float32).numpy()).reshape(-1)
    mismatches = int((flat.view(np.uint32) != back.view(np.uint32)).sum())
    changed_overflow = int((np.isinf(back) & np.isfinite(flat)).sum())
    underflow = int(((flat != 0) & (back == 0)).sum())
    return {
        "tensor": relative,
        "elements": int(flat.size),
        "bit_mismatches": mismatches,
        "cast_overflow": changed_overflow,
        "underflow_to_zero": underflow,
        "passed": mismatches == 0 and changed_overflow == 0 and underflow == 0,
    }


def run_bitexact_pass(layer: int, locations: dict, transform) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for relative, array in V.stream_layer_tensors(layer, locations):
        if relative not in TRANSFORMED_RELS:
            del array
            continue
        transformed = transform(relative, array)
        record = bitexact_check(relative, transformed)
        record["changed_elements"] = int((array != transformed).sum())
        records.append(record)
        del array, transformed
        gc.collect()
    require(len(records) == len(TRANSFORMED_RELS),
            f"layer {layer}: transformed tensor check count mismatch")
    return records


def quantize_fp32_array(array: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    weight = V.np_f32_to_mlx_bf16(array)
    reference = V.mlx_to_np_f32(weight)
    quantized, scales, biases = mx.quantize(
        weight, group_size=GROUP_SIZE, bits=BITS, mode="affine"
    )
    restored = mx.dequantize(
        quantized, scales, biases, group_size=GROUP_SIZE, bits=BITS, mode="affine"
    )
    mx.eval(quantized, scales, biases, restored)
    require(weight.dtype == mx.bfloat16 and restored.dtype == mx.bfloat16,
            "quantization input/dequantized dtype mismatch")
    require(scales.dtype == mx.bfloat16 and biases.dtype == mx.bfloat16,
            "quantization scale/bias dtype mismatch")
    require(bool(mx.all(mx.isfinite(restored)).item()), "non-finite dequantized weight")
    restored_np = V.mlx_to_np_f32(restored)
    info = {
        "bits": BITS,
        "group_size": GROUP_SIZE,
        "mode": "affine",
        "input_dtype": "BF16",
        "dequantized_dtype": str(restored.dtype),
        "packed_dtype": str(quantized.dtype),
        "scale_dtype": str(scales.dtype),
        "bias_dtype": str(biases.dtype),
        "shape": list(restored_np.shape),
    }
    del weight, quantized, scales, biases, restored
    return restored_np, reference, info


def quantization_mse_for_layer(layer: int, locations: dict, transform) -> dict[str, object]:
    squared_error = 0.0
    elements = 0
    records: list[dict[str, object]] = []
    for relative, array in V.stream_layer_tensors(layer, locations):
        if relative not in TARGET_RELS:
            del array
            continue
        transformed = transform(relative, array)
        restored, reference, info = quantize_fp32_array(transformed)
        require(restored.shape == reference.shape, f"quantization shape mismatch: {relative}")
        tensor_error = 0.0
        tensor_elements = 0
        max_abs = 0.0
        for row in range(0, restored.shape[0], 128):
            left = restored[row:row + 128].astype(np.float64)
            right = reference[row:row + 128].astype(np.float64)
            difference = left - right
            tensor_error += float(np.sum(difference * difference, dtype=np.float64))
            tensor_elements += int(difference.size)
            if difference.size:
                max_abs = max(max_abs, float(np.abs(difference).max()))
        require(tensor_elements == int(reference.size), f"quantization element count: {relative}")
        squared_error += tensor_error
        elements += tensor_elements
        records.append({"tensor": relative, "squared_error_fp64": tensor_error,
                        "elements": tensor_elements, "max_abs_error": max_abs, **info})
        del array, transformed, restored, reference
        gc.collect()
    require(len(records) == len(TARGET_RELS), f"layer {layer}: target tensor count mismatch")
    return {"squared_error_fp64": squared_error, "elements": elements, "tensors": records}


def make_quantized_transform(base_transform):
    def transform(relative: str, array: np.ndarray) -> np.ndarray:
        transformed = base_transform(relative, array)
        if relative not in TARGET_RELS:
            return transformed
        restored, _, _ = quantize_fp32_array(transformed)
        return restored
    return transform


def fixed_weight_denominator(layers: list[int]) -> int:
    """Fixed target-element denominator for the non-selection weight diagnostic."""
    denominator = 0
    for _layer in layers:
        for relative in TARGET_RELS:
            shape = V.EXPECTED_SHAPES[relative]
            denominator += int(shape[0] * shape[1])
    require(denominator > 0, "fixed denominator is empty")
    return denominator


MEASUREMENT_SCHEMA = "muse-glimmer-15-exact-scaling-arm-measurement-v2"
PREREG_RECEIPT_KEYS = {"schema", "status", "mode_label", "measurement", "environment", "details"}
ARM_RECEIPT_KEYS = {"schema", "status", "mode_label", "measurement", "environment"}
ARM_MEASUREMENT_KEYS = {
    "schema", "status", "selected_arm", "plan_sha256", "data_manifest_sha256",
    "prereg_receipt_sha256", "prereg_mode_receipt_sha256", "prereg_measurement_sha256",
    "git_head", "git_tracked_clean_inputs", "layers", "fresh_wikitext_passages",
    "total_wikitext_tokens", "parent_heldout_files_hashed_only", "held_out_model_inputs_read",
    "phase1_executed", "phase1_passed", "phase2_completed", "quantization_started",
    "selection_metric", "tie_preference", "arms", "controls", "required_checks",
    "failed_required_checks", "global_controls_passed", "layer_receipts",
    "max_resident_decoder_layers", "full_model_instantiated", "pareto_run", "drq_run",
    "tier1_build_run", "custom_metal_run", "cloud_used", "publish_or_upload",
}
ARM_RECORD_KEYS = {
    "weight_squared_error_sum_fp64", "weight_elements", "output_squared_error_sum_fp64",
    "output_elements", "parity_ok", "quantized_parity_ok", "nonidentity_ok", "storage_ok",
    "eligible", "global_output_mse_fp64", "global_weight_mse_diagnostic_fp64",
    "output_denominator", "weight_diagnostic_denominator", "bitexact", "parity",
    "weight_mse_diagnostic", "output_mse", "quantized_parity",
}
OVERLAP_KEYS = (
    "wikitext_norms", "wikitext_exact_text_hashes", "python_paths", "python_hashes",
    "tool_ids", "tool_normalized_content", "image_ids", "image_hashes",
)
OVERLAP_SIDES = ("against_parent_calibration", "against_parent_heldout")
CALIBRATION_KEYS = {
    "wikitext_validation_passages": 16,
    "python_files": 16,
    "multi_turn_tool_traces": 16,
    "synthetic_ocr_chart_images": 16,
}
PREREG_BASE_MEASUREMENT_KEYS = {
    "schema", "mode", "status", "plan_sha256", "parent_preregistration_sha256",
    "tokenizer_sha256", "script_files_verified", "supporting_script_files_verified",
    "model_integrity_files_verified", "runtime_dependency_files_verified",
    "arm_selection_semantics_verified", "parent_source_files_verified",
    "evidence_files_verified", "parent_files_hashed",
    "held_out_files_hashed_only", "held_out_prompt_contents_parsed_as_model_inputs",
    "held_out_used_for_arm_selection",
}
PREREG_DATA_MEASUREMENT_KEYS = PREREG_BASE_MEASUREMENT_KEYS | {
    "plan_sha256_argument_checked", "data_manifest_sha256", "model_outputs_generated",
    "fresh_files_verified", "calibration_counts", "fresh_wikitext_token_metadata_total",
    "measured_overlap", "held_out_metadata_disjointness_only",
    "held_out_prompts_needles_dflash_contents_parsed",
    "held_out_token_ids_used_as_model_inputs",
    "fresh_wikitext_selection_replayed", "held_wikitext_mapping_reconstructed",
    "held_wikitext_decoded_sha256", "held_python_ranges_verified",
    "held_out_token_ids_parsed", "siliquant_checkout_verified",
}
PREREG_COMPARE_MEASUREMENT_KEYS = {
    "schema", "mode", "status", "receipt_count", "measurement_mode",
    "measurement_sha256", "measurements_identical",
    "informational_environment_and_timestamps_ignored", "plan_sha256",
    "data_manifest_sha256",
}


def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def relative_tie(left: float, right: float) -> bool:
    require(np.isfinite(left) and np.isfinite(right), "non-finite selection metric")
    return abs(left - right) <= RELATIVE_TIE * max(1.0, abs(left), abs(right))


def select_arm(metrics: dict[str, dict], controls_passed: bool,
               required_checks_failed: bool = False) -> tuple[str | None, str]:
    if not controls_passed:
        return None, "FAIL_GLOBAL_CONTROLS"
    if required_checks_failed:
        return None, "FAIL_REQUIRED_CHECKS"
    eligible = [arm for arm in ARMS if metrics[arm].get("eligible", False)]
    if not eligible:
        return None, "NO_ELIGIBLE_ARM"
    values: dict[str, float] = {}
    for arm in eligible:
        value = float(metrics[arm]["global_output_mse_fp64"])
        require(np.isfinite(value) and value >= 0, f"invalid output MSE for {arm}")
        values[arm] = value
    minimum = min(values.values())
    tied = [arm for arm in eligible if relative_tie(values[arm], minimum)]
    selected = next(arm for arm in ARMS if arm in tied)
    return selected, ARM_PASS_STATUS


def run_git(arguments: list[str], allow_failure: bool = False) -> subprocess.CompletedProcess:
    result = subprocess.run(
        ["git", "-C", str(ROOT), *arguments],
        text=True, capture_output=True, timeout=30, check=False,
    )
    if not allow_failure:
        require(result.returncode == 0,
                f"git {' '.join(arguments)} failed: {result.stderr.strip()}")
    return result


def git_head() -> str:
    value = run_git(["rev-parse", "HEAD"]).stdout.strip()
    require(re.fullmatch(r"[0-9a-f]{40}", value) is not None, "invalid git HEAD")
    return value


def require_git_tracked_clean(relative: str) -> str:
    relative = require_safe_path(relative)
    tracked = run_git(["ls-files", "--error-unmatch", "--", relative], allow_failure=True)
    require(tracked.returncode == 0, f"required input is not git-tracked: {relative}")
    status = run_git(["status", "--porcelain=v1", "--", relative]).stdout.strip()
    require(not status, f"required git-tracked input is not clean: {relative}: {status}")
    return relative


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


def verify_runtime_dependencies(plan: dict[str, object]) -> dict[str, object]:
    """Verify every numeric/runtime source and binary byte before import."""
    runtime = plan.get("runtime_dependencies")
    require(isinstance(runtime, dict) and set(runtime) == set(RUNTIME_PACKAGES),
            "runtime_dependencies package set differs")
    runtime_integrity = plan.get("runtime_integrity")
    require(isinstance(runtime_integrity, dict)
            and runtime_integrity.get("bytecode_cache_policy") == BYTECODE_CACHE_POLICY
            and runtime_integrity.get("python_startup_trust") == PYTHON_STARTUP_TRUST
            and runtime_integrity.get("import_origins_required") is True
            and runtime_integrity.get("numeric_packages_pinned") == list(RUNTIME_PACKAGES),
            "runtime integrity policy differs")
    purelib = Path(sysconfig.get_path("purelib")).resolve()
    packages: dict[str, object] = {}
    all_files: dict[str, object] = {}
    total = 0
    for name in RUNTIME_PACKAGES:
        dependency = runtime[name]
        require(isinstance(dependency, dict) and set(dependency) == {
            "distribution", "version", "package", "purelib", "upstream_commit", "files",
        }, f"runtime dependency keys differ: {name}")
        require(dependency.get("distribution") == RUNTIME_DISTRIBUTIONS[name]
                and dependency.get("package") == name
                and isinstance(dependency.get("version"), str) and dependency["version"],
                f"runtime distribution differs: {name}")
        require(isinstance(dependency.get("purelib"), str)
                and Path(dependency["purelib"]).resolve() == purelib,
                f"runtime purelib differs: {name}")
        commit = dependency.get("upstream_commit")
        upstream = plan.get("upstream_commits")
        if name == "mlx_vlm":
            require(isinstance(upstream, dict) and commit == upstream.get("mlx_vlm_pr_3022")
                    and re.fullmatch(r"[0-9a-f]{40}", str(commit)) is not None,
                    "mlx_vlm upstream commit differs")
        else:
            require(commit is None, f"unexpected upstream commit for wheel package: {name}")
        records = dependency.get("files")
        require(isinstance(records, list) and bool(records),
                f"runtime source pins missing: {name}")
        seen: set[str] = set()
        for record in records:
            require(isinstance(record, dict) and set(record) == {"path", "bytes", "sha256"},
                    f"runtime file pin keys differ: {name}")
            relative = require_safe_path(record.get("path"))
            require(relative not in seen, f"duplicate runtime pin: {relative}")
            seen.add(relative)
            path = purelib / PurePosixPath(relative)
            require(path.resolve().is_relative_to(purelib),
                    f"runtime path escapes purelib: {relative}")
            cursor = path
            while cursor != purelib:
                require(not cursor.is_symlink(), f"symlinked runtime path: {cursor}")
                cursor = cursor.parent
            require(path.is_file(), f"missing runtime file: {relative}")
            expected_bytes = record.get("bytes")
            require(is_int(expected_bytes) and int(expected_bytes) >= 0
                    and path.stat().st_size == int(expected_bytes),
                    f"runtime byte count differs: {relative}")
            require(sha256_file(path) == require_sha256(
                record.get("sha256"), f"runtime SHA-256 for {relative}"),
                    f"runtime file hash differs: {relative}")
        package_root = purelib / name
        require(package_root.is_dir() and not package_root.is_symlink(),
                f"runtime package root is missing or symlinked: {name}")
        pinned_package = {relative for relative in seen if relative.startswith(name + "/")}
        actual_package: set[str] = set()
        for path in package_root.rglob("*"):
            if "__pycache__" in path.parts:
                continue
            require(not path.is_symlink(), f"symlink in runtime package: {path}")
            if path.is_file():
                actual_package.add(path.relative_to(purelib).as_posix())
        require(pinned_package == actual_package,
                f"installed {name} package file set differs from frozen pins")
        dist_info = f"{name}-{dependency['version']}.dist-info"
        if name == "mlx_vlm":
            dist_info = f"mlx_vlm-{dependency['version']}.dist-info"
        required = {f"{dist_info}/METADATA", f"{dist_info}/RECORD"}
        if name == "mlx_vlm":
            required.add(f"{dist_info}/direct_url.json")
        require(required <= seen, f"runtime dist-info pins missing: {name}")
        if name == "mlx_vlm":
            direct_url = load_json(purelib / dist_info / "direct_url.json")
            require(isinstance(direct_url, dict) and set(direct_url) == {"url", "vcs_info"}
                    and direct_url.get("url") == "https://github.com/Neywa-Labs/mlx-vlm.git",
                    "mlx_vlm direct_url source differs")
            vcs_info = direct_url.get("vcs_info")
            require(isinstance(vcs_info, dict)
                    and set(vcs_info) == {"vcs", "commit_id", "requested_revision"}
                    and vcs_info.get("vcs") == "git"
                    and vcs_info.get("commit_id") == commit
                    and vcs_info.get("requested_revision") == commit,
                    "installed mlx_vlm commit provenance differs")
        require(importlib_metadata.version(RUNTIME_DISTRIBUTIONS[name]) == dependency["version"],
                f"installed distribution version differs: {name}")
        packages[name] = {
            "version": dependency["version"], "upstream_commit": commit,
            "files_verified": len(seen),
            "pin_sha256": sha256_bytes(canonical_json_bytes(records)),
        }
        all_files[name] = records
        total += len(seen)
    require(total >= 16000, "numeric runtime pin list is incomplete")
    return {
        "files_verified": total,
        "pin_sha256": sha256_bytes(canonical_json_bytes(all_files)),
        "purelib": str(purelib),
        "packages": packages,
    }


def bootstrap_runtime(plan_path: Path, expected_plan_sha: str) -> dict[str, object]:
    """Authenticate code pins, isolate bytecode, then import exact runtime origins."""
    global mx, np, torch, tokenizers, Tokenizer, V, PYCACHE_TEMP
    require(V is None, "runtime dependencies were already imported")
    expected_plan_sha = require_sha256(expected_plan_sha, "--plan-sha256")
    plan_bytes = plan_path.read_bytes()
    require(sha256_bytes(plan_bytes) == expected_plan_sha, "plan SHA-256 mismatch before import")
    plan = parse_json_bytes(plan_bytes, "plan before runtime import")
    require(isinstance(plan, dict) and plan.get("schema") == PLAN_SCHEMA
            and plan.get("status") == "FROZEN_BEFORE_DATA",
            "unexpected plan before runtime import")
    verify_arm_plan_semantics(plan)
    plan_relative = plan_path.resolve().relative_to(ROOT.resolve()).as_posix()
    require_git_tracked_clean(plan_relative)
    scripts = verify_record_list(plan.get("script_files"), "script_files")
    require(set(scripts) == EXPECTED_SCRIPT_PATHS and len(scripts) == 3,
            "script pin set mismatch before import")
    supporting = verify_record_list(plan.get("supporting_script_files"), "supporting_script_files")
    require(set(supporting) == EXPECTED_SUPPORTING_PATHS and len(supporting) == 1,
            "supporting pin set mismatch before import")
    for relative in sorted(set(scripts) | set(supporting)):
        require_git_tracked_clean(relative)
    verify_siliquant_checkout(plan)
    runtime = verify_runtime_dependencies(plan)

    PYCACHE_TEMP = tempfile.TemporaryDirectory(prefix="muse-glimmer-empty-pycache-")
    sys.pycache_prefix = str(Path(PYCACHE_TEMP.name).resolve())
    require(not list(Path(sys.pycache_prefix).iterdir()), "bytecode isolation directory is not empty")
    sys.dont_write_bytecode = True
    mx = importlib.import_module("mlx.core")
    np = importlib.import_module("numpy")
    torch = importlib.import_module("torch")
    tokenizers = importlib.import_module("tokenizers")
    Tokenizer = tokenizers.Tokenizer
    safetensors = importlib.import_module("safetensors")
    helper_path = SCRIPT_DIR / "verify_muse_gauges_live.py"
    spec = importlib.util.spec_from_file_location("_muse_glimmer_frozen_gauges", helper_path)
    require(spec is not None and spec.loader is not None, "cannot create exact helper loader")
    V = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = V
    spec.loader.exec_module(V)

    purelib = Path(runtime["purelib"])
    for module in (mx, np, torch, tokenizers, safetensors):
        origin = getattr(module, "__file__", None)
        require(isinstance(origin, str) and Path(origin).resolve().is_relative_to(purelib),
                f"import origin escapes pinned purelib: {module.__name__}")
    mlx_vlm = sys.modules.get("mlx_vlm")
    require(mlx_vlm is not None and isinstance(getattr(mlx_vlm, "__file__", None), str)
            and Path(mlx_vlm.__file__).resolve().is_relative_to(purelib / "mlx_vlm"),
            "mlx_vlm import origin differs")
    require(isinstance(V.__file__, str) and os.path.samefile(V.__file__, helper_path),
            "frozen helper import origin differs")
    siliquant = sys.modules.get("siliquant")
    require(siliquant is not None and isinstance(getattr(siliquant, "__file__", None), str)
            and os.path.samefile(Path(siliquant.__file__).parent, ROOT / "siliquant"),
            "siliquant import origin differs")
    require(V.BF16_HARD_THRESHOLD == BF16_THRESHOLD
            and V.FP32_HARD_THRESHOLD == FP32_THRESHOLD
            and V.PEAK_RSS_LIMIT_BYTES == PEAK_LIMIT
            and V.HIDDEN_SIZE == HIDDEN_SIZE,
            "frozen helper constants differ from the arm runner")
    return {"plan": plan, "plan_sha256": expected_plan_sha, "runtime": runtime}


def load_numpy_for_self_test() -> None:
    global np
    if np is None:
        np = importlib.import_module("numpy")


def validate_mode_label(label: object, environment: dict[str, object]) -> str:
    require(isinstance(label, str) and label in MODE_LABEL_FLAGS, f"invalid mode label: {label}")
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


def environment_record() -> dict[str, object]:
    flags = {
        key: getattr(sys.flags, key)
        for key in dir(sys.flags)
        if not key.startswith("_") and isinstance(getattr(sys.flags, key), (int, bool))
    }
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "sys_flags": flags,
        "sys_warnoptions": list(sys.warnoptions),
    }


def require_zero_overlap(overlap: object) -> None:
    require(isinstance(overlap, dict) and set(overlap) == set(OVERLAP_SIDES),
            "overlap sides differ")
    for side in OVERLAP_SIDES:
        values = overlap[side]
        require(isinstance(values, dict) and set(values) == set(OVERLAP_KEYS) | {"total"},
                f"overlap keys differ: {side}")
        for key in OVERLAP_KEYS:
            require(is_int(values[key]) and int(values[key]) >= 0,
                    f"invalid overlap count: {side}/{key}")
        require(is_int(values["total"]) and int(values["total"]) >= 0
                and values["total"] == sum(int(values[key]) for key in OVERLAP_KEYS)
                and values["total"] == 0,
                f"overlap must be zero: {side}")


def validate_prereg_data_measurement(measurement: object, plan_sha: str | None = None,
                                     data_sha: str | None = None) -> dict[str, object]:
    require(isinstance(measurement, dict), "prereg measurement must be an object")
    require(set(measurement) == PREREG_DATA_MEASUREMENT_KEYS,
            "prereg data measurement keys differ")
    require(measurement.get("schema") == PREREG_MEASUREMENT_SCHEMA
            and measurement.get("mode") == "data"
            and measurement.get("status") == "PASS",
            "prereg data measurement is not PASS data mode")
    measured_plan = require_sha256(measurement.get("plan_sha256"), "prereg plan hash")
    measured_data = require_sha256(measurement.get("data_manifest_sha256"), "prereg data hash")
    require_sha256(measurement.get("parent_preregistration_sha256"), "parent prereg hash")
    require_sha256(measurement.get("tokenizer_sha256"), "prereg tokenizer hash")
    if plan_sha is not None:
        require(measured_plan == plan_sha, "prereg receipt plan hash mismatch")
    if data_sha is not None:
        require(measured_data == data_sha, "prereg receipt data hash mismatch")
    require(measurement.get("plan_sha256_argument_checked") is True
            and measurement.get("script_files_verified") == 3
            and measurement.get("supporting_script_files_verified") == 1
            and measurement.get("model_integrity_files_verified") == 4
            and is_int(measurement.get("runtime_dependency_files_verified"))
            and int(measurement["runtime_dependency_files_verified"]) >= 1900
            and measurement.get("arm_selection_semantics_verified") is True,
            "prereg integrity counts differ")
    for key in ("parent_source_files_verified", "evidence_files_verified", "parent_files_hashed"):
        require(is_int(measurement.get(key)) and int(measurement[key]) > 0,
                f"invalid prereg count: {key}")
    require(measurement.get("parent_files_hashed") == 68
            and measurement.get("held_out_files_hashed_only") == 29,
            "prereg parent file counts differ")
    require(measurement.get("held_out_prompt_contents_parsed_as_model_inputs") is False
            and measurement.get("held_out_used_for_arm_selection") is False
            and measurement.get("model_outputs_generated") is False
            and measurement.get("fresh_files_verified") == 36
            and measurement.get("calibration_counts") == CALIBRATION_KEYS,
            "prereg data policy or counts differ")
    total = measurement.get("fresh_wikitext_token_metadata_total")
    require(is_int(total) and int(total) > 0, "invalid prereg fresh token total")
    require_zero_overlap(measurement.get("measured_overlap"))
    require(measurement.get("held_out_metadata_disjointness_only") is True
            and measurement.get("held_out_prompts_needles_dflash_contents_parsed") is False
            and measurement.get("held_out_token_ids_used_as_model_inputs") is False,
            "prereg held-out policy differs")
    require(measurement.get("fresh_wikitext_selection_replayed") is True
            and measurement.get("held_wikitext_mapping_reconstructed") is True
            and measurement.get("held_python_ranges_verified") is True
            and measurement.get("held_out_token_ids_parsed") is False
            and measurement.get("siliquant_checkout_verified") is True,
            "prereg replay evidence differs")
    require_sha256(measurement.get("held_wikitext_decoded_sha256"),
                   "prereg held-out WikiText decoded hash")
    return measurement


def validate_prereg_envelope(receipt: object) -> tuple[dict[str, object], str, dict[str, object]]:
    require(isinstance(receipt, dict) and set(receipt) == PREREG_RECEIPT_KEYS,
            "prereg receipt keys differ")
    require(receipt.get("schema") == PREREG_RECEIPT_SCHEMA
            and receipt.get("status") == "PASS", "prereg receipt is not PASS")
    environment = receipt.get("environment")
    details = receipt.get("details")
    require(isinstance(environment, dict) and isinstance(details, dict),
            "prereg receipt environment/details missing")
    label = validate_mode_label(receipt.get("mode_label"), environment)
    measurement = receipt.get("measurement")
    require(isinstance(measurement, dict), "prereg receipt measurement missing")
    return measurement, label, details


def validate_prereg_final_receipt(receipt: object, plan_sha: str, data_sha: str) -> dict[str, object]:
    measurement, _label, details = validate_prereg_envelope(receipt)
    require(set(measurement) == PREREG_COMPARE_MEASUREMENT_KEYS,
            "final prereg compare measurement keys differ")
    require(measurement.get("schema") == PREREG_MEASUREMENT_SCHEMA
            and measurement.get("mode") == "compare"
            and measurement.get("status") == "PASS"
            and measurement.get("receipt_count") == 3
            and measurement.get("measurement_mode") == "data"
            and measurement.get("measurements_identical") is True
            and measurement.get("informational_environment_and_timestamps_ignored") is True,
            "final prereg compare measurement is invalid")
    require(measurement.get("plan_sha256") == plan_sha
            and measurement.get("data_manifest_sha256") == data_sha,
            "final prereg compare hashes differ")
    require(set(details) == {
        "compare_receipt_sha256", "compare_receipt_paths", "compare_mode_labels"
    }, "final prereg compare details keys differ")
    hashes = details["compare_receipt_sha256"]
    paths = details["compare_receipt_paths"]
    labels = details["compare_mode_labels"]
    require(isinstance(hashes, list) and isinstance(paths, list) and isinstance(labels, list)
            and len(hashes) == len(paths) == len(labels) == 3,
            "final prereg compare evidence must contain three entries")
    require(len(set(labels)) == 3 and set(labels) == set(MODE_LABELS),
            "final prereg compare mode labels differ")
    require(len(set(paths)) == 3 and len(set(hashes)) == 3,
            "final prereg compare paths and hashes must be distinct")
    measurements: list[dict[str, object]] = []
    clean_paths: list[str] = []
    for index in range(3):
        relative = require_safe_path(paths[index])
        expected_hash = require_sha256(hashes[index], "compared prereg receipt hash")
        require(isinstance(labels[index], str), "invalid compared mode label")
        path = ROOT / PurePosixPath(relative)
        require(path.is_file() and not path.is_symlink(),
                f"compared prereg receipt missing: {relative}")
        require(sha256_file(path) == expected_hash,
                f"compared prereg receipt hash changed: {relative}")
        require_git_tracked_clean(relative)
        clean_paths.append(relative)
        mode_receipt = load_json(path)
        mode_measurement, mode_label, _details = validate_prereg_envelope(mode_receipt)
        require(mode_label == labels[index], f"compared mode label order differs: {relative}")
        measurements.append(validate_prereg_data_measurement(
            mode_measurement, plan_sha, data_sha
        ))
    require(measurements[0] == measurements[1] == measurements[2],
            "compared prereg data measurements differ")
    digest = sha256_bytes(canonical_json_bytes(measurements[0]))
    require(measurement.get("measurement_sha256") == digest,
            "final prereg measurement digest does not match mode receipts")
    return {
        "mode_receipt_paths": paths,
        "mode_receipt_sha256": hashes,
        "mode_labels": labels,
        "measurement_sha256": digest,
        "git_tracked_clean_paths": clean_paths,
    }


def verify_arm_plan_semantics(plan: dict[str, object]) -> None:
    owner = plan.get("owner_rulings")
    require(isinstance(owner, dict)
            and owner.get("selection_metric") == "LAYER_OUTPUT_MSE_AGAINST_COMMON_ORIGINAL_BF16_OUTPUT"
            and owner.get("relative_tie_threshold") == RELATIVE_TIE
            and owner.get("relative_tie_formula") == TIE_FORMULA
            and owner.get("tie_preference") == list(ARMS),
            "owner rulings differ")
    arm = plan.get("arm_selection")
    require(isinstance(arm, dict) and arm.get("layers") == [0, 3]
            and arm.get("candidate_arms") == list(ARMS)
            and arm.get("tie_preference") == list(ARMS)
            and arm.get("input_source") == "eval/exact-scaling-calibration/wikitext.jsonl only"
            and arm.get("input_passages") == 16,
            "arm selection scope differs")
    metric = arm.get("selection_metric")
    require(isinstance(metric, dict)
            and metric.get("error") == "FP64 squared error of quantized layer output versus original unquantized no-gauge BF16 layer output"
            and metric.get("reference") == "The same original BF16 output for every arm at each layer"
            and metric.get("denominator") == "2 * total_tokens * 6656 across both layers; total_tokens * 6656 per layer"
            and metric.get("metric") == "global_squared_error_fp64 / (2 * total_tokens * 6656)"
            and metric.get("weight_tensor_mse") == "Diagnostic only; never used for arm selection"
            and metric.get("relative_tie_threshold") == RELATIVE_TIE
            and metric.get("relative_tie_formula") == TIE_FORMULA
            and metric.get("tie_break") == "Compute the numeric minimum among eligible arms, include every arm satisfying relative_tie(value, minimum), then choose candidate_arms order within that set.",
            "selection metric differs")
    quantization = arm.get("quantization")
    require(isinstance(quantization, dict)
            and quantization.get("bits") == BITS
            and quantization.get("group_size") == GROUP_SIZE
            and quantization.get("mode") == "affine"
            and quantization.get("axis") == -1
            and quantization.get("input_dtype") == "BF16"
            and quantization.get("targets") == list(TARGET_RELS)
            and quantization.get("same_settings_for_every_arm") is True,
            "quantization plan differs")
    parity = arm.get("parity")
    require(isinstance(parity, dict)
            and parity.get("bf16_max_abs_threshold") == BF16_THRESHOLD
            and parity.get("fp32_max_abs_threshold") == FP32_THRESHOLD
            and parity.get("quantized_bf16_max_abs_threshold") == BF16_THRESHOLD,
            "plan and runner parity thresholds differ")
    memory = arm.get("memory")
    require(isinstance(memory, dict)
            and memory.get("peak_rss_max_bytes") == PEAK_LIMIT
            and memory.get("peak_rss_scope") == PEAK_RSS_SCOPE,
            "plan and runner peak-RSS scope differ")
    controls = arm.get("controls")
    require(isinstance(controls, dict)
            and controls.get("global_controls_must_pass") is True
            and controls.get("any_required_check_failure_halts_run") is True
            and controls.get("floor_and_ceil_d_v_and_d_mlp_nonidentity") is True
            and controls.get("bitexact_storage_all_transformed_tensors") is True,
            "global controls differ")
    sequence = arm.get("execution_sequence")
    require(isinstance(sequence, list) and len(sequence) == 6
            and "before any quantization" in sequence[1]
            and "both layers 0 and 3" in sequence[1]
            and "Phase 2" in sequence[3]
            and "one DecoderLayer at a time" in sequence[3],
            "execution phase barrier differs")
    output = arm.get("output")
    require(isinstance(output, dict)
            and output.get("three_isolated_modes_required") is True
            and output.get("mode_labels") == list(MODE_LABELS)
            and output.get("pass_status") == ARM_PASS_STATUS
            and output.get("exact_measurement_keys_required") is True
            and output.get("compare_requires_distinct_receipt_paths") is True
            and output.get("compare_pass_receipts_only") is True
            and output.get("compare_requires_empty_failed_required_checks") is True
            and output.get("compare_rebinds_current_plan_data_prereg_and_git_head") is True
            and output.get("compare_recomputes_metrics_and_selected_arm") is True
            and output.get("atomic_exclusive_receipt_publication") is True
            and output.get("log_written_before_receipt") is True,
            "output receipt rules differ")
    integrity = plan.get("generated_input_integrity")
    require(isinstance(integrity, dict)
            and integrity.get("data_manifest_and_prereg_receipt_git_tracked_clean_required") is True
            and integrity.get("prereg_mode_receipts_git_tracked_clean_required") is True
            and integrity.get("plan_and_scripts_git_tracked_clean_required") is True
            and integrity.get("record_git_head") is True
            and integrity.get("runtime_source_pins_verified_before_import") is True
            and integrity.get("live_model_tensor_sha256_required") is True
            and integrity.get("prereg_receipt_schema") == PREREG_RECEIPT_SCHEMA,
            "generated input integrity rules differ")


def extract_model_tensor_pins(plan: dict[str, object], calibration: dict[str, object],
                              model_index: dict[str, object]) -> dict[str, object]:
    """Bind the calibration receipt's 48 raw-BF16 pins to the live model index."""
    repositories = plan.get("model_repositories")
    require(isinstance(repositories, dict) and isinstance(repositories.get("bf16"), dict),
            "missing BF16 model repository pin")
    repository = repositories["bf16"]
    model = calibration.get("model")
    require(isinstance(model, dict)
            and model.get("repository") == repository.get("repo")
            and model.get("revision") == repository.get("revision")
            and re.fullmatch(r"[0-9a-f]{40}", str(model.get("revision"))) is not None,
            "calibration model repository/revision differs from the frozen plan")
    weight_map = model_index.get("weight_map")
    require(isinstance(weight_map, dict) and weight_map
            and all(isinstance(key, str) and isinstance(value, str)
                    for key, value in weight_map.items()),
            "invalid model index weight_map")
    layers = calibration.get("layers")
    require(isinstance(layers, list) and len(layers) == 4
            and [layer.get("layer") for layer in layers if isinstance(layer, dict)] == [0, 1, 2, 3],
            "calibration tensor pins must cover layers 0-3")
    pins: dict[int, dict[str, dict]] = {}
    pin_records: list[dict[str, object]] = []
    for layer_record in layers:
        layer = int(layer_record["layer"])
        records = layer_record.get("tensors")
        require(isinstance(records, list) and len(records) == 12,
                f"layer {layer} must have 12 tensor pins")
        by_relative: dict[str, dict] = {}
        prefix = f"model.language_model.layers.{layer}."
        for record in records:
            require(isinstance(record, dict), f"invalid layer {layer} tensor record")
            relative = record.get("relative_key")
            require(isinstance(relative, str) and relative in V.EXPECTED_SHAPES
                    and relative not in by_relative,
                    f"invalid or duplicate layer {layer} tensor key")
            require(record.get("source_key") == prefix + relative
                    and record.get("shape") == list(V.EXPECTED_SHAPES[relative])
                    and record.get("dtype") == "bfloat16"
                    and record.get("strict_loaded") is True
                    and record.get("independent_reread_exact") is True,
                    f"tensor geometry/provenance differs: {layer}/{relative}")
            require_sha256(record.get("sha256"), f"tensor pin {layer}/{relative}")
            shard = record.get("source_shard")
            require(isinstance(shard, str) and shard == Path(shard).name
                    and shard.endswith(".safetensors")
                    and weight_map.get(prefix + relative) == shard,
                    f"tensor shard/index mismatch: {layer}/{relative}")
            by_relative[relative] = dict(record)
            pin_records.append(dict(record))
        require(set(by_relative) == set(V.EXPECTED_SHAPES),
                f"layer {layer} tensor pin set differs")
        pins[layer] = by_relative
    embed_key = "model.language_model.embed_tokens.weight"
    embed = calibration.get("embed")
    require(isinstance(embed, dict) and embed.get("source_key") == embed_key
            and weight_map.get(embed_key) == embed.get("source_shard"),
            "embed calibration/index placement differs")
    pin_records.sort(key=lambda record: str(record["source_key"]))
    return {
        "pins": pins,
        "weight_map": dict(weight_map),
        "revision": model["revision"],
        "repository": model["repository"],
        "pin_sha256": sha256_bytes(canonical_json_bytes(pin_records)),
        "unique_tensors": len(pin_records),
    }


def verify_plan_and_data(plan_path: Path, expected_plan_sha: str,
                         data_path: Path, runtime_info: dict[str, object]) -> dict[str, object]:
    expected_plan_sha = require_sha256(expected_plan_sha, "--plan-sha256")
    require(isinstance(runtime_info, dict) and set(runtime_info) == {
        "files_verified", "pin_sha256", "purelib", "packages",
    } and is_int(runtime_info.get("files_verified"))
            and int(runtime_info["files_verified"]) >= 16000,
            "invalid verified runtime evidence")
    require_sha256(runtime_info.get("pin_sha256"), "runtime pin digest")
    packages = runtime_info.get("packages")
    require(isinstance(packages, dict) and set(packages) == set(RUNTIME_PACKAGES),
            "verified runtime package set differs")
    for name, evidence in packages.items():
        require(isinstance(evidence, dict) and set(evidence) == {
            "version", "upstream_commit", "files_verified", "pin_sha256",
        } and isinstance(evidence.get("version"), str) and evidence["version"]
                and is_int(evidence.get("files_verified"))
                and int(evidence["files_verified"]) > 0,
                f"invalid runtime package evidence: {name}")
        require_sha256(evidence.get("pin_sha256"), f"runtime package pin digest: {name}")
    head_before = git_head()
    plan_bytes = plan_path.read_bytes()
    plan_sha = sha256_bytes(plan_bytes)
    require(plan_sha == expected_plan_sha, "plan SHA-256 mismatch")
    plan = load_json(plan_path)
    require(isinstance(plan, dict) and plan.get("schema") == PLAN_SCHEMA,
            "unexpected plan schema")
    require(plan.get("status") == "FROZEN_BEFORE_DATA"
            and plan.get("local_only") is True
            and plan.get("paid_cloud_runs_allowed") is False
            and plan.get("publish_or_upload_authorized") is False
            and plan.get("custom_metal_before_tier1") is False
            and plan.get("pareto_drq_allowed") is False
            and plan.get("full_tier1_build_allowed") is False,
            "plan scope flags differ")
    verify_arm_plan_semantics(plan)
    require(verify_runtime_dependencies(plan) == runtime_info,
            "runtime source pins changed after import")
    siliquant_revision = verify_siliquant_checkout(plan)
    plan_relative = plan_path.resolve().relative_to(ROOT.resolve()).as_posix()
    clean_paths = [require_git_tracked_clean(plan_relative)]

    scripts = verify_record_list(plan.get("script_files"), "script_files")
    require(len(scripts) == 3 and set(scripts) == EXPECTED_SCRIPT_PATHS,
            "script pin set mismatch")
    supporting = verify_record_list(plan.get("supporting_script_files"), "supporting_script_files")
    require(len(supporting) == 1 and set(supporting) == EXPECTED_SUPPORTING_PATHS
            and not (set(supporting) & set(scripts)),
            "supporting script pin set mismatch")
    for relative in sorted(set(scripts) | set(supporting)):
        clean_paths.append(require_git_tracked_clean(relative))

    parent_pin = plan.get("parent_preregistration")
    require(isinstance(parent_pin, dict), "missing parent pin")
    parent_relative = verify_record(parent_pin)
    require(parent_relative == "prereg_muse_glimmer_15_m1max.json", "unexpected parent path")
    parent = load_json(ROOT / PurePosixPath(parent_relative))
    require(isinstance(parent, dict), "parent prereg must be an object")
    require(is_int(plan.get("random_seed")) and is_int(parent.get("random_seed")),
            "plan and parent random_seed must be integers")
    for key in ("model_repositories", "tokenizer_sha256", "upstream_commits",
                "tier1_allocation", "publish_gates", "memory_safety", "held_out", "random_seed"):
        require(plan.get(key) == parent.get(key), f"plan {key} differs from parent")
    parent_files = parent.get("files")
    require(isinstance(parent_files, list) and plan.get("parent_data_files") == parent_files,
            "parent data pin list changed")
    parent_records = verify_record_list(parent_files, "parent_data_files")
    require(len(parent_records) == 68, "parent data file count changed")
    held_hashes = sum(relative.startswith("eval/data/heldout/") for relative in parent_records)
    require(held_hashes == 29, "parent held-out hash count changed")
    for collection in ("parent_source_files", "evidence"):
        records = verify_record_list(plan.get(collection), collection)
        require(all(not relative.startswith("eval/data/heldout/") for relative in records),
                f"held-out path in {collection}")

    model_integrity = plan.get("model_integrity")
    require(isinstance(model_integrity, dict) and set(model_integrity) == {
        "calibration_receipt", "embed_full_key_sha256", "model_config", "model_index",
        "tokenizer", "layer_tensor_sha256_source",
    }, "model integrity keys differ")
    require(model_integrity.get("layer_tensor_sha256_source")
            == "receipts/calibrate-layers0-3-text.json#/layers/0..3/tensors",
            "layer tensor pin source differs")
    expected_model_paths = {
        "calibration_receipt": "receipts/calibrate-layers0-3-text.json",
        "model_config": "models/bf16/config.json",
        "model_index": "models/bf16/model.safetensors.index.json",
        "tokenizer": "models/bf16/tokenizer.json",
    }
    for key, expected_relative in expected_model_paths.items():
        record = model_integrity.get(key)
        require(isinstance(record, dict), f"missing model pin: {key}")
        require(verify_record(record) == expected_relative, f"unexpected {key} path")
    calibration = load_json(ROOT / expected_model_paths["calibration_receipt"])
    require(isinstance(calibration, dict) and isinstance(calibration.get("embed"), dict),
            "invalid calibration receipt")
    embed_sha = require_sha256(model_integrity.get("embed_full_key_sha256"), "embed hash")
    require(calibration["embed"].get("full_key_sha256") == embed_sha,
            "embed hash pin mismatch")
    config = load_json(ROOT / expected_model_paths["model_config"])
    require(isinstance(config, dict), "model config must be an object")
    model_index = load_json(ROOT / expected_model_paths["model_index"])
    require(isinstance(model_index, dict), "model index must be an object")
    model_integrity_evidence = extract_model_tensor_pins(plan, calibration, model_index)
    require(model_integrity_evidence["unique_tensors"] == 48,
            "unique layer tensor pin count differs")

    data_bytes = data_path.read_bytes()
    data_sha = sha256_bytes(data_bytes)
    data = load_json(data_path)
    require(isinstance(data, dict) and data.get("schema") == DATA_SCHEMA,
            "unexpected data schema")
    require(data.get("status") == "FROZEN_BEFORE_MODEL_OUTPUTS"
            and data.get("plan_sha256") == plan_sha
            and data.get("model_outputs_generated") is False
            and data.get("local_only") is True
            and data.get("paid_cloud_runs_allowed") is False
            and data.get("publish_or_upload_authorized") is False,
            "data scope or plan hash differs")
    data_relative = data_path.resolve().relative_to(ROOT.resolve()).as_posix()
    clean_paths.append(require_git_tracked_clean(data_relative))
    data_root = ROOT / "eval" / "exact-scaling-calibration"
    require(data.get("data_root") == "eval/exact-scaling-calibration"
            and data_root.is_dir(), "data root mismatch")
    require(data.get("calibration") == CALIBRATION_KEYS, "data calibration counts differ")
    require_zero_overlap(data.get("measured_overlap"))
    records = verify_record_list(data.get("files"), "fresh_data_files")
    require(len(records) == 36, "fresh data must contain 36 files")
    require(all(relative.startswith("eval/exact-scaling-calibration/") for relative in records),
            "fresh data record outside root")
    for path in data_root.rglob("*"):
        require(not path.is_symlink(), f"symlink in fresh data root: {path}")
    actual = {path.relative_to(ROOT).as_posix() for path in data_root.rglob("*") if path.is_file()}
    require(set(records) == actual and len(actual) == 36, "fresh data file set mismatch")

    tokenizer_relative = require_safe_path(data.get("tokenizer_path"))
    require(tokenizer_relative == expected_model_paths["tokenizer"],
            "unexpected tokenizer path")
    tokenizer_path = ROOT / PurePosixPath(tokenizer_relative)
    tokenizer_sha = sha256_file(tokenizer_path)
    require(tokenizer_sha == data.get("tokenizer_sha256") == plan.get("tokenizer_sha256"),
            "tokenizer hash mismatch")

    required_receipts = plan.get("required_receipts")
    require(isinstance(required_receipts, dict), "required_receipts must be an object")
    receipt_relative = require_safe_path(required_receipts.get("prereg_verification"))
    require(receipt_relative == "receipts/exact-scaling-prereg-verification.json",
            "unexpected prereg receipt path")
    receipt_path = ROOT / PurePosixPath(receipt_relative)
    require(receipt_path.is_file() and not receipt_path.is_symlink(),
            "independent prereg compare receipt is missing")
    clean_paths.append(require_git_tracked_clean(receipt_relative))
    prereg_receipt = load_json(receipt_path)
    prereg_evidence = validate_prereg_final_receipt(prereg_receipt, plan_sha, data_sha)
    clean_paths.extend(prereg_evidence["git_tracked_clean_paths"])

    fresh_rows = load_jsonl(data_root / "wikitext.jsonl")
    require(len(fresh_rows) == 16, "fresh WikiText passage count mismatch")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    all_ids: list[list[int]] = []
    source_rows: set[int] = set()
    norms: set[str] = set()
    total_tokens = 0
    for row in fresh_rows:
        require(set(row) >= {"source_row", "text", "tokens"}, "fresh WikiText row keys mismatch")
        source_row = row["source_row"]
        text = row["text"]
        tokens = row["tokens"]
        require(is_int(source_row) and int(source_row) >= 0
                and isinstance(text, str) and bool(text.strip())
                and is_int(tokens) and int(tokens) > 0,
                "invalid fresh WikiText row")
        norm = " ".join(text.split()).casefold()
        require(int(source_row) not in source_rows and norm not in norms,
                "duplicate fresh WikiText row")
        source_rows.add(int(source_row))
        norms.add(norm)
        ids = tokenizer.encode(text).ids
        require(len(ids) == int(tokens), "fresh WikiText token count mismatch")
        all_ids.append(ids)
        total_tokens += len(ids)
    require(is_int(data.get("total_wikitext_tokens"))
            and int(data["total_wikitext_tokens"]) == total_tokens,
            "data total WikiText tokens differs from re-encoded fresh rows")
    require(total_tokens > 0 and HIDDEN_SIZE == 6656, "invalid output denominator geometry")
    require(git_head() == head_before, "git HEAD changed during input verification")
    return {
        "plan": plan, "data": data, "config": config,
        "plan_sha256": plan_sha, "data_sha256": data_sha,
        "runtime": runtime_info,
        "model_tensor_pins": model_integrity_evidence["pins"],
        "model_weight_map": model_integrity_evidence["weight_map"],
        "model_revision": model_integrity_evidence["revision"],
        "model_repository": model_integrity_evidence["repository"],
        "model_tensor_pin_sha256": model_integrity_evidence["pin_sha256"],
        "tokenizer": tokenizer, "fresh_rows": fresh_rows, "all_ids": all_ids,
        "total_tokens": total_tokens, "embed_sha256": embed_sha,
        "parent_heldout_files_hashed_only": held_hashes,
        "prereg_receipt_sha256": sha256_file(receipt_path),
        "prereg_evidence": prereg_evidence,
        "git_head": head_before,
        "siliquant_revision": siliquant_revision,
        "git_tracked_clean_inputs": sorted(set(clean_paths)),
    }


def add_check(checks: list[dict], arm: str, layer: int, phase: str, name: str,
              passed: bool, detail: str, global_control: bool = False) -> None:
    checks.append({
        "arm": arm, "layer": layer, "phase": phase, "check": name,
        "required": True, "passed": bool(passed), "detail": detail,
        "global_control": bool(global_control),
    })


def process_plain_layer_checked(layer_index: int, text_config, locations: dict,
                                inputs: list[mx.array]) -> list[mx.array]:
    """Run an untransformed handoff layer and verify its instantiated config."""
    is_sliding = V.EXPECTED_LAYER_TYPES[layer_index] == "sliding_attention"
    use_rope = V.EXPECTED_USE_ROPE[layer_index]
    sliding_window = text_config.sliding_window
    log(f"=== layer {layer_index} checked plain forward (handoff only) ===")
    layer = V.DecoderLayer(text_config, layer_index)
    require(layer.is_sliding == is_sliding and layer.self_attn.use_rope == use_rope,
            f"plain layer {layer_index} configuration mismatch")
    V.load_weights_into_module(
        layer_index, locations[layer_index], layer, mx.bfloat16, transform=None
    )
    outputs = V.run_layer_forward(layer, inputs, is_sliding, sliding_window, mx.bfloat16)
    next_inputs = [mx.array(output).astype(mx.bfloat16) for output in outputs]
    mx.eval(*next_inputs)
    del outputs, layer
    V.release_mlx_memory()
    V.check_peak(f"layer{layer_index}_checked_plain")
    return next_inputs


def prepare_layer(layer_index: int, text_config, locations: dict, inputs: list[mx.array],
                  metrics: dict[str, dict], checks: list[dict]) -> tuple[dict, list[mx.array]]:
    """Phase 1: all unquantized references, parity, storage, and controls."""
    is_sliding = V.EXPECTED_LAYER_TYPES[layer_index] == "sliding_attention"
    use_rope = V.EXPECTED_USE_ROPE[layer_index]
    sliding_window = text_config.sliding_window
    loc = locations[layer_index]
    log(f"=== phase 1 exact-scaling layer {layer_index} ===")
    weights = V.load_layer_weights_f32(layer_index, loc)
    V.check_peak(f"layer{layer_index}_weights")
    d_v = V.compute_dv_gauge_from_weights(weights)
    d_mlp = V.compute_dmlp_gauge_from_weights(weights)
    require(d_v["nonidentity"] and d_mlp["nonidentity"], "arbitrary gauge is identity")
    converted_v = floor_ceil_convert(d_v["d_f64"])
    converted_mlp = floor_ceil_convert(d_mlp["d_f64"])
    del weights
    gc.collect()
    transforms = {arm: make_arm_transform(arm, d_v, d_mlp, converted_v, converted_mlp)
                  for arm in ARMS}
    arbitrary_transform = V.make_transform("all_combined", {"d_v": d_v, "d_mlp": d_mlp}, None)
    wrong_transform = make_wrong_geometry_transform(d_v, d_mlp, converted_v, converted_mlp)

    for arm in ARMS:
        if arm in ("floor", "ceil"):
            for gauge, converted in (("d_v", converted_v), ("d_mlp", converted_mlp)):
                count = int(converted[arm]["n_nonidentity"])
                passed = count > 0
                add_check(checks, arm, layer_index, "phase1", f"{arm}_{gauge}_nonidentity",
                          passed, f"{count} channels", global_control=True)
                metrics[arm]["nonidentity_ok"] = metrics[arm]["nonidentity_ok"] and passed
        bitexact = run_bitexact_pass(layer_index, loc, transforms[arm])
        passed = all(record["passed"] for record in bitexact)
        add_check(checks, arm, layer_index, "phase1", f"{arm}_bitexact_storage",
                  passed, f"{sum(r['bit_mismatches'] for r in bitexact)} bit mismatches",
                  global_control=True)
        metrics[arm]["storage_ok"] = metrics[arm]["storage_ok"] and passed
        metrics[arm].setdefault("bitexact", {})[str(layer_index)] = bitexact
    V.check_peak(f"layer{layer_index}_bitexact")

    layer = V.DecoderLayer(text_config, layer_index)
    require(layer.is_sliding == is_sliding and layer.self_attn.use_rope == use_rope,
            "layer configuration mismatch")
    V.load_weights_into_module(layer_index, loc, layer, mx.bfloat16, transform=None)
    original_bf16 = V.run_layer_forward(layer, inputs, is_sliding, sliding_window, mx.bfloat16)
    next_inputs = [mx.array(output).astype(mx.bfloat16) for output in original_bf16]
    mx.eval(*next_inputs)
    V.load_weights_into_module(layer_index, loc, layer, mx.float32, transform=None)
    original_fp32 = V.run_layer_forward(layer, inputs, is_sliding, sliding_window, mx.float32)
    V.release_mlx_memory()
    V.check_peak(f"layer{layer_index}_references")

    for arm in ARMS:
        for dtype, reference, threshold, label in (
            (mx.bfloat16, original_bf16, BF16_THRESHOLD, "bf16"),
            (mx.float32, original_fp32, FP32_THRESHOLD, "fp32"),
        ):
            V.load_weights_into_module(layer_index, loc, layer, dtype, transform=transforms[arm])
            output = V.run_layer_forward(layer, inputs, is_sliding, sliding_window, dtype)
            max_abs, per_passage = V.max_abs_diff_npy(reference, output)
            passed = max_abs == 0.0 if arm == "no_gauge" else max_abs <= threshold
            add_check(checks, arm, layer_index, "phase1", f"{arm}_{label}_parity",
                      passed, f"max_abs={max_abs:.9e}; threshold={threshold}")
            metrics[arm]["parity_ok"] = metrics[arm]["parity_ok"] and passed
            metrics[arm].setdefault("parity", {}).setdefault(label, {})[str(layer_index)] = \
                arm_record(max_abs, per_passage, f"original {label}")
            del output
            V.release_mlx_memory()
            V.check_peak(f"layer{layer_index}_{arm}_{label}")
    del original_fp32

    V.load_weights_into_module(layer_index, loc, layer, mx.bfloat16, transform=identity_transform)
    output = V.run_layer_forward(layer, inputs, is_sliding, sliding_window, mx.bfloat16)
    max_abs, per_passage = V.max_abs_diff_npy(original_bf16, output)
    add_check(checks, "_global", layer_index, "phase1", "noop_bf16_exactly_zero",
              max_abs == 0.0, f"max_abs={max_abs}", global_control=True)
    del output
    V.release_mlx_memory()
    for name, transform in (("arbitrary_d_must_fail", arbitrary_transform),
                            ("wrong_geometry_must_fail", wrong_transform)):
        V.load_weights_into_module(layer_index, loc, layer, mx.bfloat16, transform=transform)
        output = V.run_layer_forward(layer, inputs, is_sliding, sliding_window, mx.bfloat16)
        max_abs, per_passage = V.max_abs_diff_npy(original_bf16, output)
        passed = max_abs > ARBITRARY_CONTROL_MIN
        add_check(checks, "_global", layer_index, "phase1", name, passed,
                  f"max_abs={max_abs:.9e}; must_exceed={ARBITRARY_CONTROL_MIN}",
                  global_control=True)
        metrics.setdefault("controls", {})[f"{name}_{layer_index}"] = \
            arm_record(max_abs, per_passage, "original BF16")
        del output
        V.release_mlx_memory()
        V.check_peak(f"layer{layer_index}_{name}")
    del layer
    V.release_mlx_memory()
    receipt = {
        "layer": layer_index, "is_sliding": is_sliding, "use_rope": use_rope,
        "max_resident_decoder_layers": 1, "unquantized_parity_completed": True,
        "quantization_started": False,
    }
    context = {
        "layer_index": layer_index, "is_sliding": is_sliding, "use_rope": use_rope,
        "sliding_window": sliding_window, "inputs": inputs,
        "original_bf16": original_bf16, "transforms": transforms, "receipt": receipt,
    }
    return context, next_inputs


def output_error_metrics(reference: list[np.ndarray], output: list[np.ndarray]) -> dict[str, object]:
    """FP64 output squared error against one common original BF16 reference."""
    require(len(reference) == len(output) and bool(reference), "output passage count mismatch")
    squared_error = 0.0
    elements = 0
    per_passage: list[float] = []
    for ref, out in zip(reference, output):
        require(isinstance(ref, np.ndarray) and isinstance(out, np.ndarray)
                and ref.shape == out.shape and ref.ndim == 3
                and ref.shape[0] == 1 and ref.shape[2] == HIDDEN_SIZE,
                "output shape mismatch")
        require(bool(np.isfinite(ref).all()) and bool(np.isfinite(out).all()),
                "non-finite output error input")
        passage_error = 0.0
        for start in range(0, ref.shape[1], 128):
            left = ref[:, start:start + 128, :].astype(np.float64)
            right = out[:, start:start + 128, :].astype(np.float64)
            difference = left - right
            passage_error += float(np.sum(difference * difference, dtype=np.float64))
            elements += int(difference.size)
        per_passage.append(passage_error)
        squared_error += passage_error
    return {
        "squared_error_fp64": squared_error,
        "elements": elements,
        "per_passage_squared_error_fp64": per_passage,
    }


def quantize_layer(context: dict, text_config, locations: dict,
                   metrics: dict[str, dict], checks: list[dict]) -> dict:
    """Phase 2: diagnostic weight MSE, then quantized forwards and output MSE."""
    layer_index = int(context["layer_index"])
    loc = locations[layer_index]
    log(f"=== phase 2 exact-scaling layer {layer_index} ===")
    for arm in ARMS:
        quantization = quantization_mse_for_layer(
            layer_index, loc, context["transforms"][arm]
        )
        require(quantization["elements"] > 0, "quantization measured no elements")
        metrics[arm]["weight_squared_error_sum_fp64"] += float(quantization["squared_error_fp64"])
        metrics[arm]["weight_elements"] += int(quantization["elements"])
        metrics[arm].setdefault("weight_mse_diagnostic", {})[str(layer_index)] = quantization
        V.check_peak(f"layer{layer_index}_{arm}_weight_mse_diagnostic")

    layer = V.DecoderLayer(text_config, layer_index)
    for arm in ARMS:
        V.load_weights_into_module(
            layer_index, loc, layer, mx.bfloat16,
            transform=make_quantized_transform(context["transforms"][arm]),
        )
        output = V.run_layer_forward(
            layer, context["inputs"], context["is_sliding"],
            context["sliding_window"], mx.bfloat16,
        )
        max_abs, per_passage = V.max_abs_diff_npy(context["original_bf16"], output)
        passed = max_abs <= BF16_THRESHOLD
        add_check(checks, arm, layer_index, "phase2", f"{arm}_quantized_bf16_parity",
                  passed, f"max_abs={max_abs:.9e}; threshold={BF16_THRESHOLD}")
        metrics[arm]["quantized_parity_ok"] = metrics[arm]["quantized_parity_ok"] and passed
        error = output_error_metrics(context["original_bf16"], output)
        require(error["elements"] > 0, "output MSE measured no elements")
        metrics[arm]["output_squared_error_sum_fp64"] += float(error["squared_error_fp64"])
        metrics[arm]["output_elements"] += int(error["elements"])
        metrics[arm].setdefault("output_mse", {})[str(layer_index)] = {
            **error,
            "max_abs_diff": max_abs,
            "per_passage_max_abs_diff": per_passage,
            "compared_against": "original unquantized no-gauge BF16 layer output",
        }
        metrics[arm].setdefault("quantized_parity", {})[str(layer_index)] = \
            arm_record(max_abs, per_passage, "original BF16")
        del output
        V.release_mlx_memory()
        V.check_peak(f"layer{layer_index}_{arm}_quantized_forward")
    del layer
    V.release_mlx_memory()
    return {
        "layer": layer_index, "max_resident_decoder_layers": 1,
        "phase2_completed": True,
        "selection_reference": "original unquantized no-gauge BF16 layer output",
    }


def new_metrics() -> dict[str, dict]:
    return {
        arm: {
            "weight_squared_error_sum_fp64": 0.0, "weight_elements": 0,
            "output_squared_error_sum_fp64": 0.0, "output_elements": 0,
            "parity_ok": True, "quantized_parity_ok": True,
            "nonidentity_ok": True, "storage_ok": True, "eligible": False,
        }
        for arm in ARMS
    }


def run_arm_selection(args) -> dict[str, object]:
    require(args.plan.resolve() == DEFAULT_PLAN.resolve(), "--plan must name the frozen v2 plan")
    require(args.data_manifest.resolve() == DEFAULT_DATA_MANIFEST.resolve(),
            "--data-manifest must name the frozen v2 data manifest")
    started = datetime.now(timezone.utc).isoformat()
    bootstrap = bootstrap_runtime(args.plan, args.plan_sha256)
    V.log = log
    integrity = verify_plan_and_data(
        args.plan, args.plan_sha256, args.data_manifest, bootstrap["runtime"]
    )
    V.configure_model_integrity(
        integrity["model_tensor_pins"], integrity["model_weight_map"],
        integrity["model_revision"],
    )
    plan = integrity["plan"]
    arm_plan = plan.get("arm_selection")
    require(isinstance(arm_plan, dict), "missing arm_selection plan")
    layers = list(arm_plan.get("layers", []))
    require(layers == [0, 3], "this runner is pinned to layers 0 and 3")
    total_tokens = int(integrity["total_tokens"])
    per_layer_denominator = total_tokens * HIDDEN_SIZE
    output_denominator = 2 * per_layer_denominator
    weight_denominator = fixed_weight_denominator(layers)
    require(weight_denominator == 586153984, "weight diagnostic denominator changed")
    metrics = new_metrics()
    checks: list[dict] = []
    log(f"plan_sha256={integrity['plan_sha256']} data_sha256={integrity['data_sha256']}")
    log(f"git_head={integrity['git_head']}")
    log(f"output_denominator={output_denominator} weight_diagnostic_denominator={weight_denominator}")

    config = integrity["config"]
    require(config.get("model_type") == "muse_glimmer", "unexpected model type")
    text_json = config["text_config"]
    V.verify_config_facts(text_json)
    kwargs = {key: value for key, value in text_json.items()
              if key in inspect.signature(V.TextConfig).parameters}
    text_config = V.TextConfig(**kwargs)
    locations, embed_shard = V.locate_all_keys()
    embed_rows, unique_ids = V.load_embed_rows(
        embed_shard, integrity["all_ids"], integrity["embed_sha256"]
    )
    hidden = build_layer0_inputs(text_config, integrity["all_ids"], embed_rows, unique_ids)
    del embed_rows
    V.check_peak("fresh_inputs_ready")

    context0, hidden = prepare_layer(0, text_config, locations, hidden, metrics, checks)
    for layer_index in (1, 2):
        hidden = process_plain_layer_checked(layer_index, text_config, locations, hidden)
        V.check_peak(f"plain_layer_{layer_index}")
    context3, hidden = prepare_layer(3, text_config, locations, hidden, metrics, checks)
    del hidden
    V.release_mlx_memory()
    contexts = [context0, context3]
    phase1_checks = [check for check in checks if check["phase"] == "phase1"]
    require(len(phase1_checks) == 32, f"phase 1 check count changed: {len(phase1_checks)}")
    phase1_failed = [check for check in phase1_checks if not check["passed"]]
    phase2_receipts: list[dict] = []
    phase2_completed = False
    if phase1_failed:
        log("phase 1 failed; quantization is forbidden")
    else:
        log("phase 1 passed on both layers; starting phase 2")
        for context in contexts:
            phase2_receipts.append(quantize_layer(
                context, text_config, locations, metrics, checks
            ))
        phase2_completed = True
        require(len([check for check in checks if check["phase"] == "phase2"]) == 6,
                "phase 2 check count changed")
    control_records = metrics.pop("controls", {})
    phase1_receipts = [context0["receipt"], context3["receipt"]]
    for context in contexts:
        context["inputs"].clear()
        context["original_bf16"].clear()
    del contexts, context0, context3
    V.release_mlx_memory()

    require(sha256_file(args.plan) == integrity["plan_sha256"]
            and sha256_file(args.data_manifest) == integrity["data_sha256"]
            and sha256_file(ROOT / "receipts" / "exact-scaling-prereg-verification.json")
            == integrity["prereg_receipt_sha256"],
            "plan, data, or prereg receipt changed during arm selection")
    verify_record_list(integrity["data"].get("files"), "fresh_data_files_final")
    for relative in integrity["git_tracked_clean_inputs"]:
        require_git_tracked_clean(relative)
    require(git_head() == integrity["git_head"], "git HEAD changed during arm selection")
    require(verify_siliquant_checkout(plan) == integrity["siliquant_revision"],
            "siliquant checkout changed during arm selection")
    require(verify_runtime_dependencies(plan) == integrity["runtime"],
            "mlx_vlm source changed during arm selection")
    final_model_tensors_verified = V.verify_model_tensors_once(
        locations, embed_shard, integrity["embed_sha256"]
    )

    for arm in ARMS:
        if phase2_completed:
            require(metrics[arm]["output_elements"] == output_denominator,
                    f"{arm} output element count differs from fixed denominator")
            for layer in layers:
                require(metrics[arm]["output_mse"][str(layer)]["elements"] == per_layer_denominator,
                        f"{arm} layer {layer} output element count differs from per-layer denominator")
            require(metrics[arm]["weight_elements"] == weight_denominator,
                    f"{arm} weight diagnostic element count differs")
            metrics[arm]["global_output_mse_fp64"] = (
                metrics[arm]["output_squared_error_sum_fp64"] / output_denominator
            )
            metrics[arm]["global_weight_mse_diagnostic_fp64"] = (
                metrics[arm]["weight_squared_error_sum_fp64"] / weight_denominator
            )
        else:
            metrics[arm]["global_output_mse_fp64"] = None
            metrics[arm]["global_weight_mse_diagnostic_fp64"] = None
        metrics[arm]["output_denominator"] = output_denominator
        metrics[arm]["weight_diagnostic_denominator"] = weight_denominator
        metrics[arm]["eligible"] = bool(
            phase2_completed and metrics[arm]["parity_ok"]
            and metrics[arm]["quantized_parity_ok"] and metrics[arm]["nonidentity_ok"]
            and metrics[arm]["storage_ok"]
        )
    global_checks = [check for check in checks if check["global_control"]]
    require(len(global_checks) == 20, f"global control count changed: {len(global_checks)}")
    controls_passed = all(check["passed"] for check in global_checks)
    failed = [check for check in checks if check["required"] and not check["passed"]]
    selected, status = select_arm(metrics, controls_passed,
                                  required_checks_failed=bool(failed) or not phase2_completed)
    peak = V.check_peak("final")
    require(peak < PEAK_LIMIT, "peak RSS limit reached")
    measurement = {
        "schema": MEASUREMENT_SCHEMA,
        "status": status,
        "selected_arm": selected,
        "plan_sha256": integrity["plan_sha256"],
        "data_manifest_sha256": integrity["data_sha256"],
        "prereg_receipt_sha256": integrity["prereg_receipt_sha256"],
        "prereg_mode_receipt_sha256": integrity["prereg_evidence"]["mode_receipt_sha256"],
        "prereg_measurement_sha256": integrity["prereg_evidence"]["measurement_sha256"],
        "git_head": integrity["git_head"],
        "git_tracked_clean_inputs": integrity["git_tracked_clean_inputs"],
        "layers": layers,
        "fresh_wikitext_passages": len(integrity["fresh_rows"]),
        "total_wikitext_tokens": total_tokens,
        "parent_heldout_files_hashed_only": integrity["parent_heldout_files_hashed_only"],
        "held_out_model_inputs_read": False,
        "phase1_executed": True,
        "phase1_passed": not phase1_failed,
        "phase2_completed": phase2_completed,
        "quantization_started": phase2_completed,
        "selection_metric": {
            "metric": "global_output_squared_error_fp64 / (2 * total_tokens * 6656)",
            "reference": "same original unquantized no-gauge BF16 output for every arm",
            "fixed_global_denominator": output_denominator,
            "per_layer_denominator": per_layer_denominator,
            "relative_tie_formula": TIE_FORMULA,
            "weight_tensor_mse": "diagnostic only, not selection",
            "weight_diagnostic_denominator": weight_denominator,
        },
        "tie_preference": list(ARMS),
        "arms": metrics,
        "controls": control_records,
        "required_checks": checks,
        "failed_required_checks": failed,
        "global_controls_passed": controls_passed,
        "layer_receipts": [
            {"phase1": receipt} for receipt in phase1_receipts
        ] + [{"phase2": receipt} for receipt in phase2_receipts],
        "max_resident_decoder_layers": 1,
        "full_model_instantiated": False,
        "pareto_run": False, "drq_run": False, "tier1_build_run": False,
        "custom_metal_run": False, "cloud_used": False, "publish_or_upload": False,
    }
    environment = {
        **environment_record(),
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "mlx": mx.__version__, "numpy": np.__version__, "torch": torch.__version__,
        "tokenizers": tokenizers.__version__,
        "mlx_vlm": integrity["runtime"]["version"],
        "mlx_vlm_upstream_commit": integrity["runtime"]["upstream_commit"],
        "mlx_vlm_source_files_verified": integrity["runtime"]["files_verified"],
        "mlx_vlm_source_pin_sha256": integrity["runtime"]["pin_sha256"],
        "model_repository": integrity["model_repository"],
        "model_revision": integrity["model_revision"],
        "model_tensor_pin_sha256": integrity["model_tensor_pin_sha256"],
        "final_model_tensors_verified": final_model_tensors_verified,
        "peak_rss_bytes_informational": peak, "peak_rss_limit_bytes": PEAK_LIMIT,
        "peak_rss_scope": PEAK_RSS_SCOPE,
        "argv": list(sys.argv),
    }
    validate_mode_label(args.mode_label, environment)
    return {
        "schema": RECEIPT_SCHEMA, "status": status, "mode_label": args.mode_label,
        "measurement": measurement, "environment": environment,
    }


def expected_check_specs() -> set[tuple[str, int, str, str, bool]]:
    """Exact required-check identities; counts alone are not evidence."""
    specs: set[tuple[str, int, str, str, bool]] = set()
    for layer in (0, 3):
        for arm in ARMS:
            if arm in ("floor", "ceil"):
                for gauge in ("d_v", "d_mlp"):
                    specs.add((arm, layer, "phase1", f"{arm}_{gauge}_nonidentity", True))
            specs.add((arm, layer, "phase1", f"{arm}_bitexact_storage", True))
            specs.add((arm, layer, "phase1", f"{arm}_bf16_parity", False))
            specs.add((arm, layer, "phase1", f"{arm}_fp32_parity", False))
            specs.add((arm, layer, "phase2", f"{arm}_quantized_bf16_parity", False))
        specs.add(("_global", layer, "phase1", "noop_bf16_exactly_zero", True))
        specs.add(("_global", layer, "phase1", "arbitrary_d_must_fail", True))
        specs.add(("_global", layer, "phase1", "wrong_geometry_must_fail", True))
    require(len(specs) == 38, "internal required-check specification count differs")
    return specs


def finite_nonnegative(value: object, label: str) -> float:
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and bool(np.isfinite(value)) and float(value) >= 0,
            f"invalid finite nonnegative metric: {label}")
    return float(value)


def validate_arm_measurement(measurement: object,
                             context: dict[str, object]) -> dict[str, object]:
    require(isinstance(measurement, dict) and set(measurement) == ARM_MEASUREMENT_KEYS,
            "arm measurement keys differ")
    require(isinstance(context, dict), "comparison context must be an object")
    require(measurement.get("schema") == MEASUREMENT_SCHEMA
            and measurement.get("status") == ARM_PASS_STATUS
            and measurement.get("selected_arm") in ARMS
            and measurement.get("phase1_executed") is True
            and measurement.get("phase1_passed") is True
            and measurement.get("phase2_completed") is True
            and measurement.get("quantization_started") is True
            and measurement.get("global_controls_passed") is True
            and measurement.get("failed_required_checks") == [],
            "arm measurement is not a complete PASS")
    for key, context_key in (
        ("plan_sha256", "plan_sha256"),
        ("data_manifest_sha256", "data_sha256"),
        ("prereg_receipt_sha256", "prereg_receipt_sha256"),
        ("git_head", "git_head"),
    ):
        require_sha256(measurement.get(key), key) if key != "git_head" else None
        require(measurement.get(key) == context.get(context_key),
                f"arm receipt {key} is not bound to the current context")
    require(re.fullmatch(r"[0-9a-f]{40}", str(measurement.get("git_head"))) is not None,
            "invalid arm receipt git HEAD")
    evidence = context.get("prereg_evidence")
    require(isinstance(evidence, dict), "comparison context lacks prereg evidence")
    require(measurement.get("prereg_mode_receipt_sha256") == evidence.get("mode_receipt_sha256")
            and measurement.get("prereg_measurement_sha256") == evidence.get("measurement_sha256"),
            "arm receipt is not bound to the current prereg chain")
    require(measurement.get("git_tracked_clean_inputs") == context.get("git_tracked_clean_inputs"),
            "arm receipt git-clean input set differs from current context")
    clean_inputs = measurement.get("git_tracked_clean_inputs")
    require(isinstance(clean_inputs, list) and bool(clean_inputs)
            and len(clean_inputs) == len(set(clean_inputs)),
            "invalid git-clean input list")
    for relative in clean_inputs:
        require_safe_path(relative)
    require(measurement.get("layers") == [0, 3]
            and measurement.get("fresh_wikitext_passages") == 16
            and measurement.get("total_wikitext_tokens") == context.get("total_tokens")
            and is_int(measurement.get("total_wikitext_tokens"))
            and int(measurement["total_wikitext_tokens"]) > 0
            and measurement.get("parent_heldout_files_hashed_only") == 29
            and measurement.get("held_out_model_inputs_read") is False,
            "arm input counts or held-out policy differ")
    total_tokens = int(measurement["total_wikitext_tokens"])
    per_layer = total_tokens * HIDDEN_SIZE
    selection = measurement.get("selection_metric")
    require(isinstance(selection, dict) and set(selection) == {
        "metric", "reference", "fixed_global_denominator", "per_layer_denominator",
        "relative_tie_formula", "weight_tensor_mse", "weight_diagnostic_denominator",
    }, "arm selection metric keys differ")
    require(selection.get("metric") == "global_output_squared_error_fp64 / (2 * total_tokens * 6656)"
            and selection.get("reference") == "same original unquantized no-gauge BF16 output for every arm"
            and selection.get("fixed_global_denominator") == 2 * per_layer
            and selection.get("per_layer_denominator") == per_layer
            and selection.get("relative_tie_formula") == TIE_FORMULA
            and selection.get("weight_tensor_mse") == "diagnostic only, not selection"
            and selection.get("weight_diagnostic_denominator") == 586153984,
            "arm selection metric values differ")
    require(measurement.get("tie_preference") == list(ARMS), "arm tie preference differs")
    arms = measurement.get("arms")
    require(isinstance(arms, dict) and set(arms) == set(ARMS), "arm measurement arms differ")
    for arm in ARMS:
        record = arms[arm]
        require(isinstance(record, dict) and set(record) == ARM_RECORD_KEYS,
                f"arm record keys differ: {arm}")
        require(record.get("eligible") is True and record.get("parity_ok") is True
                and record.get("quantized_parity_ok") is True
                and record.get("nonidentity_ok") is True and record.get("storage_ok") is True,
                f"arm is not eligible: {arm}")
        require(record.get("output_denominator") == 2 * per_layer
                and record.get("weight_diagnostic_denominator") == 586153984
                and record.get("output_elements") == 2 * per_layer
                and record.get("weight_elements") == 586153984,
                f"arm denominators differ: {arm}")
        output_sum = finite_nonnegative(record.get("output_squared_error_sum_fp64"),
                                        f"{arm} output sum")
        weight_sum = finite_nonnegative(record.get("weight_squared_error_sum_fp64"),
                                        f"{arm} weight sum")
        output_mse = finite_nonnegative(record.get("global_output_mse_fp64"),
                                        f"{arm} global output MSE")
        weight_mse = finite_nonnegative(record.get("global_weight_mse_diagnostic_fp64"),
                                        f"{arm} global weight MSE")
        require(output_mse == output_sum / (2 * per_layer)
                and weight_mse == weight_sum / 586153984,
                f"arm global metrics were not recomputed from their sums: {arm}")
        require(set(record.get("bitexact", {})) == {"0", "3"}
                and set(record.get("weight_mse_diagnostic", {})) == {"0", "3"}
                and set(record.get("output_mse", {})) == {"0", "3"}
                and set(record.get("quantized_parity", {})) == {"0", "3"},
                f"arm layer records differ: {arm}")
        parity = record.get("parity")
        require(isinstance(parity, dict) and set(parity) == {"bf16", "fp32"}
                and all(set(parity[label]) == {"0", "3"} for label in ("bf16", "fp32")),
                f"arm parity records differ: {arm}")
        layer_output_sum = 0.0
        layer_weight_sum = 0.0
        for layer in ("0", "3"):
            output = record["output_mse"][layer]
            require(isinstance(output, dict) and output.get("elements") == per_layer,
                    f"arm per-layer denominator differs: {arm} layer {layer}")
            squared = finite_nonnegative(output.get("squared_error_fp64"),
                                         f"{arm} layer {layer} output sum")
            per_passage = output.get("per_passage_squared_error_fp64")
            require(isinstance(per_passage, list) and len(per_passage) == 16
                    and all(isinstance(value, (int, float)) and not isinstance(value, bool)
                            and bool(np.isfinite(value)) and float(value) >= 0
                            for value in per_passage)
                    and sum(per_passage) == squared,
                    f"arm per-passage output sum differs: {arm} layer {layer}")
            require(output.get("compared_against")
                    == "original unquantized no-gauge BF16 layer output",
                    f"arm output reference differs: {arm} layer {layer}")
            layer_output_sum += squared
            weight = record["weight_mse_diagnostic"][layer]
            require(isinstance(weight, dict) and weight.get("elements") > 0,
                    f"arm weight diagnostic differs: {arm} layer {layer}")
            weight_squared = finite_nonnegative(weight.get("squared_error_fp64"),
                                                f"{arm} layer {layer} weight sum")
            layer_weight_sum += weight_squared
            bitexact = record["bitexact"][layer]
            require(isinstance(bitexact, list) and len(bitexact) == 4
                    and all(isinstance(item, dict) and item.get("passed") is True
                            and item.get("bit_mismatches") == 0 for item in bitexact),
                    f"arm BF16 storage evidence differs: {arm} layer {layer}")
        require(layer_output_sum == output_sum and layer_weight_sum == weight_sum,
                f"arm global sums differ from per-layer sums: {arm}")
    require(set(measurement.get("controls", {})) == {
        "arbitrary_d_must_fail_0", "arbitrary_d_must_fail_3",
        "wrong_geometry_must_fail_0", "wrong_geometry_must_fail_3",
    }, "arm control records differ")
    checks = measurement.get("required_checks")
    require(isinstance(checks, list) and len(checks) == 38,
            "arm required-check count differs")
    actual_specs: set[tuple[str, int, str, str, bool]] = set()
    for check in checks:
        require(isinstance(check, dict) and set(check) == {
            "arm", "layer", "phase", "check", "required", "passed", "detail", "global_control"
        } and check.get("required") is True and check.get("passed") is True
                and isinstance(check.get("detail"), str) and check["detail"],
            "arm required check is incomplete or failed")
        spec = (check["arm"], check["layer"], check["phase"], check["check"],
                check["global_control"])
        require(spec not in actual_specs, f"duplicate required check: {spec}")
        actual_specs.add(spec)
    require(actual_specs == expected_check_specs(), "required-check identities differ")
    require(sum(check["phase"] == "phase1" for check in checks) == 32
            and sum(check["phase"] == "phase2" for check in checks) == 6
            and sum(check["global_control"] is True for check in checks) == 20,
            "arm phase or global-control counts differ")
    receipts = measurement.get("layer_receipts")
    require(isinstance(receipts, list) and len(receipts) == 4
            and all(isinstance(receipt, dict) for receipt in receipts),
            "arm layer receipt count differs")
    require(all(set(receipt) == {"phase1"} for receipt in receipts[:2])
            and all(set(receipt) == {"phase2"} for receipt in receipts[2:]),
            "arm layer receipt phases differ")
    for receipt in receipts[:2]:
        require(receipt["phase1"].get("unquantized_parity_completed") is True
                and receipt["phase1"].get("quantization_started") is False
                and receipt["phase1"].get("max_resident_decoder_layers") == 1,
                "phase 1 layer receipt differs")
    for receipt in receipts[2:]:
        require(receipt["phase2"].get("phase2_completed") is True
                and receipt["phase2"].get("max_resident_decoder_layers") == 1,
                "phase 2 layer receipt differs")
    require(measurement.get("max_resident_decoder_layers") == 1
            and measurement.get("full_model_instantiated") is False
            and all(measurement.get(key) is False for key in (
                "pareto_run", "drq_run", "tier1_build_run", "custom_metal_run",
                "cloud_used", "publish_or_upload")),
            "arm scope flags differ")
    selected, status = select_arm(arms, controls_passed=True, required_checks_failed=False)
    require(status == ARM_PASS_STATUS and selected == measurement.get("selected_arm"),
            "selected arm is not re-derived from the recorded output MSE metrics")
    return measurement


def validate_arm_receipt(receipt: object, context: dict[str, object]) -> tuple[dict[str, object], str]:
    require(isinstance(receipt, dict) and set(receipt) == ARM_RECEIPT_KEYS,
            "arm receipt keys differ")
    require(receipt.get("schema") == RECEIPT_SCHEMA
            and receipt.get("status") == ARM_PASS_STATUS,
            "arm receipt status is not the exact scoped PASS")
    environment = receipt.get("environment")
    require(isinstance(environment, dict), "arm receipt environment missing")
    label = validate_mode_label(receipt.get("mode_label"), environment)
    runtime = context.get("runtime")
    require(isinstance(runtime, dict), "comparison context lacks runtime evidence")
    require(environment.get("mlx_vlm") == runtime.get("version")
            and environment.get("mlx_vlm_upstream_commit") == runtime.get("upstream_commit")
            and environment.get("mlx_vlm_source_files_verified") == runtime.get("files_verified")
            and environment.get("mlx_vlm_source_pin_sha256") == runtime.get("pin_sha256"),
            "arm receipt is not bound to the verified mlx_vlm source")
    require(environment.get("model_repository") == context.get("model_repository")
            and environment.get("model_revision") == context.get("model_revision")
            and environment.get("model_tensor_pin_sha256") == context.get("model_tensor_pin_sha256")
            and environment.get("final_model_tensors_verified") == 49,
            "arm receipt is not bound to the verified model bytes")
    peak = environment.get("peak_rss_bytes_informational")
    require(is_int(peak) and 0 < int(peak) < PEAK_LIMIT
            and environment.get("peak_rss_limit_bytes") == PEAK_LIMIT
            and environment.get("peak_rss_scope") == PEAK_RSS_SCOPE,
            "arm receipt peak-RSS evidence is missing or exceeds the bound")
    measurement = validate_arm_measurement(receipt.get("measurement"), context)
    return measurement, label


def compare_receipts(paths: list[Path], context: dict[str, object]) -> dict[str, object]:
    """Compare only receipts bound to the current frozen inputs and re-derived choice."""
    require(len(paths) == 3, "compare requires exactly three receipts")
    resolved = [path.resolve() for path in paths]
    require(len(set(resolved)) == 3, "compare receipts must use three distinct paths")
    receipts_root = (ROOT / "receipts").resolve()
    measurements: list[dict[str, object]] = []
    labels: list[str] = []
    hashes: list[str] = []
    relatives: list[str] = []
    for path in resolved:
        require(path.parent == receipts_root and path.suffix == ".json"
                and path.is_file() and not path.is_symlink(),
                f"compare receipt must be a real JSON file inside receipts/: {path}")
        relative = path.relative_to(ROOT.resolve()).as_posix()
        relatives.append(relative)
        hashes.append(sha256_file(path))
        measurement, label = validate_arm_receipt(load_json(path), context)
        measurements.append(measurement)
        labels.append(label)
    require(len(set(labels)) == 3 and set(labels) == set(MODE_LABELS),
            "compare receipts must carry exactly three distinct mode labels")
    require(measurements[0] == measurements[1] == measurements[2],
            "three-mode measurement mismatch")
    return {
        "status": ARM_PASS_STATUS, "modes": 3,
        "selected_arm": measurements[0]["selected_arm"],
        "plan_sha256": context["plan_sha256"],
        "data_manifest_sha256": context["data_sha256"],
        "prereg_receipt_sha256": context["prereg_receipt_sha256"],
        "git_head": context["git_head"],
        "measurement_sha256": sha256_bytes(canonical_json_bytes(measurements[0])),
        "mode_labels": labels, "receipt_sha256": hashes, "receipt_paths": relatives,
        "informational_environment_compared": False,
        "metrics_and_selected_arm_recomputed": True,
        "current_context_rebound": True,
    }


def synthetic_context() -> dict[str, object]:
    return {
        "plan_sha256": "0" * 64,
        "data_sha256": "1" * 64,
        "prereg_receipt_sha256": "2" * 64,
        "prereg_evidence": {
            "mode_receipt_sha256": ["3" * 64, "4" * 64, "5" * 64],
            "measurement_sha256": "6" * 64,
        },
        "git_head": "a" * 40,
        "git_tracked_clean_inputs": ["prereg_exact_scaling_plan_v2.json"],
        "total_tokens": 2391,
        "runtime": {
            "version": "0.8.5", "upstream_commit": "b" * 40,
            "files_verified": 1919, "pin_sha256": "7" * 64,
        },
        "model_repository": "meta-models/Muse-Glimmer-1.5-30B",
        "model_revision": "c" * 40,
        "model_tensor_pin_sha256": "8" * 64,
    }


def synthetic_arm_measurement(context: dict[str, object]) -> dict[str, object]:
    total_tokens = int(context["total_tokens"])
    per_layer = total_tokens * HIDDEN_SIZE
    layers = ("0", "3")
    arms: dict[str, object] = {}
    for arm in ARMS:
        arms[arm] = {
            "weight_squared_error_sum_fp64": 586153984.0, "weight_elements": 586153984,
            "output_squared_error_sum_fp64": float(2 * per_layer),
            "output_elements": 2 * per_layer,
            "parity_ok": True, "quantized_parity_ok": True,
            "nonidentity_ok": True, "storage_ok": True, "eligible": True,
            "global_output_mse_fp64": 1.0, "global_weight_mse_diagnostic_fp64": 1.0,
            "output_denominator": 2 * per_layer, "weight_diagnostic_denominator": 586153984,
            "bitexact": {layer: [
                {"passed": True, "bit_mismatches": 0} for _ in range(4)
            ] for layer in layers},
            "parity": {label: {layer: {} for layer in layers} for label in ("bf16", "fp32")},
            "weight_mse_diagnostic": {layer: {
                "elements": 293076992, "squared_error_fp64": 293076992.0,
            } for layer in layers},
            "output_mse": {layer: {
                "elements": per_layer, "squared_error_fp64": float(per_layer),
                "per_passage_squared_error_fp64": [0.0] * 15 + [float(per_layer)],
                "compared_against": "original unquantized no-gauge BF16 layer output",
            } for layer in layers},
            "quantized_parity": {layer: {} for layer in layers},
        }
    checks = [
        {
            "arm": arm, "layer": layer, "phase": phase, "check": name,
            "required": True, "passed": True, "detail": "synthetic",
            "global_control": global_control,
        }
        for arm, layer, phase, name, global_control in sorted(expected_check_specs())
    ]
    phase1_receipts = [{"phase1": {
        "layer": int(layer), "is_sliding": True, "use_rope": True,
        "max_resident_decoder_layers": 1, "unquantized_parity_completed": True,
        "quantization_started": False,
    }} for layer in layers]
    phase2_receipts = [{"phase2": {
        "layer": int(layer), "max_resident_decoder_layers": 1,
        "phase2_completed": True, "selection_reference": "synthetic original BF16",
    }} for layer in layers]
    measurement = {
        "schema": MEASUREMENT_SCHEMA, "status": ARM_PASS_STATUS, "selected_arm": "no_gauge",
        "plan_sha256": context["plan_sha256"],
        "data_manifest_sha256": context["data_sha256"],
        "prereg_receipt_sha256": context["prereg_receipt_sha256"],
        "prereg_mode_receipt_sha256": context["prereg_evidence"]["mode_receipt_sha256"],
        "prereg_measurement_sha256": context["prereg_evidence"]["measurement_sha256"],
        "git_head": context["git_head"],
        "git_tracked_clean_inputs": context["git_tracked_clean_inputs"],
        "layers": [0, 3], "fresh_wikitext_passages": 16,
        "total_wikitext_tokens": total_tokens, "parent_heldout_files_hashed_only": 29,
        "held_out_model_inputs_read": False,
        "phase1_executed": True, "phase1_passed": True, "phase2_completed": True,
        "quantization_started": True,
        "selection_metric": {
            "metric": "global_output_squared_error_fp64 / (2 * total_tokens * 6656)",
            "reference": "same original unquantized no-gauge BF16 output for every arm",
            "fixed_global_denominator": 2 * per_layer, "per_layer_denominator": per_layer,
            "relative_tie_formula": TIE_FORMULA,
            "weight_tensor_mse": "diagnostic only, not selection",
            "weight_diagnostic_denominator": 586153984,
        },
        "tie_preference": list(ARMS), "arms": arms,
        "controls": {key: {} for key in (
            "arbitrary_d_must_fail_0", "arbitrary_d_must_fail_3",
            "wrong_geometry_must_fail_0", "wrong_geometry_must_fail_3",
        )},
        "required_checks": checks, "failed_required_checks": [],
        "global_controls_passed": True,
        "layer_receipts": phase1_receipts + phase2_receipts,
        "max_resident_decoder_layers": 1, "full_model_instantiated": False,
        "pareto_run": False, "drq_run": False, "tier1_build_run": False,
        "custom_metal_run": False, "cloud_used": False, "publish_or_upload": False,
    }
    require(set(measurement) == ARM_MEASUREMENT_KEYS, "synthetic measurement keys differ")
    return measurement


def synthetic_arm_receipt(label: str, context: dict[str, object]) -> dict[str, object]:
    expected = MODE_LABEL_FLAGS[label]
    environment = {
        "sys_flags": {**{key: int(value) for key, value in COMMON_MODE_FLAGS.items()},
                      "optimize": int(expected["optimize"])},
        "sys_warnoptions": ["error"] if expected["error_warnings"] else [],
        "mlx_vlm": context["runtime"]["version"],
        "mlx_vlm_upstream_commit": context["runtime"]["upstream_commit"],
        "mlx_vlm_source_files_verified": context["runtime"]["files_verified"],
        "mlx_vlm_source_pin_sha256": context["runtime"]["pin_sha256"],
        "model_repository": context["model_repository"],
        "model_revision": context["model_revision"],
        "model_tensor_pin_sha256": context["model_tensor_pin_sha256"],
        "final_model_tensors_verified": 49,
        "peak_rss_bytes_informational": 1024,
        "peak_rss_limit_bytes": PEAK_LIMIT,
        "peak_rss_scope": PEAK_RSS_SCOPE,
    }
    return {
        "schema": RECEIPT_SCHEMA, "status": ARM_PASS_STATUS, "mode_label": label,
        "measurement": synthetic_arm_measurement(context), "environment": environment,
    }


def self_test() -> dict[str, object]:
    load_numpy_for_self_test()
    values = np.array([0.01, 0.125, 0.5, 1.0, 2.0, 10.0, 100.0], dtype=np.float64)
    converted = floor_ceil_convert(values)
    require(converted["floor"]["d_p2_f64"].tolist()
            == [0.0625, 0.125, 0.5, 1.0, 2.0, 8.0, 16.0], "floor rule self-test")
    require(converted["ceil"]["d_p2_f64"].tolist()
            == [0.0625, 0.125, 0.5, 1.0, 2.0, 16.0, 16.0], "ceil rule self-test")
    reference = np.zeros((1, 2, HIDDEN_SIZE), dtype=np.float32)
    output = np.ones((1, 2, HIDDEN_SIZE), dtype=np.float32)
    output[0, 1, :] = 2.0
    output_error = output_error_metrics([reference], [output])
    require(output_error["elements"] == 2 * HIDDEN_SIZE
            and output_error["squared_error_fp64"] == 5.0 * HIDDEN_SIZE,
            "FP64 output squared-error self-test")

    fake = {arm: {"global_output_mse_fp64": 1.0, "eligible": True} for arm in ARMS}
    selected, status = select_arm(fake, True)
    require(selected == "no_gauge" and status == ARM_PASS_STATUS, "exact tie preference")
    fake["floor"]["global_output_mse_fp64"] = 1.0 - 5e-13
    selected, _ = select_arm(fake, True)
    require(selected == "no_gauge", "relative tie preference")
    fake["no_gauge"]["global_output_mse_fp64"] = 1.0
    fake["floor"]["global_output_mse_fp64"] = 1.0 - 0.9e-12
    fake["ceil"]["global_output_mse_fp64"] = 1.0 - 1.8e-12
    selected, _ = select_arm(fake, True)
    require(selected == "floor", "minimum-referenced non-transitive tie preference")
    fake["no_gauge"]["global_output_mse_fp64"] = 1.0
    fake["floor"]["global_output_mse_fp64"] = 0.5
    fake["ceil"]["global_output_mse_fp64"] = 1.0
    selected, _ = select_arm(fake, True)
    require(selected == "floor", "output MSE selection")
    selected, status = select_arm(fake, True, required_checks_failed=True)
    require(selected is None and status == "FAIL_REQUIRED_CHECKS", "required-check fail-closed")
    selected, status = select_arm(fake, False)
    require(selected is None and status == "FAIL_GLOBAL_CONTROLS", "global-control fail-closed")
    for arm in ARMS:
        fake[arm]["eligible"] = False
    selected, status = select_arm(fake, True)
    require(selected is None and status == "NO_ELIGIBLE_ARM", "no-eligible status")

    def expect_error(operation, expected: str) -> None:
        try:
            operation()
        except RuntimeError as error:
            require(expected in str(error), f"wrong error {error}; expected {expected}")
            return
        raise RuntimeError(f"operation was accepted; expected {expected}")

    global ROOT
    original_root = ROOT
    with tempfile.TemporaryDirectory(prefix="arm-runner-self-") as temporary:
        root = Path(temporary)
        try:
            ROOT = root
            receipts = root / "receipts"
            receipts.mkdir()
            context = synthetic_context()
            path = root / "exclusive"
            write_exclusive(path, b"one")
            expect_error(lambda: write_exclusive(path, b"two"), "refusing to overwrite")
            require(path.read_bytes() == b"one", "exclusive content changed")
            require(not list(root.glob(".exclusive.*")), "atomic temporary file leaked")
            paths = []
            for index, label in enumerate(MODE_LABELS):
                receipt_path = receipts / f"receipt-{index}.json"
                write_exclusive(receipt_path, json_bytes(synthetic_arm_receipt(label, context)))
                paths.append(receipt_path)
            compared = compare_receipts(paths, context)
            require(compared["status"] == ARM_PASS_STATUS and compared["modes"] == 3
                    and compared["metrics_and_selected_arm_recomputed"] is True,
                    "valid arm comparison failed")
            expect_error(lambda: compare_receipts([paths[0], paths[0], paths[1]], context),
                         "distinct paths")

            wrong = synthetic_arm_receipt("I-B", context)
            wrong["environment"]["sys_flags"]["optimize"] = 1
            wrong_path = receipts / "wrong.json"
            write_exclusive(wrong_path, json_bytes(wrong))
            expect_error(lambda: compare_receipts([wrong_path, paths[1], paths[2]], context),
                         "contradicts sys_flags")

            failed = synthetic_arm_receipt("I-B", context)
            failed["status"] = "FAIL_REQUIRED_CHECKS"
            failed_path = receipts / "failed.json"
            write_exclusive(failed_path, json_bytes(failed))
            expect_error(lambda: compare_receipts([failed_path, paths[1], paths[2]], context),
                         "exact scoped PASS")

            wrong_site = synthetic_arm_receipt("I-B", context)
            wrong_site["environment"]["sys_flags"]["no_site"] = 1
            wrong_site_path = receipts / "wrong-site.json"
            write_exclusive(wrong_site_path, json_bytes(wrong_site))
            expect_error(lambda: compare_receipts([wrong_site_path, paths[1], paths[2]], context),
                         "no_site")

            nonempty = synthetic_arm_receipt("I-B", context)
            nonempty["measurement"]["failed_required_checks"] = [{"passed": False}]
            nonempty_path = receipts / "nonempty.json"
            write_exclusive(nonempty_path, json_bytes(nonempty))
            expect_error(lambda: compare_receipts([nonempty_path, paths[1], paths[2]], context),
                         "complete PASS")

            truncated = synthetic_arm_receipt("I-B", context)
            del truncated["measurement"]["required_checks"]
            truncated_path = receipts / "truncated.json"
            write_exclusive(truncated_path, json_bytes(truncated))
            expect_error(lambda: compare_receipts([truncated_path, paths[1], paths[2]], context),
                         "measurement keys differ")

            wrong_choice = synthetic_arm_receipt("I-B", context)
            wrong_choice["measurement"]["selected_arm"] = "ceil"
            wrong_choice_path = receipts / "wrong-choice.json"
            write_exclusive(wrong_choice_path, json_bytes(wrong_choice))
            expect_error(lambda: compare_receipts(
                [wrong_choice_path, paths[1], paths[2]], context), "re-derived")

            wrong_plan = synthetic_arm_receipt("I-B", context)
            wrong_plan["measurement"]["plan_sha256"] = "f" * 64
            wrong_plan_path = receipts / "wrong-plan.json"
            write_exclusive(wrong_plan_path, json_bytes(wrong_plan))
            expect_error(lambda: compare_receipts([wrong_plan_path, paths[1], paths[2]], context),
                         "current context")

            wrong_metric = synthetic_arm_receipt("I-B", context)
            wrong_metric["measurement"]["arms"]["no_gauge"]["global_output_mse_fp64"] = 2.0
            wrong_metric_path = receipts / "wrong-metric.json"
            write_exclusive(wrong_metric_path, json_bytes(wrong_metric))
            expect_error(lambda: compare_receipts([wrong_metric_path, paths[1], paths[2]], context),
                         "recomputed from their sums")

            wrong_check = synthetic_arm_receipt("I-B", context)
            wrong_check["measurement"]["required_checks"][0]["check"] = "fabricated"
            wrong_check_path = receipts / "wrong-check.json"
            write_exclusive(wrong_check_path, json_bytes(wrong_check))
            expect_error(lambda: compare_receipts([wrong_check_path, paths[1], paths[2]], context),
                         "identities differ")

            outside = root / "outside.json"
            write_exclusive(outside, json_bytes(synthetic_arm_receipt("I-B", context)))
            expect_error(lambda: compare_receipts([outside, paths[1], paths[2]], context),
                         "inside")
        finally:
            ROOT = original_root

    for unsafe in ("../escape", "/absolute", "./a", "a\\b"):
        try:
            require_safe_path(unsafe)
        except RuntimeError:
            pass
        else:
            raise RuntimeError(f"unsafe path accepted: {unsafe}")
    require(V is None and "mlx_vlm" not in sys.modules,
            "self-test imported the frozen model runtime")
    return {
        "status": "PASS", "floor_ceil_rule": "PASS",
        "output_squared_error_fp64": output_error["squared_error_fp64"],
        "output_elements": output_error["elements"],
        "relative_tie": TIE_FORMULA,
        "tie_preference": "no_gauge>floor>ceil",
        "minimum_referenced_nontransitive_tie": "floor",
        "exact_scoped_pass_status": ARM_PASS_STATUS,
        "required_check_failure": "FAIL_REQUIRED_CHECKS",
        "global_control_failure": "FAIL_GLOBAL_CONTROLS",
        "compare_repeated_path_rejected": True,
        "compare_false_mode_rejected": True,
        "compare_unexpected_no_site_rejected": True,
        "compare_failure_receipt_rejected": True,
        "compare_failed_checks_rejected": True,
        "compare_truncated_measurement_rejected": True,
        "compare_forged_plan_rejected": True,
        "compare_forged_metric_rejected": True,
        "compare_forged_check_rejected": True,
        "compare_wrong_selected_arm_rejected": True,
        "compare_outside_receipt_rejected": True,
        "atomic_exclusive_write": "PASS", "unsafe_paths_rejected": 4,
        "model_weights_loaded": False, "mlx_vlm_imported": False, "project_writes": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("self-test", "run", "compare"), default="self-test")
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--data-manifest", type=Path, default=DEFAULT_DATA_MANIFEST)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--compare", nargs=3, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode-label", choices=MODE_LABELS)
    args = parser.parse_args()
    receipt_touched = False
    try:
        if args.mode == "self-test":
            require(args.receipt is None and args.log is None and args.mode_label is None
                    and args.compare is None and args.output is None,
                    "self-test does not accept receipt, compare, or output options")
            print(json.dumps(self_test(), sort_keys=True, allow_nan=False))
            return
        if args.mode == "compare":
            require(args.compare is not None, "--compare is required")
            require(args.plan_sha256 is not None, "compare mode requires --plan-sha256")
            require(args.receipt is None and args.log is None and args.mode_label is None,
                    "compare mode accepts only --output, not run receipt options")
            if args.output is not None:
                require_repository_output(args.output, ".json")
                require(all(args.output.resolve() != path.resolve() for path in args.compare),
                        "compare output must differ from every input receipt")
            bootstrap = bootstrap_runtime(args.plan, args.plan_sha256)
            integrity = verify_plan_and_data(
                args.plan, args.plan_sha256, args.data_manifest, bootstrap["runtime"]
            )
            result = compare_receipts(args.compare, integrity)
            if args.output is not None:
                write_exclusive(args.output, json_bytes(result))
            print(json.dumps(result, sort_keys=True, allow_nan=False))
            return
        require(args.compare is None and args.output is None,
                "run mode does not accept --compare or --output")
        require(args.plan_sha256 is not None, "run mode requires --plan-sha256")
        require(args.receipt is not None and args.log is not None,
                "run mode requires explicit --receipt and --log")
        require(args.mode_label is not None, "run mode requires --mode-label")
        require_repository_output(args.receipt, ".json")
        require_repository_output(args.log, ".log")
        require(args.receipt.resolve() != args.log.resolve(),
                "receipt and log paths must differ")
        require(not args.receipt.exists(), "receipt already exists")
        require(not args.log.exists(), "log already exists")
        validate_mode_label(args.mode_label, environment_record())
        result = run_arm_selection(args)
        print(json.dumps(result["measurement"], sort_keys=True, allow_nan=False), flush=True)
        write_exclusive(args.log, ("\n".join(LOG_LINES) + "\n").encode("utf-8"))
        receipt_touched = True
        write_exclusive(args.receipt, json_bytes(result))
        receipt_touched = False
    except Exception as error:
        if args.mode == "run" and args.receipt is not None:
            try:
                require_repository_output(args.receipt, ".json")
                safe_receipt = True
            except Exception:
                safe_receipt = False
            if safe_receipt:
                if receipt_touched and args.receipt.exists():
                    args.receipt.unlink()
                if not args.receipt.exists():
                    failure = {
                        "schema": FAILURE_RECEIPT_SCHEMA, "status": "FAIL_RUN_ERROR",
                        "mode_label": args.mode_label,
                        "error": f"{type(error).__name__}: {error}",
                        "environment": environment_record(),
                    }
                    try:
                        if args.log is not None and not args.log.exists():
                            require_repository_output(args.log, ".log")
                            write_exclusive(args.log, ("\n".join(LOG_LINES) + "\n").encode("utf-8"))
                        write_exclusive(args.receipt, json_bytes(failure))
                    except Exception:
                        pass
        raise SystemExit(f"FAIL: {type(error).__name__}: {error}") from error


if __name__ == "__main__":
    main()
