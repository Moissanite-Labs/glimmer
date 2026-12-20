#!/usr/bin/env python3
"""Exploratory combined power-of-two gauge probe for Muse Glimmer 1.5 layers 0 and 3.

NOT_FROZEN_GATE_A. NO_PLAN_CHANGE. This is NOT the frozen Gate A harness
(scripts/verify_muse_gauges_live.py) and a run of this script is NOT a
frozen-plan pass. The frozen harness, the prereg, all existing receipts and
verification/AUDIT_LOG.md are never modified; this script only imports the
frozen harness and adds new probe receipts/logs.

Candidate rule (fixed before reading any new outputs):
  1. Compute the existing arbitrary D_v and D_mlp values with the frozen
     harness functions (compute_dv_gauge_from_weights /
     compute_dmlp_gauge_from_weights).
  2. Convert each d independently to the nearest power of two:
     d_p2 = 2.0 ** np.round(np.log2(d)) in FP64 (numpy default ties-to-even
     rounding), then np.clip(d_p2, 0.125, 8.0), then cast to FP32 (exact:
     powers of two). Record the exact rule and nonidentity counts.
  3. D_v: v_proj rows *= d_p2; the corresponding GQA o_proj columns *= 1/d_p2.
     D_mlp: up_proj rows *= d_p2; down_proj columns *= 1/d_p2. Gate rows
     untouched.
  4. Combined arm only: no G1, no U128, no other gauge or architecture change.

Protocol: 16 frozen WikiText calibration passages on real layers 0 and 3.
Original BF16 and FP32 forwards are the references; the original BF16 layer-0
output is handed off through plain layers 1 and 2 so layer 3 sees the same
inputs as the frozen harness. Candidate compared in BF16 and FP32 with the
existing max-abs and relative metrics against the original thresholds
(FP32 <= 1e-4, BF16 <= 2e-2). Those thresholds are MEASUREMENT REFERENCES
ONLY, not the frozen Gate A; they are additionally recorded as explicit
required checks so a threshold exceedance can never hide behind an
ALL_CHECKS_PASSED status. This changed arm is exploratory and needs owner
approval before any real plan use.

Required controls/checks: no-op BF16 exactly zero (hard require); combined
arbitrary-d D_v+D_mlp BF16 arm is a must-fail control that must exceed 0.02;
candidate D_v and D_mlp each nonidentity; per-tensor BF16 bit-exact storage
checks with no NaN/Inf or overflow; peak RSS < 8,589,934,592 bytes with at
most one DecoderLayer resident; held-out data never read; no Pareto, DRQ,
quantization build, or full model instantiation.

Fail-closed: infrastructure and safety validations use require() (never bare
assert, so -O cannot strip them). Scientific required checks (nonidentity,
must-fail control, bit-exactness) are recorded with explicit passed flags and
fail the receipt status, following the frozen harness's own record-and-fail
pattern for controls, so a failed check never silently passes and never
destroys the measurements.

Modes: probe mode writes one receipt + log to the given paths; compare mode
(--compare R1 R2 R3) merges three mode receipts into one final receipt with a
three-mode exact-equality comparison.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import platform
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    # python3 -I implies -P: the script directory is NOT on sys.path, so add
    # it explicitly to import the frozen harness (read-only import, no edits).
    sys.path.insert(0, str(SCRIPT_DIR))

import mlx.core as mx
import numpy as np
import torch

import verify_muse_gauges_live as V  # frozen harness, imported unmodified

T0 = time.time()
LOG_HANDLE = None
MODE_LABEL = "unset"

PROBE_SCHEMA = "muse-glimmer-15-power2-gauge-probe-v1"
FINAL_SCHEMA = "muse-glimmer-15-power2-gauge-probe-final-v1"

P2_CLIP_LO = 0.125
P2_CLIP_HI = 8.0
ARBITRARY_CONTROL_MIN_BF16 = 0.02  # must-fail control must EXCEED this
FP32_REF_THRESHOLD = V.FP32_HARD_THRESHOLD  # 1e-4, measurement reference only
BF16_REF_THRESHOLD = V.BF16_HARD_THRESHOLD  # 2e-2, measurement reference only
BF16_MAX_FINITE = float(torch.finfo(torch.bfloat16).max)

TRANSFORMED_KEYS = (
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)
CHUNK = 1 << 20

RULE_TEXT = (
    "Per channel independently, from the frozen harness's arbitrary d_f64: "
    "d_p2 = 2.0 ** np.round(np.log2(d)) computed in FP64 with numpy default "
    "rounding (ties-to-even), then d_p2 = np.clip(d_p2, 0.125, 8.0), then cast "
    "to FP32 (exact: powers of two). Log-space rounding boundaries sit at "
    "2**(k+0.5); an exact .5 exponent tie resolves toward the even exponent."
)
ARM_SCOPE_TEXT = (
    "Combined arm only: D_v (v_proj rows *= d_p2; corresponding GQA o_proj "
    "columns *= 1/d_p2) + D_mlp (up_proj rows *= d_p2; down_proj columns "
    "*= 1/d_p2; gate rows untouched). No G1, no U128, no other gauge or "
    "architecture change."
)

DISCLAIMERS = {
    "NOT_FROZEN_GATE_A": True,
    "NO_PLAN_CHANGE": True,
    "is_frozen_plan_pass": False,
    "thresholds_are_measurement_references_only": True,
    "owner_approval_required_before_any_plan_use": True,
    "text": (
        "Exploratory combined power-of-two gauge probe on real Muse Glimmer 1.5 "
        "layers 0 and 3. This is NOT the frozen Gate A and this run is NOT a "
        "frozen-plan pass; it does not modify the frozen harness, the prereg, "
        "any existing receipt, or verification/AUDIT_LOG.md. The FP32 <= 1e-4 "
        "and BF16 <= 2e-2 thresholds are measurement references only; this "
        "changed arm is exploratory and needs owner approval before any real "
        "plan use. No Pareto, no DRQ, no quantization build, no full model "
        "instantiation. Held-out data never read. Local only; no cloud; no "
        "commit; no push."
    ),
}


def log(message: str) -> None:
    line = (f"[{time.time() - T0:8.1f}s][peak {V.peak_rss_bytes() / 2**30:6.3f} GiB] "
            f"{message}")
    print(line, flush=True)
    if LOG_HANDLE is not None:
        LOG_HANDLE.write(line + "\n")
        LOG_HANDLE.flush()


def open_log(path: Path) -> None:
    global LOG_HANDLE
    V.require(not path.exists(), f"refusing to overwrite log {path}")
    LOG_HANDLE = path.open("x", encoding="utf-8", newline="\n")


def close_log() -> None:
    global LOG_HANDLE
    if LOG_HANDLE is not None:
        LOG_HANDLE.close()
        LOG_HANDLE = None


def write_receipt_exclusive(path: Path, value: object) -> None:
    """Serialize in memory FIRST so a TypeError never leaves a partial file."""
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    V.require(not path.exists(), f"refusing to overwrite receipt {path}")
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)


def count_where(fn, *arrs) -> int:
    """Chunked elementwise count to bound transient memory."""
    flats = [np.ascontiguousarray(a).reshape(-1) for a in arrs]
    n = flats[0].size
    total = 0
    for i in range(0, n, CHUNK):
        sl = slice(i, min(i + CHUNK, n))
        total += int(fn(*[f[sl] for f in flats]).sum())
    return total


def power2_convert(d_f64: np.ndarray) -> dict:
    """The fixed candidate rule, applied to the harness's arbitrary d_f64."""
    V.require(bool(np.isfinite(d_f64).all()) and bool((d_f64 > 0).all()),
              "arbitrary d must be finite and positive")
    log2d = np.log2(d_f64)
    exponent = np.round(log2d)  # numpy default: ties-to-even
    p2 = np.power(2.0, exponent)
    clip_lo = int((p2 < P2_CLIP_LO).sum())
    clip_hi = int((p2 > P2_CLIP_HI).sum())
    p2 = np.clip(p2, P2_CLIP_LO, P2_CLIP_HI)
    tie_mask = (log2d - np.floor(log2d)) == 0.5
    vals, counts = np.unique(p2, return_counts=True)
    return {
        "d_p2_f64": p2,
        "d_p2_f32": p2.astype(np.float32),
        "rule_text": RULE_TEXT,
        "n_channels": int(p2.size),
        "n_nonidentity": int((p2 != 1.0).sum()),
        "n_changed_vs_arbitrary": int((p2 != d_f64).sum()),
        "n_exact_half_exponent_ties": int(tie_mask.sum()),
        "clip_lo_count": clip_lo,
        "clip_hi_count": clip_hi,
        "p2_min": float(p2.min()),
        "p2_max": float(p2.max()),
        "histogram": {repr(float(v)): int(c) for v, c in zip(vals, counts)},
    }


def strip_arrays(d: dict, keys: tuple) -> dict:
    return {k: v for k, v in d.items() if k not in keys}


def bitexact_check(rel: str, arr_f32: np.ndarray) -> dict:
    """Verify transformed FP32 values survive the BF16 cast bit-exactly."""
    a = np.ascontiguousarray(arr_f32, dtype=np.float32)
    n = int(a.size)
    af = a.reshape(-1)
    n_nan = count_where(lambda x: np.isnan(x), af)
    n_inf = count_where(lambda x: np.isinf(x), af)
    V.require(n_nan == 0, f"{rel}: NaN present in transformed FP32 values")
    V.require(n_inf == 0, f"{rel}: Inf present in transformed FP32 values")
    max_abs = float(np.abs(af).max()) if n else 0.0
    V.require(max_abs <= BF16_MAX_FINITE,
              f"{rel}: transformed max abs {max_abs} exceeds BF16 finite max "
              f"{BF16_MAX_FINITE}")
    # Same cast path the harness uses for BF16 loads (torch RNE).
    bf = torch.from_numpy(a).to(torch.bfloat16)
    back = np.ascontiguousarray(bf.to(torch.float32).numpy())
    bf_flat = back.reshape(-1)
    n_cast_inf = count_where(lambda x, y: np.isinf(y) & np.isfinite(x), af, bf_flat)
    V.require(n_cast_inf == 0, f"{rel}: BF16 cast overflowed finite values to Inf")
    n_underflow_zero = count_where(lambda x, y: (x != 0) & (y == 0), af, bf_flat)
    a_bits = af.view(np.uint32)
    b_bits = bf_flat.view(np.uint32)
    n_bit_mismatch = count_where(lambda x, y: x != y, a_bits, b_bits)
    n_value_mismatch = count_where(lambda x, y: x != y, af, bf_flat)
    return {
        "tensor": rel,
        "shape": list(a.shape),
        "n_elements": n,
        "n_nan": n_nan,
        "n_inf": n_inf,
        "n_cast_to_inf_overflow": n_cast_inf,
        "n_underflow_to_zero": n_underflow_zero,
        "n_bit_mismatch": n_bit_mismatch,
        "n_value_mismatch": n_value_mismatch,
        "max_abs_transformed": max_abs,
        "within_bf16_finite_range": True,
        "bit_exact_passed": bool(n_bit_mismatch == 0),
    }


def run_bitexact_pass(layer_idx: int, loc: dict, transform) -> list[dict]:
    """Stream each transformed tensor from disk and check BF16 storage."""
    checks = []
    for rel, arr in V.stream_layer_tensors(layer_idx, loc):
        if rel not in TRANSFORMED_KEYS:
            del arr
            continue
        trans = transform(rel, arr)
        n_changed = count_where(lambda x, y: x != y, arr, trans)
        rec = bitexact_check(rel, trans)
        rec["n_elements_changed_by_transform"] = n_changed
        checks.append(rec)
        log(f"L{layer_idx} bitexact {rel}: n={rec['n_elements']} "
            f"changed={n_changed} bit_mismatch={rec['n_bit_mismatch']} "
            f"underflow0={rec['n_underflow_to_zero']}")
        del arr, trans
        gc.collect()
    V.require(len(checks) == len(TRANSFORMED_KEYS),
              f"layer {layer_idx}: expected {len(TRANSFORMED_KEYS)} transformed "
              f"tensors, checked {len(checks)}")
    return checks


def arm_record(ma, per, mr, per_rel, reference: str) -> dict:
    return {
        "max_abs_diff": ma,
        "per_passage_max_abs_diff": per,
        "max_rel_diff": mr,
        "per_passage_max_rel_diff": per_rel,
        "compared_against": reference,
    }


def probe_gauge_layer(layer_idx: int, text_config, locations: dict,
                      inputs_bf16: list, hash_record: dict,
                      checks: list) -> tuple[dict, list]:
    is_sliding = V.EXPECTED_LAYER_TYPES[layer_idx] == "sliding_attention"
    use_rope = V.EXPECTED_USE_ROPE[layer_idx]
    sliding_window = text_config.sliding_window
    loc = locations[layer_idx]
    log(f"=== layer {layer_idx} power2 probe (sliding={is_sliding}, rope={use_rope}) ===")

    # --- Pass 1: arbitrary d via the frozen harness functions ---
    weights_f32 = V.load_layer_weights_f32(layer_idx, loc)
    V.check_peak(f"layer{layer_idx}_weights_loaded")
    d_v = V.compute_dv_gauge_from_weights(weights_f32)
    d_mlp = V.compute_dmlp_gauge_from_weights(weights_f32)
    V.require(d_v["nonidentity"], f"L{layer_idx} arbitrary D_v identity (harness)")
    V.require(d_mlp["nonidentity"], f"L{layer_idx} arbitrary D_mlp identity (harness)")
    log(f"L{layer_idx} arbitrary D_v d[{d_v['d_min']:.4f},{d_v['d_max']:.4f}]; "
        f"D_mlp d[{d_mlp['d_min']:.4f},{d_mlp['d_max']:.4f}]")
    del weights_f32
    gc.collect()

    # --- Fixed candidate rule: power-of-two conversion ---
    p2v = power2_convert(d_v["d_f64"])
    p2m = power2_convert(d_mlp["d_f64"])
    log(f"L{layer_idx} power2 D_v: nonidentity {p2v['n_nonidentity']}/{p2v['n_channels']} "
        f"hist={p2v['histogram']}")
    log(f"L{layer_idx} power2 D_mlp: nonidentity {p2m['n_nonidentity']}/{p2m['n_channels']} "
        f"hist={p2m['histogram']}")
    checks.append({
        "check": "candidate_d_v_nonidentity", "layer": layer_idx, "required": True,
        "passed": bool(p2v["n_nonidentity"] > 0),
        "detail": f"{p2v['n_nonidentity']}/{p2v['n_channels']} channels with d_p2 != 1",
    })
    checks.append({
        "check": "candidate_d_mlp_nonidentity", "layer": layer_idx, "required": True,
        "passed": bool(p2m["n_nonidentity"] > 0),
        "detail": f"{p2m['n_nonidentity']}/{p2m['n_channels']} channels with d_p2 != 1",
    })

    # --- Transforms built by the frozen harness's own make_transform ---
    transform_arb = V.make_transform("all_combined", {"d_v": d_v, "d_mlp": d_mlp}, None)
    params_p2 = {
        "d_v": {**d_v, "d_f32": p2v["d_p2_f32"]},
        "d_mlp": {**d_mlp, "d_f32": p2m["d_p2_f32"]},
    }
    transform_p2 = V.make_transform("all_combined", params_p2, None)

    # --- Bit-exact BF16 storage checks on every transformed tensor ---
    bitexact = run_bitexact_pass(layer_idx, loc, transform_p2)
    n_bit_bad = sum(c["n_bit_mismatch"] for c in bitexact)
    checks.append({
        "check": "bitexact_bf16_storage_all_transformed_tensors", "layer": layer_idx,
        "required": True, "passed": bool(n_bit_bad == 0),
        "detail": f"total bit mismatches={n_bit_bad} across {len(bitexact)} tensors",
    })
    V.check_peak(f"layer{layer_idx}_bitexact")

    # --- Exactly one DecoderLayer resident from here to the end of this function ---
    layer = V.DecoderLayer(text_config, layer_idx)
    V.require(layer.is_sliding == is_sliding, "is_sliding mismatch")
    V.require(layer.self_attn.use_rope == use_rope, "use_rope mismatch")

    # References: original forwards streamed from disk, no transform.
    V.load_weights_into_module(layer_idx, loc, layer, mx.bfloat16, transform=None)
    orig_bf16 = V.run_layer_forward(layer, inputs_bf16, is_sliding, sliding_window,
                                    mx.bfloat16)
    next_inputs = [mx.array(o).astype(mx.bfloat16) for o in orig_bf16]
    mx.eval(*next_inputs)
    log(f"L{layer_idx}: original BF16 reference forward done")
    V.check_peak(f"layer{layer_idx}_orig_bf16")

    V.load_weights_into_module(layer_idx, loc, layer, mx.float32, transform=None)
    orig_fp32 = V.run_layer_forward(layer, inputs_bf16, is_sliding, sliding_window,
                                    mx.float32)
    log(f"L{layer_idx}: original FP32 reference forward done")
    V.release_mlx_memory()
    V.check_peak(f"layer{layer_idx}_orig_fp32")

    arms: dict[str, dict] = {}

    # No-op BF16 control: hard require exactly zero (determinism gate).
    V.load_weights_into_module(layer_idx, loc, layer, mx.bfloat16, transform=None)
    out = V.run_layer_forward(layer, inputs_bf16, is_sliding, sliding_window, mx.bfloat16)
    ma, per = V.max_abs_diff_npy(orig_bf16, out)
    mr, per_rel = V.rel_diff_npy(orig_bf16, out)
    V.require(ma == 0.0,
              f"L{layer_idx} no-op BF16 max_abs {ma} != 0 (nondeterminism detected)")
    rec = arm_record(ma, per, mr, per_rel, "original BF16 forward")
    rec["exactly_zero"] = True
    rec["enforced_by"] = "hard require (fail-closed)"
    arms["noop_bf16"] = rec
    checks.append({
        "check": "noop_bf16_exactly_zero", "layer": layer_idx, "required": True,
        "passed": True, "detail": "max_abs_diff == 0.0 exactly (hard require)",
    })
    log(f"L{layer_idx} no-op BF16: max_abs={ma:.3e} (exactly zero, hard require passed)")
    del out
    V.release_mlx_memory()

    # Candidate combined power2 arm, BF16.
    V.load_weights_into_module(layer_idx, loc, layer, mx.bfloat16, transform=transform_p2)
    out = V.run_layer_forward(layer, inputs_bf16, is_sliding, sliding_window, mx.bfloat16)
    ma, per = V.max_abs_diff_npy(orig_bf16, out)
    mr, per_rel = V.rel_diff_npy(orig_bf16, out)
    rec = arm_record(ma, per, mr, per_rel, "original BF16 forward")
    rec["reference_threshold"] = BF16_REF_THRESHOLD
    rec["passed_vs_reference_threshold"] = bool(ma <= BF16_REF_THRESHOLD)
    rec["threshold_role"] = "measurement reference only; exploratory arm"
    arms["candidate_power2_bf16"] = rec
    checks.append({
        "check": "candidate_power2_bf16_within_reference_threshold", "layer": layer_idx,
        "required": True, "passed": bool(ma <= BF16_REF_THRESHOLD),
        "detail": (f"max_abs_diff={ma:.6e} vs BF16 reference threshold "
                   f"{BF16_REF_THRESHOLD} (exploratory arm; NOT the frozen Gate A; "
                   f"owner approval required before any plan use)"),
    })
    log(f"L{layer_idx} candidate power2 BF16: max_abs={ma:.3e} rel={mr:.3e} "
        f"(reference threshold {BF16_REF_THRESHOLD})")
    del out
    V.release_mlx_memory()
    V.check_peak(f"layer{layer_idx}_candidate_bf16")

    # Candidate combined power2 arm, FP32.
    V.load_weights_into_module(layer_idx, loc, layer, mx.float32, transform=transform_p2)
    out = V.run_layer_forward(layer, inputs_bf16, is_sliding, sliding_window, mx.float32)
    ma, per = V.max_abs_diff_npy(orig_fp32, out)
    mr, per_rel = V.rel_diff_npy(orig_fp32, out)
    rec = arm_record(ma, per, mr, per_rel, "original FP32 forward")
    rec["reference_threshold"] = FP32_REF_THRESHOLD
    rec["passed_vs_reference_threshold"] = bool(ma <= FP32_REF_THRESHOLD)
    rec["threshold_role"] = "measurement reference only; exploratory arm"
    arms["candidate_power2_fp32"] = rec
    checks.append({
        "check": "candidate_power2_fp32_within_reference_threshold", "layer": layer_idx,
        "required": True, "passed": bool(ma <= FP32_REF_THRESHOLD),
        "detail": (f"max_abs_diff={ma:.6e} vs FP32 reference threshold "
                   f"{FP32_REF_THRESHOLD} (exploratory arm; NOT the frozen Gate A; "
                   f"owner approval required before any plan use)"),
    })
    log(f"L{layer_idx} candidate power2 FP32: max_abs={ma:.3e} rel={mr:.3e} "
        f"(reference threshold {FP32_REF_THRESHOLD})")
    del out
    V.release_mlx_memory()
    V.check_peak(f"layer{layer_idx}_candidate_fp32")

    # Must-fail control: combined ARBITRARY-d D_v+D_mlp in BF16 must exceed 0.02.
    V.load_weights_into_module(layer_idx, loc, layer, mx.bfloat16, transform=transform_arb)
    out = V.run_layer_forward(layer, inputs_bf16, is_sliding, sliding_window, mx.bfloat16)
    ma, per = V.max_abs_diff_npy(orig_bf16, out)
    mr, per_rel = V.rel_diff_npy(orig_bf16, out)
    ok = bool(ma > ARBITRARY_CONTROL_MIN_BF16)
    rec = arm_record(ma, per, mr, per_rel, "original BF16 forward")
    rec["must_exceed"] = ARBITRARY_CONTROL_MIN_BF16
    rec["correctly_fails"] = ok
    rec["role"] = "must-fail control: arbitrary (non-power-of-two) d must NOT survive BF16"
    arms["arbitrary_d_combined_bf16_mustfail_control"] = rec
    checks.append({
        "check": "arbitrary_d_combined_bf16_must_exceed_0.02", "layer": layer_idx,
        "required": True, "passed": ok,
        "detail": f"max_abs_diff={ma:.6e} must exceed {ARBITRARY_CONTROL_MIN_BF16}",
    })
    log(f"L{layer_idx} arbitrary-d combined BF16 must-fail control: max_abs={ma:.3e} "
        f"[{'OK(must-fail)' if ok else 'CONTROL FAILURE'}])")
    del out
    V.release_mlx_memory()
    V.check_peak(f"layer{layer_idx}_arbitrary_control")

    del layer
    V.release_mlx_memory()
    log(f"layer {layer_idx}: module released")
    V.check_peak(f"layer{layer_idx}_done")

    layer_receipt = {
        "layer": layer_idx,
        "is_sliding": is_sliding,
        "use_rope": use_rope,
        "h_hashes": hash_record["h_hashes"][str(layer_idx)],
        "d_v_arbitrary": strip_arrays(d_v, ("d_f64", "d_f32")),
        "d_mlp_arbitrary": strip_arrays(d_mlp, ("d_f64", "d_f32")),
        "d_v_power2": strip_arrays(p2v, ("d_p2_f64", "d_p2_f32")),
        "d_mlp_power2": strip_arrays(p2m, ("d_p2_f64", "d_p2_f32")),
        "bitexact_storage_checks": bitexact,
        "arms": arms,
        "references": {
            "original_bf16": "streamed from disk, no transform, BF16 load, BF16 forward",
            "original_fp32": "streamed from disk, no transform, FP32 load, FP32 forward "
                             "(BF16 inputs cast to FP32)",
        },
        "handoff_next_inputs": ("original BF16 layer output cast to BF16; plain layers "
                                 "1 and 2 then run untransformed before layer 3, matching "
                                 "the frozen harness input path"),
        "max_resident_decoder_layers": 1,
    }
    return layer_receipt, next_inputs


def build_layer0_inputs(text_config, all_ids, embed_rows_np, unique_ids) -> list:
    """Mirror of the frozen harness's layer-0 input construction."""
    embed_norm = V.RMSNormNoScale(text_config.rms_norm_eps)
    pos_of = {t: i for i, t in enumerate(unique_ids)}
    embed_rows_mlx = mx.array(embed_rows_np).astype(mx.bfloat16)
    mx.eval(embed_rows_mlx)
    hidden = []
    for ids in all_ids:
        x_ids = mx.array([pos_of[i] for i in ids])[None, :]
        hidden.append(embed_norm(embed_rows_mlx[x_ids]))
    mx.eval(*hidden)
    for h, ids in zip(hidden, all_ids):
        V.require(tuple(h.shape) == (1, len(ids), V.HIDDEN_SIZE), f"hidden shape {h.shape}")
        V.require(h.dtype == mx.bfloat16, f"hidden dtype {h.dtype}")
    del embed_rows_mlx, embed_norm
    V.release_mlx_memory()
    return hidden


def environment_record() -> dict:
    # sys.flags is a structseq: dir() also exposes inherited tuple methods
    # (count, index) which are not JSON serializable. Keep integer fields only.
    flags = {k: getattr(sys.flags, k) for k in dir(sys.flags)
             if not k.startswith("_") and isinstance(getattr(sys.flags, k), int)}
    return {
        "mode_label": MODE_LABEL,
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "mlx": mx.__version__,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "mx_default_device": str(mx.default_device()),
        "metal_available": bool(mx.metal.is_available()),
        "sys_flags": flags,
        "sys_warnoptions": list(sys.warnoptions),
        "argv": list(sys.argv),
    }


def source_hashes(hash_record: dict) -> dict:
    return {
        "probe_script_sha256": V.sha256_file(Path(__file__).resolve()),
        "frozen_harness_sha256": V.sha256_file(SCRIPT_DIR / "verify_muse_gauges_live.py"),
        "prereg_sha256": hash_record["prereg_sha256"],
    }


def run_probe(args, receipt: dict) -> None:
    global MODE_LABEL
    MODE_LABEL = args.mode_label
    started = V.utc_now()
    open_log(args.log)
    log("=== EXPLORATORY COMBINED POWER-OF-TWO GAUGE PROBE (layers 0 and 3) ===")
    log("NOT_FROZEN_GATE_A / NO_PLAN_CHANGE: not the frozen Gate A, not a frozen-plan pass")
    log(f"mode_label={args.mode_label} argv={sys.argv}")
    log(f"python={sys.version.split()[0]} mlx={mx.__version__} numpy={np.__version__} "
        f"torch={torch.__version__} platform={platform.platform()}")
    log(f"sys.flags: isolated={sys.flags.isolated} optimize={sys.flags.optimize} "
        f"dont_write_bytecode={sys.flags.dont_write_bytecode} "
        f"safe_path={getattr(sys.flags, 'safe_path', None)} warnoptions={sys.warnoptions}")
    # Runtime-only tee so frozen-harness log lines reach this log file too.
    # No harness file or computation is modified; its SHA-256 is recorded.
    V.log = log

    hash_record = V.verify_all_hashes()
    receipt["source_hashes"] = source_hashes(hash_record)
    tokenizer, rows, all_ids = V.load_frozen_passages()

    config = json.loads((V.MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    V.require(config.get("model_type") == "muse_glimmer", "unexpected model_type")
    text_json = config["text_config"]
    config_facts = V.verify_config_facts(text_json)
    kwargs = {k: v for k, v in text_json.items()
              if k in inspect.signature(V.TextConfig).parameters}
    text_config = V.TextConfig(**kwargs)
    locations, embed_shard = V.locate_all_keys()
    embed_rows_np, unique_ids = V.load_embed_rows(
        embed_shard, all_ids, hash_record["embed_full_key_sha256_from_receipt"])
    hidden = build_layer0_inputs(text_config, all_ids, embed_rows_np, unique_ids)
    del embed_rows_np
    log(f"layer-0 inputs ready (16 passages BF16); MLX active: "
        f"{int(mx.get_active_memory()) / 2**20:.1f} MiB")
    V.check_peak("embed_release")

    checks: list[dict] = []
    layers_receipt: list[dict] = []

    r0, hidden = probe_gauge_layer(0, text_config, locations, hidden, hash_record, checks)
    layers_receipt.append(r0)
    V.check_peak("layer0_complete")

    for L in (1, 2):
        hidden = V.process_plain_layer(L, text_config, locations, hidden)
        V.check_peak(f"layer{L}_complete")

    r3, hidden = probe_gauge_layer(3, text_config, locations, hidden, hash_record, checks)
    layers_receipt.append(r3)
    del hidden
    V.release_mlx_memory()
    peak = V.check_peak("final")

    failed = [c for c in checks if c.get("required") and not c.get("passed")]
    status = ("PROBE_COMPLETE_WITH_FAILED_REQUIRED_CHECKS_NOT_FROZEN_GATE_A" if failed
              else "PROBE_COMPLETE_ALL_REQUIRED_CHECKS_PASSED_NOT_FROZEN_GATE_A")

    receipt.update({
        "status": status,
        "probe_type": "EXPLORATORY_COMBINED_POWER2_GAUGE_PROBE_LAYERS0_3",
        "disclaimers": DISCLAIMERS,
        "mode": environment_record(),
        "candidate_rule": {
            "rule_text": RULE_TEXT,
            "arm_scope": ARM_SCOPE_TEXT,
            "fixed_before_reading_new_outputs": True,
            "clip_lo": P2_CLIP_LO,
            "clip_hi": P2_CLIP_HI,
            "rounding": "numpy np.round default ties-to-even on log2(d) in FP64",
            "source_of_d": ("frozen harness compute_dv_gauge_from_weights / "
                            "compute_dmlp_gauge_from_weights (arbitrary d_f64)"),
            "transform_code": ("frozen harness make_transform('all_combined', params, None) "
                               "with d_f32 replaced by d_p2_f32; no new transform code"),
        },
        "integrity": hash_record,
        "config_facts": config_facts,
        "runtime_instrumentation": (
            "V.log replaced in-memory with a tee so frozen-harness log lines reach "
            "this log file; no harness file or computation modified; "
            "frozen_harness_sha256 recorded in source_hashes"),
        "layers": layers_receipt,
        "required_checks": checks,
        "failed_required_checks": failed,
        "thresholds": {
            "fp32_reference": FP32_REF_THRESHOLD,
            "bf16_reference": BF16_REF_THRESHOLD,
            "arbitrary_control_must_exceed_bf16": ARBITRARY_CONTROL_MIN_BF16,
            "threshold_role": ("measurement references only; this exploratory changed "
                               "arm needs owner approval before any real plan use"),
            "peak_rss_limit_bytes": V.PEAK_RSS_LIMIT_BYTES,
        },
        "peak_rss_bytes": peak,
        "peak_rss_limit_bytes": V.PEAK_RSS_LIMIT_BYTES,
        "peak_rss_below_limit": True,
        "peak_rss_scope": "DARWIN_RUSAGE_SELF_HIGH_WATER_MARK",
        "mlx_peak_memory_bytes": int(mx.get_peak_memory()),
        "max_resident_decoder_layers": 1,
        "held_out_data_read": False,
        "full_model_instantiated": False,
        "pareto_run": False,
        "drq_run": False,
        "quantization_build_run": False,
        "local_only": True,
        "cloud_used": False,
        "commit_made": False,
        "push_made": False,
        "started_utc": started,
        "finished_utc": V.utc_now(),
        "receipt_path": str(args.receipt),
        "log_path": str(args.log),
    })
    write_receipt_exclusive(args.receipt, receipt)

    summary = {
        "status": status,
        "mode_label": args.mode_label,
        "peak_rss_bytes": peak,
        "failed_required_checks": [f"{c['check']}@L{c['layer']}" for c in failed],
        "layers": {
            str(lr["layer"]): {
                "candidate_power2_bf16_max_abs": lr["arms"]["candidate_power2_bf16"]["max_abs_diff"],
                "candidate_power2_fp32_max_abs": lr["arms"]["candidate_power2_fp32"]["max_abs_diff"],
                "noop_bf16_max_abs": lr["arms"]["noop_bf16"]["max_abs_diff"],
                "arbitrary_control_bf16_max_abs": lr["arms"]["arbitrary_d_combined_bf16_mustfail_control"]["max_abs_diff"],
                "d_v_power2_nonidentity": lr["d_v_power2"]["n_nonidentity"],
                "d_mlp_power2_nonidentity": lr["d_mlp_power2"]["n_nonidentity"],
                "bitexact_bit_mismatches": sum(c["n_bit_mismatch"] for c in lr["bitexact_storage_checks"]),
            }
            for lr in layers_receipt
        },
    }
    log("=== PROBE SUMMARY ===")
    log(json.dumps(summary, indent=2, sort_keys=True))
    log(f"=== {status} ===")


def run_probe_mode(args) -> None:
    V.require(not args.receipt.exists(), f"refusing to overwrite receipt {args.receipt}")
    receipt = {
        "schema": PROBE_SCHEMA,
        "status": "PROBE_RUNNING_NOT_FROZEN_GATE_A",
        "disclaimers": DISCLAIMERS,
    }
    try:
        run_probe(args, receipt)
    except Exception as exc:
        receipt["status"] = "PROBE_FAILED_HARD_REQUIRE_NOT_FROZEN_GATE_A"
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        receipt["peak_rss_bytes"] = V.peak_rss_bytes()
        receipt["peak_rss_limit_bytes"] = V.PEAK_RSS_LIMIT_BYTES
        receipt["finished_utc"] = V.utc_now()
        try:
            write_receipt_exclusive(args.receipt, receipt)
        except Exception as write_exc:
            log(f"could not write failure receipt to {args.receipt}: {write_exc}")
        log(f"FAILED: {type(exc).__name__}: {exc}")
        raise SystemExit(1) from exc


def fingerprint(receipt: dict) -> dict:
    """Canonical numeric-result fingerprint of one mode receipt."""
    fp: dict = {}
    for lr in receipt["layers"]:
        L = str(lr["layer"])
        arms = lr["arms"]
        for arm_name, arm in arms.items():
            for field in ("max_abs_diff", "max_rel_diff", "per_passage_max_abs_diff",
                          "per_passage_max_rel_diff"):
                if field in arm:
                    fp[f"L{L}.{arm_name}.{field}"] = arm[field]
        for gauge in ("d_v_arbitrary", "d_mlp_arbitrary"):
            g = lr[gauge]
            fp[f"L{L}.{gauge}.d_min"] = g["d_min"]
            fp[f"L{L}.{gauge}.d_max"] = g["d_max"]
        for gauge in ("d_v_power2", "d_mlp_power2"):
            g = lr[gauge]
            for field in ("n_channels", "n_nonidentity", "n_changed_vs_arbitrary",
                          "n_exact_half_exponent_ties", "clip_lo_count", "clip_hi_count",
                          "p2_min", "p2_max", "histogram"):
                fp[f"L{L}.{gauge}.{field}"] = g[field]
        for bc in lr["bitexact_storage_checks"]:
            t = bc["tensor"]
            for field in ("n_elements", "n_elements_changed_by_transform", "n_nan",
                          "n_inf", "n_cast_to_inf_overflow", "n_underflow_to_zero",
                          "n_bit_mismatch", "n_value_mismatch", "max_abs_transformed"):
                fp[f"L{L}.bitexact.{t}.{field}"] = bc[field]
        fp[f"L{L}.required_checks"] = [
            [c["check"], c["layer"], bool(c["passed"])]
            for c in receipt["required_checks"] if c["layer"] == lr["layer"]
        ]
    fp["peak_rss_bytes"] = receipt["peak_rss_bytes"]
    return fp


def run_compare(args) -> None:
    global MODE_LABEL
    MODE_LABEL = "compare"
    started = V.utc_now()
    open_log(args.log)
    log("=== THREE-MODE COMPARISON + FINAL RECEIPT ===")
    log("NOT_FROZEN_GATE_A / NO_PLAN_CHANGE: exploratory probe, not a frozen-plan pass")
    V.log = log

    receipts = [json.loads(p.read_text(encoding="utf-8")) for p in args.compare]
    for r, p in zip(receipts, args.compare):
        V.require(r.get("schema") == PROBE_SCHEMA, f"{p}: unexpected schema")
        V.require(str(r.get("status", "")).startswith("PROBE_COMPLETE"),
                  f"{p}: mode run did not complete (status={r.get('status')})")
    labels = [r["mode"]["mode_label"] for r in receipts]
    V.require(len(set(labels)) == 3, f"mode labels not distinct: {labels}")
    log(f"mode labels: {labels}")

    # Integrity must be identical across modes and match a fresh verification.
    fresh_hash_record = V.verify_all_hashes()
    for r, p in zip(receipts, args.compare):
        V.require(r["integrity"] == fresh_hash_record,
                  f"{p}: integrity differs from fresh verification")
    V.require(receipts[0]["integrity"] == receipts[1]["integrity"] == receipts[2]["integrity"],
              "integrity differs across modes")
    V.require(receipts[0]["candidate_rule"] == receipts[1]["candidate_rule"] == receipts[2]["candidate_rule"],
              "candidate rule differs across modes")
    log("integrity + candidate rule identical across all three modes and fresh-verified")

    fps = [fingerprint(r) for r in receipts]
    keys = sorted(set().union(*[set(fp) for fp in fps]))
    mismatches = []
    for k in keys:
        vals = [fp.get(k, "<missing>") for fp in fps]
        if not (vals[0] == vals[1] == vals[2]):
            mismatches.append({"field": k, "values": {labels[i]: vals[i] for i in range(3)}})
    measurement_mismatches = [m for m in mismatches if m["field"] != "peak_rss_bytes"]
    peak_match = all(fp.get("peak_rss_bytes") == fps[0].get("peak_rss_bytes") for fp in fps)
    log(f"compared {len(keys)} fields; mismatches={len(mismatches)} "
        f"(measurement mismatches={len(measurement_mismatches)}, peak_rss match={peak_match})")
    for m in mismatches:
        log(f"MISMATCH {m['field']}: {m['values']}")

    any_failed = any(r.get("failed_required_checks") for r in receipts)
    failed_union = sorted({(c["check"], c["layer"])
                           for r in receipts for c in r.get("failed_required_checks", [])})
    # Peak RSS is a process high-water mark (informational); only measurement
    # field mismatches and failed required checks mark the final as deviating.
    deviations = bool(any_failed or measurement_mismatches)
    informational_mismatch_fields = sorted({m["field"] for m in mismatches
                                            if m["field"] == "peak_rss_bytes"})
    status = ("PROBE_FINAL_WITH_DEVIATIONS_NOT_FROZEN_GATE_A" if deviations
              else "PROBE_FINAL_ALL_CHECKS_PASSED_NOT_FROZEN_GATE_A")

    peaks = {labels[i]: receipts[i]["peak_rss_bytes"] for i in range(3)}
    key_results = {
        str(lr["layer"]): {
            "candidate_power2_bf16_max_abs": lr["arms"]["candidate_power2_bf16"]["max_abs_diff"],
            "candidate_power2_bf16_max_rel": lr["arms"]["candidate_power2_bf16"]["max_rel_diff"],
            "candidate_power2_bf16_within_reference_threshold": lr["arms"]["candidate_power2_bf16"]["passed_vs_reference_threshold"],
            "candidate_power2_fp32_max_abs": lr["arms"]["candidate_power2_fp32"]["max_abs_diff"],
            "candidate_power2_fp32_max_rel": lr["arms"]["candidate_power2_fp32"]["max_rel_diff"],
            "candidate_power2_fp32_within_reference_threshold": lr["arms"]["candidate_power2_fp32"]["passed_vs_reference_threshold"],
            "noop_bf16_max_abs": lr["arms"]["noop_bf16"]["max_abs_diff"],
            "arbitrary_d_combined_bf16_control_max_abs": lr["arms"]["arbitrary_d_combined_bf16_mustfail_control"]["max_abs_diff"],
            "arbitrary_control_correctly_fails": lr["arms"]["arbitrary_d_combined_bf16_mustfail_control"]["correctly_fails"],
            "d_v_power2_nonidentity_count": lr["d_v_power2"]["n_nonidentity"],
            "d_v_power2_histogram": lr["d_v_power2"]["histogram"],
            "d_mlp_power2_nonidentity_count": lr["d_mlp_power2"]["n_nonidentity"],
            "d_mlp_power2_histogram": lr["d_mlp_power2"]["histogram"],
            "bitexact_total_bit_mismatches": sum(c["n_bit_mismatch"] for c in lr["bitexact_storage_checks"]),
            "bitexact_total_underflow_to_zero": sum(c["n_underflow_to_zero"] for c in lr["bitexact_storage_checks"]),
        }
        for lr in receipts[0]["layers"]
    }

    final = {
        "schema": FINAL_SCHEMA,
        "status": status,
        "probe_type": "EXPLORATORY_COMBINED_POWER2_GAUGE_PROBE_LAYERS0_3",
        "disclaimers": DISCLAIMERS,
        "candidate_rule": receipts[0]["candidate_rule"],
        "source_hashes": source_hashes(fresh_hash_record),
        "integrity": fresh_hash_record,
        "integrity_matches_all_mode_receipts": True,
        "key_results_from_mode": labels[0],
        "key_results": key_results,
        "three_mode_comparison": {
            "mode_labels": labels,
            "method": ("exact equality (==) on every numeric result field: arm metrics "
                       "and per-passage lists, arbitrary d ranges, power2 counts and "
                       "histograms, bit-exact storage counts, required-check outcomes"),
            "compared_field_count": len(keys),
            "all_fields_match": not mismatches,
            "measurement_fields_match": not measurement_mismatches,
            "peak_rss_match_informational": peak_match,
            "informational_mismatch_fields": informational_mismatch_fields,
            "mismatches": mismatches,
            "note": ("peak RSS is a process high-water mark and may legitimately vary "
                     "between runs; all measurement fields are expected bit-identical"),
        },
        "required_checks_consolidated": {
            "any_failed_required_check": any_failed,
            "failed_checks_union": [f"{c}@L{L}" for c, L in failed_union],
            "per_mode_failed": {labels[i]: receipts[i].get("failed_required_checks", [])
                                for i in range(3)},
        },
        "peak_rss_bytes_per_mode": peaks,
        "peak_rss_bytes_max": max(peaks.values()),
        "peak_rss_limit_bytes": V.PEAK_RSS_LIMIT_BYTES,
        "peak_rss_below_limit_all_modes": all(p < V.PEAK_RSS_LIMIT_BYTES for p in peaks.values()),
        "max_resident_decoder_layers": 1,
        "environment_per_mode": {labels[i]: receipts[i]["mode"] for i in range(3)},
        "modes": {labels[i]: receipts[i] for i in range(3)},
        "files_added": [
            "scripts/probe_power2_gauges.py",
            "receipts/power2-gauge-probe-layer0-3.json",
            "receipts/power2-gauge-probe-layer0-3.log",
        ],
        "held_out_data_read": False,
        "full_model_instantiated": False,
        "pareto_run": False,
        "drq_run": False,
        "quantization_build_run": False,
        "local_only": True,
        "cloud_used": False,
        "commit_made": False,
        "push_made": False,
        "started_utc": started,
        "finished_utc": V.utc_now(),
        "receipt_path": str(args.receipt),
        "log_path": str(args.log),
    }
    V.require(not args.receipt.exists(), f"refusing to overwrite receipt {args.receipt}")
    write_receipt_exclusive(args.receipt, final)
    log("=== FINAL SUMMARY ===")
    log(json.dumps({
        "status": status,
        "key_results": key_results,
        "three_mode_comparison": final["three_mode_comparison"],
        "failed_checks_union": final["required_checks_consolidated"]["failed_checks_union"],
        "peak_rss_bytes_per_mode": peaks,
    }, indent=2, sort_keys=True))
    log(f"=== {status} ===")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True,
                        help="receipt JSON path (created exclusively; never overwritten)")
    parser.add_argument("--log", type=Path, required=True,
                        help="log path (created exclusively; never overwritten)")
    parser.add_argument("--mode-label", type=str, default=None,
                        help="label for this run mode, e.g. I-B / I-O-B / I-B-Werror")
    parser.add_argument("--compare", type=Path, nargs=3, default=None,
                        metavar=("R1", "R2", "R3"),
                        help="compare mode: merge three mode receipts into the final receipt")
    args = parser.parse_args()
    try:
        if args.compare is not None:
            run_compare(args)
        else:
            V.require(args.mode_label, "--mode-label is required in probe mode")
            run_probe_mode(args)
    finally:
        close_log()


if __name__ == "__main__":
    main()
