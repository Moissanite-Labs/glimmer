#!/usr/bin/env python3
"""Exploratory combined FLOOR/CEIL power-of-two gauge probe, Muse Glimmer 1.5 layers 0 and 3.

EXPLORATORY_NOT_FROZEN_GATE_A. NO_PLAN_CHANGE. This is NOT the frozen Gate A
harness and a run of this script is NOT a frozen-plan pass. Real use needs
owner approval and fresh preregistration. The frozen harness, the prereg, all
existing receipts (including the preserved nearest-rule probe record
scripts/probe_power2_gauges.py and receipts/power2-gauge-probe-layer0-3.*)
and verification/AUDIT_LOG.md are never modified.

Recovered rule (from receipts/gauge-parity-layer0-3-independent-audit.json and
verification/independent/gate-a-rescues-2026-12-20/), applied to the frozen
harness's clamped arbitrary d_f64:
  d_floor = 2**clip(floor(log2(d)), -4, +4)
  d_ceil  = 2**clip(ceil(log2(d)),  -4, +4)
Exponent clip [-4, +4] as in the earlier rescue (POW2_E_MAX = 4). Same D_v/D_mlp
geometry as the frozen harness: D_v v_proj rows *= d, matching GQA o_proj
columns *= 1/d; D_mlp up_proj rows *= d, down_proj columns *= 1/d, gate rows
untouched. Combined arms only: no G1, no U128, no other change. The separate
pre-sqrt-ratio round variant is NOT tested here and must not be conflated.

Layer-0 anchors (hard required to match exactly): D_v floor 108/256, ceil
148/256 nonidentity channels; D_mlp floor 12144/19968, ceil 7824/19968.
Layer-3 floor/ceil has never been run before this probe.

Protocol: 16 frozen WikiText calibration passages on real layers 0 and 3.
Original BF16 and FP32 forwards are the references; the original BF16 layer-0
output is handed off through plain layers 1 and 2. Controls: no-op BF16
exactly zero (hard require); combined arbitrary-d D_v+D_mlp BF16 must-fail
control must exceed 0.02; per-tensor BF16 bit-exact storage for each candidate
(floor and ceil separately); candidate BF16 <= 0.02 and FP32 <= 1e-4 as
explicit required checks. Thresholds are measurement references only.

Reporting discipline (kept from the nearest-rule probe): candidate threshold
results are explicit required checks; final status is based on
any_failed or measurement_mismatches, never on informational peak-RSS
variation. Fail-closed require() on infrastructure and safety paths; no bare
asserts. Peak RSS < 8,589,934,592 bytes, one DecoderLayer resident, held-out
data never read, no Pareto/DRQ/build/full model/cloud/commit/push.

Modes: probe mode writes one receipt + log to the given paths; compare mode
(--compare R1 R2 R3) merges three mode receipts into one final receipt with an
exact-equality three-mode comparison.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import platform
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    # python3 -I implies -P: the script directory is NOT on sys.path.
    sys.path.insert(0, str(SCRIPT_DIR))

import mlx.core as mx
import numpy as np

import verify_muse_gauges_live as V  # frozen harness, imported unmodified
import probe_power2_gauges as P      # preserved nearest-rule probe, read-only reuse

PROBE_SCHEMA = "muse-glimmer-15-power2-floor-ceil-probe-v1"
FINAL_SCHEMA = "muse-glimmer-15-power2-floor-ceil-probe-final-v1"

EXP_CLIP = 4  # exponent clip [-4, +4], as in the earlier rescue (POW2_E_MAX = 4)
ARBITRARY_CONTROL_MIN_BF16 = 0.02
FP32_REF_THRESHOLD = V.FP32_HARD_THRESHOLD  # 1e-4, measurement reference only
BF16_REF_THRESHOLD = V.BF16_HARD_THRESHOLD  # 2e-2, measurement reference only

# Layer-0 anchors from the recovered rescue evidence. Nonidentity channel counts.
LAYER0_ANCHORS = {
    ("d_v", "floor"): 108,
    ("d_v", "ceil"): 148,
    ("d_mlp", "floor"): 12144,
    ("d_mlp", "ceil"): 7824,
}
ANCHOR_TOTALS = {"d_v": V.KV_DIM, "d_mlp": V.INTERMEDIATE_SIZE}
ANCHOR_SOURCE = (
    "receipts/gauge-parity-layer0-3-independent-audit.json "
    "(power_of_two_rescues) and verification/independent/gate-a-rescues-2026-12-20/ "
    "(pow2_followup_result.json, rescue_layer0_result.json)"
)

RULE_TEXT = (
    "Per channel independently, from the frozen harness's clamped arbitrary d_f64: "
    "d_floor = 2.0 ** np.clip(np.floor(np.log2(d)), -4, +4) and "
    "d_ceil = 2.0 ** np.clip(np.ceil(np.log2(d)), -4, +4), computed in FP64, "
    "then cast to FP32 (exact: powers of two). Exponent clip [-4, +4] as in the "
    "earlier rescue (POW2_E_MAX = 4). floor nonidentity <=> d < 1; "
    "ceil nonidentity <=> d > 1 (the clip never maps an exponent to 0)."
)
ARM_SCOPE_TEXT = (
    "Combined arms only, one per variant: D_v (v_proj rows *= d_variant; "
    "corresponding GQA o_proj columns *= 1/d_variant) + D_mlp (up_proj rows "
    "*= d_variant; down_proj columns *= 1/d_variant; gate rows untouched). "
    "No G1, no U128, no other gauge or architecture change. The pre-sqrt-ratio "
    "round variant is separate and NOT tested here."
)

DISCLAIMERS = {
    "EXPLORATORY_NOT_FROZEN_GATE_A": True,
    "NOT_FROZEN_GATE_A": True,
    "NO_PLAN_CHANGE": True,
    "is_frozen_plan_pass": False,
    "thresholds_are_measurement_references_only": True,
    "owner_approval_and_fresh_preregistration_required_before_any_real_use": True,
    "text": (
        "Exploratory combined FLOOR/CEIL power-of-two gauge probe on real Muse "
        "Glimmer 1.5 layers 0 and 3. This is NOT the frozen Gate A and this run "
        "is NOT a frozen-plan pass. Real use needs owner approval and fresh "
        "preregistration. It does not modify the frozen harness, the prereg, any "
        "existing receipt (including the preserved nearest-rule probe record), or "
        "verification/AUDIT_LOG.md. The FP32 <= 1e-4 and BF16 <= 2e-2 thresholds "
        "are measurement references only. No Pareto, no DRQ, no quantization "
        "build, no full model instantiation. Held-out data never read. Local "
        "only; no cloud; no commit; no push."
    ),
}


def log(message: str) -> None:
    P.log(message)


def floor_ceil_convert(d_f64: np.ndarray) -> dict:
    """The recovered floor/ceil rule with exponent clip [-4, +4]."""
    V.require(bool(np.isfinite(d_f64).all()) and bool((d_f64 > 0).all()),
              "arbitrary d must be finite and positive")
    log2d = np.log2(d_f64)
    out: dict = {"rule_text": RULE_TEXT, "exponent_clip": [-EXP_CLIP, EXP_CLIP]}
    for name, fn in (("floor", np.floor), ("ceil", np.ceil)):
        e_raw = fn(log2d)
        n_clip_lo = int((e_raw < -EXP_CLIP).sum())
        n_clip_hi = int((e_raw > EXP_CLIP).sum())
        e = np.clip(e_raw, -EXP_CLIP, EXP_CLIP)
        d_p2 = np.exp2(e)
        vals, counts = np.unique(d_p2, return_counts=True)
        out[name] = {
            "d_p2_f64": d_p2,
            "d_p2_f32": d_p2.astype(np.float32),
            "exponents": sorted({int(x) for x in e.tolist()}),
            "n_channels": int(d_p2.size),
            "n_nonidentity": int((d_p2 != 1.0).sum()),
            "n_changed_vs_arbitrary": int((d_p2 != d_f64).sum()),
            "n_exponent_clipped_lo": n_clip_lo,
            "n_exponent_clipped_hi": n_clip_hi,
            "p2_min": float(d_p2.min()),
            "p2_max": float(d_p2.max()),
            "histogram": {repr(float(v)): int(c) for v, c in zip(vals, counts)},
        }
    out["n_d_lt_1"] = int((d_f64 < 1).sum())
    out["n_d_eq_1"] = int((d_f64 == 1).sum())
    out["n_d_gt_1"] = int((d_f64 > 1).sum())
    # Consistency: clip never maps an exponent to 0, so these must agree.
    out["floor_nonidentity_equals_n_d_lt_1"] = bool(
        out["floor"]["n_nonidentity"] == out["n_d_lt_1"])
    out["ceil_nonidentity_equals_n_d_gt_1"] = bool(
        out["ceil"]["n_nonidentity"] == out["n_d_gt_1"])
    return out


def check_layer0_anchors(conv_v: dict, conv_m: dict, anchor_record: list) -> None:
    """Hard require: reconstructed layer-0 counts match the recovered anchors."""
    for (gauge, variant), expected in LAYER0_ANCHORS.items():
        conv = conv_v if gauge == "d_v" else conv_m
        actual = conv[variant]["n_nonidentity"]
        total = ANCHOR_TOTALS[gauge]
        match = bool(actual == expected)
        anchor_record.append({
            "gauge": gauge, "variant": variant,
            "expected_nonidentity": expected, "actual_nonidentity": actual,
            "total_channels": total, "match": match, "source": ANCHOR_SOURCE,
        })
        V.require(match,
                  f"layer-0 anchor mismatch {gauge}/{variant}: expected "
                  f"{expected}/{total}, reconstructed {actual}/{total}")
    log("layer-0 anchors verified: D_v floor 108/256 ceil 148/256; "
        "D_mlp floor 12144/19968 ceil 7824/19968")


def probe_gauge_layer(layer_idx: int, text_config, locations: dict,
                      inputs_bf16: list, hash_record: dict,
                      checks: list, anchor_record: list) -> tuple[dict, list]:
    is_sliding = V.EXPECTED_LAYER_TYPES[layer_idx] == "sliding_attention"
    use_rope = V.EXPECTED_USE_ROPE[layer_idx]
    sliding_window = text_config.sliding_window
    loc = locations[layer_idx]
    log(f"=== layer {layer_idx} floor/ceil probe (sliding={is_sliding}, rope={use_rope}) ===")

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

    # --- Recovered floor/ceil rule ---
    conv_v = floor_ceil_convert(d_v["d_f64"])
    conv_m = floor_ceil_convert(d_mlp["d_f64"])
    if layer_idx == 0:
        check_layer0_anchors(conv_v, conv_m, anchor_record)
    for gauge, conv in (("d_v", conv_v), ("d_mlp", conv_m)):
        for variant in ("floor", "ceil"):
            c = conv[variant]
            log(f"L{layer_idx} {variant} {gauge}: nonidentity "
                f"{c['n_nonidentity']}/{c['n_channels']} exponents={c['exponents']} "
                f"hist={c['histogram']}")
            checks.append({
                "check": f"candidate_{variant}_{gauge}_nonidentity",
                "layer": layer_idx, "required": True,
                "passed": bool(c["n_nonidentity"] > 0),
                "detail": (f"{c['n_nonidentity']}/{c['n_channels']} channels with "
                           f"d_{variant} != 1"),
            })

    # --- Transforms built by the frozen harness's own make_transform ---
    def make_variant_transform(conv_v_, conv_m_, variant):
        params = {
            "d_v": {**d_v, "d_f32": conv_v_[variant]["d_p2_f32"]},
            "d_mlp": {**d_mlp, "d_f32": conv_m_[variant]["d_p2_f32"]},
        }
        return V.make_transform("all_combined", params, None)

    transform_floor = make_variant_transform(conv_v, conv_m, "floor")
    transform_ceil = make_variant_transform(conv_v, conv_m, "ceil")
    transform_arb = V.make_transform("all_combined", {"d_v": d_v, "d_mlp": d_mlp}, None)

    # --- Bit-exact BF16 storage checks, per candidate variant ---
    bitexact = {}
    for variant, transform in (("floor", transform_floor), ("ceil", transform_ceil)):
        bitexact[variant] = P.run_bitexact_pass(layer_idx, loc, transform)
        n_bit_bad = sum(c["n_bit_mismatch"] for c in bitexact[variant])
        checks.append({
            "check": f"bitexact_bf16_storage_{variant}_all_transformed_tensors",
            "layer": layer_idx, "required": True, "passed": bool(n_bit_bad == 0),
            "detail": (f"total bit mismatches={n_bit_bad} across "
                       f"{len(bitexact[variant])} tensors"),
        })
    V.check_peak(f"layer{layer_idx}_bitexact")

    # --- Exactly one DecoderLayer resident from here to the end ---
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
    rec = P.arm_record(ma, per, mr, per_rel, "original BF16 forward")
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

    # Candidate arms: floor and ceil, each in BF16 and FP32.
    for variant, transform in (("floor", transform_floor), ("ceil", transform_ceil)):
        for dtype, reference, ref_threshold, ref_name in (
            (mx.bfloat16, orig_bf16, BF16_REF_THRESHOLD, "original BF16 forward"),
            (mx.float32, orig_fp32, FP32_REF_THRESHOLD, "original FP32 forward"),
        ):
            dtype_name = "bf16" if dtype == mx.bfloat16 else "fp32"
            V.load_weights_into_module(layer_idx, loc, layer, dtype, transform=transform)
            out = V.run_layer_forward(layer, inputs_bf16, is_sliding, sliding_window, dtype)
            ma, per = V.max_abs_diff_npy(reference, out)
            mr, per_rel = V.rel_diff_npy(reference, out)
            rec = P.arm_record(ma, per, mr, per_rel, ref_name)
            rec["reference_threshold"] = ref_threshold
            rec["passed_vs_reference_threshold"] = bool(ma <= ref_threshold)
            rec["threshold_role"] = "measurement reference only; exploratory arm"
            arm_key = f"candidate_{variant}_{dtype_name}"
            arms[arm_key] = rec
            checks.append({
                "check": f"candidate_{variant}_{dtype_name}_within_reference_threshold",
                "layer": layer_idx, "required": True,
                "passed": bool(ma <= ref_threshold),
                "detail": (f"max_abs_diff={ma:.6e} vs {dtype_name.upper()} reference "
                           f"threshold {ref_threshold} (exploratory arm; NOT the frozen "
                           f"Gate A; owner approval and fresh preregistration required)"),
            })
            log(f"L{layer_idx} candidate {variant} {dtype_name}: max_abs={ma:.3e} "
                f"rel={mr:.3e} (reference threshold {ref_threshold})")
            del out
            V.release_mlx_memory()
            V.check_peak(f"layer{layer_idx}_{arm_key}")

    # Must-fail control: combined ARBITRARY-d D_v+D_mlp in BF16 must exceed 0.02.
    V.load_weights_into_module(layer_idx, loc, layer, mx.bfloat16, transform=transform_arb)
    out = V.run_layer_forward(layer, inputs_bf16, is_sliding, sliding_window, mx.bfloat16)
    ma, per = V.max_abs_diff_npy(orig_bf16, out)
    mr, per_rel = V.rel_diff_npy(orig_bf16, out)
    ok = bool(ma > ARBITRARY_CONTROL_MIN_BF16)
    rec = P.arm_record(ma, per, mr, per_rel, "original BF16 forward")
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
        f"[{'OK(must-fail)' if ok else 'CONTROL FAILURE'}]")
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
        "d_v_arbitrary": P.strip_arrays(d_v, ("d_f64", "d_f32")),
        "d_mlp_arbitrary": P.strip_arrays(d_mlp, ("d_f64", "d_f32")),
        "d_v_floor_ceil": {
            "rule_text": RULE_TEXT,
            "exponent_clip": [-EXP_CLIP, EXP_CLIP],
            "n_d_lt_1": conv_v["n_d_lt_1"], "n_d_eq_1": conv_v["n_d_eq_1"],
            "n_d_gt_1": conv_v["n_d_gt_1"],
            "floor_nonidentity_equals_n_d_lt_1": conv_v["floor_nonidentity_equals_n_d_lt_1"],
            "ceil_nonidentity_equals_n_d_gt_1": conv_v["ceil_nonidentity_equals_n_d_gt_1"],
            "floor": P.strip_arrays(conv_v["floor"], ("d_p2_f64", "d_p2_f32")),
            "ceil": P.strip_arrays(conv_v["ceil"], ("d_p2_f64", "d_p2_f32")),
        },
        "d_mlp_floor_ceil": {
            "rule_text": RULE_TEXT,
            "exponent_clip": [-EXP_CLIP, EXP_CLIP],
            "n_d_lt_1": conv_m["n_d_lt_1"], "n_d_eq_1": conv_m["n_d_eq_1"],
            "n_d_gt_1": conv_m["n_d_gt_1"],
            "floor_nonidentity_equals_n_d_lt_1": conv_m["floor_nonidentity_equals_n_d_lt_1"],
            "ceil_nonidentity_equals_n_d_gt_1": conv_m["ceil_nonidentity_equals_n_d_gt_1"],
            "floor": P.strip_arrays(conv_m["floor"], ("d_p2_f64", "d_p2_f32")),
            "ceil": P.strip_arrays(conv_m["ceil"], ("d_p2_f64", "d_p2_f32")),
        },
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


def source_hashes(hash_record: dict) -> dict:
    return {
        "floor_ceil_probe_script_sha256": V.sha256_file(Path(__file__).resolve()),
        "preserved_nearest_rule_probe_sha256": V.sha256_file(
            SCRIPT_DIR / "probe_power2_gauges.py"),
        "frozen_harness_sha256": V.sha256_file(SCRIPT_DIR / "verify_muse_gauges_live.py"),
        "prereg_sha256": hash_record["prereg_sha256"],
    }


def run_probe(args, receipt: dict) -> None:
    P.MODE_LABEL = args.mode_label
    started = V.utc_now()
    P.open_log(args.log)
    log("=== EXPLORATORY COMBINED FLOOR/CEIL POWER-OF-TWO GAUGE PROBE (layers 0 and 3) ===")
    log("EXPLORATORY_NOT_FROZEN_GATE_A / NO_PLAN_CHANGE: real use needs owner approval "
        "and fresh preregistration")
    log(f"mode_label={args.mode_label} argv={sys.argv}")
    log(f"python={sys.version.split()[0]} mlx={mx.__version__} numpy={np.__version__} "
        f"platform={platform.platform()}")
    log(f"sys.flags: isolated={sys.flags.isolated} optimize={sys.flags.optimize} "
        f"dont_write_bytecode={sys.flags.dont_write_bytecode} warnoptions={sys.warnoptions}")
    V.log = log  # runtime-only tee; no harness file or computation modified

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
    hidden = P.build_layer0_inputs(text_config, all_ids, embed_rows_np, unique_ids)
    del embed_rows_np
    log(f"layer-0 inputs ready (16 passages BF16); MLX active: "
        f"{int(mx.get_active_memory()) / 2**20:.1f} MiB")
    V.check_peak("embed_release")

    checks: list[dict] = []
    anchor_record: list[dict] = []
    layers_receipt: list[dict] = []

    r0, hidden = probe_gauge_layer(0, text_config, locations, hidden, hash_record,
                                   checks, anchor_record)
    layers_receipt.append(r0)
    V.check_peak("layer0_complete")

    for L in (1, 2):
        hidden = V.process_plain_layer(L, text_config, locations, hidden)
        V.check_peak(f"layer{L}_complete")

    r3, hidden = probe_gauge_layer(3, text_config, locations, hidden, hash_record,
                                   checks, anchor_record)
    layers_receipt.append(r3)
    del hidden
    V.release_mlx_memory()
    peak = V.check_peak("final")

    failed = [c for c in checks if c.get("required") and not c.get("passed")]
    status = ("PROBE_COMPLETE_WITH_FAILED_REQUIRED_CHECKS_EXPLORATORY_NOT_FROZEN_GATE_A"
              if failed else
              "PROBE_COMPLETE_ALL_REQUIRED_CHECKS_PASSED_EXPLORATORY_NOT_FROZEN_GATE_A")

    receipt.update({
        "status": status,
        "probe_type": "EXPLORATORY_COMBINED_FLOOR_CEIL_POWER2_GAUGE_PROBE_LAYERS0_3",
        "disclaimers": DISCLAIMERS,
        "mode": P.environment_record(),
        "candidate_rule": {
            "rule_text": RULE_TEXT,
            "arm_scope": ARM_SCOPE_TEXT,
            "exponent_clip": [-EXP_CLIP, EXP_CLIP],
            "exponent_clip_source": "earlier rescue POW2_E_MAX = 4 (documented bound)",
            "fixed_before_reading_new_outputs": True,
            "source_of_d": ("frozen harness compute_dv_gauge_from_weights / "
                            "compute_dmlp_gauge_from_weights (clamped arbitrary d_f64)"),
            "transform_code": ("frozen harness make_transform('all_combined', params, None) "
                               "with d_f32 replaced by the floor/ceil d_p2_f32"),
            "pre_sqrt_ratio_round_variant": "NOT tested here; separate variant, must not be conflated",
        },
        "layer0_anchor_check": {
            "source": ANCHOR_SOURCE,
            "hard_required_exact_match": True,
            "all_match": all(a["match"] for a in anchor_record),
            "anchors": anchor_record,
        },
        "integrity": hash_record,
        "config_facts": config_facts,
        "runtime_instrumentation": (
            "V.log replaced in-memory with a tee; shared helpers reused read-only from "
            "the preserved scripts/probe_power2_gauges.py; no file modified"),
        "layers": layers_receipt,
        "required_checks": checks,
        "failed_required_checks": failed,
        "thresholds": {
            "fp32_reference": FP32_REF_THRESHOLD,
            "bf16_reference": BF16_REF_THRESHOLD,
            "arbitrary_control_must_exceed_bf16": ARBITRARY_CONTROL_MIN_BF16,
            "threshold_role": ("measurement references only; exploratory arms need owner "
                               "approval and fresh preregistration before any real use"),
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
    P.write_receipt_exclusive(args.receipt, receipt)

    summary = {
        "status": status,
        "mode_label": args.mode_label,
        "peak_rss_bytes": peak,
        "anchor_all_match": all(a["match"] for a in anchor_record),
        "failed_required_checks": [f"{c['check']}@L{c['layer']}" for c in failed],
        "layers": {
            str(lr["layer"]): {
                "floor_bf16_max_abs": lr["arms"]["candidate_floor_bf16"]["max_abs_diff"],
                "floor_fp32_max_abs": lr["arms"]["candidate_floor_fp32"]["max_abs_diff"],
                "ceil_bf16_max_abs": lr["arms"]["candidate_ceil_bf16"]["max_abs_diff"],
                "ceil_fp32_max_abs": lr["arms"]["candidate_ceil_fp32"]["max_abs_diff"],
                "noop_bf16_max_abs": lr["arms"]["noop_bf16"]["max_abs_diff"],
                "arbitrary_control_bf16_max_abs": lr["arms"]["arbitrary_d_combined_bf16_mustfail_control"]["max_abs_diff"],
                "d_v_floor_nonidentity": lr["d_v_floor_ceil"]["floor"]["n_nonidentity"],
                "d_v_ceil_nonidentity": lr["d_v_floor_ceil"]["ceil"]["n_nonidentity"],
                "d_mlp_floor_nonidentity": lr["d_mlp_floor_ceil"]["floor"]["n_nonidentity"],
                "d_mlp_ceil_nonidentity": lr["d_mlp_floor_ceil"]["ceil"]["n_nonidentity"],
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
        "status": "PROBE_RUNNING_EXPLORATORY_NOT_FROZEN_GATE_A",
        "disclaimers": DISCLAIMERS,
    }
    try:
        run_probe(args, receipt)
    except Exception as exc:
        receipt["status"] = "PROBE_FAILED_HARD_REQUIRE_EXPLORATORY_NOT_FROZEN_GATE_A"
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        receipt["peak_rss_bytes"] = V.peak_rss_bytes()
        receipt["peak_rss_limit_bytes"] = V.PEAK_RSS_LIMIT_BYTES
        receipt["finished_utc"] = V.utc_now()
        try:
            P.write_receipt_exclusive(args.receipt, receipt)
        except Exception as write_exc:
            log(f"could not write failure receipt to {args.receipt}: {write_exc}")
        log(f"FAILED: {type(exc).__name__}: {exc}")
        raise SystemExit(1) from exc


def fingerprint(receipt: dict) -> dict:
    """Canonical numeric-result fingerprint of one mode receipt."""
    fp: dict = {}
    for lr in receipt["layers"]:
        L = str(lr["layer"])
        for arm_name, arm in lr["arms"].items():
            for field in ("max_abs_diff", "max_rel_diff", "per_passage_max_abs_diff",
                          "per_passage_max_rel_diff"):
                if field in arm:
                    fp[f"L{L}.{arm_name}.{field}"] = arm[field]
        for gauge in ("d_v_arbitrary", "d_mlp_arbitrary"):
            g = lr[gauge]
            fp[f"L{L}.{gauge}.d_min"] = g["d_min"]
            fp[f"L{L}.{gauge}.d_max"] = g["d_max"]
        for gauge in ("d_v_floor_ceil", "d_mlp_floor_ceil"):
            g = lr[gauge]
            for field in ("n_d_lt_1", "n_d_eq_1", "n_d_gt_1",
                          "floor_nonidentity_equals_n_d_lt_1",
                          "ceil_nonidentity_equals_n_d_gt_1"):
                fp[f"L{L}.{gauge}.{field}"] = g[field]
            for variant in ("floor", "ceil"):
                c = g[variant]
                for field in ("n_channels", "n_nonidentity", "n_changed_vs_arbitrary",
                              "n_exponent_clipped_lo", "n_exponent_clipped_hi",
                              "p2_min", "p2_max", "histogram", "exponents"):
                    fp[f"L{L}.{gauge}.{variant}.{field}"] = c[field]
        for variant in ("floor", "ceil"):
            for bc in lr["bitexact_storage_checks"][variant]:
                t = bc["tensor"]
                for field in ("n_elements", "n_elements_changed_by_transform", "n_nan",
                              "n_inf", "n_cast_to_inf_overflow", "n_underflow_to_zero",
                              "n_bit_mismatch", "n_value_mismatch", "max_abs_transformed"):
                    fp[f"L{L}.bitexact.{variant}.{t}.{field}"] = bc[field]
        fp[f"L{L}.required_checks"] = [
            [c["check"], c["layer"], bool(c["passed"])]
            for c in receipt["required_checks"] if c["layer"] == lr["layer"]
        ]
    for a in receipt["layer0_anchor_check"]["anchors"]:
        fp[f"anchor.{a['gauge']}.{a['variant']}"] = [a["expected_nonidentity"],
                                                     a["actual_nonidentity"], a["match"]]
    fp["peak_rss_bytes"] = receipt["peak_rss_bytes"]
    return fp


def run_compare(args) -> None:
    P.MODE_LABEL = "compare"
    started = V.utc_now()
    P.open_log(args.log)
    log("=== THREE-MODE COMPARISON + FINAL RECEIPT (FLOOR/CEIL PROBE) ===")
    log("EXPLORATORY_NOT_FROZEN_GATE_A / NO_PLAN_CHANGE")
    V.log = log

    receipts = [json.loads(p.read_text(encoding="utf-8")) for p in args.compare]
    for r, p in zip(receipts, args.compare):
        V.require(r.get("schema") == PROBE_SCHEMA, f"{p}: unexpected schema")
        V.require(str(r.get("status", "")).startswith("PROBE_COMPLETE"),
                  f"{p}: mode run did not complete (status={r.get('status')})")
    labels = [r["mode"]["mode_label"] for r in receipts]
    V.require(len(set(labels)) == 3, f"mode labels not distinct: {labels}")
    log(f"mode labels: {labels}")

    fresh_hash_record = V.verify_all_hashes()
    for r, p in zip(receipts, args.compare):
        V.require(r["integrity"] == fresh_hash_record,
                  f"{p}: integrity differs from fresh verification")
    V.require(receipts[0]["integrity"] == receipts[1]["integrity"] == receipts[2]["integrity"],
              "integrity differs across modes")
    V.require(receipts[0]["candidate_rule"] == receipts[1]["candidate_rule"] == receipts[2]["candidate_rule"],
              "candidate rule differs across modes")
    V.require(all(r["layer0_anchor_check"]["all_match"] for r in receipts),
              "layer-0 anchor check failed in some mode")
    log("integrity, candidate rule, and layer-0 anchors identical across modes and fresh-verified")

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
    status = ("PROBE_FINAL_WITH_DEVIATIONS_EXPLORATORY_NOT_FROZEN_GATE_A" if deviations
              else "PROBE_FINAL_ALL_CHECKS_PASSED_EXPLORATORY_NOT_FROZEN_GATE_A")

    peaks = {labels[i]: receipts[i]["peak_rss_bytes"] for i in range(3)}
    key_results = {
        str(lr["layer"]): {
            "candidate_floor_bf16_max_abs": lr["arms"]["candidate_floor_bf16"]["max_abs_diff"],
            "candidate_floor_bf16_max_rel": lr["arms"]["candidate_floor_bf16"]["max_rel_diff"],
            "candidate_floor_fp32_max_abs": lr["arms"]["candidate_floor_fp32"]["max_abs_diff"],
            "candidate_floor_fp32_max_rel": lr["arms"]["candidate_floor_fp32"]["max_rel_diff"],
            "candidate_ceil_bf16_max_abs": lr["arms"]["candidate_ceil_bf16"]["max_abs_diff"],
            "candidate_ceil_bf16_max_rel": lr["arms"]["candidate_ceil_bf16"]["max_rel_diff"],
            "candidate_ceil_fp32_max_abs": lr["arms"]["candidate_ceil_fp32"]["max_abs_diff"],
            "candidate_ceil_fp32_max_rel": lr["arms"]["candidate_ceil_fp32"]["max_rel_diff"],
            "noop_bf16_max_abs": lr["arms"]["noop_bf16"]["max_abs_diff"],
            "arbitrary_d_combined_bf16_control_max_abs": lr["arms"]["arbitrary_d_combined_bf16_mustfail_control"]["max_abs_diff"],
            "arbitrary_control_correctly_fails": lr["arms"]["arbitrary_d_combined_bf16_mustfail_control"]["correctly_fails"],
            "d_v_floor_nonidentity": lr["d_v_floor_ceil"]["floor"]["n_nonidentity"],
            "d_v_floor_histogram": lr["d_v_floor_ceil"]["floor"]["histogram"],
            "d_v_ceil_nonidentity": lr["d_v_floor_ceil"]["ceil"]["n_nonidentity"],
            "d_v_ceil_histogram": lr["d_v_floor_ceil"]["ceil"]["histogram"],
            "d_mlp_floor_nonidentity": lr["d_mlp_floor_ceil"]["floor"]["n_nonidentity"],
            "d_mlp_floor_histogram": lr["d_mlp_floor_ceil"]["floor"]["histogram"],
            "d_mlp_ceil_nonidentity": lr["d_mlp_floor_ceil"]["ceil"]["n_nonidentity"],
            "d_mlp_ceil_histogram": lr["d_mlp_floor_ceil"]["ceil"]["histogram"],
            "bitexact_floor_total_bit_mismatches": sum(
                c["n_bit_mismatch"] for c in lr["bitexact_storage_checks"]["floor"]),
            "bitexact_ceil_total_bit_mismatches": sum(
                c["n_bit_mismatch"] for c in lr["bitexact_storage_checks"]["ceil"]),
        }
        for lr in receipts[0]["layers"]
    }

    final = {
        "schema": FINAL_SCHEMA,
        "status": status,
        "probe_type": "EXPLORATORY_COMBINED_FLOOR_CEIL_POWER2_GAUGE_PROBE_LAYERS0_3",
        "disclaimers": DISCLAIMERS,
        "candidate_rule": receipts[0]["candidate_rule"],
        "layer0_anchor_check": receipts[0]["layer0_anchor_check"],
        "source_hashes": source_hashes(fresh_hash_record),
        "integrity": fresh_hash_record,
        "integrity_matches_all_mode_receipts": True,
        "key_results_from_mode": labels[0],
        "key_results": key_results,
        "three_mode_comparison": {
            "mode_labels": labels,
            "method": ("exact equality (==) on every numeric result field: arm metrics "
                       "and per-passage lists, arbitrary d ranges, floor/ceil counts, "
                       "histograms and exponents, bit-exact storage counts, anchor "
                       "matches, required-check outcomes"),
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
            "scripts/probe_power2_floor_ceil_gauges.py",
            "receipts/power2-floor-ceil-probe-layer0-3.json",
            "receipts/power2-floor-ceil-probe-layer0-3.log",
        ],
        "preserved_unchanged": [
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
    P.write_receipt_exclusive(args.receipt, final)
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
        P.close_log()


if __name__ == "__main__":
    main()
