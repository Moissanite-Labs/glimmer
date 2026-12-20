#!/usr/bin/env python3
"""Gate-10 independent advocate check: exploratory combined floor/ceil power-of-two
D_v+D_mlp probe (layers 0 and 3), Muse Glimmer 1.5.

ZERO SHARED CODE with the producer evidence:
  scripts/probe_power2_floor_ceil_gauges.py, scripts/probe_power2_gauges.py,
  scripts/verify_muse_gauges_live.py are read-only inputs here and are NEVER
imported. The only reused code is the advocate's own prior modules
  <TMP>/independent_gateA_audit.py and <TMP>/rescue_layer0.py (written in earlier
  sessions, themselves zero-shared-code with the producer), plus freshly written
  combined-arm, bit-exactness, and three-mode-fingerprint logic in this file.

Checks (per the Gate-10 brief):
 1. Recompute floor=2**clip(floor(log2(d)),-4,4), ceil=2**clip(ceil(log2(d)),-4,4)
    from real layer weights with the advocate's own D_v/D_mlp moment code;
    match layer-0 anchors 108/148 and 12144/7824; report layer-3 counts.
 2. Run COMBINED D_v+D_mlp floor and ceil arms on real layers 0 and 3, all 16
    frozen passages, BF16 and FP32, vs original BF16 and FP32 forwards.
 3. Transformed-element counts, BF16 cast bit-exactness, NaN/Inf/overflow/
    underflow; no-op zero controls; arbitrary-d combined BF16 must-fail > 0.02;
    plus advocate-added must-fail controls (wrong-geometry reciprocal flip;
    literal-round combined arm as a non-vacuity witness).
 4. Inspect producer receipt/script for defects; recompute the three-mode
    fingerprint comparison from the receipt bytes (R7); verify source hashes;
    verify the original-BF16 handoff through layers 1-2 gives layer 3 the frozen
    harness input path (arbitrary-d layer-3 solo arms vs the frozen receipt).
 5. Scope: changed exploratory arm, NOT frozen Gate A, NOT a quality result,
    NOT owner approval.

Read-only w.r.t. the project. Outputs to <TMP> only. No cloud/commit/push/upload.
Run under: python -I -B | python -I -O -B | python -I -B -W error (R4 parity).
No bare asserts on validation paths (require() raises instead; survives -O).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import inspect
import json
import math
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from safetensors import safe_open


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


audit = load_mod("adv_audit", "<TMP>/independent_gateA_audit.py")
r0 = load_mod("adv_r0", "<TMP>/rescue_layer0.py")

from mlx_vlm.models.base import create_attention_mask
from mlx_vlm.models.muse_glimmer.config import TextConfig
from mlx_vlm.models.muse_glimmer.language import DecoderLayer, RMSNormNoScale

ROOT = audit.ROOT
MODEL_DIR = audit.MODEL_DIR
H_ROOT = ROOT / "quant" / "calibration-layers0-3-text"
PRODUCER_RECEIPT = ROOT / "receipts" / "power2-floor-ceil-probe-layer0-3.json"
FROZEN_RECEIPT = ROOT / "receipts" / "gauge-parity-layer0-3.json"
CAL_RECEIPT = ROOT / "receipts" / "calibrate-layers0-3-text.json"
H_TAP_FILES = audit.H_TAP_FILES

HIDDEN, INTER, N_Q, N_KV, HD = 6656, 19968, 32, 2, 128
GQA = N_Q // N_KV
Q_DIM, KV_DIM = N_Q * HD, N_KV * HD
EXP_CLIP = 4  # documented bound, same as earlier rescue POW2_E_MAX
BF16_MUSTFAIL_MIN = 0.02
FP32_REF = 1e-4
BF16_REF = 0.02
TRANSFORMED_KEYS = (
    "self_attn.v_proj.weight", "self_attn.o_proj.weight",
    "mlp.up_proj.weight", "mlp.down_proj.weight",
)


def log(msg):
    print(f"[gate10][rss {audit.peak_rss()/2**30:6.2f} GiB] {msg}", flush=True)


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def sha256_file(path):
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            d.update(chunk)
    return d.hexdigest()


# ---------------------------------------------------------------------------
# fresh gauge-rule code (advocate's own; no producer code)
# ---------------------------------------------------------------------------

def floor_ceil_rule(d_f64):
    """d_floor = 2**clip(floor(log2(d)),-4,4); d_ceil = 2**clip(ceil(log2(d)),-4,4)."""
    require(bool(np.isfinite(d_f64).all()) and bool((d_f64 > 0).all()), "d not finite/positive")
    log2d = np.log2(d_f64)
    out = {"n_d_lt_1": int((d_f64 < 1).sum()), "n_d_eq_1": int((d_f64 == 1).sum()),
           "n_d_gt_1": int((d_f64 > 1).sum())}
    for name, fn in (("floor", np.floor), ("ceil", np.ceil)):
        e_raw = fn(log2d)
        e = np.clip(e_raw, -EXP_CLIP, EXP_CLIP)
        p2 = np.exp2(e)
        vals, counts = np.unique(p2, return_counts=True)
        out[name] = {
            "d_p2_f64": p2, "d_p2_f32": p2.astype(np.float32),
            "exponents": sorted({int(x) for x in e.tolist()}),
            "n_nonidentity": int((p2 != 1.0).sum()),
            "n_exponent_clipped_lo": int((e_raw < -EXP_CLIP).sum()),
            "n_exponent_clipped_hi": int((e_raw > EXP_CLIP).sum()),
            "histogram": {repr(float(v)): int(c) for v, c in zip(vals, counts)},
        }
    return out


def round_rule(d_f64):
    """Literal nearest-round variant (advocate-added non-vacuity witness)."""
    e = np.clip(np.round(np.log2(d_f64)), -EXP_CLIP, EXP_CLIP)
    return np.exp2(e)


def make_combined_transform(dv_f32, dmlp_f32, c_of_col, down_mode, o_sign=1.0):
    """Advocate's own combined D_v+D_mlp transform.
    down_mode: 'recip' (exact reciprocal multiply, powers of two) or 'div'
    (frozen-harness semantics: FP32 division). o_sign=-1 flips the o_proj
    reciprocal (wrong-geometry must-fail control)."""
    o_scale = np.ones(Q_DIM, dtype=np.float32)
    o_scale /= dv_f32[c_of_col]
    if o_sign < 0:
        o_scale = np.ones(Q_DIM, dtype=np.float32)
        o_scale *= dv_f32[c_of_col]
    dn_rec = None if down_mode == "div" else (np.float32(1.0) / dmlp_f32).astype(np.float32)

    def t(rel, arr):
        if rel == "self_attn.v_proj.weight":
            return arr * dv_f32[:, None]
        if rel == "self_attn.o_proj.weight":
            return arr * o_scale[None, :]
        if rel == "mlp.up_proj.weight":
            return arr * dmlp_f32[:, None]
        if rel == "mlp.down_proj.weight":
            if dn_rec is not None:
                return arr * dn_rec[None, :]
            return arr / dmlp_f32[None, :]
        return arr
    return t, o_scale, dn_rec


# ---------------------------------------------------------------------------
# fresh bit-exactness / changed-element checks (advocate's own)
# ---------------------------------------------------------------------------

def bitexact_tensor_check(arr_f32, trans_f32, scale_f32, axis, chunk_rows=128):
    """Advocate's own per-tensor check, row-chunked to bound memory.
    Verifies (a) producer semantics: transformed FP32 values survive the BF16
    cast bit-exactly; (b) stronger: BF16(trans) == BF16(orig)*scale bitwise;
    plus NaN/Inf/overflow/underflow counts and changed-element count."""
    a = np.ascontiguousarray(arr_f32, dtype=np.float32)
    t = np.ascontiguousarray(trans_f32, dtype=np.float32)
    require(a.shape == t.shape, "shape mismatch")
    rows = a.shape[0]
    n = int(a.size)
    acc = {"n_elements": n, "n_elements_changed_by_transform": 0, "n_nan": 0,
           "n_inf": 0, "n_cast_to_inf_overflow": 0, "n_underflow_to_zero": 0,
           "n_bit_mismatch": 0, "n_value_mismatch": 0,
           "n_strong_bf16_eq_orig_times_scale_mismatch": 0,
           "max_abs_transformed": 0.0}
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        ac = np.ascontiguousarray(a[r0:r1])
        tc = np.ascontiguousarray(t[r0:r1])
        af, tf = ac.reshape(-1), tc.reshape(-1)
        acc["n_elements_changed_by_transform"] += int((af != tf).sum())
        acc["n_nan"] += int(np.isnan(tf).sum())
        acc["n_inf"] += int(np.isinf(tf).sum())
        if tf.size:
            acc["max_abs_transformed"] = max(acc["max_abs_transformed"],
                                             float(np.abs(tf).max()))
        bf_t = torch.from_numpy(tc).to(torch.bfloat16)
        back = np.ascontiguousarray(bf_t.to(torch.float32).numpy()).reshape(-1)
        acc["n_cast_to_inf_overflow"] += int((np.isinf(back) & np.isfinite(tf)).sum())
        acc["n_underflow_to_zero"] += int(((tf != 0) & (back == 0)).sum())
        acc["n_bit_mismatch"] += int((tf.view(np.uint32) != back.view(np.uint32)).sum())
        acc["n_value_mismatch"] += int((tf != back).sum())
        # stronger: BF16(trans) == BF16(orig) * scale, bitwise
        bf_o = torch.from_numpy(ac).to(torch.bfloat16)
        orig_bf_f32 = np.ascontiguousarray(bf_o.to(torch.float32).numpy())
        sc = scale_f32.astype(np.float32)
        if axis == 0:
            expected = orig_bf_f32 * sc[r0:r1, None]
        else:
            expected = orig_bf_f32 * sc[None, :]
        expected = np.ascontiguousarray(expected, dtype=np.float32).reshape(-1)
        acc["n_strong_bf16_eq_orig_times_scale_mismatch"] += int(
            (expected.view(np.uint32) != back.view(np.uint32)).sum())
        del ac, tc, bf_t, back, bf_o, orig_bf_f32, expected
    return acc


# ---------------------------------------------------------------------------
# fresh three-mode fingerprint recompute (R7: from receipt bytes)
# ---------------------------------------------------------------------------

def producer_fingerprint(receipt):
    """Replicates the producer's documented fingerprint method exactly, from bytes."""
    fp = {}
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


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    res = {
        "check": "gate10-independent-advocate-floor-ceil-combined-pow2",
        "tag": args.tag,
        "sys_flags": {"isolated": bool(sys.flags.isolated),
                      "optimize": int(sys.flags.optimize),
                      "dont_write_bytecode": bool(sys.flags.dont_write_bytecode),
                      "warnoptions": list(sys.warnoptions)},
        "scope": ("changed exploratory arm; NOT frozen Gate A; NOT a quality result; "
                  "NOT owner approval; thresholds are measurement references only"),
        "zero_shared_code_with_producer": True,
    }

    # ---- 0. hashes: advocate's own verification + producer source-hash recompute ----
    hashes = audit.verify_hashes()
    cal_receipt = json.loads(CAL_RECEIPT.read_bytes().decode("utf-8"))
    # layer-3 H taps too (advocate's own check; audit.verify_hashes covers layer 0 only)
    h_shas = {"0": {}, "3": {}}
    for L in (0, 3):
        entry = next(l for l in cal_receipt["layers"] if l["layer"] == L)
        for tap, e in entry["taps"].items():
            p = H_ROOT / f"layer{L}" / e["verification"]["path"]
            actual = sha256_file(p)
            require(actual == e["verification"]["sha256"], f"H sha mismatch L{L} {tap}")
            h_shas[str(L)][tap] = actual
    res["hash_verification"] = {
        "advocate_verify_hashes_passed": True,
        "h_shas_layers_0_3": h_shas,
        "prereg_sha256": hashes["prereg_sha256"],
        "tokenizer_sha256": hashes["tokenizer_sha256"],
        "calibration_sha256": hashes["calibration_sha256"],
        "calibrate_receipt_sha256": hashes["calibrate_receipt_sha256"],
    }
    prod = json.loads(PRODUCER_RECEIPT.read_bytes().decode("utf-8"))
    src_recompute = {
        "floor_ceil_probe_script_sha256": sha256_file(ROOT / "scripts" / "probe_power2_floor_ceil_gauges.py"),
        "preserved_nearest_rule_probe_sha256": sha256_file(ROOT / "scripts" / "probe_power2_gauges.py"),
        "frozen_harness_sha256": sha256_file(ROOT / "scripts" / "verify_muse_gauges_live.py"),
        "prereg_sha256": sha256_file(ROOT / "prereg_muse_glimmer_15_m1max.json"),
    }
    res["producer_source_hashes_recomputed"] = src_recompute
    res["producer_source_hashes_match_receipt"] = (src_recompute == prod["source_hashes"])
    require(res["producer_source_hashes_match_receipt"], "producer source hashes mismatch")
    log("hashes verified (advocate + producer source hashes recomputed from bytes)")

    # ---- 1. data + inputs (advocate's own code) ----
    rows, all_ids = audit.load_passages()
    config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    text_json = config["text_config"]
    kwargs = {k: v for k, v in text_json.items()
              if k in inspect.signature(TextConfig).parameters}
    text_config = TextConfig(**kwargs)
    locs, prefixes = {}, {}
    for L in range(4):
        locs[L], prefixes[L] = r0.locate_layer(L)
    embed_shard = None
    for shard in sorted(MODEL_DIR.glob("model-*.safetensors")):
        with safe_open(shard, framework="pt") as h:
            if audit.EMBED_KEY in h.keys():
                embed_shard = shard
                break
    embed_rows_np, unique_ids, embed_sha = audit.load_embed_rows(
        embed_shard, all_ids, hashes["embed_full_key_sha256_expected"])
    res["hash_verification"]["embed_full_key_sha256"] = embed_sha
    # producer receipt integrity: embed key hash field
    prod_integrity = prod["modes"]["I-B"]["integrity"]
    res["producer_integrity_embed_matches"] = (
        embed_sha == prod_integrity["embed_full_key_sha256_from_receipt"])
    res["producer_integrity_prereg_matches"] = (
        hashes["prereg_sha256"] == prod_integrity["prereg_sha256"])
    res["producer_integrity_h_hashes_match"] = (h_shas == prod_integrity["h_hashes"])
    require(res["producer_integrity_embed_matches"], "embed sha vs producer integrity")
    require(res["producer_integrity_h_hashes_match"], "H shas vs producer integrity")

    embed_norm = RMSNormNoScale(text_config.rms_norm_eps)
    pos_of = {t: i for i, t in enumerate(unique_ids)}
    erm = mx.array(embed_rows_np).astype(mx.bfloat16)
    mx.eval(erm)
    del embed_rows_np
    inputs = []
    for ids in all_ids:
        inputs.append(embed_norm(erm[mx.array([pos_of[i] for i in ids])[None, :]]))
    mx.eval(*inputs)
    del erm, embed_norm
    gc.collect(); mx.clear_cache()
    log("layer-0 inputs ready (16 passages)")

    # ---- helpers: streaming, module load, forward (advocate's own) ----
    def stream_for(L):
        return r0.make_streamer(locs[L], prefixes[L])

    def load_arm(module, L, transform, dtype):
        mw = {}
        for rel, arr in stream_for(L)():
            if transform is not None:
                arr = transform(rel, arr)
            mw[rel] = (audit.np_f32_to_mlx_bf16(arr) if dtype == "bf16"
                       else mx.array(np.ascontiguousarray(arr, dtype=np.float32)))
            del arr
        mx.eval(*mw.values())
        module.load_weights(mw, strict=True)
        del mw
        mx.clear_cache()

    def run_forward(module, L, inputs_list, dtype):
        sliding = (L != 3)
        outs = []
        for h in inputs_list:
            h_in = h.astype(mx.float32) if dtype == "fp32" else h
            mask = (create_attention_mask(h_in, None, window_size=2048) if sliding
                    else create_attention_mask(h_in, None))
            o = module(h_in, mask=mask, cache=None)
            mx.eval(o)
            outs.append(np.array(o.astype(mx.float32)))
        return outs

    def max_abs_per(ref, out):
        return [float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
                for a, b in zip(ref, out)]

    def rel_per(ref, out):
        r = []
        for a, b in zip(ref, out):
            af = a.astype(np.float64)
            num = float(np.abs(af - b.astype(np.float64)).max())
            r.append(num / max(float(np.abs(af).max()), 1e-30))
        return r

    arms = {}

    def run_arm(name, module, L, inputs_list, transform, dtype, refs):
        load_arm(module, L, transform, dtype)
        outs = run_forward(module, L, inputs_list, dtype)
        entry = {"dtype": dtype, "comparisons": {}}
        for ref_name, ref_out, threshold in refs:
            per = max_abs_per(ref_out, outs)
            entry["comparisons"][ref_name] = {
                "per_passage_max_abs_diff": per, "max_abs_diff": max(per),
                "max_rel_diff": max(rel_per(ref_out, outs)),
                "threshold": threshold,
                "passed": (max(per) <= threshold) if threshold is not None else None,
            }
        entry["outs"] = outs
        arms[name] = entry
        log(f"{name} ({dtype}, L{L}): " + "; ".join(
            f"vs {rn}: {entry['comparisons'][rn]['max_abs_diff']:.6e}" for rn, _, _ in refs))
        gc.collect(); mx.clear_cache()

    # ---- 2. layer-0 params (advocate's own moment code) ----
    w0 = {}
    for rel, arr in stream_for(0)():
        w0[rel] = arr
    dv0 = audit.compute_dv(w0["self_attn.v_proj.weight"], w0["self_attn.o_proj.weight"])
    dmlp0 = r0.compute_dmlp(w0["mlp.up_proj.weight"], w0["mlp.down_proj.weight"])
    fc0_v = floor_ceil_rule(dv0["d_f64"])
    fc0_m = floor_ceil_rule(dmlp0["d_f64"])
    round0_v = round_rule(dv0["d_f64"])
    round0_m = round_rule(dmlp0["d_f64"])
    c_of_col0 = dv0["c_of_col"]
    res["layer0"] = {
        "d_v_arbitrary": {"d_min": dv0["d_min"], "d_max": dv0["d_max"]},
        "d_mlp_arbitrary": {"d_min": dmlp0["d_min"], "d_max": dmlp0["d_max"]},
        "d_v_floor_ceil": {k: (v if k not in ("floor", "ceil") else
                               {kk: vv for kk, vv in v.items() if kk not in ("d_p2_f64", "d_p2_f32")})
                              for k, v in fc0_v.items()},
        "d_mlp_floor_ceil": {k: (v if k not in ("floor", "ceil") else
                                 {kk: vv for kk, vv in v.items() if kk not in ("d_p2_f64", "d_p2_f32")})
                             for k, v in fc0_m.items()},
        "round_nonidentity": {"d_v": int((round0_v != 1.0).sum()),
                              "d_mlp": int((round0_m != 1.0).sum())},
    }
    log(f"L0 counts: d_v floor {fc0_v['floor']['n_nonidentity']}/256 ceil "
        f"{fc0_v['ceil']['n_nonidentity']}/256; d_mlp floor {fc0_m['floor']['n_nonidentity']}/19968 "
        f"ceil {fc0_m['ceil']['n_nonidentity']}/19968; round d_v {int((round0_v!=1).sum())} "
        f"d_mlp {int((round0_m!=1).sum())}")
    # anchor check (advocate's own anchors from prior sessions)
    anchors = {("d_v", "floor"): 108, ("d_v", "ceil"): 148,
               ("d_mlp", "floor"): 12144, ("d_mlp", "ceil"): 7824}
    anchor_res = []
    for (g, v), exp in anchors.items():
        conv = fc0_v if g == "d_v" else fc0_m
        act = conv[v]["n_nonidentity"]
        anchor_res.append({"gauge": g, "variant": v, "expected": exp, "actual": act,
                           "match": act == exp})
        require(act == exp, f"layer-0 anchor mismatch {g}/{v}: {act} != {exp}")
    res["layer0"]["anchor_check"] = anchor_res
    log("layer-0 anchors matched: 108/148, 12144/7824")
    del w0  # free the FP32 param dict before any module is resident; arms stream from disk
    gc.collect()

    # ---- 3. layer-0 module: refs, controls, combined arms, bitexact ----
    module = DecoderLayer(text_config, 0)
    require(module.is_sliding and module.self_attn.use_rope, "L0 flags")
    load_arm(module, 0, None, "bf16")
    orig_bf16_0 = run_forward(module, 0, inputs, "bf16")
    arms["orig_bf16_L0"] = {"outs": orig_bf16_0, "comparisons": {}}
    load_arm(module, 0, None, "fp32")
    orig_fp32_0 = run_forward(module, 0, inputs, "fp32")
    arms["orig_fp32_L0"] = {"outs": orig_fp32_0, "comparisons": {}}
    log("L0 references done")

    refs_bf16 = [("orig_bf16", orig_bf16_0, None)]
    refs_fp32 = [("orig_fp32", orig_fp32_0, None)]
    run_arm("noop_bf16_L0", module, 0, inputs, None, "bf16", refs_bf16)
    require(arms["noop_bf16_L0"]["comparisons"]["orig_bf16"]["max_abs_diff"] == 0.0,
            "L0 noop bf16 not exactly zero")
    run_arm("noop_fp32_L0", module, 0, inputs, None, "fp32", refs_fp32)
    require(arms["noop_fp32_L0"]["comparisons"]["orig_fp32"]["max_abs_diff"] == 0.0,
            "L0 noop fp32 not exactly zero")

    # combined floor/ceil arms (advocate's own transforms)
    tr_floor, o_scale_f, dn_rec_f = make_combined_transform(
        fc0_v["floor"]["d_p2_f32"], fc0_m["floor"]["d_p2_f32"], c_of_col0, "recip")
    tr_ceil, o_scale_c, dn_rec_c = make_combined_transform(
        fc0_v["ceil"]["d_p2_f32"], fc0_m["ceil"]["d_p2_f32"], c_of_col0, "recip")
    run_arm("comb_floor_bf16_L0", module, 0, inputs, tr_floor, "bf16",
            [("orig_bf16", orig_bf16_0, BF16_REF)])
    run_arm("comb_floor_fp32_L0", module, 0, inputs, tr_floor, "fp32",
            [("orig_fp32", orig_fp32_0, FP32_REF)])
    run_arm("comb_ceil_bf16_L0", module, 0, inputs, tr_ceil, "bf16",
            [("orig_bf16", orig_bf16_0, BF16_REF)])
    run_arm("comb_ceil_fp32_L0", module, 0, inputs, tr_ceil, "fp32",
            [("orig_fp32", orig_fp32_0, FP32_REF)])
    # arbitrary-d combined must-fail control (frozen-harness div semantics)
    tr_arb, _, _ = make_combined_transform(dv0["d_f32"], dmlp0["d_f32"], c_of_col0, "div")
    run_arm("arb_combined_bf16_mustfail_L0", module, 0, inputs, tr_arb, "bf16",
            [("orig_bf16", orig_bf16_0, None)])
    arb0 = arms["arb_combined_bf16_mustfail_L0"]["comparisons"]["orig_bf16"]["max_abs_diff"]
    require(arb0 > BF16_MUSTFAIL_MIN, f"L0 arbitrary control {arb0} <= {BF16_MUSTFAIL_MIN}")
    # wrong-geometry must-fail control: o_proj columns scaled by +d instead of 1/d
    tr_wrong, _, _ = make_combined_transform(fc0_v["floor"]["d_p2_f32"],
                                             fc0_m["floor"]["d_p2_f32"], c_of_col0,
                                             "recip", o_sign=-1.0)
    run_arm("wronggeom_floor_bf16_mustfail_L0", module, 0, inputs, tr_wrong, "bf16",
            [("orig_bf16", orig_bf16_0, None)])
    wrong0 = arms["wronggeom_floor_bf16_mustfail_L0"]["comparisons"]["orig_bf16"]["max_abs_diff"]
    require(wrong0 > BF16_MUSTFAIL_MIN, f"L0 wrong-geometry control {wrong0} <= min")
    # literal-round combined arm (advocate-added non-vacuity witness)
    tr_round, _, _ = make_combined_transform(round0_v.astype(np.float32),
                                             round0_m.astype(np.float32), c_of_col0, "recip")
    run_arm("round_combined_bf16_L0", module, 0, inputs, tr_round, "bf16", refs_bf16)

    # bitexact + changed-element checks, layer 0 (advocate's own)
    def bitexact_pass(L, transform, dv_f32, dmlp_f32, o_scale, dn_rec, tag):
        out = {}
        for rel, arr in stream_for(L)():
            if rel not in TRANSFORMED_KEYS:
                del arr
                continue
            trans = transform(rel, arr)
            if rel == "self_attn.v_proj.weight":
                scale, axis = dv_f32, 0
            elif rel == "self_attn.o_proj.weight":
                scale, axis = o_scale, 1
            elif rel == "mlp.up_proj.weight":
                scale, axis = dmlp_f32, 0
            else:
                scale, axis = (dn_rec if dn_rec is not None else
                               (np.float32(1.0) / dmlp_f32).astype(np.float32)), 1
            rec = bitexact_tensor_check(arr, trans, scale, axis)
            out[rel] = rec
            del arr, trans
            gc.collect()
        require(set(out) == set(TRANSFORMED_KEYS), f"bitexact tensors {tag}")
        return out

    bitexact0 = {
        "floor": bitexact_pass(0, tr_floor, fc0_v["floor"]["d_p2_f32"],
                               fc0_m["floor"]["d_p2_f32"], o_scale_f, dn_rec_f, "L0 floor"),
        "ceil": bitexact_pass(0, tr_ceil, fc0_v["ceil"]["d_p2_f32"],
                             fc0_m["ceil"]["d_p2_f32"], o_scale_c, dn_rec_c, "L0 ceil"),
    }
    for variant in ("floor", "ceil"):
        tot = {k: sum(c[k] for c in bitexact0[variant].values()) for k in
               ("n_elements_changed_by_transform", "n_bit_mismatch", "n_nan", "n_inf",
                "n_cast_to_inf_overflow", "n_underflow_to_zero", "n_value_mismatch",
                "n_strong_bf16_eq_orig_times_scale_mismatch")}
        res["layer0"][f"bitexact_{variant}_totals"] = tot
        log(f"L0 bitexact {variant} totals: {tot}")
        require(tot["n_bit_mismatch"] == 0 and tot["n_nan"] == 0 and tot["n_inf"] == 0
                and tot["n_cast_to_inf_overflow"] == 0 and tot["n_underflow_to_zero"] == 0
                and tot["n_strong_bf16_eq_orig_times_scale_mismatch"] == 0,
                f"L0 bitexact {variant} failure")
    res["layer0"]["bitexact"] = bitexact0
    # keep orig_bf16_0 for handoff
    next_inputs = [mx.array(o).astype(mx.bfloat16) for o in orig_bf16_0]
    mx.eval(*next_inputs)
    del module
    gc.collect(); mx.clear_cache()
    log("L0 arms + bitexact done; module released")

    # ---- 4. original-BF16 handoff through layers 1-2 (advocate's own) ----
    hidden = next_inputs
    for L in (1, 2):
        m = DecoderLayer(text_config, L)
        require(m.is_sliding and m.self_attn.use_rope, f"L{L} flags")
        load_arm(m, L, None, "bf16")
        outs = run_forward(m, L, hidden, "bf16")
        hidden = [mx.array(o).astype(mx.bfloat16) for o in outs]
        mx.eval(*hidden)
        del m, outs
        gc.collect(); mx.clear_cache()
        log(f"handoff layer {L} done (original BF16, untransformed)")
    l3_inputs = hidden

    # ---- 5. layer-3 params (advocate's own moment code) ----
    w3 = {}
    for rel, arr in stream_for(3)():
        w3[rel] = arr
    dv3 = audit.compute_dv(w3["self_attn.v_proj.weight"], w3["self_attn.o_proj.weight"])
    dmlp3 = r0.compute_dmlp(w3["mlp.up_proj.weight"], w3["mlp.down_proj.weight"])
    fc3_v = floor_ceil_rule(dv3["d_f64"])
    fc3_m = floor_ceil_rule(dmlp3["d_f64"])
    c_of_col3 = dv3["c_of_col"]
    res["layer3"] = {
        "d_v_arbitrary": {"d_min": dv3["d_min"], "d_max": dv3["d_max"]},
        "d_mlp_arbitrary": {"d_min": dmlp3["d_min"], "d_max": dmlp3["d_max"]},
        "d_v_floor_ceil": {k: (v if k not in ("floor", "ceil") else
                               {kk: vv for kk, vv in v.items() if kk not in ("d_p2_f64", "d_p2_f32")})
                              for k, v in fc3_v.items()},
        "d_mlp_floor_ceil": {k: (v if k not in ("floor", "ceil") else
                                 {kk: vv for kk, vv in v.items() if kk not in ("d_p2_f64", "d_p2_f32")})
                             for k, v in fc3_m.items()},
    }
    log(f"L3 counts: d_v floor {fc3_v['floor']['n_nonidentity']}/256 ceil "
        f"{fc3_v['ceil']['n_nonidentity']}/256; d_mlp floor {fc3_m['floor']['n_nonidentity']}/19968 "
        f"ceil {fc3_m['ceil']['n_nonidentity']}/19968")
    del w3  # free the FP32 param dict before the layer-3 module is resident
    gc.collect()

    # ---- 6. layer-3 module: refs, arms, input-path proof vs frozen receipt ----
    module3 = DecoderLayer(text_config, 3)
    require((not module3.is_sliding) and (not module3.self_attn.use_rope), "L3 flags")
    load_arm(module3, 3, None, "bf16")
    orig_bf16_3 = run_forward(module3, 3, l3_inputs, "bf16")
    arms["orig_bf16_L3"] = {"outs": orig_bf16_3, "comparisons": {}}
    load_arm(module3, 3, None, "fp32")
    orig_fp32_3 = run_forward(module3, 3, l3_inputs, "fp32")
    arms["orig_fp32_L3"] = {"outs": orig_fp32_3, "comparisons": {}}
    log("L3 references done (inputs via advocate handoff through layers 0-2)")

    refs3_bf16 = [("orig_bf16", orig_bf16_3, None)]
    refs3_fp32 = [("orig_fp32", orig_fp32_3, None)]
    run_arm("noop_bf16_L3", module3, 3, l3_inputs, None, "bf16", refs3_bf16)
    require(arms["noop_bf16_L3"]["comparisons"]["orig_bf16"]["max_abs_diff"] == 0.0,
            "L3 noop bf16 not exactly zero")
    run_arm("noop_fp32_L3", module3, 3, l3_inputs, None, "fp32", refs3_fp32)
    require(arms["noop_fp32_L3"]["comparisons"]["orig_fp32"]["max_abs_diff"] == 0.0,
            "L3 noop fp32 not exactly zero")

    tr3_floor, o3_f, dn3_f = make_combined_transform(
        fc3_v["floor"]["d_p2_f32"], fc3_m["floor"]["d_p2_f32"], c_of_col3, "recip")
    tr3_ceil, o3_c, dn3_c = make_combined_transform(
        fc3_v["ceil"]["d_p2_f32"], fc3_m["ceil"]["d_p2_f32"], c_of_col3, "recip")
    run_arm("comb_floor_bf16_L3", module3, 3, l3_inputs, tr3_floor, "bf16",
            [("orig_bf16", orig_bf16_3, BF16_REF)])
    run_arm("comb_floor_fp32_L3", module3, 3, l3_inputs, tr3_floor, "fp32",
            [("orig_fp32", orig_fp32_3, FP32_REF)])
    run_arm("comb_ceil_bf16_L3", module3, 3, l3_inputs, tr3_ceil, "bf16",
            [("orig_bf16", orig_bf16_3, BF16_REF)])
    run_arm("comb_ceil_fp32_L3", module3, 3, l3_inputs, tr3_ceil, "fp32",
            [("orig_fp32", orig_fp32_3, FP32_REF)])
    tr3_arb, _, _ = make_combined_transform(dv3["d_f32"], dmlp3["d_f32"], c_of_col3, "div")
    run_arm("arb_combined_bf16_mustfail_L3", module3, 3, l3_inputs, tr3_arb, "bf16",
            [("orig_bf16", orig_bf16_3, None)])
    arb3 = arms["arb_combined_bf16_mustfail_L3"]["comparisons"]["orig_bf16"]["max_abs_diff"]
    require(arb3 > BF16_MUSTFAIL_MIN, f"L3 arbitrary control {arb3} <= min")

    # input-path proof: arbitrary-d solo arms on layer 3 vs the FROZEN receipt
    frozen = json.loads(FROZEN_RECEIPT.read_bytes().decode("utf-8"))
    fr3 = next(l for l in frozen["layers"] if l["layer"] == 3)
    tr_dv_only, _, _ = make_combined_transform(dv3["d_f32"], np.ones(INTER, dtype=np.float32),
                                               c_of_col3, "div")
    # NOTE: d_mlp=1 makes the D_mlp part identity, so this is D_v-only
    run_arm("arb_dv_only_bf16_L3", module3, 3, l3_inputs, tr_dv_only, "bf16", refs3_bf16)
    tr_dmlp_only, _, _ = make_combined_transform(np.ones(KV_DIM, dtype=np.float32),
                                                 dmlp3["d_f32"], c_of_col3, "div")
    run_arm("arb_dmlp_only_bf16_L3", module3, 3, l3_inputs, tr_dmlp_only, "bf16", refs3_bf16)
    path_proof = {}
    for my_name, fr_key in (("arb_dv_only_bf16_L3", "d_v_only"),
                            ("arb_dmlp_only_bf16_L3", "d_mlp_only")):
        mine = arms[my_name]["comparisons"]["orig_bf16"]["per_passage_max_abs_diff"]
        theirs = fr3["bf16_arms"][fr_key]["per_passage_max_abs_diff"]
        path_proof[my_name] = {
            "match_frozen_receipt_exact": all(a == b for a, b in zip(mine, theirs)),
            "max_delta": max(abs(a - b) for a, b in zip(mine, theirs)),
            "my_max": max(mine), "frozen_receipt_max": max(theirs),
        }
        require(path_proof[my_name]["match_frozen_receipt_exact"],
                f"L3 input path proof failed for {my_name}")
    res["layer3_input_path_proof_vs_frozen_receipt"] = path_proof
    log(f"L3 input-path proof vs frozen receipt: {path_proof}")

    bitexact3 = {
        "floor": bitexact_pass(3, tr3_floor, fc3_v["floor"]["d_p2_f32"],
                               fc3_m["floor"]["d_p2_f32"], o3_f, dn3_f, "L3 floor"),
        "ceil": bitexact_pass(3, tr3_ceil, fc3_v["ceil"]["d_p2_f32"],
                              fc3_m["ceil"]["d_p2_f32"], o3_c, dn3_c, "L3 ceil"),
    }
    res["layer3"]["bitexact"] = bitexact3
    for variant in ("floor", "ceil"):
        tot = {k: sum(c[k] for c in bitexact3[variant].values()) for k in
               ("n_elements_changed_by_transform", "n_bit_mismatch", "n_nan", "n_inf",
                "n_cast_to_inf_overflow", "n_underflow_to_zero", "n_value_mismatch",
                "n_strong_bf16_eq_orig_times_scale_mismatch")}
        res["layer3"][f"bitexact_{variant}_totals"] = tot
        log(f"L3 bitexact {variant} totals: {tot}")
        require(tot["n_bit_mismatch"] == 0 and tot["n_nan"] == 0 and tot["n_inf"] == 0
                and tot["n_cast_to_inf_overflow"] == 0 and tot["n_underflow_to_zero"] == 0
                and tot["n_strong_bf16_eq_orig_times_scale_mismatch"] == 0,
                f"L3 bitexact {variant} failure")
    del module3
    gc.collect(); mx.clear_cache()

    # ---- 7. compare arms to producer receipt per-passage arrays ----
    prod_mode = prod["modes"]["I-B"]
    name_map = {
        ("comb_floor_bf16_L0", 0): "candidate_floor_bf16",
        ("comb_floor_fp32_L0", 0): "candidate_floor_fp32",
        ("comb_ceil_bf16_L0", 0): "candidate_ceil_bf16",
        ("comb_ceil_fp32_L0", 0): "candidate_ceil_fp32",
        ("noop_bf16_L0", 0): "noop_bf16",
        ("arb_combined_bf16_mustfail_L0", 0): "arbitrary_d_combined_bf16_mustfail_control",
        ("comb_floor_bf16_L3", 3): "candidate_floor_bf16",
        ("comb_floor_fp32_L3", 3): "candidate_floor_fp32",
        ("comb_ceil_bf16_L3", 3): "candidate_ceil_bf16",
        ("comb_ceil_fp32_L3", 3): "candidate_ceil_fp32",
        ("noop_bf16_L3", 3): "noop_bf16",
        ("arb_combined_bf16_mustfail_L3", 3): "arbitrary_d_combined_bf16_mustfail_control",
    }
    prod_layers = {lr["layer"]: lr for lr in prod_mode["layers"]}
    comparisons = {}
    for (my_name, L), prod_name in name_map.items():
        mine = arms[my_name]["comparisons"][
            "orig_bf16" if "bf16" in my_name else "orig_fp32"]["per_passage_max_abs_diff"]
        theirs = prod_layers[L]["arms"][prod_name]["per_passage_max_abs_diff"]
        comparisons[my_name] = {
            "producer_arm": prod_name, "layer": L,
            "match_exact": all(a == b for a, b in zip(mine, theirs)),
            "max_delta": max(abs(a - b) for a, b in zip(mine, theirs)),
            "my_max": max(mine), "producer_max": max(theirs),
        }
    res["arm_comparisons_vs_producer_receipt"] = comparisons
    all_match = all(c["match_exact"] for c in comparisons.values())
    res["all_arm_comparisons_match_producer"] = all_match
    log(f"arm comparisons vs producer receipt: all_match={all_match}")
    for k, v in comparisons.items():
        log(f"  {k}: match={v['match_exact']} my_max={v['my_max']:.6e} "
            f"producer_max={v['producer_max']:.6e} delta={v['max_delta']:.3e}")

    # count comparisons vs producer receipt
    count_comp = {}
    for L, fc_v, fc_m, key in ((0, fc0_v, fc0_m, "layer0"), (3, fc3_v, fc3_m, "layer3")):
        pl = prod_layers[L]
        count_comp[key] = {
            "d_v_floor": {"mine": fc_v["floor"]["n_nonidentity"],
                          "producer": pl["d_v_floor_ceil"]["floor"]["n_nonidentity"]},
            "d_v_ceil": {"mine": fc_v["ceil"]["n_nonidentity"],
                         "producer": pl["d_v_floor_ceil"]["ceil"]["n_nonidentity"]},
            "d_mlp_floor": {"mine": fc_m["floor"]["n_nonidentity"],
                            "producer": pl["d_mlp_floor_ceil"]["floor"]["n_nonidentity"]},
            "d_mlp_ceil": {"mine": fc_m["ceil"]["n_nonidentity"],
                           "producer": pl["d_mlp_floor_ceil"]["ceil"]["n_nonidentity"]},
            "d_v_n_d_lt1_eq1_gt1_mine": [fc_v["n_d_lt_1"], fc_v["n_d_eq_1"], fc_v["n_d_gt_1"]],
            "d_v_n_d_lt1_eq1_gt1_producer": [pl["d_v_floor_ceil"]["n_d_lt_1"],
                                             pl["d_v_floor_ceil"]["n_d_eq_1"],
                                             pl["d_v_floor_ceil"]["n_d_gt_1"]],
            "d_mlp_n_d_lt1_eq1_gt1_mine": [fc_m["n_d_lt_1"], fc_m["n_d_eq_1"], fc_m["n_d_gt_1"]],
            "d_mlp_n_d_lt1_eq1_gt1_producer": [pl["d_mlp_floor_ceil"]["n_d_lt_1"],
                                               pl["d_mlp_floor_ceil"]["n_d_eq_1"],
                                               pl["d_mlp_floor_ceil"]["n_d_gt_1"]],
        }
        for g in ("d_v", "d_mlp"):
            for v in ("floor", "ceil"):
                m = count_comp[key][f"{g}_{v}"]["mine"]
                p = count_comp[key][f"{g}_{v}"]["producer"]
                count_comp[key][f"{g}_{v}"]["match"] = (m == p)
                require(m == p, f"count mismatch {key} {g} {v}: {m} vs {p}")
        # bitexact changed-element totals vs producer
        for variant in ("floor", "ceil"):
            mine_tot = res[key][f"bitexact_{variant}_totals"]["n_elements_changed_by_transform"]
            prod_tot = sum(c["n_elements_changed_by_transform"]
                           for c in pl["bitexact_storage_checks"][variant])
            count_comp[key][f"bitexact_changed_{variant}"] = {
                "mine": mine_tot, "producer": prod_tot, "match": mine_tot == prod_tot}
            require(mine_tot == prod_tot,
                    f"changed-element mismatch {key} {variant}: {mine_tot} vs {prod_tot}")
            prod_bit = sum(c["n_bit_mismatch"] for c in pl["bitexact_storage_checks"][variant])
            count_comp[key][f"bitexact_bit_mismatch_{variant}"] = {
                "mine": res[key][f"bitexact_{variant}_totals"]["n_bit_mismatch"],
                "producer": prod_bit}
    res["count_comparisons_vs_producer"] = count_comp
    log(f"count comparisons vs producer: {json.dumps(count_comp, default=str)[:400]}")

    # ---- 8. three-mode fingerprint recompute from receipt bytes (R7) ----
    modes = prod["modes"]
    labels = list(modes.keys())
    require(len(set(labels)) == 3, "mode labels not distinct")
    fps = {lbl: producer_fingerprint(m) for lbl, m in modes.items()}
    keys = sorted(set().union(*[set(fp) for fp in fps.values()]))
    mismatches = []
    for k in keys:
        vals = [fps[lbl].get(k, "<missing>") for lbl in labels]
        if not (vals[0] == vals[1] == vals[2]):
            mismatches.append({"field": k, "values": dict(zip(labels, vals))})
    measurement_mismatches = [m for m in mismatches if m["field"] != "peak_rss_bytes"]
    tm = prod["three_mode_comparison"]
    res["three_mode_recompute"] = {
        "mode_labels": labels,
        "my_compared_field_count": len(keys),
        "producer_declared_count": tm["compared_field_count"],
        "count_matches": len(keys) == tm["compared_field_count"],
        "my_mismatch_fields": [m["field"] for m in mismatches],
        "producer_declared_mismatch_fields": [m["field"] for m in tm["mismatches"]],
        "my_measurement_mismatches": [m["field"] for m in measurement_mismatches],
        "producer_measurement_fields_match": tm["measurement_fields_match"],
        "producer_all_fields_match": tm["all_fields_match"],
        "my_measurement_fields_match": (len(measurement_mismatches) == 0),
        "mode_statuses": {lbl: modes[lbl]["status"] for lbl in labels},
        "mode_started_utc": {lbl: modes[lbl]["started_utc"] for lbl in labels},
        "mode_peak_rss": {lbl: modes[lbl]["peak_rss_bytes"] for lbl in labels},
        "integrity_equal_across_modes": (modes[labels[0]]["integrity"] ==
                                         modes[labels[1]]["integrity"] ==
                                         modes[labels[2]]["integrity"]),
    }
    require(res["three_mode_recompute"]["count_matches"], "fingerprint count mismatch")
    require(res["three_mode_recompute"]["my_mismatch_fields"] == ["peak_rss_bytes"],
            f"unexpected mismatch fields: {res['three_mode_recompute']['my_mismatch_fields']}")
    require(res["three_mode_recompute"]["integrity_equal_across_modes"], "integrity differs")
    log(f"three-mode recompute: {len(keys)} fields, mismatches="
        f"{res['three_mode_recompute']['my_mismatch_fields']}")

    # ---- 9. producer receipt inspection findings (advocate's notes) ----
    res["producer_receipt_inspection"] = {
        "status": prod["status"],
        "disclaimers_present": bool(prod.get("disclaimers")),
        "thresholds_role": prod.get("thresholds", {}).get("threshold_role"),
        "held_out_data_read_declared": prod.get("held_out_data_read"),
        "max_resident_decoder_layers": prod.get("max_resident_decoder_layers"),
        "notes": [
            "producer imports frozen harness + preserved probe (shared code); "
            "advocate run is the zero-shared-code reproduction",
            "probe-mode receipt hardcodes peak_rss_below_limit=True (enforced "
            "fail-closed by check_peak; compare mode computes it)",
            "compared_field_count 299 includes peak_rss_bytes; measurement fields "
            "= 298, all match; only informational peak_rss_bytes differs",
            "producer bitexact check verifies transformed FP32 values are "
            "BF16-representable (cast round-trip); advocate adds the stronger "
            "BF16(trans)==BF16(orig)*scale bitwise check",
        ],
    }

    # ---- 10. wrap up ----
    for name in arms:
        arms[name].pop("outs", None)
    res["arms"] = {k: {kk: vv for kk, vv in v.items() if kk != "outs"}
                   for k, v in arms.items()}
    res["peak_rss_bytes"] = audit.peak_rss()
    res["mlx_peak_memory_bytes"] = int(mx.get_peak_memory())
    res["all_checks_passed"] = bool(all_match)
    Path(args.out).write_text(json.dumps(res, indent=2, sort_keys=True, default=str) + "\n",
                              encoding="utf-8")
    log(f"wrote {args.out}; peak RSS {audit.peak_rss()/2**30:.3f} GiB; "
        f"all arm comparisons match producer: {all_match}")
    print("=== GATE10 ADVOCATE SUMMARY ===")
    print(json.dumps({
        "tag": args.tag,
        "all_arm_comparisons_match_producer": all_match,
        "layer0_counts": {k: v for k, v in res["layer0"].items() if "floor_ceil" in k},
        "layer3_counts": {k: v for k, v in res["layer3"].items() if "floor_ceil" in k},
        "three_mode_recompute": res["three_mode_recompute"],
        "peak_rss_bytes": res["peak_rss_bytes"],
    }, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
