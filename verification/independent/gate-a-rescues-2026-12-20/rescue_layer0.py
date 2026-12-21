#!/usr/bin/env python3
"""Follow-up rescue tests, PART A (layer 0), read-only, <TMP> only.

(1) D_mlp power-of-two floor/ceil/round variants, BF16 arms, all 16 passages,
    nonidentity counts + BF16 application exactness + bit-exactness.
(2) FP16 storage arms: orig-vs-gauged both cast to FP16 (isolates gauge rounding
    from the exact BF16->FP16 source conversion); layer-0 G1-input, D_v, D_mlp,
    all-combined (no U128); no-op FP16 control; 0.02 threshold on FP16-vs-FP16;
    original-BF16-vs-gauged-FP16 reported separately as transition metric.
(3) Per-channel exact power-of-two G1 storage search: for s=2^k, does a BF16
    w_new exist with stock FP32 runtime fl32(1+w_new) == FP32(gamma/s), with
    W*s exact in BF16? Closest-to-guide-d choice, d_ex=1 fallback, coverage /
    nonidentity counts, BF16 arm on all 16 passages if non-vacuous.

Reuses numeric primitives from <TMP>/independent_gateA_audit.py (import-safe).
Does NOT import the producer script. Gauge plan frozen; thresholds not relaxed.
"""
import gc
import importlib.util
import inspect
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from safetensors import safe_open

spec = importlib.util.spec_from_file_location("audit", "<TMP>/independent_gateA_audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

from mlx_vlm.models.base import create_attention_mask
from mlx_vlm.models.muse_glimmer.config import TextConfig
from mlx_vlm.models.muse_glimmer.language import DecoderLayer, RMSNormNoScale

ROOT = audit.ROOT
MODEL_DIR = audit.MODEL_DIR
H_ROOT = ROOT / "quant" / "calibration-layers0-3-text"
OUT = Path("<TMP>/rescue_layer0_result.json")
LAYER = 0
HIDDEN, INTER, N_Q, N_KV, HD = 6656, 19968, 32, 2, 128
GQA = N_Q // N_KV
Q_DIM, KV_DIM = N_Q * HD, N_KV * HD
G1_INPUT_PROJS = audit.G1_INPUT_PROJS
G1_PRE_PROJS = ["mlp.gate_proj.weight", "mlp.up_proj.weight"]
EXPECTED_SHAPES = audit.EXPECTED_SHAPES
POW2_E_MAX = 4          # documented exponent bound for pow2 variants
K_RANGE = list(range(-8, 9))  # documented candidate-scale range for the G1 search
FP16_THRESHOLD = 0.02   # existing frozen BF16 absolute threshold, applied to FP16-vs-FP16

log = audit.log


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def np_f32_to_mlx_fp16(arr):
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    h = t.to(torch.float16)
    return mx.array(h.view(torch.uint16).numpy()).view(mx.float16)


def fp16_roundtrip_dev(arr_f32):
    t = torch.from_numpy(np.ascontiguousarray(arr_f32, dtype=np.float32))
    back = t.to(torch.float16).to(torch.float32).numpy()
    return float(np.abs(back - arr_f32).max())


def locate_layer(L):
    prefix = f"model.language_model.layers.{L}."
    loc = {}
    for shard in sorted(MODEL_DIR.glob("model-*.safetensors")):
        with safe_open(shard, framework="pt") as h:
            for key in h.keys():
                if key.startswith(prefix):
                    loc[key] = shard
    expected = {prefix + n for n in EXPECTED_SHAPES}
    if not (set(loc) == expected):
        raise AssertionError(f"layer {L} key set mismatch")
    return loc, prefix


def make_streamer(loc, prefix):
    by_shard = {}
    for k, s in loc.items():
        by_shard.setdefault(s, []).append(k)

    def stream():
        for shard in sorted(by_shard):
            with safe_open(shard, framework="pt") as h:
                for key in sorted(by_shard[shard]):
                    rel = key[len(prefix):]
                    t = h.get_tensor(key)
                    if not (tuple(t.shape) == EXPECTED_SHAPES[rel]):
                        raise AssertionError('tuple(t.shape) == EXPECTED_SHAPES[rel]')
                    if not (t.dtype == torch.bfloat16):
                        raise AssertionError('t.dtype == torch.bfloat16')
                    yield rel, t.to(torch.float32).numpy()
    return stream


def read_h_diag(layer, tap):
    path = H_ROOT / f"layer{layer}" / audit.H_TAP_FILES[tap]
    H = np.load(path, mmap_mode="r")
    width = H.shape[0]
    diag = np.empty(width, dtype=np.float64)
    for i in range(0, width, 512):
        j = min(i + 512, width)
        diag[i:j] = np.diag(np.array(H[i:j, i:j])).astype(np.float64)
    del H
    if not (np.isfinite(diag).all() and (diag >= 0).all()):
        raise AssertionError('np.isfinite(diag).all() and (diag >= 0).all()')
    return diag


def compute_dmlp(up_f32, down_f32):
    """Receipt D_mlp: source_rms=RMS(up row j); dest_rms=RMS(down col j);
    d=clamp(sqrt(dest/src),0.1,10); up row*=d; down col*=1/d; gate untouched."""
    src = np.empty(INTER, dtype=np.float64)
    for r0 in range(0, INTER, 256):
        blk = up_f32[r0:r0 + 256].astype(np.float64)
        src[r0:r0 + blk.shape[0]] = np.sqrt((blk * blk).mean(axis=1))
        del blk
    dst = np.empty(INTER, dtype=np.float64)
    for c0 in range(0, INTER, 256):
        blk = down_f32[:, c0:c0 + 256].astype(np.float64)
        dst[c0:c0 + blk.shape[1]] = np.sqrt((blk * blk).mean(axis=0))
        del blk
    if not (np.isfinite(src).all() and (src > 0).all()):
        raise AssertionError('np.isfinite(src).all() and (src > 0).all()')
    if not (np.isfinite(dst).all() and (dst > 0).all()):
        raise AssertionError('np.isfinite(dst).all() and (dst > 0).all()')
    d_raw = np.sqrt(dst / src)
    d = np.clip(d_raw, 0.1, 10.0)
    return {
        "d_f64": d, "d_f32": d.astype(np.float32),
        "clamp_lo_count": int((d_raw < 0.1).sum()),
        "clamp_hi_count": int((d_raw > 10.0).sum()),
        "d_min": float(d.min()), "d_max": float(d.max()),
        "nonidentity": bool((np.abs(d - 1.0) > 1e-12).any()),
    }


def pow2_variants(d_f64, e_max=POW2_E_MAX):
    out = {}
    for name, fn in (("floor", np.floor), ("ceil", np.ceil), ("round", np.round)):
        e = np.clip(fn(np.log2(d_f64)), -e_max, e_max)
        out[name] = {"d_pow2": np.exp2(e), "exponents": e.astype(int)}
    return out


def bf16_exactness_dev(w_f32, scale_f32, axis):
    """max |BF16(w*scale) - BF16(w)*scale| (FP64 compare); 0.0 == exact in BF16."""
    scaled = w_f32 * (scale_f32[:, None] if axis == 0 else scale_f32[None, :])
    lhs = audit.bf16_round_f64_np(scaled.astype(np.float64))
    base = audit.bf16_round_f64_np(w_f32.astype(np.float64))
    rhs = base * (scale_f32.astype(np.float64)[:, None] if axis == 0
                  else scale_f32.astype(np.float64)[None, :])
    return float(np.abs(lhs - rhs).max())


def make_dmlp_transform(d_f32, down_mode):
    if down_mode == "div":  # producer-equivalent arbitrary-d reference
        def t(rel, arr):
            if rel == "mlp.up_proj.weight":
                return arr * d_f32[:, None]
            if rel == "mlp.down_proj.weight":
                return arr / d_f32[None, :]
            return arr
    else:  # exact reciprocal multiply (power-of-two)
        rec = (np.float32(1.0) / d_f32).astype(np.float32)

        def t(rel, arr):
            if rel == "mlp.up_proj.weight":
                return arr * d_f32[:, None]
            if rel == "mlp.down_proj.weight":
                return arr * rec[None, :]
            return arr
    return t


def compose(*transforms):
    def t(rel, arr):
        for tr in transforms:
            arr = tr(rel, arr)
        return arr
    return t


def make_g1_transform_fixed(params, projs_scaled, norm_key):
    """G1 fold transform with EXPLICIT norm key (audit.make_g1_transform
    hardcodes input_layernorm.weight, which is wrong for the G1-pre arm)."""
    d_ex_f32 = params["d_ex_f32"]
    w_new_f32 = params["w_new_f32"]

    def t(rel, arr):
        if rel in projs_scaled:
            return arr * d_ex_f32[None, :]
        if rel == norm_key:
            return w_new_f32.copy()
        return arr
    return t


# ---------------------------------------------------------------------------
# item (3): exact power-of-two G1 storage search
# ---------------------------------------------------------------------------

def g1_exact_search(w_norm_f32, guide_d_f64, proj_mats, k_range=K_RANGE):
    gamma = 1.0 + w_norm_f32.astype(np.float64)
    g_f32 = gamma.astype(np.float32)

    # achievable runtime values A = { fl32(1+w) : w finite BF16 }
    patterns = np.arange(65536, dtype=np.uint32)
    w_all = (patterns << 16).view(np.float32)
    t_all = np.float32(1.0) + w_all
    valid = np.isfinite(w_all) & np.isfinite(t_all)
    t_bits = t_all[valid].view(np.uint32)
    w_valid = w_all[valid]
    A_bits, idx = np.unique(t_bits, return_index=True)
    A_w = w_valid[idx]

    ks = np.array(k_range)
    S = np.exp2(ks.astype(np.float64))
    t_task = (gamma[:, None] / S[None, :]).astype(np.float32)   # FP32(gamma/s)
    t_be = g_f32[:, None] / S[None, :].astype(np.float32)        # fl32(gamma)/s (exact div)

    def membership(T):
        bits = np.ascontiguousarray(T).ravel().view(np.uint32)
        pos = np.searchsorted(A_bits, bits)
        ok = np.zeros(bits.shape, dtype=bool)
        inb = pos < len(A_bits)
        ok[inb] = A_bits[pos[inb]] == bits[inb]
        return ok.reshape(T.shape), np.clip(pos, 0, len(A_bits) - 1).reshape(T.shape)

    hit_task, pos_task = membership(t_task)
    hit_be, _ = membership(t_be)

    guard_gamma = np.abs(gamma) >= 1e-4
    guard_t = np.abs(t_task) >= 1e-6
    cand = hit_task & guard_gamma[:, None] & guard_t

    # natural-candidate check: w_nat = BF16(gamma/s - 1); runtime == FP32(gamma/s)?
    w_nat = audit.bf16_round_f64_np(gamma[:, None] / S[None, :] - 1.0)
    rt_nat = np.float32(1.0) + w_nat.astype(np.float32)
    nat_ok = (np.ascontiguousarray(rt_nat).view(np.uint32)
              == np.ascontiguousarray(t_task).view(np.uint32))

    # W*s exactness in BF16 for every candidate channel/scale
    ws_dev = {}
    for ki, k in enumerate(ks):
        chans = np.where(cand[:, ki])[0]
        if len(chans) == 0 or k == 0:
            continue
        s = float(np.exp2(k))
        worst = 0.0
        for P in proj_mats:
            for r0 in range(0, P.shape[0], 512):
                blk = np.ascontiguousarray(P[r0:r0 + 512][:, chans])
                lhs = audit.bf16_round_f64_np((blk * np.float32(s)).astype(np.float64))
                base = audit.bf16_round_f64_np(blk.astype(np.float64))
                worst = max(worst, float(np.abs(lhs - base * np.float64(s)).max()))
                del blk, lhs, base
        ws_dev[int(k)] = {"n_channels": int(len(chans)), "max_dev": worst}
    # reject candidates failing W*s exactness
    for ki, k in enumerate(ks):
        if k != 0 and int(k) in ws_dev and ws_dev[int(k)]["max_dev"] > 0.0:
            cand[:, ki] = False

    # choose closest to guide d (log2 metric; tie -> smaller |k|)
    log2_guide = np.log2(guide_d_f64)
    chosen_k = np.zeros(HIDDEN, dtype=int)
    chosen_pos = np.zeros(HIDDEN, dtype=int)
    for j in range(HIDDEN):
        hits = [int(k) for ki, k in enumerate(ks) if cand[j, ki]]
        if not hits:
            continue
        best = min(hits, key=lambda k: (abs(k - log2_guide[j]), abs(k)))
        chosen_k[j] = best
        chosen_pos[j] = int(pos_task[j, list(ks).index(best)])

    nonid = chosen_k != 0
    s_arm = np.exp2(chosen_k.astype(np.float64))
    w_arm = w_norm_f32.copy()
    for j in np.where(nonid)[0]:
        w_arm[j] = A_w[chosen_pos[j]]

    # bit-exact criterion for chosen: runtime(=t_task) == fl32(gamma)/s ?
    be_ok = np.zeros(HIDDEN, dtype=bool)
    for j in np.where(nonid)[0]:
        ki = list(ks).index(int(chosen_k[j]))
        be_ok[j] = bool(hit_be[j, ki]) and bool(
            np.ascontiguousarray(t_task[j, ki]).view(np.uint32)
            == np.ascontiguousarray(t_be[j, ki]).view(np.uint32))

    return {
        "gamma_range": [float(gamma.min()), float(gamma.max())],
        "n_achievable_runtime_values": int(len(A_bits)),
        "coverage_any_exact_incl_k0": int(cand.any(axis=1).sum()),
        "coverage_nonidentity_exact": int((cand & (ks[None, :] != 0)).any(axis=1).sum()),
        "chosen_nonidentity": int(nonid.sum()),
        "chosen_k_histogram": {int(k): int((chosen_k == k).sum()) for k in np.unique(chosen_k)},
        "chosen_satisfies_bitexact_criterion": int(be_ok.sum()),
        "natural_candidate_ok_count": int(nat_ok.sum()),
        "natural_candidate_ok_nonidentity_k": int((nat_ok & (ks[None, :] != 0)).sum()),
        "ws_exactness_per_k": ws_dev,
        "guide_d_range": [float(guide_d_f64.min()), float(guide_d_f64.max())],
        "chosen_log2_distance_to_guide": (
            [float(np.abs(chosen_k[nonid] - log2_guide[nonid]).min()),
             float(np.abs(chosen_k[nonid] - log2_guide[nonid]).max())]
            if nonid.any() else None),
        "s_arm": s_arm, "w_arm": w_arm, "chosen_k": chosen_k,
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    result = {"part": "A-layer0", "items": {}}
    hashes = audit.verify_hashes()
    rows, all_ids = audit.load_passages()
    config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    text_json = config["text_config"]
    kwargs = {k: v for k, v in text_json.items()
              if k in inspect.signature(TextConfig).parameters}
    text_config = TextConfig(**kwargs)

    loc0, prefix0 = locate_layer(LAYER)
    # embed shard
    embed_shard = None
    for shard in sorted(MODEL_DIR.glob("model-*.safetensors")):
        with safe_open(shard, framework="pt") as h:
            if audit.EMBED_KEY in h.keys():
                embed_shard = shard
                break
    embed_rows_np, unique_ids, embed_sha = audit.load_embed_rows(
        embed_shard, all_ids, hashes["embed_full_key_sha256_expected"])

    embed_norm = RMSNormNoScale(text_config.rms_norm_eps)
    pos_of = {t: i for i, t in enumerate(unique_ids)}
    embed_rows_mlx = mx.array(embed_rows_np).astype(mx.bfloat16)
    mx.eval(embed_rows_mlx)
    del embed_rows_np
    inputs = []
    for ids in all_ids:
        x_ids = mx.array([pos_of[i] for i in ids])[None, :]
        inputs.append(embed_norm(embed_rows_mlx[x_ids]))
    mx.eval(*inputs)
    del embed_rows_mlx, embed_norm
    gc.collect(); mx.clear_cache()
    log(f"inputs ready: {len(inputs)} passages")

    # FP16 exactness of the input cast (BF16 -> FP16)
    in_dev = 0.0
    in_max = 0.0
    for h in inputs:
        h32 = np.array(h.astype(mx.float32))
        h16 = np.array(h.astype(mx.float16).astype(mx.float32))
        in_dev = max(in_dev, float(np.abs(h16 - h32).max()))
        in_max = max(in_max, float(np.abs(h32).max()))
    log(f"input BF16->FP16 cast max dev={in_dev}, input max|.|={in_max:.4f}")

    # ---------------- params phase ----------------
    stream0 = make_streamer(loc0, prefix0)
    w = {}
    for rel, arr in stream0():
        w[rel] = arr
    log("layer-0 weights loaded FP32 for params")

    # FP16 source-conversion exactness per tensor
    fp16_src_dev = {rel: fp16_roundtrip_dev(arr) for rel, arr in w.items()}
    w_maxabs = {rel: float(np.abs(arr).max()) for rel, arr in w.items()}

    diag_HA = read_h_diag(LAYER, "A")
    diag_HC = read_h_diag(LAYER, "C")

    dv = audit.compute_dv(w["self_attn.v_proj.weight"], w["self_attn.o_proj.weight"])
    dmlp = compute_dmlp(w["mlp.up_proj.weight"], w["mlp.down_proj.weight"])
    log(f"D_mlp: d[{dmlp['d_min']:.16f},{dmlp['d_max']:.16f}] clamps "
        f"{dmlp['clamp_lo_count']}/{dmlp['clamp_hi_count']}")

    wcs_in = audit.w_col_sq_equal_weight(w, G1_INPUT_PROJS)
    g1_in = audit.compute_g1(w["input_layernorm.weight"], wcs_in, diag_HA)
    del wcs_in
    wcs_pre = audit.w_col_sq_equal_weight(w, G1_PRE_PROJS)
    g1_pre = audit.compute_g1(w["pre_feedforward_layernorm.weight"], wcs_pre, diag_HC)
    del wcs_pre
    log(f"G1-pre: d_ex[{g1_pre['d_ex_min']},{g1_pre['d_ex_max']}] "
        f"d[{g1_pre['d_min']},{g1_pre['d_max']}] clamp_hi={g1_pre['clamp_hi_count']} "
        f"fb={g1_pre['fallback_count']} ggnf={g1_pre['guard_gamma_new_fail_count']}")

    # item (1): D_mlp pow2 variants
    dmlp_p2 = pow2_variants(dmlp["d_f64"])
    up_f32 = w["mlp.up_proj.weight"]
    down_f32 = w["mlp.down_proj.weight"]
    p2_info = {}
    for name, v in dmlp_p2.items():
        dp = v["d_pow2"]
        dp_f32 = dp.astype(np.float32)
        rec_f32 = (np.float32(1.0) / dp_f32).astype(np.float32)
        nonid = int((dp != 1.0).sum())
        dev_up = bf16_exactness_dev(up_f32, dp_f32, axis=0)
        dev_down = bf16_exactness_dev(down_f32, rec_f32, axis=1)
        p2_info[name] = {
            "exponents": sorted(set(v["exponents"].tolist())),
            "nonidentity_channels": nonid,
            "bf16_exactness_up_rows_max_dev": dev_up,
            "bf16_exactness_down_cols_max_dev": dev_down,
        }
        log(f"D_mlp pow2 {name}: exponents={p2_info[name]['exponents']} "
            f"nonid={nonid}/19968 exactness dev up={dev_up} down={dev_down}")

    # item (3): exact pow2 G1 search
    proj_mats = [w[k] for k in G1_INPUT_PROJS]
    search = g1_exact_search(w["input_layernorm.weight"], g1_in["d_f64"], proj_mats)
    log(f"G1 exact search: coverage_any={search['coverage_any_exact_incl_k0']} "
        f"coverage_nonid={search['coverage_nonidentity_exact']} "
        f"chosen_nonid={search['chosen_nonidentity']} "
        f"k_hist={search['chosen_k_histogram']} "
        f"bitexact={search['chosen_satisfies_bitexact_criterion']} "
        f"natural_ok={search['natural_candidate_ok_count']}")
    s_arm = search.pop("s_arm")
    w_arm = search.pop("w_arm")
    chosen_k = search.pop("chosen_k")
    result["items"]["3_g1_exact_search"] = search

    # arm weight exactness verification for chosen s per channel
    s_arm_f32 = s_arm.astype(np.float32)
    uniq_s = sorted(set(s_arm.tolist()))
    arm_ws_dev = 0.0
    for s in uniq_s:
        if s == 1.0:
            continue
        chans = np.where(s_arm == s)[0]
        for P in proj_mats:
            for r0 in range(0, P.shape[0], 512):
                blk = np.ascontiguousarray(P[r0:r0 + 512][:, chans])
                lhs = audit.bf16_round_f64_np((blk * np.float32(s)).astype(np.float64))
                base = audit.bf16_round_f64_np(blk.astype(np.float64))
                arm_ws_dev = max(arm_ws_dev, float(np.abs(lhs - base * np.float64(s)).max()))
                del blk, lhs, base
    result["items"]["3_g1_exact_search"]["arm_Ws_exactness_max_dev"] = arm_ws_dev
    log(f"G1 exact arm W*s exactness max dev={arm_ws_dev}")

    result["params"] = {
        "d_v": {k: dv[k] for k in ("d_min", "d_max", "clamp_lo_count", "clamp_hi_count")},
        "d_mlp": {k: dmlp[k] for k in ("d_min", "d_max", "clamp_lo_count", "clamp_hi_count",
                                       "nonidentity")},
        "d_mlp_pow2": p2_info,
        "g1_input": {k: g1_in[k] for k in ("d_ex_min", "d_ex_max", "d_min", "d_max",
                                           "clamp_hi_count", "fallback_count")},
        "g1_pre": {k: g1_pre[k] for k in ("d_ex_min", "d_ex_max", "d_min", "d_max",
                                          "clamp_lo_count", "clamp_hi_count",
                                          "fallback_count", "guard_gamma_fail_count",
                                          "guard_gamma_new_fail_count")},
        "fp16_source_conversion_max_dev_per_tensor": fp16_src_dev,
        "fp16_source_conversion_max_dev_overall": max(fp16_src_dev.values()),
        "weight_maxabs": w_maxabs,
        "input_fp16_cast_max_dev": in_dev,
        "input_maxabs": in_max,
    }

    del w, up_f32, down_f32, proj_mats
    gc.collect()
    log("weights freed; starting arms")

    # ---------------- arms ----------------
    module = DecoderLayer(text_config, LAYER)
    if not (module.is_sliding and module.self_attn.use_rope):
        raise AssertionError('module.is_sliding and module.self_attn.use_rope')

    def load_arm(transform, dtype):
        mw = {}
        for rel, arr in stream0():
            if transform is not None:
                arr = transform(rel, arr)
            if dtype == "bf16":
                mw[rel] = audit.np_f32_to_mlx_bf16(arr)
            elif dtype == "fp16":
                mw[rel] = np_f32_to_mlx_fp16(arr)
            else:
                mw[rel] = mx.array(np.ascontiguousarray(arr, dtype=np.float32))
            del arr
        mx.eval(*mw.values())
        module.load_weights(mw, strict=True)
        del mw
        mx.clear_cache()

    def run_forward(dtype):
        outs, dtypes = [], set()
        for h in inputs:
            h_in = h.astype(mx.float16) if dtype == "fp16" else h
            mask = create_attention_mask(h_in, None, window_size=2048)
            o = module(h_in, mask=mask, cache=None)
            mx.eval(o)
            dtypes.add(str(o.dtype))
            outs.append(np.array(o.astype(mx.float32)))
        finite = all(np.isfinite(o).all() for o in outs)
        maxabs = max(float(np.abs(o).max()) for o in outs)
        return outs, sorted(dtypes), bool(finite), maxabs

    arms = {}

    def run_arm(name, transform, dtype, refs):
        load_arm(transform, dtype)
        outs, dtypes, finite, maxabs = run_forward(dtype)
        entry = {"dtype": dtype, "out_dtypes": dtypes, "finite": finite,
                 "out_maxabs": maxabs, "comparisons": {}}
        for ref_name, threshold in refs:
            ref = arms[ref_name]["outs"]
            per = audit.max_abs_per(ref, outs)
            rel = audit.rel_per(ref, outs)
            entry["comparisons"][ref_name] = {
                "per_passage_max_abs_diff": per,
                "max_abs_diff": max(per),
                "max_rel_diff": max(rel),
                "threshold": threshold,
                "passed": (max(per) <= threshold) if threshold is not None else None,
            }
        arms[name] = entry
        arms[name]["outs"] = outs
        log(f"arm {name} ({dtype}, out {dtypes}, finite={finite}, maxabs={maxabs:.4f}): " +
            "; ".join(f"vs {r}: {entry['comparisons'][r]['max_abs_diff']:.6e}"
                      for r, _ in refs))
        gc.collect(); mx.clear_cache()

    # references
    load_arm(None, "bf16")
    o, dt, fin, ma = run_forward("bf16")
    arms["orig_bf16"] = {"dtype": "bf16", "outs": o, "out_dtypes": dt, "finite": fin,
                         "out_maxabs": ma, "comparisons": {}}
    log(f"orig_bf16 ref done (out {dt}, maxabs={ma:.4f})")

    load_arm(None, "fp16")
    o, dt, fin, ma = run_forward("fp16")
    arms["orig_fp16"] = {"dtype": "fp16", "outs": o, "out_dtypes": dt, "finite": fin,
                         "out_maxabs": ma, "comparisons": {}}
    log(f"orig_fp16 ref done (out {dt}, finite={fin}, maxabs={ma:.4f})")
    # source-conversion baseline: orig_fp16 vs orig_bf16
    per = audit.max_abs_per(arms["orig_bf16"]["outs"], arms["orig_fp16"]["outs"])
    arms["orig_fp16"]["comparisons"]["orig_bf16"] = {
        "per_passage_max_abs_diff": per, "max_abs_diff": max(per),
        "max_rel_diff": max(audit.rel_per(arms["orig_bf16"]["outs"], arms["orig_fp16"]["outs"])),
        "threshold": None, "passed": None,
        "note": "source-conversion + compute-dtype baseline (not a gated metric)"}
    log(f"orig_fp16 vs orig_bf16 (source baseline): max_abs={max(per):.6e}")

    # no-op controls
    run_arm("noop_bf16", None, "bf16", [("orig_bf16", None)])
    run_arm("noop_fp16", None, "fp16", [("orig_fp16", None)])

    # gauge transforms (defined before all arms that use them)
    dv_t, _ = audit.make_dv_transform(dv["d_f32"], dv["c_of_col"])
    g1in_t = make_g1_transform_fixed(g1_in, G1_INPUT_PROJS, "input_layernorm.weight")
    g1pre_t = make_g1_transform_fixed(g1_pre, G1_PRE_PROJS, "pre_feedforward_layernorm.weight")
    dmlp_t = make_dmlp_transform(dmlp["d_f32"], "div")
    FP16_REFS = [("orig_fp16", FP16_THRESHOLD), ("orig_bf16", None)]

    # item (1): D_mlp arms (BF16)
    run_arm("d_mlp_only_bf16", make_dmlp_transform(dmlp["d_f32"], "div"), "bf16",
            [("orig_bf16", None)])
    for name, v in dmlp_p2.items():
        run_arm(f"d_mlp_pow2_{name}_bf16",
                make_dmlp_transform(v["d_pow2"].astype(np.float32), "mulrecip"),
                "bf16", [("orig_bf16", None)])

    # G1-pre solo + all-combined BF16 (receipt cross-checks: 0.125 / 0.15625)
    run_arm("g1_pre_only_bf16", g1pre_t, "bf16", [("orig_bf16", None)])
    run_arm("all_combined_noU128_bf16",
            compose(g1in_t, g1pre_t, dv_t, dmlp_t), "bf16", [("orig_bf16", None)])

    # item (2): FP16 storage arms (layer 0)
    run_arm("g1_input_only_fp16", g1in_t, "fp16", FP16_REFS)
    run_arm("g1_pre_only_fp16", g1pre_t, "fp16", FP16_REFS)
    run_arm("d_v_only_fp16", dv_t, "fp16", FP16_REFS)
    run_arm("d_mlp_only_fp16", dmlp_t, "fp16", FP16_REFS)
    run_arm("all_combined_noU128_fp16",
            compose(g1in_t, g1pre_t, dv_t, dmlp_t), "fp16", FP16_REFS)

    # item (3): exact-search G1 arm (BF16)
    def g1_exact_t(rel, arr):
        if rel in G1_INPUT_PROJS:
            return arr * s_arm_f32[None, :]
        if rel == "input_layernorm.weight":
            return w_arm.astype(np.float32).copy()
        return arr
    run_arm("g1_exact_pow2_bf16", g1_exact_t, "bf16", [("orig_bf16", None)])

    # strip outs
    for name in arms:
        arms[name].pop("outs", None)
    result["arms"] = arms

    # receipt cross-checks
    receipt = json.loads(audit.GAUGE_RECEIPT_PATH.read_bytes().decode("utf-8"))
    r0 = next(l for l in receipt["layers"] if l["layer"] == LAYER)
    cc = {}
    cc["d_mlp_params"] = {
        "my_d_min": dmlp["d_min"], "receipt_d_min": r0["d_mlp"]["d_min"],
        "my_d_max": dmlp["d_max"], "receipt_d_max": r0["d_mlp"]["d_max"],
        "d_min_match": dmlp["d_min"] == r0["d_mlp"]["d_min"],
        "d_max_match": dmlp["d_max"] == r0["d_mlp"]["d_max"],
    }
    cc["g1_pre_params"] = {
        "my": result["params"]["g1_pre"],
        "receipt": {k: r0["g1_pre"][k] for k in (
            "d_ex_min", "d_ex_max", "d_min", "d_max", "clamp_lo_count",
            "clamp_hi_count", "fallback_count", "guard_gamma_fail_count",
            "guard_gamma_new_fail_count")},
    }
    cc["g1_pre_params"]["all_match"] = all(
        result["params"]["g1_pre"][k] == r0["g1_pre"][k] for k in (
            "d_ex_min", "d_ex_max", "d_min", "d_max", "clamp_lo_count",
            "clamp_hi_count", "fallback_count", "guard_gamma_fail_count",
            "guard_gamma_new_fail_count"))
    mine = arms["d_mlp_only_bf16"]["comparisons"]["orig_bf16"]["per_passage_max_abs_diff"]
    theirs = r0["bf16_arms"]["d_mlp_only"]["per_passage_max_abs_diff"]
    cc["d_mlp_only_bf16_arm"] = {
        "match_exact": all(a == b for a, b in zip(mine, theirs)),
        "max_delta": max(abs(a - b) for a, b in zip(mine, theirs)),
        "my_max": max(mine), "receipt_max": max(theirs),
    }
    for arm_name, receipt_key in (("g1_pre_only_bf16", "g1_pre_only"),
                                  ("all_combined_noU128_bf16", "all_combined")):
        mine = arms[arm_name]["comparisons"]["orig_bf16"]["per_passage_max_abs_diff"]
        theirs = r0["bf16_arms"][receipt_key]["per_passage_max_abs_diff"]
        cc[arm_name] = {
            "match_exact": all(a == b for a, b in zip(mine, theirs)),
            "max_delta": max(abs(a - b) for a, b in zip(mine, theirs)),
            "my_max": max(mine), "receipt_max": max(theirs),
        }
    result["receipt_crosscheck"] = cc

    result["peak_rss_bytes"] = audit.peak_rss()
    result["mlx_peak_memory_bytes"] = int(mx.get_peak_memory())
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"wrote {OUT}; peak RSS {audit.peak_rss()/2**30:.3f} GiB")
    print("=== PART A SUMMARY ===")
    print(json.dumps({
        "arms": {k: {c: v["comparisons"][c]["max_abs_diff"] for c in v["comparisons"]}
                 for k, v in arms.items()},
        "receipt_crosscheck": cc,
        "g1_exact_search": result["items"]["3_g1_exact_search"],
        "d_mlp_pow2": p2_info,
        "peak_rss_bytes": result["peak_rss_bytes"],
    }, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
