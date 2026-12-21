#!/usr/bin/env python3
"""Follow-up rescue tests, PART B (layer 3), read-only, <TMP> only.

Item (2) layer-3 coverage: independently compute original hidden inputs through
layers 0-2 (stock DecoderLayer, BF16, correct sliding masks), then run layer-3
FP16 storage arms: no-op control, U128-only, all-combined (U128+G1-input+
G1-pre+D_v+D_mlp). FP16-vs-FP16 compared against the frozen 0.02 threshold;
original-BF16-vs-gauged-FP16 reported separately as transition metric.
BF16 U128-only / all-combined arms included as receipt cross-checks (validates
layer-3 inputs, params, U128, and compose order end-to-end).

Reuses helpers from <TMP>/rescue_layer0.py and <TMP>/independent_gateA_audit.py
(both import-safe). Does NOT import the producer script.
"""
import gc
import importlib.util
import inspect
import json
import math
import sys

import mlx.core as mx
import numpy as np

spec = importlib.util.spec_from_file_location("r0", "<TMP>/rescue_layer0.py")
r0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r0)
audit = r0.audit

sys.path.insert(0, str(r0.ROOT))
from siliquant.codecs.sloane_had16 import SLOANE_HAD_16_3_INT

from mlx_vlm.models.base import create_attention_mask
from mlx_vlm.models.muse_glimmer.config import TextConfig
from mlx_vlm.models.muse_glimmer.language import DecoderLayer, RMSNormNoScale
from safetensors import safe_open

OUT = "<TMP>/rescue_layer3_result.json"
HIDDEN, INTER, N_Q, N_KV, HD = 6656, 19968, 32, 2, 128
GQA = N_Q // N_KV
Q_DIM, KV_DIM = N_Q * HD, N_KV * HD
G1_INPUT_PROJS = r0.G1_INPUT_PROJS
G1_PRE_PROJS = r0.G1_PRE_PROJS
FP16_THRESHOLD = 0.02
log = r0.log


def build_u128():
    h8 = np.array([[1.0]], dtype=np.float64)
    while h8.shape[0] < 8:
        h8 = np.block([[h8, h8], [h8, -h8]])
    h16 = np.array(SLOANE_HAD_16_3_INT, dtype=np.float64)
    U = np.kron(h8, h16) / math.sqrt(128.0)
    if not (U.shape == (128, 128)):
        raise AssertionError('U.shape == (128, 128)')
    err = float(np.abs(U.T @ U - np.eye(128, dtype=np.float64)).max())
    return U, err


def make_u128_transform(U):
    Ut = np.ascontiguousarray(U.T.astype(np.float32))

    def t(rel, arr):
        if rel == "self_attn.q_proj.weight":
            heads = arr.reshape(N_Q, HD, HIDDEN)
            return np.einsum("ij,hjk->hik", Ut, heads).reshape(Q_DIM, HIDDEN)
        if rel == "self_attn.k_proj.weight":
            heads = arr.reshape(N_KV, HD, HIDDEN)
            return np.einsum("ij,hjk->hik", Ut, heads).reshape(KV_DIM, HIDDEN)
        return arr
    return t


def main():
    res = {"part": "B-layer3"}
    hashes = audit.verify_hashes()
    rows, all_ids = audit.load_passages()
    config = json.loads((r0.MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    text_json = config["text_config"]
    kwargs = {k: v for k, v in text_json.items()
              if k in inspect.signature(TextConfig).parameters}
    text_config = TextConfig(**kwargs)
    if not (text_json["layer_types"][3] == "full_attention"):
        raise AssertionError('text_json["layer_types"][3] == "full_attention"')
    if not (float(text_json["layer_rope_theta"][3]) == 0.0):
        raise AssertionError('float(text_json["layer_rope_theta"][3]) == 0.0')

    # locate layers 0-3 + embed
    locs, prefixes = {}, {}
    embed_shard = None
    for L in range(4):
        locs[L], prefixes[L] = r0.locate_layer(L)
    for shard in sorted(r0.MODEL_DIR.glob("model-*.safetensors")):
        with safe_open(shard, framework="pt") as h:
            if audit.EMBED_KEY in h.keys():
                embed_shard = shard
                break
    embed_rows_np, unique_ids, _ = audit.load_embed_rows(
        embed_shard, all_ids, hashes["embed_full_key_sha256_expected"])
    embed_norm = RMSNormNoScale(text_config.rms_norm_eps)
    pos_of = {t: i for i, t in enumerate(unique_ids)}
    erm = mx.array(embed_rows_np).astype(mx.bfloat16)
    mx.eval(erm)
    del embed_rows_np
    hidden = []
    for ids in all_ids:
        hidden.append(embed_norm(erm[mx.array([pos_of[i] for i in ids])[None, :]]))
    mx.eval(*hidden)
    del erm, embed_norm
    gc.collect(); mx.clear_cache()
    log("layer-0 inputs ready")

    # ---- independently compute layer-3 inputs through layers 0-2 (orig BF16) ----
    for L in (0, 1, 2):
        streamL = r0.make_streamer(locs[L], prefixes[L])
        module = DecoderLayer(text_config, L)
        if not (module.is_sliding and module.self_attn.use_rope):
            raise AssertionError('module.is_sliding and module.self_attn.use_rope')
        mw = {}
        for rel, arr in streamL():
            mw[rel] = audit.np_f32_to_mlx_bf16(arr)
            del arr
        mx.eval(*mw.values())
        module.load_weights(mw, strict=True)
        del mw
        mx.clear_cache()
        outs = []
        for h in hidden:
            mask = create_attention_mask(h, None, window_size=2048)
            o = module(h, mask=mask, cache=None)
            mx.eval(o)
            outs.append(o.astype(mx.bfloat16))
        mx.eval(*outs)
        hidden = outs
        del module, outs
        gc.collect(); mx.clear_cache()
        log(f"layer {L} orig BF16 forward done; hidden passed on")
    l3_inputs = hidden
    in_dev = 0.0
    in_max = 0.0
    for h in l3_inputs:
        h32 = np.array(h.astype(mx.float32))
        h16 = np.array(h.astype(mx.float16).astype(mx.float32))
        in_dev = max(in_dev, float(np.abs(h16 - h32).max()))
        in_max = max(in_max, float(np.abs(h32).max()))
    res["l3_input_fp16_cast_max_dev"] = in_dev
    res["l3_input_maxabs"] = in_max
    log(f"layer-3 inputs ready: max|.|={in_max:.4f}, fp16 cast dev={in_dev}")

    # ---- layer-3 params ----
    stream3 = r0.make_streamer(locs[3], prefixes[3])
    w = {}
    for rel, arr in stream3():
        w[rel] = arr
    log("layer-3 weights loaded FP32")
    fp16_src_dev = {rel: r0.fp16_roundtrip_dev(arr) for rel, arr in w.items()}
    diag_HA = r0.read_h_diag(3, "A")
    diag_HC = r0.read_h_diag(3, "C")
    dv = audit.compute_dv(w["self_attn.v_proj.weight"], w["self_attn.o_proj.weight"])
    dmlp = r0.compute_dmlp(w["mlp.up_proj.weight"], w["mlp.down_proj.weight"])
    wcs_in = audit.w_col_sq_equal_weight(w, G1_INPUT_PROJS)
    g1_in = audit.compute_g1(w["input_layernorm.weight"], wcs_in, diag_HA)
    del wcs_in
    wcs_pre = audit.w_col_sq_equal_weight(w, G1_PRE_PROJS)
    g1_pre = audit.compute_g1(w["pre_feedforward_layernorm.weight"], wcs_pre, diag_HC)
    del wcs_pre
    U, uerr = build_u128()
    log(f"L3 params: d_v[{dv['d_min']:.16f},{dv['d_max']:.16f}] "
        f"d_mlp[{dmlp['d_min']:.16f},{dmlp['d_max']:.16f}] "
        f"g1in d_ex[{g1_in['d_ex_min']},{g1_in['d_ex_max']}] "
        f"g1pre d_ex[{g1_pre['d_ex_min']},{g1_pre['d_ex_max']}] fb={g1_pre['fallback_count']} "
        f"U128 orth err={uerr:.3e}")
    res["params"] = {
        "d_v": {k: dv[k] for k in ("d_min", "d_max", "clamp_lo_count", "clamp_hi_count")},
        "d_mlp": {k: dmlp[k] for k in ("d_min", "d_max", "clamp_lo_count", "clamp_hi_count")},
        "g1_input": {k: g1_in[k] for k in ("d_ex_min", "d_ex_max", "d_min", "d_max",
                                           "clamp_lo_count", "clamp_hi_count",
                                           "fallback_count", "guard_gamma_fail_count",
                                           "guard_gamma_new_fail_count")},
        "g1_pre": {k: g1_pre[k] for k in ("d_ex_min", "d_ex_max", "d_min", "d_max",
                                          "clamp_lo_count", "clamp_hi_count",
                                          "fallback_count", "guard_gamma_fail_count",
                                          "guard_gamma_new_fail_count")},
        "u128_orth_max_abs_err": uerr,
        "fp16_source_conversion_max_dev_overall": max(fp16_src_dev.values()),
    }
    del w
    gc.collect()

    # ---- layer-3 module + arms ----
    module = DecoderLayer(text_config, 3)
    if not (module.is_sliding is False and module.self_attn.use_rope is False):
        raise AssertionError('module.is_sliding is False and module.self_attn.use_rope is False')
    log("DecoderLayer(3) instantiated: full attention, NoPE")

    def load_arm(transform, dtype):
        mw = {}
        for rel, arr in stream3():
            if transform is not None:
                arr = transform(rel, arr)
            mw[rel] = (audit.np_f32_to_mlx_bf16(arr) if dtype == "bf16"
                       else r0.np_f32_to_mlx_fp16(arr))
            del arr
        mx.eval(*mw.values())
        module.load_weights(mw, strict=True)
        del mw
        mx.clear_cache()

    def run_forward(dtype):
        outs, dtypes = [], set()
        for h in l3_inputs:
            h_in = h.astype(mx.float16) if dtype == "fp16" else h
            mask = create_attention_mask(h_in, None)  # full attention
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
            per = audit.max_abs_per(arms[ref_name]["outs"], outs)
            entry["comparisons"][ref_name] = {
                "per_passage_max_abs_diff": per,
                "max_abs_diff": max(per),
                "max_rel_diff": max(audit.rel_per(arms[ref_name]["outs"], outs)),
                "threshold": threshold,
                "passed": (max(per) <= threshold) if threshold is not None else None,
            }
        entry["outs"] = outs
        arms[name] = entry
        log(f"arm {name} ({dtype}, out {dtypes}, finite={finite}): " +
            "; ".join(f"vs {r}: {entry['comparisons'][r]['max_abs_diff']:.6e}"
                      for r, _ in refs))
        gc.collect(); mx.clear_cache()

    load_arm(None, "bf16")
    o, dt, fin, ma = run_forward("bf16")
    arms["orig_bf16_L3"] = {"dtype": "bf16", "outs": o, "out_dtypes": dt,
                            "finite": fin, "out_maxabs": ma, "comparisons": {}}
    load_arm(None, "fp16")
    o, dt, fin, ma = run_forward("fp16")
    arms["orig_fp16_L3"] = {"dtype": "fp16", "outs": o, "out_dtypes": dt,
                            "finite": fin, "out_maxabs": ma, "comparisons": {}}
    per = audit.max_abs_per(arms["orig_bf16_L3"]["outs"], arms["orig_fp16_L3"]["outs"])
    arms["orig_fp16_L3"]["comparisons"]["orig_bf16_L3"] = {
        "per_passage_max_abs_diff": per, "max_abs_diff": max(per),
        "max_rel_diff": max(audit.rel_per(arms["orig_bf16_L3"]["outs"],
                                          arms["orig_fp16_L3"]["outs"])),
        "threshold": None, "passed": None,
        "note": "source-conversion + compute-dtype baseline (not gated)"}
    log(f"L3 refs done; orig_fp16 vs orig_bf16 baseline max_abs={max(per):.6e}")

    dv_t, _ = audit.make_dv_transform(dv["d_f32"], dv["c_of_col"])
    g1in_t = r0.make_g1_transform_fixed(g1_in, G1_INPUT_PROJS, "input_layernorm.weight")
    g1pre_t = r0.make_g1_transform_fixed(g1_pre, G1_PRE_PROJS, "pre_feedforward_layernorm.weight")
    dmlp_t = r0.make_dmlp_transform(dmlp["d_f32"], "div")
    u128_t = make_u128_transform(U)
    FP16_REFS = [("orig_fp16_L3", FP16_THRESHOLD), ("orig_bf16_L3", None)]

    run_arm("noop_fp16_L3", None, "fp16", [("orig_fp16_L3", None)])
    # BF16 receipt cross-check arms
    run_arm("u128_only_bf16_L3", u128_t, "bf16", [("orig_bf16_L3", None)])
    run_arm("all_combined_bf16_L3",
            r0.compose(g1in_t, g1pre_t, dv_t, dmlp_t, u128_t), "bf16",
            [("orig_bf16_L3", None)])
    # FP16 storage arms (item 2, layer 3)
    run_arm("u128_only_fp16_L3", u128_t, "fp16", FP16_REFS)
    run_arm("all_combined_fp16_L3",
            r0.compose(g1in_t, g1pre_t, dv_t, dmlp_t, u128_t), "fp16", FP16_REFS)

    for name in arms:
        arms[name].pop("outs", None)
    res["arms"] = arms

    # receipt cross-checks (layer 3)
    receipt = json.loads(audit.GAUGE_RECEIPT_PATH.read_bytes().decode("utf-8"))
    r3 = next(l for l in receipt["layers"] if l["layer"] == 3)
    cc = {}
    cc["params_d_v"] = {"my": res["params"]["d_v"],
                        "receipt": {k: r3["d_v"][k] for k in ("d_min", "d_max")},
                        "match": (res["params"]["d_v"]["d_min"] == r3["d_v"]["d_min"]
                                  and res["params"]["d_v"]["d_max"] == r3["d_v"]["d_max"])}
    cc["params_d_mlp"] = {"my": res["params"]["d_mlp"],
                          "receipt": {k: r3["d_mlp"][k] for k in ("d_min", "d_max")},
                          "match": (res["params"]["d_mlp"]["d_min"] == r3["d_mlp"]["d_min"]
                                    and res["params"]["d_mlp"]["d_max"] == r3["d_mlp"]["d_max"])}
    for gname, rkey in (("g1_input", "g1_input"), ("g1_pre", "g1_pre")):
        keys = ("d_ex_min", "d_ex_max", "d_min", "d_max", "clamp_lo_count",
                "clamp_hi_count", "fallback_count", "guard_gamma_fail_count",
                "guard_gamma_new_fail_count")
        cc[f"params_{gname}"] = {
            "my": res["params"][gname],
            "receipt": {k: r3[rkey][k] for k in keys},
            "all_match": all(res["params"][gname][k] == r3[rkey][k] for k in keys),
        }
    cc["u128_orth"] = {"my_err": uerr, "receipt_err": r3["u128"]["orthogonality_max_abs_err"],
                       "match": uerr == r3["u128"]["orthogonality_max_abs_err"]}
    for arm_name, rkey in (("u128_only_bf16_L3", "u128_only"),
                           ("all_combined_bf16_L3", "all_combined")):
        mine = arms[arm_name]["comparisons"]["orig_bf16_L3"]["per_passage_max_abs_diff"]
        theirs = r3["bf16_arms"][rkey]["per_passage_max_abs_diff"]
        cc[arm_name] = {
            "match_exact": all(a == b for a, b in zip(mine, theirs)),
            "max_delta": max(abs(a - b) for a, b in zip(mine, theirs)),
            "my_max": max(mine), "receipt_max": max(theirs),
            "my_per_passage": mine, "receipt_per_passage": theirs,
        }
    res["receipt_crosscheck"] = cc
    res["peak_rss_bytes"] = audit.peak_rss()
    res["mlx_peak_memory_bytes"] = int(mx.get_peak_memory())
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2, sort_keys=True, default=str)
    log(f"wrote {OUT}; peak RSS {audit.peak_rss()/2**30:.3f} GiB")
    print("=== PART B SUMMARY ===")
    print(json.dumps({
        "arms": {k: {c: v["comparisons"][c]["max_abs_diff"] for c in v["comparisons"]}
                 for k, v in arms.items()},
        "receipt_crosscheck": {k: (v if not isinstance(v, dict) else
                                   {kk: vv for kk, vv in v.items() if kk != "my_per_passage" and kk != "receipt_per_passage"})
                               for k, v in cc.items()},
        "peak_rss_bytes": res["peak_rss_bytes"],
    }, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
