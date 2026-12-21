#!/usr/bin/env python3
"""Follow-up: power-of-two D_v rescue sensitivity variants (layer 0, BF16).

Reuses the independent audit module (import-safe; main() is guarded).
Adds documented rounding-mode variants of d_pow2 = 2^round(log2(d_rms)):
  - round (task formula), on literal clamped d and on pre-sqrt RMS ratio
  - floor / ceil on log2(d)  (sensitivity: many nonidentity channels)
All with exponent clamp +/-4 (documented bounds). Reports channel-level
details and per-passage max-abs vs the original BF16 forward.
"""
import importlib.util
import inspect
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

spec = importlib.util.spec_from_file_location("audit", "<TMP>/independent_gateA_audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)  # safe: main() guarded by __name__

ROOT = audit.ROOT
MODEL_DIR = audit.MODEL_DIR

from mlx_vlm.models.muse_glimmer.config import TextConfig
from mlx_vlm.models.muse_glimmer.language import DecoderLayer, RMSNormNoScale
from mlx_vlm.models.base import create_attention_mask


def main():
    out = {"audit": "pow2-rescue-followup-layer0"}
    cal_receipt = json.loads(audit.CAL_RECEIPT_PATH.read_bytes().decode("utf-8"))
    rows, all_ids = audit.load_passages()
    config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    text_json = config["text_config"]
    kwargs = {k: v for k, v in text_json.items()
              if k in inspect.signature(TextConfig).parameters}
    text_config = TextConfig(**kwargs)
    loc, embed_shard = audit.locate_keys()
    embed_rows_np, unique_ids, sha = audit.load_embed_rows(
        embed_shard, all_ids, cal_receipt["embed"]["full_key_sha256"])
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
    import gc; gc.collect(); mx.clear_cache()

    stream = audit.make_streamer(loc)
    w = audit.load_weights_f32(stream)
    dv = audit.compute_dv(w["self_attn.v_proj.weight"], w["self_attn.o_proj.weight"])
    d = dv["d_f64"]; r = dv["rms_ratio"]; c_of_col = dv["c_of_col"]

    # channel-level details
    below = np.where(r < 2 ** -0.5)[0]
    above = np.where(r > 2 ** 0.5)[0]
    out["channel_details"] = {
        "d_range": [float(d.min()), float(d.max())],
        "rms_ratio_range": [float(r.min()), float(r.max())],
        "n_channels_d_lt_1": int((d < 1).sum()),
        "n_channels_d_eq_1": int((d == 1).sum()),
        "n_channels_d_gt_1": int((d > 1).sum()),
        "n_channels_ratio_below_2^-0.5 (round->exp -1)": int(len(below)),
        "n_channels_ratio_above_2^0.5 (round->exp +1)": int(len(above)),
        "channels_round_exp_-1": [
            {"c": int(c), "d": float(d[c]), "rms_ratio": float(r[c])} for c in below],
    }
    audit.log(f"channels with r<2^-0.5: {below.tolist()}; d<1: {int((d<1).sum())}, "
              f"d>1: {int((d>1).sum())}")

    E = audit.POW2_E_MAX
    variants = {
        "round_literal_d": np.clip(np.round(np.log2(d)), -E, E),
        "round_rms_ratio": np.clip(np.round(np.log2(r)), -E, E),
        "floor_d": np.clip(np.floor(np.log2(d)), -E, E),
        "ceil_d": np.clip(np.ceil(np.log2(d)), -E, E),
    }
    v_f32 = w["self_attn.v_proj.weight"]
    o_f32 = w["self_attn.o_proj.weight"]
    vinfo = {}
    for name, e in variants.items():
        dp = np.exp2(e)
        dp_f32 = dp.astype(np.float32)
        o_scale = np.ones(audit.Q_DIM, dtype=np.float32)
        o_scale /= dp_f32[c_of_col]
        nonid = int((dp != 1.0).sum())
        ex_v = audit_bf16_exactness = None
        # BF16 exactness of application
        scaled_v = v_f32 * dp_f32[:, None]
        lhs = audit.bf16_round_f64_np(scaled_v.astype(np.float64))
        rhs = audit.bf16_round_f64_np(v_f32.astype(np.float64)) * dp[:, None]
        dev_v = float(np.abs(lhs - rhs).max())
        scaled_o = o_f32 * o_scale[None, :]
        lhs_o = audit.bf16_round_f64_np(scaled_o.astype(np.float64))
        rhs_o = audit.bf16_round_f64_np(o_f32.astype(np.float64)) * o_scale.astype(np.float64)[None, :]
        dev_o = float(np.abs(lhs_o - rhs_o).max())
        vinfo[name] = {"exponents": sorted(set(e.astype(int).tolist())),
                       "nonidentity_channels": nonid,
                       "bf16_exactness_v_rows_max_dev": dev_v,
                       "bf16_exactness_o_cols_max_dev": dev_o}
        audit.log(f"variant {name}: exponents {vinfo[name]['exponents']} nonid={nonid} "
                  f"exactness dev v={dev_v} o={dev_o}")
    out["variants"] = vinfo
    del w, v_f32, o_f32
    gc.collect()

    # one stock module, sequential arms
    layer = DecoderLayer(text_config, 0)
    if not (layer.is_sliding and layer.self_attn.use_rope):
        raise AssertionError('layer.is_sliding and layer.self_attn.use_rope')

    def load_arm(transform, dtype="bf16"):
        mw = {}
        for rel, arr in stream():
            if transform is not None:
                arr = transform(rel, arr)
            mw[rel] = audit.np_f32_to_mlx_bf16(arr) if dtype == "bf16" else mx.array(
                np.ascontiguousarray(arr, dtype=np.float32))
            del arr
        mx.eval(*mw.values())
        layer.load_weights(mw, strict=True)
        del mw
        mx.clear_cache()

    def run_forward():
        outs = []
        for h in inputs:
            mask = create_attention_mask(h, None, window_size=audit.SLIDING_WINDOW)
            o = layer(h, mask=mask, cache=None)
            mx.eval(o)
            outs.append(np.array(o.astype(mx.float32)))
        return outs

    load_arm(None)
    ref = run_forward()
    audit.log("orig_bf16 reference done")

    arms = {}
    for name, e in variants.items():
        dp_f32 = np.exp2(e).astype(np.float32)
        t, _ = audit.make_dv_transform(dp_f32, c_of_col)
        load_arm(t)
        outs = run_forward()
        per = audit.max_abs_per(ref, outs)
        arms[name] = {"per_passage_max_abs_diff": per, "max_abs_diff": max(per),
                      "nonidentity_channels": vinfo[name]["nonidentity_channels"]}
        audit.log(f"arm {name}: max_abs={max(per):.6e} per-passage={per}")
        del outs
        gc.collect(); mx.clear_cache()

    out["arms"] = arms
    out["peak_rss_bytes"] = audit.peak_rss()
    Path("<TMP>/pow2_followup_result.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("=== POW2 FOLLOWUP ===")
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
