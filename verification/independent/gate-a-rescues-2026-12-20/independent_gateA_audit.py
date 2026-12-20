#!/usr/bin/env python3
"""Independent READ-ONLY audit of FAIL_LIVE_GAUGE_GATE_A evidence (layer 0 only).

Does NOT import or call scripts/verify_muse_gauges_live.py. Re-derives every
gauge from the receipt formulas + installed language.py, strict-loads one real
DecoderLayer(0), runs original and gauged weights sequentially through that one
stock module with the correct mask/RoPE, and compares per-passage max-abs values
to the producer receipt. Temporary files only under <TMP>. No held-out data.

Arms:
  (1) no-op BF16 original vs reloaded identical weights
  (2) D_v-only BF16, receipt channel-RMS formula, independent v-row/o-col mapping
  (3) power-of-two D_v rescue d_pow2 = 2^round(log2(d_rms)), documented bounds,
      applied exactly in BF16 to v rows and reciprocally to o columns
      (two readings of d_rms: literal clamped d, and pre-sqrt RMS ratio)
  (4) G1-input BF16: diag(H_A), equal-weight column mean-square, exact BF16
      storage sequence, d_ex only inside projection columns
  (5) FP32 sanity versions of D_v and G1
  (6) CORRECTED omit-attn-gate must-fail control (input_layernorm changed,
      q/k/v columns scaled, attn.gate_proj completely unscaled) plus the
      producer's weaker variant (gate merely omitted from w_col_sq mean but
      still scaled)
"""
from __future__ import annotations

import gc
import hashlib
import inspect
import json
import math
import platform
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from mlx_vlm.models.base import create_attention_mask
from mlx_vlm.models.muse_glimmer.config import TextConfig
from mlx_vlm.models.muse_glimmer.language import DecoderLayer, RMSNormNoScale

ROOT = Path("<PROJECT_ROOT>")
MODEL_DIR = ROOT / "models" / "bf16"
CAL_PATH = ROOT / "eval" / "data" / "calibration" / "wikitext.jsonl"
PREREG_PATH = ROOT / "prereg_muse_glimmer_15_m1max.json"
CAL_RECEIPT_PATH = ROOT / "receipts" / "calibrate-layers0-3-text.json"
GAUGE_RECEIPT_PATH = ROOT / "receipts" / "gauge-parity-layer0-3.json"
H_DIR = ROOT / "quant" / "calibration-layers0-3-text" / "layer0"
OUT_PATH = Path("<TMP>/independent_gateA_result.json")

LAYER = 0
HIDDEN = 6656
INTER = 19968
N_Q = 32
N_KV = 2
HD = 128
GQA = N_Q // N_KV          # 16 query heads per KV head
Q_DIM = N_Q * HD           # 4096
KV_DIM = N_KV * HD         # 256
SLIDING_WINDOW = 2048
EMBED_KEY = "model.language_model.embed_tokens.weight"
PREFIX = f"model.language_model.layers.{LAYER}."
G1_INPUT_PROJS = ["self_attn.q_proj.weight", "self_attn.k_proj.weight",
                  "self_attn.v_proj.weight", "self_attn.gate_proj.weight"]
EXPECTED_SHAPES = {
    "input_layernorm.weight": (HIDDEN,),
    "post_attention_layernorm.weight": (HIDDEN,),
    "pre_feedforward_layernorm.weight": (HIDDEN,),
    "post_feedforward_layernorm.weight": (HIDDEN,),
    "self_attn.q_proj.weight": (Q_DIM, HIDDEN),
    "self_attn.k_proj.weight": (KV_DIM, HIDDEN),
    "self_attn.v_proj.weight": (KV_DIM, HIDDEN),
    "self_attn.gate_proj.weight": (Q_DIM, HIDDEN),
    "self_attn.o_proj.weight": (HIDDEN, Q_DIM),
    "mlp.gate_proj.weight": (INTER, HIDDEN),
    "mlp.up_proj.weight": (INTER, HIDDEN),
    "mlp.down_proj.weight": (HIDDEN, INTER),
}
H_TAP_FILES = {
    "A": "hessian_tapA_post_input_layernorm.npy",
    "B": "hessian_tapB_post_sigmoid_gate_attn_output.npy",
    "C": "hessian_tapC_post_pre_feedforward_layernorm.npy",
    "D": "hessian_tapD_post_swiglu.npy",
}
MOMENT_CHUNK_ROWS = 256
H_DIAG_CHUNK = 512
POW2_E_MAX = 4  # documented bound: exponent clamp for the pow2 rescue

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time()-T0:7.1f}s][rss {peak_rss()/2**30:6.2f} GiB] {msg}", flush=True)


def peak_rss() -> int:
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v if sys.platform == "darwin" else v * 1024


def sha256_file(path: Path) -> str:
    d = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            d.update(chunk)
    return d.hexdigest()


def bf16_round_f64_np(x: np.ndarray) -> np.ndarray:
    """FP64 -> BF16 (RNE) -> FP64, via torch."""
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64))
    return t.to(torch.bfloat16).to(torch.float64).numpy()


def np_f32_to_mlx_bf16(arr: np.ndarray) -> mx.array:
    """FP32 numpy -> MLX BF16 via torch RNE + uint16 view handoff."""
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    b = t.to(torch.bfloat16)
    bits = mx.array(b.view(torch.uint16).numpy())
    return bits.view(mx.bfloat16)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


# ---------------------------------------------------------------------------
# Hash verification BEFORE any calibration data is read
# ---------------------------------------------------------------------------

def verify_hashes() -> dict:
    prereg_bytes = PREREG_PATH.read_bytes()
    prereg = json.loads(prereg_bytes.decode("utf-8"))
    require(prereg.get("schema") == "muse-glimmer-15-prereg-v1", "prereg schema")
    require(prereg.get("status") == "FROZEN_BEFORE_QUANTIZATION", "prereg not frozen")

    tok_sha = sha256_file(MODEL_DIR / "tokenizer.json")
    require(tok_sha == prereg["tokenizer_sha256"], "tokenizer sha mismatch")

    cal_entry = next(f for f in prereg["files"]
                     if f["path"] == "eval/data/calibration/wikitext.jsonl")
    cal_sha = sha256_file(CAL_PATH)
    require(cal_sha == cal_entry["sha256"], "calibration sha mismatch")

    cal_receipt = json.loads(CAL_RECEIPT_PATH.read_bytes().decode("utf-8"))
    require(cal_receipt.get("status") == "PASS_CALIBRATION_LAYERS0_3_TEXT_PILOT",
            "calibrate receipt not PASS")
    require(cal_receipt["integrity"]["tokenizer_sha256"] == tok_sha, "receipt tok sha")
    require(cal_receipt["integrity"]["calibration_sha256"] == cal_sha, "receipt cal sha")

    h_shas = {}
    layer_entry = next(l for l in cal_receipt["layers"] if l["layer"] == LAYER)
    for tap, entry in layer_entry["taps"].items():
        p = H_DIR / entry["verification"]["path"]
        require(p.exists(), f"missing H file {p}")
        actual = sha256_file(p)
        require(actual == entry["verification"]["sha256"], f"H tap {tap} sha mismatch")
        h_shas[tap] = actual
    log("hashes verified: prereg/tokenizer/wikitext/calibrate-receipt/4 H taps (layer 0)")

    return {
        "prereg_sha256": hashlib.sha256(prereg_bytes).hexdigest(),
        "tokenizer_sha256": tok_sha,
        "calibration_sha256": cal_sha,
        "calibrate_receipt_sha256": sha256_file(CAL_RECEIPT_PATH),
        "h_shas_layer0": h_shas,
        "embed_full_key_sha256_expected": cal_receipt["embed"]["full_key_sha256"],
        "verified_before_data_read": True,
    }


# ---------------------------------------------------------------------------
# Frozen passages + embed rows (safe_open, gathered rows)
# ---------------------------------------------------------------------------

def load_passages():
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    rows = []
    with CAL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    require(len(rows) == 16, f"expected 16 passages, got {len(rows)}")
    all_ids = []
    for row in rows:
        ids = tokenizer.encode(row["text"]).ids
        require(len(ids) == row["tokens"], f"token count mismatch row {row['source_row']}")
        all_ids.append(ids)
    log(f"16 frozen passages tokenized; total N={sum(len(i) for i in all_ids)}; "
        f"max len={max(len(i) for i in all_ids)} (sliding window {SLIDING_WINDOW})")
    return rows, all_ids


def locate_keys():
    shards = sorted(MODEL_DIR.glob("model-*.safetensors"))
    require(len(shards) == 12, f"expected 12 shards, got {len(shards)}")
    loc = {}
    embed_shard = None
    for shard in shards:
        with safe_open(shard, framework="pt") as h:
            for key in h.keys():
                if key == EMBED_KEY:
                    embed_shard = shard
                elif key.startswith(PREFIX):
                    loc[key] = shard
    require(embed_shard is not None, "embed key not found")
    expected = {PREFIX + n for n in EXPECTED_SHAPES}
    require(set(loc) == expected, "layer-0 tensor set mismatch")
    log(f"layer-0 keys located across {len(set(loc.values()))} shards; embed in {embed_shard.name}")
    return loc, embed_shard


def load_embed_rows(embed_shard: Path, all_ids, expected_sha: str):
    """Stream full-key SHA over uint16 views in row chunks, then gather unique rows."""
    with safe_open(embed_shard, framework="pt") as h:
        sl = h.get_slice(EMBED_KEY)
        require(tuple(sl.get_shape()) == (202048, HIDDEN), f"embed shape {sl.get_shape()}")
        digest = hashlib.sha256()
        for r0 in range(0, 202048, 2048):
            blk = sl[r0:r0 + 2048]
            digest.update(blk.view(torch.uint16).numpy().tobytes())
        full_sha = digest.hexdigest()
        require(full_sha == expected_sha, "embed full-key sha mismatch")
        log(f"embed full-key SHA-256 verified: {full_sha[:16]}...")
        unique_ids = sorted({i for ids in all_ids for i in ids})
        rows_np = np.empty((len(unique_ids), HIDDEN), dtype=np.float32)
        for idx, tok in enumerate(unique_ids):
            rows_np[idx] = sl[tok].to(torch.float32).numpy()
    log(f"gathered {len(unique_ids)} unique embed rows via safe_open slices")
    return rows_np, unique_ids, full_sha


# ---------------------------------------------------------------------------
# Layer-0 weight streaming
# ---------------------------------------------------------------------------

def make_streamer(loc):
    by_shard = {}
    for key, shard in loc.items():
        by_shard.setdefault(shard, []).append(key)

    def stream():
        for shard in sorted(by_shard):
            with safe_open(shard, framework="pt") as h:
                for key in sorted(by_shard[shard]):
                    rel = key[len(PREFIX):]
                    t = h.get_tensor(key)
                    require(tuple(t.shape) == EXPECTED_SHAPES[rel], f"shape {key}")
                    require(t.dtype == torch.bfloat16, f"not BF16: {key}")
                    arr = t.to(torch.float32).numpy()
                    del t
                    yield rel, arr
    return stream


def load_weights_f32(stream):
    w = {}
    for rel, arr in stream():
        w[rel] = arr
    require(len(w) == 12, f"expected 12 tensors, got {len(w)}")
    return w


# ---------------------------------------------------------------------------
# H diagonal
# ---------------------------------------------------------------------------

def read_h_diagonal(tap: str) -> np.ndarray:
    path = H_DIR / H_TAP_FILES[tap]
    H = np.load(path, mmap_mode="r")
    require(H.shape == (HIDDEN, HIDDEN), f"H shape {H.shape}")
    diag = np.empty(HIDDEN, dtype=np.float64)
    for i in range(0, HIDDEN, H_DIAG_CHUNK):
        j = min(i + H_DIAG_CHUNK, HIDDEN)
        block = np.array(H[i:j, i:j])
        diag[i:j] = np.diag(block).astype(np.float64)
    del H
    require(bool(np.isfinite(diag).all()), "non-finite diag")
    require(bool((diag >= 0).all()), "negative diag")
    return diag


# ---------------------------------------------------------------------------
# Gauge parameter computation (independent re-derivation from receipt formulas)
# ---------------------------------------------------------------------------

def column_mean_squares_f64(P: np.ndarray) -> np.ndarray:
    """Per-column mean-square of an FP32 (rows, HIDDEN) projection, FP64, chunked."""
    acc = np.zeros(HIDDEN, dtype=np.float64)
    for r0 in range(0, P.shape[0], MOMENT_CHUNK_ROWS):
        block = P[r0:r0 + MOMENT_CHUNK_ROWS].astype(np.float64)
        acc += (block * block).sum(axis=0)
        del block
    return acc / float(P.shape[0])


def w_col_sq_equal_weight(weights_f32, proj_keys):
    """Receipt: equal-weight mean of per-column mean-squares across projections."""
    acc = np.zeros(HIDDEN, dtype=np.float64)
    for key in proj_keys:
        acc += column_mean_squares_f64(weights_f32[key])
    return acc / float(len(proj_keys))


def compute_g1(norm_weight_f32, w_col_sq_f64, act_x2_f64):
    """Receipt G1: gamma=1+w; d=clamp(((act_x2+1e-8)/(w_col_sq+1e-8))^0.25,0.1,10);
    BF16 storage: tg=BF16(gamma/d); w_new=BF16(FP64(tg)-1); gamma_new=1+FP64(w_new);
    d_ex=gamma/gamma_new; guards |gamma|>=1e-4, |gamma_new|>=1e-6 else d_ex=1, orig."""
    w = norm_weight_f32.astype(np.float64)
    gamma = 1.0 + w
    act = np.maximum(act_x2_f64, 0.0)
    wcs = np.maximum(w_col_sq_f64, 0.0)
    d_raw = np.power((act + 1e-8) / (wcs + 1e-8), 0.25)
    d = np.clip(d_raw, 0.1, 10.0)
    tg = bf16_round_f64_np(gamma / d)
    w_new = bf16_round_f64_np(tg - 1.0)
    gamma_new = 1.0 + w_new
    guard_gamma = np.abs(gamma) >= 1e-4
    guard_gamma_new = np.abs(gamma_new) >= 1e-6
    valid = guard_gamma & guard_gamma_new
    d_ex = np.where(valid, gamma / np.where(valid, gamma_new, 1.0), 1.0)
    w_final = np.where(valid, w_new, w)
    return {
        "d_ex_f64": d_ex, "d_ex_f32": d_ex.astype(np.float32),
        "w_new_f32": w_final.astype(np.float32),
        "d_f64": d,
        "clamp_lo_count": int((d_raw < 0.1).sum()),
        "clamp_hi_count": int((d_raw > 10.0).sum()),
        "fallback_count": int((~valid).sum()),
        "guard_gamma_fail_count": int((~guard_gamma).sum()),
        "guard_gamma_new_fail_count": int((~guard_gamma_new).sum()),
        "d_ex_min": float(d_ex.min()), "d_ex_max": float(d_ex.max()),
        "d_min": float(d.min()), "d_max": float(d.max()),
        "nonidentity": bool((np.abs(d_ex - 1.0) > 0).any() or (np.abs(w_final - w) > 0).any()),
    }


def o_col_to_kv_channel() -> np.ndarray:
    """INDEPENDENT mapping, derived column-side from the receipt formula
    'o_proj columns {q*128+hd : q in GQA group of c//128}':
    o_proj column j belongs to query head q=j//128, head dim hd=j%128;
    query head q attends to KV head q//GQA; KV channel c = (q//GQA)*128 + hd."""
    j = np.arange(Q_DIM)
    q = j // HD
    hd = j % HD
    return (q // GQA) * HD + hd


def receipt_channel_to_o_cols(c: int) -> list[int]:
    """Receipt-formula direction: channel c -> its GQA o_proj columns."""
    kv = c // HD
    hd = c % HD
    return [(kv * GQA + g) * HD + hd for g in range(GQA)]


def compute_dv(v_f32: np.ndarray, o_f32: np.ndarray) -> dict:
    """Receipt D_v: per KV channel c in [0,256): source_rms=RMS(v_proj row c);
    dest_rms=RMS(o_proj columns of the GQA group); d=clamp(sqrt(dest/source),0.1,10)."""
    v64 = v_f32.astype(np.float64)
    source_rms = np.empty(KV_DIM, dtype=np.float64)
    for c in range(KV_DIM):
        row = v64[c, :]
        source_rms[c] = math.sqrt(float((row * row).mean()))

    # o_proj per-column mean-square, FP64 chunked over rows
    col_ss = np.zeros(Q_DIM, dtype=np.float64)
    for r0 in range(0, o_f32.shape[0], MOMENT_CHUNK_ROWS):
        block = o_f32[r0:r0 + MOMENT_CHUNK_ROWS].astype(np.float64)
        col_ss += (block * block).sum(axis=0)
        del block
    col_ms = col_ss / float(o_f32.shape[0])

    # dest mean-square per channel via the independent column-side mapping:
    # channel c=(kv,hd) pools columns {(kv*GQA+g)*HD+hd}; reshape groups exactly so.
    dest_ms = col_ms.reshape(N_KV, GQA, HD).mean(axis=1).reshape(KV_DIM)
    dest_rms = np.sqrt(dest_ms)

    # cross-check the two mapping directions agree
    c_of_col = o_col_to_kv_channel()
    for c in range(KV_DIM):
        mine = sorted(np.where(c_of_col == c)[0].tolist())
        require(mine == sorted(receipt_channel_to_o_cols(c)), f"mapping mismatch c={c}")

    require(bool(np.isfinite(source_rms).all() and (source_rms > 0).all()), "bad source_rms")
    require(bool(np.isfinite(dest_rms).all() and (dest_rms > 0).all()), "bad dest_rms")
    r = dest_rms / source_rms          # pre-sqrt channel-RMS ratio ("d_rms" reading B)
    d_raw = np.sqrt(r)
    d = np.clip(d_raw, 0.1, 10.0)
    return {
        "d_f64": d, "d_f32": d.astype(np.float32),
        "source_rms": source_rms, "dest_rms": dest_rms, "rms_ratio": r,
        "clamp_lo_count": int((d_raw < 0.1).sum()),
        "clamp_hi_count": int((d_raw > 10.0).sum()),
        "d_min": float(d.min()), "d_max": float(d.max()),
        "nonidentity": bool((np.abs(d - 1.0) > 1e-12).any()),
        "c_of_col": c_of_col,
    }


def pow2_rescue(x: np.ndarray, e_max: int = POW2_E_MAX):
    """d_pow2 = 2^round(log2(x)) with exponent clamped to [-e_max, e_max].
    Bounds rationale: keeps per-channel scaling within [2^-4, 2^4]; with BF16
    weight magnitudes ~1e-2..1e-1 and activations O(10..100) this is far from
    BF16 overflow (~3.4e38) and subnormal underflow (~1.2e-38); powers of two are
    exactly representable in BF16/FP32 and multiply/divide exactly (no mantissa
    change), so the gauge is applied EXACTLY in BF16 storage."""
    e = np.round(np.log2(x))
    e = np.clip(e, -e_max, e_max)
    return np.exp2(e), e.astype(int)


# ---------------------------------------------------------------------------
# Transforms (FP32 numpy in/out; BF16 cast happens at load)
# ---------------------------------------------------------------------------

def make_dv_transform(d_f32: np.ndarray, c_of_col: np.ndarray):
    o_scale = np.ones(Q_DIM, dtype=np.float32)
    o_scale /= d_f32[c_of_col]          # FP32 elementwise division, each column once
    def t(rel, arr):
        if rel == "self_attn.v_proj.weight":
            return arr * d_f32[:, None]
        if rel == "self_attn.o_proj.weight":
            return arr * o_scale[None, :]
        return arr
    return t, o_scale


def make_g1_transform(params: dict, projs_scaled: list[str]):
    d_ex_f32 = params["d_ex_f32"]
    w_new_f32 = params["w_new_f32"]
    def t(rel, arr):
        if rel in projs_scaled:
            return arr * d_ex_f32[None, :]   # d_ex ONLY inside projection columns
        if rel == "input_layernorm.weight":
            return w_new_f32.copy()
        return arr
    return t


# ---------------------------------------------------------------------------
# Forward helpers
# ---------------------------------------------------------------------------

def max_abs_per(ref, out):
    return [float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
            for a, b in zip(ref, out)]


def rel_per(ref, out):
    res = []
    for a, b in zip(ref, out):
        af = a.astype(np.float64); bf = b.astype(np.float64)
        num = float(np.abs(af - bf).max())
        den = max(float(np.abs(af).max()), 1e-30)
        res.append(num / den)
    return res


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    result = {
        "audit": "independent-readonly-FAIL_LIVE_GAUGE_GATE_A-layer0",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0], "mlx": mx.__version__,
            "numpy": np.__version__, "torch": torch.__version__,
            "platform": platform.platform(),
            "mx_default_device": str(mx.default_device()),
            "metal_available": bool(mx.metal.is_available()),
        },
    }

    hashes = verify_hashes()
    result["hashes"] = hashes

    rows, all_ids = load_passages()
    result["passages"] = {"n": len(rows), "tokens": [r["tokens"] for r in rows],
                          "source_rows": [r["source_row"] for r in rows]}

    config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    require(config.get("model_type") == "muse_glimmer", "model_type")
    text_json = config["text_config"]
    require(text_json["layer_types"][LAYER] == "sliding_attention", "layer type")
    require(float(text_json["layer_rope_theta"][LAYER]) == 500000.0, "rope theta")
    require(text_json["sliding_window"] == SLIDING_WINDOW, "sliding window")
    kwargs = {k: v for k, v in text_json.items()
              if k in inspect.signature(TextConfig).parameters}
    text_config = TextConfig(**kwargs)

    loc, embed_shard = locate_keys()
    embed_rows_np, unique_ids, embed_sha = load_embed_rows(
        embed_shard, all_ids, hashes["embed_full_key_sha256_expected"])
    result["hashes"]["embed_full_key_sha256_actual"] = embed_sha
    result["embed"] = {"unique_rows": len(unique_ids)}

    # Layer-0 inputs: gathered embed rows -> RMSNormNoScale (stock TextModel input path)
    embed_norm = RMSNormNoScale(text_config.rms_norm_eps)
    pos_of = {t: i for i, t in enumerate(unique_ids)}
    embed_rows_mlx = mx.array(embed_rows_np).astype(mx.bfloat16)
    mx.eval(embed_rows_mlx)
    del embed_rows_np
    inputs = []
    for ids in all_ids:
        x_ids = mx.array([pos_of[i] for i in ids])[None, :]
        h = embed_norm(embed_rows_mlx[x_ids])
        require(tuple(h.shape) == (1, len(ids), HIDDEN), f"hidden shape {h.shape}")
        require(h.dtype == mx.bfloat16, f"hidden dtype {h.dtype}")
        inputs.append(h)
    mx.eval(*inputs)
    del embed_rows_mlx, embed_norm
    gc.collect(); mx.clear_cache()
    log(f"layer-0 inputs ready: {len(inputs)} passages BF16")

    # --- gauge parameters (FP32 weights loaded once, then freed) ---
    stream = make_streamer(loc)
    weights_f32 = load_weights_f32(stream)
    log("layer-0 12 BF16 tensors loaded as FP32 numpy for moment computation")

    diag_HA = read_h_diagonal("A")
    log(f"diag(H_A) read: min={diag_HA.min():.6e} max={diag_HA.max():.6e}")

    wcs_full = w_col_sq_equal_weight(weights_f32, G1_INPUT_PROJS)
    g1_full = compute_g1(weights_f32["input_layernorm.weight"], wcs_full, diag_HA)
    del wcs_full
    wcs_omit = w_col_sq_equal_weight(weights_f32, G1_INPUT_PROJS[:3])  # omit attn.gate
    g1_omit = compute_g1(weights_f32["input_layernorm.weight"], wcs_omit, diag_HA)
    del wcs_omit
    log(f"G1-input full: d_ex[{g1_full['d_ex_min']:.6f},{g1_full['d_ex_max']:.6f}] "
        f"d[{g1_full['d_min']:.6f},{g1_full['d_max']:.6f}] clamp_lo/hi="
        f"{g1_full['clamp_lo_count']}/{g1_full['clamp_hi_count']} fb={g1_full['fallback_count']}")
    log(f"G1-input omit-gate: d_ex[{g1_omit['d_ex_min']:.6f},{g1_omit['d_ex_max']:.6f}] "
        f"d[{g1_omit['d_min']:.6f},{g1_omit['d_max']:.6f}] clamp_lo/hi="
        f"{g1_omit['clamp_lo_count']}/{g1_omit['clamp_hi_count']} fb={g1_omit['fallback_count']}")

    dv = compute_dv(weights_f32["self_attn.v_proj.weight"],
                    weights_f32["self_attn.o_proj.weight"])
    log(f"D_v: d[{dv['d_min']:.16f},{dv['d_max']:.16f}] clamp_lo/hi="
        f"{dv['clamp_lo_count']}/{dv['clamp_hi_count']} nonidentity={dv['nonidentity']}")

    # power-of-two rescue variants
    d_pow2_A, e_A = pow2_rescue(dv["d_f64"])            # literal: nearest pow2 to clamped d
    d_pow2_B, e_B = pow2_rescue(dv["rms_ratio"])         # d_rms := pre-sqrt RMS ratio
    nonid_A = int((d_pow2_A != 1.0).sum())
    nonid_B = int((d_pow2_B != 1.0).sum())
    log(f"pow2 variant A (2^round(log2(d))): exponents {sorted(set(e_A.tolist()))}, "
        f"nonidentity channels={nonid_A}/256")
    log(f"pow2 variant B (2^round(log2(dest_rms/source_rms)))): exponents "
        f"{sorted(set(e_B.tolist()))}, nonidentity channels={nonid_B}/256")

    # exactness of BF16 application for variant B (and A): BF16(w*d_pow2) == BF16(w)*d_pow2
    def bf16_exactness(w_f32, scale_f32, axis):
        scaled = w_f32 * (scale_f32[:, None] if axis == 0 else scale_f32[None, :])
        lhs = bf16_round_f64_np(scaled.astype(np.float64))
        base = bf16_round_f64_np(w_f32.astype(np.float64))
        rhs = base * (scale_f32.astype(np.float64)[:, None] if axis == 0
                      else scale_f32.astype(np.float64)[None, :])
        return float(np.abs(lhs - rhs).max())

    v_f32 = weights_f32["self_attn.v_proj.weight"]
    o_f32 = weights_f32["self_attn.o_proj.weight"]
    c_of_col = dv["c_of_col"]
    exact = {}
    for name, dp in (("A", d_pow2_A), ("B", d_pow2_B)):
        dp_f32 = dp.astype(np.float32)
        o_scale = np.ones(Q_DIM, dtype=np.float32)
        o_scale /= dp_f32[c_of_col]
        exact[name] = {
            "v_rows_max_abs_deviation": bf16_exactness(v_f32, dp_f32, axis=0),
            "o_cols_max_abs_deviation": bf16_exactness(o_f32, o_scale, axis=1),
        }
    log(f"pow2 BF16 exactness: {exact}")

    result["params"] = {
        "d_v": {k: dv[k] for k in ("d_min", "d_max", "clamp_lo_count", "clamp_hi_count",
                                   "nonidentity")},
        "d_v_source_rms_range": [float(dv["source_rms"].min()), float(dv["source_rms"].max())],
        "d_v_dest_rms_range": [float(dv["dest_rms"].min()), float(dv["dest_rms"].max())],
        "d_v_rms_ratio_range": [float(dv["rms_ratio"].min()), float(dv["rms_ratio"].max())],
        "mapping_crosscheck": "column-side c(j)=((j//128)//16)*128+(j%128) == receipt "
                              "channel-side cols(c) for all 256 channels: True",
        "pow2_variant_A_literal_d": {
            "definition": "d_pow2 = 2^round(log2(d)) with d the receipt clamped d; "
                          f"exponent clamp +/-{POW2_E_MAX}",
            "exponents": sorted(set(e_A.tolist())), "nonidentity_channels": nonid_A,
            "bf16_exactness": exact["A"],
        },
        "pow2_variant_B_rms_ratio": {
            "definition": "d_pow2 = 2^round(log2(d_rms)) with d_rms = dest_rms/source_rms "
                          "(the pre-sqrt channel-RMS ratio inside receipt d=clamp(sqrt(d_rms),0.1,10)); "
                          f"exponent clamp +/-{POW2_E_MAX}",
            "exponents": sorted(set(e_B.tolist())), "nonidentity_channels": nonid_B,
            "bf16_exactness": exact["B"],
        },
        "g1_input_full": {k: g1_full[k] for k in (
            "d_ex_min", "d_ex_max", "d_min", "d_max", "clamp_lo_count", "clamp_hi_count",
            "fallback_count", "guard_gamma_fail_count", "guard_gamma_new_fail_count",
            "nonidentity")},
        "g1_input_omit_gate": {k: g1_omit[k] for k in (
            "d_ex_min", "d_ex_max", "d_min", "d_max", "clamp_lo_count", "clamp_hi_count",
            "fallback_count", "guard_gamma_fail_count", "guard_gamma_new_fail_count",
            "nonidentity")},
    }

    del weights_f32, v_f32, o_f32
    gc.collect()
    log("FP32 numpy weights freed; arms will stream from disk")

    # --- ONE stock module, sequential arms ---
    layer = DecoderLayer(text_config, LAYER)
    require(layer.is_sliding is True, "is_sliding")
    require(layer.self_attn.use_rope is True, "use_rope")
    require(layer.self_attn.sliding_window == SLIDING_WINDOW, "sliding_window")
    log("DecoderLayer(0) instantiated: is_sliding=True, use_rope=True (theta 500000)")

    def load_arm(transform, dtype):
        mw = {}
        for rel, arr in stream():
            if transform is not None:
                arr = transform(rel, arr)
            if dtype == "bf16":
                mw[rel] = np_f32_to_mlx_bf16(arr)
            else:
                mw[rel] = mx.array(np.ascontiguousarray(arr, dtype=np.float32))
            del arr
        mx.eval(*mw.values())
        layer.load_weights(mw, strict=True)
        del mw
        mx.clear_cache()

    def run_forward(dtype):
        outs = []
        for h in inputs:
            h_in = h.astype(mx.float32) if dtype == "fp32" else h
            mask = create_attention_mask(h_in, None, window_size=SLIDING_WINDOW)
            out = layer(h_in, mask=mask, cache=None)
            mx.eval(out)
            outs.append(np.array(out.astype(mx.float32)))
        return outs

    arms = {}

    def run_arm(name, transform, dtype, ref_name):
        load_arm(transform, dtype)
        outs = run_forward(dtype)
        ref = arms[ref_name]["outputs"]
        per_abs = max_abs_per(ref, outs)
        per_rel = rel_per(ref, outs)
        arms[name] = {
            "dtype": dtype, "reference": ref_name,
            "per_passage_max_abs_diff": per_abs,
            "max_abs_diff": max(per_abs),
            "per_passage_max_rel_diff": per_rel,
            "max_rel_diff": max(per_rel),
            "outputs": outs,
        }
        log(f"arm {name} ({dtype}) vs {ref_name}: max_abs={max(per_abs):.6e} "
            f"max_rel={max(per_rel):.3e}")
        del outs
        gc.collect(); mx.clear_cache()

    # references
    load_arm(None, "bf16")
    arms["orig_bf16"] = {"dtype": "bf16", "outputs": run_forward("bf16")}
    log("orig_bf16 reference done")
    load_arm(None, "fp32")
    arms["orig_fp32"] = {"dtype": "fp32", "outputs": run_forward("fp32")}
    log("orig_fp32 reference done")

    # (1) no-op BF16: reload identical weights through the same code path
    run_arm("noop_bf16", None, "bf16", "orig_bf16")

    # (2) D_v-only BF16 + (5) FP32
    dv_t, _ = make_dv_transform(dv["d_f32"], c_of_col)
    run_arm("d_v_only_bf16", dv_t, "bf16", "orig_bf16")
    run_arm("d_v_only_fp32", dv_t, "fp32", "orig_fp32")

    # (3) power-of-two rescues, BF16
    dvA_t, _ = make_dv_transform(d_pow2_A.astype(np.float32), c_of_col)
    run_arm("d_v_pow2_literal_bf16", dvA_t, "bf16", "orig_bf16")
    dvB_t, _ = make_dv_transform(d_pow2_B.astype(np.float32), c_of_col)
    run_arm("d_v_pow2_rmsratio_bf16", dvB_t, "bf16", "orig_bf16")

    # (4) G1-input BF16 + (5) FP32 (d_ex only inside projection columns)
    g1_t = make_g1_transform(g1_full, G1_INPUT_PROJS)
    run_arm("g1_input_only_bf16", g1_t, "bf16", "orig_bf16")
    run_arm("g1_input_only_fp32", g1_t, "fp32", "orig_fp32")

    # (6) omit-attn-gate controls, FP32 (must-fail threshold 1e-4)
    weak_t = make_g1_transform(g1_omit, G1_INPUT_PROJS)          # producer's weaker variant
    run_arm("nc_omitgate_weak_fp32", weak_t, "fp32", "orig_fp32")
    corr_t = make_g1_transform(g1_omit, G1_INPUT_PROJS[:3])       # CORRECTED: gate unscaled
    run_arm("nc_omitgate_corrected_fp32", corr_t, "fp32", "orig_fp32")
    corr_full_t = make_g1_transform(g1_full, G1_INPUT_PROJS[:3])  # corrected, full params
    run_arm("nc_omitgate_corrected_fullparams_fp32", corr_full_t, "fp32", "orig_fp32")
    run_arm("nc_omitgate_corrected_bf16", corr_t, "bf16", "orig_bf16")  # info

    # strip outputs, keep metrics
    for name in arms:
        arms[name].pop("outputs", None)
    result["arms"] = arms

    # --- receipt comparison (read-only) ---
    receipt = json.loads(GAUGE_RECEIPT_PATH.read_bytes().decode("utf-8"))
    r0 = next(l for l in receipt["layers"] if l["layer"] == LAYER)

    def cmp_per_passage(mine, theirs):
        deltas = [abs(a - b) for a, b in zip(mine, theirs)]
        return {"match_exact": all(d == 0.0 for d in deltas), "max_delta": max(deltas)}

    comp = {}
    comp["noop_bf16"] = cmp_per_passage(
        arms["noop_bf16"]["per_passage_max_abs_diff"],
        r0["noop_bf16"]["per_passage_max_abs_diff"])
    comp["d_v_only_bf16"] = cmp_per_passage(
        arms["d_v_only_bf16"]["per_passage_max_abs_diff"],
        r0["bf16_arms"]["d_v_only"]["per_passage_max_abs_diff"])
    comp["g1_input_only_bf16"] = cmp_per_passage(
        arms["g1_input_only_bf16"]["per_passage_max_abs_diff"],
        r0["bf16_arms"]["g1_input_only"]["per_passage_max_abs_diff"])
    comp["d_v_only_fp32"] = cmp_per_passage(
        arms["d_v_only_fp32"]["per_passage_max_abs_diff"],
        r0["fp32_arms"]["d_v_only"]["per_passage_max_abs_diff"])
    comp["g1_input_only_fp32"] = cmp_per_passage(
        arms["g1_input_only_fp32"]["per_passage_max_abs_diff"],
        r0["fp32_arms"]["g1_input_only"]["per_passage_max_abs_diff"])
    comp["nc_omitgate_weak_fp32_vs_producer_nc"] = cmp_per_passage(
        arms["nc_omitgate_weak_fp32"]["per_passage_max_abs_diff"],
        r0["negative_controls"]["g1_input_omit_attn_gate"]["per_passage_max_abs_diff"])
    comp["params_d_v"] = {
        "my_d_min": dv["d_min"], "receipt_d_min": r0["d_v"]["d_min"],
        "my_d_max": dv["d_max"], "receipt_d_max": r0["d_v"]["d_max"],
        "d_min_match": dv["d_min"] == r0["d_v"]["d_min"],
        "d_max_match": dv["d_max"] == r0["d_v"]["d_max"],
    }
    comp["params_g1_input"] = {
        "my": result["params"]["g1_input_full"],
        "receipt": {k: r0["g1_input"][k] for k in (
            "d_ex_min", "d_ex_max", "d_min", "d_max", "clamp_lo_count", "clamp_hi_count",
            "fallback_count", "guard_gamma_fail_count", "guard_gamma_new_fail_count")},
    }
    comp["params_g1_input"]["all_match"] = all(
        result["params"]["g1_input_full"][k] == r0["g1_input"][k] for k in (
            "d_ex_min", "d_ex_max", "d_min", "d_max", "clamp_lo_count", "clamp_hi_count",
            "fallback_count", "guard_gamma_fail_count", "guard_gamma_new_fail_count"))
    result["receipt_comparison"] = comp

    result["thresholds"] = receipt["thresholds"]
    result["peak_rss_bytes"] = peak_rss()
    result["peak_rss_scope"] = "DARWIN_RUSAGE_SELF_HIGH_WATER_MARK"
    result["mlx_peak_memory_bytes"] = int(mx.get_peak_memory())
    result["finished_utc"] = datetime.now(timezone.utc).isoformat()

    OUT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    log(f"wrote {OUT_PATH}; peak RSS {peak_rss()/2**30:.3f} GiB; "
        f"MLX peak {int(mx.get_peak_memory())/2**30:.3f} GiB")
    print("=== AUDIT SUMMARY ===")
    print(json.dumps({
        "arms": {k: {"max_abs": v["max_abs_diff"], "max_rel": v["max_rel_diff"]}
                 for k, v in arms.items()},
        "receipt_comparison": comp,
        "peak_rss_bytes": result["peak_rss_bytes"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
