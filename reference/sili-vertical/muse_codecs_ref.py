# SPDX-License-Identifier: Apache-2.0
"""Pure-Python reference codecs, .slqw v4 writer/reader, and fail-closed strict utilities.

Pure-stdlib at import time (zero top-level numpy/torch imports, zero bare asserts).
Bit-compatible with the .slqw v4 binary container and E8 / D4_SHIFT256 / GL(128) /
packed_q5 (5,845 B/tok across 10 QSA layers) formats.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import struct
from typing import Any, Mapping, Sequence
import zlib

KIB = 1024
MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

SLQW_MAGIC = 0x534C5157
SLQW_VERSION_V4 = 4
SLQW_VERSION_V5 = 5
SLQW_V4_HEADER_BYTES = 256
SLQW_HEADER_BYTES = 256
_SLQW4_HDR_STRUCT = struct.Struct("<21I4Q4I32s92s")
_SLQW5_HDR_STRUCT = struct.Struct("<21I4Q4I32s8I60s")

CODEC_D4_4D4STAR_H64 = 1
CODEC_D4_4D4_H64 = 2
CODEC_E8_H64 = 3
CODEC_MXFP8_G32 = 4
CODEC_FP32_RAW = 5
CODEC_INT64_RAW = 6
CODEC_E8_PLE_OFFLINE = 7
CODEC_D4_SHIFT256_H64 = 8
CODEC_D4_SHIFT256_H128 = 9

CODEC_ID_TO_NAME: dict[int, str] = {
    CODEC_D4_4D4STAR_H64: "D4_4D4STAR_H64",
    CODEC_D4_4D4_H64: "D4_4D4_H64",
    CODEC_E8_H64: "E8_H64",
    CODEC_MXFP8_G32: "MXFP8_G32",
    CODEC_FP32_RAW: "FP32_RAW",
    CODEC_INT64_RAW: "INT64_RAW",
    CODEC_E8_PLE_OFFLINE: "E8_PLE_OFFLINE",
    CODEC_D4_SHIFT256_H64: "D4_SHIFT256_H64",
    CODEC_D4_SHIFT256_H128: "D4_SHIFT256_H128",
}
CODEC_NAME_TO_ID: dict[str, int] = {v: k for k, v in CODEC_ID_TO_NAME.items()}
_V5_PROTECTED_MANIFEST_KEYS: frozenset[str] = frozenset({
    "schema", "sku", "sku_id", "family_id", "architecture", "v5_ext", "tensors", "codec_histogram",
})

FAMILY_IDS: dict[str, int] = {
    "qwen4_moe": 1,
    "gemma4_dense": 2,
    "gemma4_moe": 3,
    "gpt_oss_moe": 4,
    "muse_glimmer_dense": 5,
    "mistral_dense": 6,
    "nemotron_h_moe": 7,
    "inkling2_loop_moe": 8,
    "goedel_gdn_dense": 9,
    "eka1_mla_latent_moe": 10,
}
ATTN_MASK_GLOBAL = 1 << 0
ATTN_MASK_SWA = 1 << 1
ATTN_MASK_K_EQ_V = 1 << 2
ATTN_MASK_KBIAS_SINK = 1 << 3
ATTN_MASK_NOPE = 1 << 4
ATTN_MASK_MLA = 1 << 5
ATTN_MASK_VALID = 0x3F

SSM_KIND_IDS: dict[str, int] = {"none": 0, "gdn": 1, "mamba2": 2}
FFN_ACT_IDS: dict[str, int] = {"silu": 1, "gelu_pytorch_tanh": 2, "relu2": 3, "clamped_swiglu": 4}

# Empirically falsified mechanisms permanently rejected fail-closed
BANNED_OPERATORS: dict[str, str] = {
    "QSI_MOE_ROUTER": "unilateral inhibition cannot boost starved Zipf-tail experts on a zero-sum simplex",
    "ZERO_SHOT_CATAGLYPHIS_QSA": "pretrained basis misalignment when injecting S^1/T^k ring zero-shot into QSA",
    "SINGLE_SHELL_D4_NAV": "single-shell D4 angular variance wall; require multi-shell shifted D4 or D4/4D4*",
    "COLD_START_JERK_BRAKE": "cold-start spike LR starvation and Parseval white-noise brake drag vs AdamW",
    "UNSEPARATED_K_BIAS_KV": "folding k_proj.bias into quantized KV saturates 4-bit range; use 0-bpw query-side separation",
    "NAIVE_L2_PURE_PLE": "cold siblings dilute hot 4 KiB pages; require L2_plus_tiered + R^2_adj >= 0.30 gate",
}


def validate_no_banned_operators(operators: Sequence[str]) -> None:
    """Fail-closed rejection of all 6 empirically falsified mechanisms."""
    for op in operators:
        require(type(op) is str and len(op) > 0, "BAD_OPERATOR", "operator name must be non-empty str")
        if op in BANNED_OPERATORS:
            raise SiliVerticalError("BANNED_OPERATOR", f"banned operator {op!r} rejected: {BANNED_OPERATORS[op]}")

SKU_ID_B1 = 1
SKU_ID_B2 = 2
SKU_ID_B2_MAX = 3

# Qwen4-35B-A3B verified structural constants
QWEN4_ARCH: dict[str, int] = {
    "num_layers": 40,
    "qsa_layers": 10,
    "gdn_layers": 30,
    "hidden_size": 2048,
    "vocab_size": 248320,
    "num_experts": 256,
    "top_k": 8,
    "moe_intermediate_size": 512,
    "hc_count": 4,
    "hc_lowrank": 256,
    "ple_layer_idx": 1,
    "ple_num_heads": 16,
    "ple_head_dim": 128,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "indexer_head_dim": 128,
    "bos_token_id": 248044,
    "eos_token_id": 248044,
    "lm_head_tile_rows": 8192,
}

# Exact packed_q5 KV budget across 10 QSA layers (5,760 B NVFP4 KV + 85 B Block-4 D4_SHIFT256 idx)
PACKED_Q5_BYTES_PER_TOK_10L = 5845
BF16_KV_BYTES_PER_TOK_10L = 23040


class SiliVerticalError(ValueError):
    """Fail-closed structured error (never stripped under python3 -O)."""

    def __init__(self, code: str, message: str) -> None:
        self.code = str(code)
        self.message = str(message)
        super().__init__(f"[{self.code}] {self.message}")


def require(cond: bool, code: str, message: str) -> None:
    if cond is not True:
        raise SiliVerticalError(code, message)


def require_exact_int(val: Any, code: str, name: str) -> int:
    require(type(val) is int, code, f"{name} must be exact int, got {type(val).__name__}")
    return val


def require_exact_bool(val: Any, code: str, name: str) -> bool:
    require(type(val) is bool, code, f"{name} must be exact bool, got {type(val).__name__}")
    return val


def require_finite_float(val: Any, code: str, name: str) -> float:
    require(
        type(val) in (int, float),
        code,
        f"{name} must be int/float (not bool), got {type(val).__name__}",
    )
    try:
        f = float(val)
    except OverflowError as exc:
        raise SiliVerticalError(code, f"{name} overflows float64") from exc
    require(math.isfinite(f), code, f"{name} must be finite, got {val!r}")
    return f


def sanitize_zero_float(x: float) -> float:
    f = require_finite_float(x, "BAD_FLOAT", "x")
    if f == 0.0 and math.copysign(1.0, f) < 0.0:
        return 0.0
    return f


def canonical_json_bytes(obj: Any) -> bytes:
    txt = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return txt.encode("utf-8")


def _reject_json_constant(token: str) -> Any:
    raise SiliVerticalError("JSON_BAD_CONST", f"non-finite JSON constant rejected: {token!r}")


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        require(k not in out, "JSON_DUP_KEY", f"duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _parse_int_bounded(raw_s: str) -> int:
    require(len(raw_s) <= 4096, "JSON_INT_DIGITS", "integer token exceeds 4096 digits")
    return int(raw_s)


def _parse_float_finite(raw_s: str) -> float:
    val = float(raw_s)
    require(math.isfinite(val), "JSON_FLOAT_NONFINITE", f"non-finite float token: {raw_s!r}")
    if val == 0.0 and any(ch in "123456789" for ch in raw_s.lower().split("e")[0]):
        raise SiliVerticalError("JSON_FLOAT_UNDERFLOW", f"underflow to 0.0: {raw_s!r}")
    return val


def load_json_strict_bytes(raw: bytes) -> Any:
    require(b"\r" not in raw, "JSON_CRLF", "CRLF rejected (LF-only UTF-8 required)")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SiliVerticalError("JSON_UTF8", str(exc)) from exc
    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_dup_keys,
            parse_constant=_reject_json_constant,
            parse_int=_parse_int_bounded,
            parse_float=_parse_float_finite,
        )
    except SiliVerticalError:
        raise
    except (ValueError, TypeError) as exc:
        raise SiliVerticalError("JSON_PARSE", str(exc)) from exc


def iris_fmix32_py(h: int) -> int:
    h &= 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h


def fp8_e4m3fn_byte_to_float_py(byte_val: int) -> float:
    b = require_exact_int(byte_val, "FP8_BYTE_TYPE", "byte_val")
    require(0 <= b <= 255, "FP8_BYTE_RANGE", f"byte out of range: {b}")
    sign = -1.0 if ((b >> 7) & 1) else 1.0
    exp = (b >> 3) & 0x0F
    mant = b & 0x07
    if exp == 0:
        return sign * (float(mant) / 8.0) * (2.0 ** -6)
    if exp == 15 and mant == 7:
        return float("nan")
    return sign * (1.0 + float(mant) / 8.0) * (2.0 ** (exp - 7))


FP8_E4M3FN_LUT: tuple[float, ...] = tuple(fp8_e4m3fn_byte_to_float_py(b) for b in range(256))
FP8_POS_1_126: tuple[float, ...] = FP8_E4M3FN_LUT[1:127]

_CB_VALS = (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)
D4_SHIFT256_LUT: tuple[tuple[float, float, float, float], ...] = tuple(
    (a, b, c, d)
    for a in _CB_VALS
    for b in _CB_VALS
    for c in _CB_VALS
    for d in _CB_VALS
    if (int(round(a + b + c + d)) % 2 == 0) and (a * a + b * b + c * c + d * d <= 9.0 + 1e-9)
)


def _build_d4_4d4star_lut() -> tuple[tuple[float, float, float, float], ...]:
    pts: list[tuple[float, float, float, float]] = []
    for s0 in (-1, 1):
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                for s3 in (-1, 1):
                    pts.append((0.5 * s0, 0.5 * s1, 0.5 * s2, 0.5 * s3))
                    pts.append((float(s0), float(s1), float(s2), float(s3)))
    for i in range(4):
        for s in (-2, 2):
            v = [0.0, 0.0, 0.0, 0.0]
            v[i] = float(s)
            pts.append((v[0], v[1], v[2], v[3]))
    for i in range(4):
        for j in range(i + 1, 4):
            for si in (-1, 1):
                for sj in (-1, 1):
                    v = [0.0, 0.0, 0.0, 0.0]
                    v[i] = float(si)
                    v[j] = float(sj)
                    pts.append((v[0], v[1], v[2], v[3]))
    return tuple(pts)


D4_4D4STAR_LUT: tuple[tuple[float, float, float, float], ...] = _build_d4_4d4star_lut()

E2M1_POS_LUT: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_SIGNED_LUT: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

def _build_u_e5m3_lut() -> tuple[float, ...]:
    vals = [0.0]
    for code in range(1, 255):
        e = code >> 3
        m = code & 7
        if e == 0:
            vals.append((m / 8.0) * (2.0 ** -14))
        else:
            vals.append((1.0 + m / 8.0) * (2.0 ** (e - 15)))
    vals.append(float("nan"))  # 0xFF reserved as NaN sentinel (matches C11 & CUDA)
    return tuple(vals)

U_E5M3_LUT: tuple[float, ...] = _build_u_e5m3_lut()
U_E5M3_FINITE_LUT: tuple[float, ...] = U_E5M3_LUT[:255]

E8_SHIFT: tuple[float, ...] = tuple(
    (0.5 if i == 0 else 0.0) + 1.37e-6 * (0.31 + (0.66 * i) / 7.0)
    for i in range(8)
)

E8_B: tuple[tuple[float, ...], ...] = (
    (2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0),
    (0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
)


def fwht_orth_py(vec: Sequence[float]) -> list[float]:
    n = len(vec)
    require(n > 0 and (n & (n - 1)) == 0, "FWHT_SIZE", f"size must be power of 2, got {n}")
    out = [float(x) for x in vec]
    h = 1
    while h < n:
        step = h * 2
        for i in range(0, n, step):
            for j in range(i, i + h):
                u = out[j]
                v = out[j + h]
                out[j] = u + v
                out[j + h] = u - v
        h = step
    inv_sqrt = 1.0 / math.sqrt(float(n))
    return [x * inv_sqrt for x in out]


def decode_dn_py(vec: Sequence[float]) -> list[float]:
    f = [float(int(math.floor(x + 0.5))) for x in vec]
    if (int(round(sum(f))) & 1) == 0:
        return f
    worst_idx = 0
    worst_err = -1.0
    for i, x in enumerate(vec):
        err = abs(x - f[i])
        if err > worst_err:
            worst_err = err
            worst_idx = i
    f[worst_idx] += 1.0 if (vec[worst_idx] - f[worst_idx]) >= 0.0 else -1.0
    return f


def decode_e8_py(vec: Sequence[float]) -> list[float]:
    c1 = decode_dn_py(vec)
    c2 = [y + 0.5 for y in decode_dn_py([x - 0.5 for x in vec])]
    d1 = sum((x - a) * (x - a) for x, a in zip(vec, c1))
    d2 = sum((x - b) * (x - b) for x, b in zip(vec, c2))
    return c2 if d2 < d1 else c1


def e8_decode_nibbles_py(k_idx: Sequence[int]) -> list[float]:
    c_mod = [0.0] * 8
    for r in range(8):
        zr = float(k_idx[r])
        row = E8_B[r]
        for j in range(8):
            c_mod[j] += zr * row[j]
    q = decode_e8_py([(c_mod[i] - E8_SHIFT[i]) / 16.0 for i in range(8)])
    return [c_mod[i] - 16.0 * q[i] for i in range(8)]


def _nearest_lut_idx(lut: Sequence[float], target: float) -> int:
    lo, hi = 0, len(lut) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if lut[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    idx_hi = lo
    idx_lo = max(0, idx_hi - 1)
    return idx_hi if (lut[idx_hi] - target) < (target - lut[idx_lo]) else idx_lo


def pack_d4_shift256_h64_py(vals64: Sequence[float]) -> bytes:
    require(len(vals64) == 64, "D4_LEN", f"expected 64 values, got {len(vals64)}")
    require(len(D4_SHIFT256_LUT) == 256, "D4_LUT_LEN", f"expected 256 LUT entries, got {len(D4_SHIFT256_LUT)}")
    v_chk = [require_finite_float(v, "D4_NAN_INPUT", "vals64") for v in vals64]
    rot = fwht_orth_py(v_chk)
    rms = max(math.sqrt(sum(v * v for v in rot) / 64.0), 1e-8)
    best_mse = float("inf")
    best_sb = 1
    best_codes = [0] * 16
    for mult in (0.55, 0.75, 1.00):
        target = min(max(rms * mult, FP8_POS_1_126[0]), FP8_POS_1_126[-1])
        sb = _nearest_lut_idx(FP8_POS_1_126, target) + 1
        sc = FP8_E4M3FN_LUT[sb]
        inv_sc = 1.0 / sc
        codes = [0] * 16
        mse = 0.0
        for p in range(16):
            y0, y1, y2, y3 = (rot[4 * p + k] * inv_sc for k in range(4))
            best_c = 0
            best_d2 = float("inf")
            for c_idx, pt in enumerate(D4_SHIFT256_LUT):
                d2 = (y0 - pt[0]) ** 2 + (y1 - pt[1]) ** 2 + (y2 - pt[2]) ** 2 + (y3 - pt[3]) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_c = c_idx
            codes[p] = best_c
            pt = D4_SHIFT256_LUT[best_c]
            for k in range(4):
                diff = rot[4 * p + k] - pt[k] * sc
                mse += diff * diff
        if mse < best_mse:
            best_mse = mse
            best_sb = sb
            best_codes = codes
    return bytes([best_sb] + best_codes)


def unpack_d4_shift256_h64_py(buf17: bytes | memoryview) -> list[float]:
    require(len(buf17) == 17, "D4_UNPACK_LEN", f"expected 17 B, got {len(buf17)}")
    require((buf17[0] & 0x7F) != 0x7F, "FP8_NAN_SCALE", f"FP8 E4M3FN NaN scale byte 0x{buf17[0]:02x} rejected")
    sc = FP8_E4M3FN_LUT[buf17[0]]
    rot: list[float] = []
    for p in range(16):
        pt = D4_SHIFT256_LUT[buf17[1 + p]]
        rot.extend((pt[0] * sc, pt[1] * sc, pt[2] * sc, pt[3] * sc))
    return fwht_orth_py(rot)


def unpack_e8_h64_py(buf33: bytes | memoryview, *, apply_h64: bool = True) -> list[float]:
    require(len(buf33) == 33, "E8_UNPACK_LEN", f"expected 33 B, got {len(buf33)}")
    require((buf33[0] & 0x7F) != 0x7F, "FP8_NAN_SCALE", f"FP8 E4M3FN NaN scale byte 0x{buf33[0]:02x} rejected")
    sc = FP8_E4M3FN_LUT[buf33[0]]
    dec_rot: list[float] = []
    for blk in range(8):
        base = 1 + 4 * blk
        nibs: list[int] = []
        for j in range(4):
            bv = buf33[base + j]
            nibs.append(bv & 15)
            nibs.append((bv >> 4) & 15)
        c_dec = e8_decode_nibbles_py(nibs)
        dec_rot.extend((c_dec[k] - E8_SHIFT[k]) * sc for k in range(8))
    return fwht_orth_py(dec_rot) if apply_h64 else dec_rot


def pack_e8_h64_py(vals64: Sequence[float], *, apply_h64: bool = True) -> bytes:
    """Exact E8/16E8 + H64 packer (4.125 bpw: 1B FP8 E4M3FN scale + 32B nibbles)."""
    require(len(vals64) == 64, "E8_PACK_LEN", f"expected 64 values, got {len(vals64)}")
    v_chk = [require_finite_float(v, "E8_NAN_INPUT", "vals64") for v in vals64]
    rot = fwht_orth_py(v_chk) if apply_h64 else list(v_chk)
    amax = max(abs(v) for v in rot)
    target = min(max(amax / 5.5, FP8_POS_1_126[0]), FP8_POS_1_126[-1])
    sb = _nearest_lut_idx(FP8_POS_1_126, target) + 1
    sc = FP8_E4M3FN_LUT[sb]
    inv_sc = 1.0 / sc
    out = bytearray([sb])
    for blk in range(8):
        y8 = [rot[8 * blk + i] * inv_sc + E8_SHIFT[i] for i in range(8)]
        c = decode_e8_py(y8)
        m = [int(round(2.0 * ci)) for ci in c]
        z7 = m[7]
        z6 = (m[6] - m[7]) // 2
        z5 = (m[5] - m[7]) // 2 + z6
        z4 = (m[4] - m[7]) // 2 + z5
        z3 = (m[3] - m[7]) // 2 + z4
        z2 = (m[2] - m[7]) // 2 + z3
        z1 = (m[1] - m[7]) // 2 + z2
        z0 = (m[0] - m[7] + 2 * z1) // 4
        ks = (z0 & 15, z1 & 15, z2 & 15, z3 & 15, z4 & 15, z5 & 15, z6 & 15, z7 & 15)
        for j in range(4):
            out.append(ks[2 * j] | (ks[2 * j + 1] << 4))
    return bytes(out)


def gemv_d4_shift256_h64_py(w_packed: bytes | memoryview, x: Sequence[float], M: int, K: int) -> list[float]:
    require(M > 0 and K > 0 and (K % 64) == 0, "GEMV_DIM", f"invalid dims M={M}, K={K}")
    n_grp = K // 64
    row_bytes = n_grp * 17
    require(len(w_packed) == M * row_bytes, "GEMV_LEN", "packed weight byte length mismatch")
    mv = memoryview(w_packed)
    out: list[float] = []
    for r in range(M):
        acc = 0.0
        base = r * row_bytes
        for g in range(n_grp):
            w64 = unpack_d4_shift256_h64_py(mv[base + g * 17 : base + (g + 1) * 17])
            x_off = g * 64
            for k in range(64):
                acc += w64[k] * x[x_off + k]
        out.append(acc)
    return out


def gemv_e8_h64_py(
    w_packed: bytes | memoryview, x: Sequence[float], M: int, K: int, *, apply_h64: bool = True
) -> list[float]:
    require(M > 0 and K > 0 and (K % 64) == 0, "GEMV_DIM", f"invalid dims M={M}, K={K}")
    n_grp = K // 64
    row_bytes = n_grp * 33
    require(len(w_packed) == M * row_bytes, "GEMV_LEN", "packed weight byte length mismatch")
    mv = memoryview(w_packed)
    out: list[float] = []
    for r in range(M):
        acc = 0.0
        base = r * row_bytes
        for g in range(n_grp):
            w64 = unpack_e8_h64_py(mv[base + g * 33 : base + (g + 1) * 33], apply_h64=apply_h64)
            x_off = g * 64
            for k in range(64):
                acc += w64[k] * x[x_off + k]
        out.append(acc)
    return out


def gl128_transform_py(gl_mats: Sequence[float], x: Sequence[float], n_heads: int) -> list[float]:
    require(n_heads > 0 and len(x) == n_heads * 128, "GL128_DIM", "x len mismatch")
    require(len(gl_mats) == n_heads * 128 * 128, "GL128_MAT_LEN", "gl_mats len mismatch")
    out = [0.0] * (n_heads * 128)
    for h in range(n_heads):
        m_base = h * 16384
        x_base = h * 128
        for r in range(128):
            r_base = m_base + r * 128
            s = 0.0
            for c in range(128):
                s += gl_mats[r_base + c] * x[x_base + c]
            out[x_base + r] = s
    return out


def gemv_e8_ple_gl128_py(
    w_packed: bytes | memoryview,
    gl_mats: Sequence[float],
    x: Sequence[float],
    M: int,
    K: int,
) -> list[float]:
    require(K > 0 and (K % 128) == 0, "GL128_K", f"K={K} must be multiple of 128")
    x_gl = gl128_transform_py(gl_mats, x, K // 128)
    return gemv_e8_h64_py(w_packed, x_gl, M, K, apply_h64=False)


def nvfp4_pack_py(vec: Sequence[float], hd: int) -> tuple[bytes, bytes]:
    require(len(vec) > 0 and hd > 0 and (hd % 16) == 0 and len(vec) % hd == 0, "NVFP4_DIM", "invalid NVFP4 dims")
    for val in vec:
        require(
            not isinstance(val, bool) and math.isfinite(val),
            "NVFP4_NAN_INPUT",
            "non-finite (NaN/Inf) input rejected by NVFP4 packer",
        )
    n_vecs = len(vec) // hd
    q_out = bytearray()
    sc_out = bytearray()
    max_sc = U_E5M3_FINITE_LUT[-1]
    for v in range(n_vecs):
        v_base = v * hd
        for b in range(hd // 16):
            blk = vec[v_base + b * 16 : v_base + (b + 1) * 16]
            amax = max(abs(val) for val in blk)
            target = min(max(amax / 6.0, 0.0), max_sc)
            sc_code = _nearest_lut_idx(U_E5M3_FINITE_LUT, target)
            if amax > 0.0 and sc_code == 0:
                sc_code = 1
            sc_out.append(sc_code)
            sc_val = max(U_E5M3_FINITE_LUT[sc_code], 1e-12)
            for k in range(0, 16, 2):
                nibs = []
                for p in range(2):
                    val = blk[k + p]
                    au = min(abs(val / sc_val), 6.0)
                    best_m = 0
                    best_d = abs(au - E2M1_POS_LUT[0])
                    for m in range(1, 8):
                        d = abs(au - E2M1_POS_LUT[m])
                        if d < best_d:
                            best_d = d
                            best_m = m
                    sign_b = 8 if (val < 0.0 and best_m > 0) else 0
                    nibs.append(sign_b | best_m)
                q_out.append(nibs[0] | (nibs[1] << 4))
    return bytes(q_out), bytes(sc_out)


def nvfp4_unpack_py(q_u8: bytes | memoryview, sc_u8: bytes | memoryview, n_vecs: int, hd: int) -> list[float]:
    require(hd > 0 and (hd % 16) == 0, "NVFP4_DIM", "hd must be multiple of 16")
    out: list[float] = []
    n_blk = hd // 16
    for v in range(n_vecs):
        q_base = v * (hd // 2)
        sc_base = v * n_blk
        for b in range(n_blk):
            sc_code = sc_u8[sc_base + b]
            require(sc_code != 255, "NVFP4_NAN_SCALE", "uE5M3 0xFF NaN scale byte rejected")
            sc = U_E5M3_FINITE_LUT[sc_code]
            qb = q_base + b * 8
            for j in range(8):
                bv = q_u8[qb + j]
                out.append(E2M1_SIGNED_LUT[bv & 0x0F] * sc)
                out.append(E2M1_SIGNED_LUT[(bv >> 4) & 0x0F] * sc)
    return out


def packed_q5_sparse_attn_py(
    q: Sequence[float],
    q_idx: Sequence[float],
    idx_k_blk4: bytes | memoryview,
    k_q: bytes | memoryview,
    k_sc: bytes | memoryview,
    v_q: bytes | memoryview,
    v_sc: bytes | memoryview,
    T: int,
    n_q_heads: int,
    n_kv_heads: int,
    hd: int,
    idx_hd: int,
    top_k_blocks: int,
) -> tuple[list[float], list[int]]:
    require(T > 0 and (T % 4) == 0, "Q5_T", f"T={T} must be positive multiple of 4")
    require(n_q_heads > 0 and n_kv_heads > 0 and (n_q_heads % n_kv_heads) == 0, "Q5_HEADS", "bad GQA heads")
    n_blk = T // 4
    k_sel = min(top_k_blocks, n_blk)
    scores = gemv_d4_shift256_h64_py(idx_k_blk4, q_idx, n_blk, idx_hd)
    ranked = sorted(range(n_blk), key=lambda b: (-scores[b], b))
    sel_blocks = sorted(ranked[:k_sel])

    k_full = nvfp4_unpack_py(k_q, k_sc, T * n_kv_heads, hd)
    v_full = nvfp4_unpack_py(v_q, v_sc, T * n_kv_heads, hd)

    q_per_kv = n_q_heads // n_kv_heads
    inv_sqrt_hd = 1.0 / math.sqrt(float(hd))
    out: list[float] = [0.0] * (n_q_heads * hd)

    for qh in range(n_q_heads):
        kvh = qh // q_per_kv
        q_slice = q[qh * hd : (qh + 1) * hd]
        logits: list[float] = []
        toks: list[int] = []
        for b in sel_blocks:
            for dt in range(4):
                t = b * 4 + dt
                toks.append(t)
                k_off = (t * n_kv_heads + kvh) * hd
                dot = sum(q_slice[d] * k_full[k_off + d] for d in range(hd))
                logits.append(dot * inv_sqrt_hd)
        m_log = max(logits)
        exps = [math.exp(v - m_log) for v in logits]
        denom = sum(exps)
        weights = [e / denom for e in exps]
        o_off = qh * hd
        for w, t in zip(weights, toks):
            v_off = (t * n_kv_heads + kvh) * hd
            for d in range(hd):
                out[o_off + d] += w * v_full[v_off + d]
    return out, sel_blocks


def compute_packed_q5_bytes_per_tok(
    *,
    qsa_layers: int = 10,
    n_kv_heads: int = 2,
    head_dim: int = 256,
    idx_head_dim: int = 128,
) -> dict[str, int]:
    """Exact integer accounting of packed_q5 KV memory per token (5,845 B/tok for Qwen4-35B-A3B)."""
    require(head_dim % 16 == 0 and idx_head_dim % 64 == 0, "Q5_BUDGET_DIM", "invalid KV dims")
    # NVFP4 K + V: (hd/2 + hd/16) * 2 (K,V) * n_kv_heads per layer
    kv_per_tok_layer = n_kv_heads * 2 * (head_dim // 2 + head_dim // 16)
    kv_total_bpt = kv_per_tok_layer * qsa_layers
    # Block-4 D4_SHIFT256+H64 indexer: (idx_hd/64)*17 B per 4 tokens per layer
    idx_bytes_per_4tok_layer = (idx_head_dim // 64) * 17
    idx_bytes_per_4tok_all = idx_bytes_per_4tok_layer * qsa_layers
    require(idx_bytes_per_4tok_all % 4 == 0, "Q5_IDX_DIV", "indexer bytes per 4 tok must divide by 4")
    idx_total_bpt = idx_bytes_per_4tok_all // 4
    bf16_bpt = qsa_layers * n_kv_heads * 2 * head_dim * 2 + qsa_layers * idx_head_dim * 2
    return {
        "nvfp4_kv_bytes_per_tok": kv_total_bpt,
        "q5_idx_bytes_per_tok": idx_total_bpt,
        "packed_q5_bytes_per_tok": kv_total_bpt + idx_total_bpt,
        "bf16_kv_bytes_per_tok": qsa_layers * n_kv_heads * 2 * head_dim * 2,
        "bf16_with_idx_bytes_per_tok": bf16_bpt,
    }


def parse_slqw4_header_py(hdr_bytes: bytes) -> dict[str, Any]:
    """Fail-closed pure-Python parser for 256-byte .slqw v4 headers."""
    require(len(hdr_bytes) == SLQW_V4_HEADER_BYTES, "SLQW4_HDR_LEN", f"expected 256 bytes, got {len(hdr_bytes)}")
    vals = _SLQW4_HDR_STRUCT.unpack(hdr_bytes)
    require(vals[0] == SLQW_MAGIC, "SLQW4_BAD_MAGIC", f"bad magic 0x{vals[0]:08x}")
    require(vals[1] == SLQW_VERSION_V4, "SLQW4_BAD_VERSION", f"bad version {vals[1]}")
    require(vals[2] == SLQW_V4_HEADER_BYTES, "SLQW4_BAD_HDR_BYTES", f"bad header_bytes {vals[2]}")
    require(1 <= vals[3] <= 3, "SLQW4_BAD_SKU", f"bad sku_id {vals[3]}")
    require(vals[30] == b"\x00" * 92, "SLQW4_NONZERO_RESERVED", "reserved bytes must be zero")
    return {
        "magic": int(vals[0]),
        "version": int(vals[1]),
        "header_bytes": int(vals[2]),
        "sku_id": int(vals[3]),
        "flags": int(vals[4]),
        "num_layers": int(vals[5]),
        "hidden_size": int(vals[6]),
        "vocab_size": int(vals[7]),
        "num_experts": int(vals[8]),
        "top_k": int(vals[9]),
        "moe_intermediate_size": int(vals[10]),
        "hc_count": int(vals[11]),
        "hc_lowrank": int(vals[12]),
        "ple_layer_idx": int(vals[13]),
        "ple_num_heads": int(vals[14]),
        "ple_head_dim": int(vals[15]),
        "bos_token_id": int(vals[16]),
        "eos_token_id": int(vals[17]),
        "routed_vram_experts": int(vals[18]),
        "routed_cpu_experts": int(vals[19]),
        "num_tensors": int(vals[20]),
        "manifest_offset": int(vals[21]),
        "manifest_bytes": int(vals[22]),
        "payload_offset": int(vals[23]),
        "payload_bytes": int(vals[24]),
        "payload_crc32": int(vals[25]),
        "iris_step_fmix32": int(vals[26]),
        "iris_full_fmix32": int(vals[27]),
        "manifest_crc32": int(vals[28]),
        "payload_sha256": vals[29].hex(),
    }


def write_slqw4_archive_py(
    path: Path,
    payload: bytes,
    tensors_meta: Sequence[Mapping[str, Any]],
    *,
    sku_id: int = SKU_ID_B2,
    flags: int = 0,
    arch: Mapping[str, Any] | None = None,
    routed_vram_experts: int = 184,
    routed_cpu_experts: int = 72,
    extra_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a verified .slqw v4 archive atomically via O_CREAT|O_EXCL|O_NOFOLLOW tmp + replace."""
    a = dict(QWEN4_ARCH if arch is None else arch)
    sku_name = {SKU_ID_B1: "B1", SKU_ID_B2: "B2", SKU_ID_B2_MAX: "B2-Max"}.get(sku_id)
    require(sku_name is not None, "SLQW4_BAD_SKU", f"invalid sku_id={sku_id}")

    manifest_obj: dict[str, Any] = {
        "schema": "siliqwen4_slqw_manifest.v4",
        "sku": sku_name,
        "sku_id": sku_id,
        "tensors": list(tensors_meta),
    }
    if extra_manifest is not None:
        for k, v in extra_manifest.items():
            manifest_obj[str(k)] = v
    manifest_raw = canonical_json_bytes(manifest_obj)
    m_off = SLQW_V4_HEADER_BYTES
    m_len = len(manifest_raw)
    p_off = ((m_off + m_len + 63) // 64) * 64
    pad = b"\x00" * (p_off - (m_off + m_len))

    m_crc = zlib.crc32(manifest_raw) & 0xFFFFFFFF
    p_crc = zlib.crc32(payload) & 0xFFFFFFFF
    p_sha = hashlib.sha256(payload).digest()

    hdr = _SLQW4_HDR_STRUCT.pack(
        SLQW_MAGIC,
        SLQW_VERSION_V4,
        SLQW_V4_HEADER_BYTES,
        sku_id,
        flags,
        int(a["num_layers"]),
        int(a["hidden_size"]),
        int(a["vocab_size"]),
        int(a["num_experts"]),
        int(a["top_k"]),
        int(a["moe_intermediate_size"]),
        int(a["hc_count"]),
        int(a["hc_lowrank"]),
        max(0, int(a["ple_layer_idx"])),
        int(a["ple_num_heads"]),
        int(a["ple_head_dim"]),
        int(a["bos_token_id"]),
        int(a["eos_token_id"]),
        int(routed_vram_experts),
        int(routed_cpu_experts),
        len(tensors_meta),
        m_off,
        m_len,
        p_off,
        len(payload),
        p_crc,
        iris_fmix32_py(0x534C5134),
        iris_fmix32_py(p_crc),
        m_crc,
        p_sha,
        b"\x00" * 92,
    )
    require(len(hdr) == SLQW_V4_HEADER_BYTES, "SLQW4_HDR_LEN", "header size != 256")

    tmp_path = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    fd = os.open(
        str(tmp_path),
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
        0o600,
    )
    try:
        for chunk in (hdr, manifest_raw, pad, payload):
            mv = memoryview(chunk)
            sent = 0
            while sent < len(mv):
                sent += os.write(fd, mv[sent:])
        os.fsync(fd)
    except Exception:
        os.close(fd)
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    os.close(fd)
    os.replace(tmp_path, path)
    return {
        "file_bytes": p_off + len(payload),
        "manifest_offset": m_off,
        "manifest_bytes": m_len,
        "payload_offset": p_off,
        "payload_bytes": len(payload),
        "manifest_crc32": m_crc,
        "payload_crc32": p_crc,
        "payload_sha256": p_sha.hex(),
    }


def parse_slqw_header_py(hdr_bytes: bytes) -> dict[str, Any]:
    """Fail-closed pure-Python parser for backward-compatible 256-byte .slqw v4 and v5 headers."""
    require(len(hdr_bytes) == SLQW_HEADER_BYTES, "SLQW_HDR_LEN", f"expected 256 bytes, got {len(hdr_bytes)}")
    magic, version, hdr_sz = struct.unpack_from("<3I", hdr_bytes, 0)
    require(magic == SLQW_MAGIC, "SLQW_BAD_MAGIC", f"bad magic 0x{magic:08x}")
    require(version in (SLQW_VERSION_V4, SLQW_VERSION_V5), "SLQW_BAD_VERSION", f"bad version {version}")
    require(hdr_sz == SLQW_HEADER_BYTES, "SLQW_BAD_HDR_BYTES", f"bad header_bytes {hdr_sz}")
    if version == SLQW_VERSION_V4:
        res = parse_slqw4_header_py(hdr_bytes)
        res["v5_ext"] = None
        return res
    vals = _SLQW5_HDR_STRUCT.unpack(hdr_bytes)
    require(1 <= vals[3] <= 3, "SLQW_BAD_SKU", f"bad sku_id {vals[3]}")
    num_layers = int(vals[5])
    family_id, attn_mask, ssm_kind, ffn_act = int(vals[30]), int(vals[31]), int(vals[32]), int(vals[33])
    n_global, n_ssm, swa_win, g_hd = int(vals[34]), int(vals[35]), int(vals[36]), int(vals[37])
    require(1 <= family_id <= max(FAMILY_IDS.values()), "SLQW5_BAD_FAMILY", f"bad family_id {family_id}")
    require((attn_mask & ~ATTN_MASK_VALID) == 0, "SLQW5_BAD_ATTN_MASK", f"bad attn_mask 0x{attn_mask:x}")
    require(0 <= ssm_kind <= 2, "SLQW5_BAD_SSM", f"bad ssm_kind {ssm_kind}")
    require(1 <= ffn_act <= 4, "SLQW5_BAD_ACT", f"bad ffn_act {ffn_act}")
    require(
        n_global + n_ssm <= num_layers,
        "SLQW5_BAD_HEADER",
        f"n_global ({n_global}) + n_ssm ({n_ssm}) exceeds num_layers ({num_layers})",
    )
    if family_id == FAMILY_IDS["eka1_mla_latent_moe"] or (attn_mask & ATTN_MASK_MLA) != 0:
        req_mla = ATTN_MASK_GLOBAL | ATTN_MASK_K_EQ_V | ATTN_MASK_MLA
        require((attn_mask & req_mla) == req_mla, "SLQW5_BAD_ATTN_MASK", f"MLA archive attn_mask 0x{attn_mask:x} must set 0x25")
        require(g_hd > 0, "SLQW5_BAD_HEADER", f"MLA archive global_head_dim must be > 0, got {g_hd}")
        require(n_global > 0, "SLQW5_BAD_HEADER", f"MLA archive n_global_attn_layers must be > 0, got {n_global}")
    require(vals[38] == b"\x00" * 60, "SLQW5_NONZERO_RESERVED", "v5 trailing 60 bytes must be zero")
    return {
        "magic": int(vals[0]), "version": int(vals[1]), "header_bytes": int(vals[2]),
        "sku_id": int(vals[3]), "flags": int(vals[4]), "num_layers": int(vals[5]),
        "hidden_size": int(vals[6]), "vocab_size": int(vals[7]), "num_experts": int(vals[8]),
        "top_k": int(vals[9]), "moe_intermediate_size": int(vals[10]), "hc_count": int(vals[11]),
        "hc_lowrank": int(vals[12]), "ple_layer_idx": int(vals[13]), "ple_num_heads": int(vals[14]),
        "ple_head_dim": int(vals[15]), "bos_token_id": int(vals[16]), "eos_token_id": int(vals[17]),
        "routed_vram_experts": int(vals[18]), "routed_cpu_experts": int(vals[19]), "num_tensors": int(vals[20]),
        "manifest_offset": int(vals[21]), "manifest_bytes": int(vals[22]),
        "payload_offset": int(vals[23]), "payload_bytes": int(vals[24]),
        "payload_crc32": int(vals[25]), "iris_step_fmix32": int(vals[26]),
        "iris_full_fmix32": int(vals[27]), "manifest_crc32": int(vals[28]),
        "payload_sha256": vals[29].hex(),
        "v5_ext": {
            "family_id": family_id, "attn_mask": attn_mask, "ssm_kind": ssm_kind, "ffn_act": ffn_act,
            "n_global_attn_layers": n_global, "n_ssm_layers": n_ssm,
            "swa_window": swa_win, "global_head_dim": g_hd,
        },
    }


def _derive_codec_histogram(tensors_meta: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Derive exact sorted codec_histogram from v5 tensor metadata, failing closed on bad/mismatched codecs."""
    hist: dict[str, int] = {}
    for idx, t in enumerate(tensors_meta):
        require(isinstance(t, Mapping), "SLQW5_BAD_TENSOR", f"tensors_meta[{idx}] must be mapping")
        cname = t.get("codec")
        cid = t.get("codec_id")
        if cname is not None:
            require(
                type(cname) is str and cname in CODEC_NAME_TO_ID,
                "SLQW5_BAD_TENSOR",
                f"tensors_meta[{idx}] unknown codec {cname!r}",
            )
            if cid is not None:
                require(
                    type(cid) is int and cid == CODEC_NAME_TO_ID[cname],
                    "SLQW5_BAD_TENSOR",
                    f"tensors_meta[{idx}] codec {cname!r} mismatches codec_id {cid!r}",
                )
            resolved = cname
        elif cid is not None:
            require(
                type(cid) is int and cid in CODEC_ID_TO_NAME,
                "SLQW5_BAD_TENSOR",
                f"tensors_meta[{idx}] unknown codec_id {cid!r}",
            )
            resolved = CODEC_ID_TO_NAME[cid]
        else:
            raise SiliVerticalError("SLQW5_BAD_TENSOR", f"tensors_meta[{idx}] missing both codec and codec_id")
        hist[resolved] = hist.get(resolved, 0) + 1
    return dict(sorted(hist.items()))


def _merge_extra_manifest_v5(
    manifest_obj: dict[str, Any],
    extra_manifest: Mapping[str, Any] | None,
    derived_hist: Mapping[str, int],
) -> None:
    """Merge caller extra_manifest into v5 manifest while failing closed on forged header/histogram keys."""
    if extra_manifest is None:
        return
    for k, v in extra_manifest.items():
        ks = str(k)
        if ks == "codec_histogram":
            require(
                isinstance(v, dict)
                and all(type(ck) is str and type(cv) is int and cv > 0 for ck, cv in v.items())
                and v == derived_hist,
                "SLQW5_BAD_MANIFEST",
                f"extra_manifest codec_histogram {v!r} != derived {dict(derived_hist)!r}",
            )
        elif ks in _V5_PROTECTED_MANIFEST_KEYS:
            require(
                v == manifest_obj[ks],
                "SLQW5_BAD_MANIFEST",
                f"extra_manifest cannot alter header-bound key {ks!r}",
            )
        else:
            manifest_obj[ks] = v


def write_slqw5_archive_py(
    path: Path,
    payload: bytes,
    tensors_meta: Sequence[Mapping[str, Any]],
    *,
    family_id: int,
    attn_mask: int,
    ssm_kind: int,
    ffn_act: int,
    n_global_attn_layers: int,
    n_ssm_layers: int,
    swa_window: int,
    global_head_dim: int,
    sku_id: int = SKU_ID_B2,
    flags: int = 0,
    arch: Mapping[str, Any] | None = None,
    routed_vram_experts: int = 0,
    routed_cpu_experts: int = 0,
    extra_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a verified backward-compatible .slqw v5 archive atomically (O_CREAT|O_EXCL|O_NOFOLLOW)."""
    require(1 <= family_id <= max(FAMILY_IDS.values()), "SLQW5_BAD_FAMILY", f"invalid family_id={family_id}")
    require((attn_mask & ~ATTN_MASK_VALID) == 0, "SLQW5_BAD_ATTN_MASK", f"invalid attn_mask={attn_mask}")
    require(0 <= ssm_kind <= 2, "SLQW5_BAD_SSM", f"invalid ssm_kind={ssm_kind}")
    require(1 <= ffn_act <= 4, "SLQW5_BAD_ACT", f"invalid ffn_act={ffn_act}")
    if family_id == FAMILY_IDS["eka1_mla_latent_moe"] or (attn_mask & ATTN_MASK_MLA) != 0:
        req_mla = ATTN_MASK_GLOBAL | ATTN_MASK_K_EQ_V | ATTN_MASK_MLA
        require((attn_mask & req_mla) == req_mla, "SLQW5_BAD_ATTN_MASK", f"MLA archive attn_mask 0x{attn_mask:x} must set 0x25")
        require(global_head_dim > 0, "SLQW5_BAD_HEADER", f"MLA archive global_head_dim must be > 0, got {global_head_dim}")
        require(n_global_attn_layers > 0, "SLQW5_BAD_HEADER", f"MLA archive n_global_attn_layers must be > 0, got {n_global_attn_layers}")
    a = dict(QWEN4_ARCH if arch is None else arch)
    num_layers_a = require_exact_int(a["num_layers"], "SLQW5_BAD_HEADER", "arch.num_layers")
    require(
        n_global_attn_layers >= 0 and n_ssm_layers >= 0 and n_global_attn_layers + n_ssm_layers <= num_layers_a,
        "SLQW5_BAD_HEADER",
        f"n_global ({n_global_attn_layers}) + n_ssm ({n_ssm_layers}) exceeds num_layers ({num_layers_a})",
    )
    require(type(sku_id) is int, "SLQW_BAD_SKU", f"sku_id must be exact int, got {type(sku_id).__name__}")
    sku_name = {SKU_ID_B1: "B1", SKU_ID_B2: "B2", SKU_ID_B2_MAX: "B2-Max"}.get(sku_id)
    require(sku_name is not None, "SLQW_BAD_SKU", f"invalid sku_id={sku_id}")
    derived_hist = _derive_codec_histogram(tensors_meta)

    manifest_obj: dict[str, Any] = {
        "schema": "sili_vertical_universal.v5",
        "sku": sku_name,
        "sku_id": sku_id,
        "family_id": family_id,
        "architecture": a,
        "v5_ext": {
            "family_id": family_id,
            "attn_mask": attn_mask,
            "ssm_kind": ssm_kind,
            "ffn_act": ffn_act,
            "n_global_attn_layers": n_global_attn_layers,
            "n_ssm_layers": n_ssm_layers,
            "swa_window": swa_window,
            "global_head_dim": global_head_dim,
        },
        "codec_histogram": derived_hist,
        "tensors": list(tensors_meta),
    }
    _merge_extra_manifest_v5(manifest_obj, extra_manifest, derived_hist)
    manifest_raw = canonical_json_bytes(manifest_obj)
    m_off = SLQW_HEADER_BYTES
    m_len = len(manifest_raw)
    p_off = ((m_off + m_len + 63) // 64) * 64
    pad = b"\x00" * (p_off - (m_off + m_len))

    m_crc = zlib.crc32(manifest_raw) & 0xFFFFFFFF
    p_crc = zlib.crc32(payload) & 0xFFFFFFFF
    p_sha = hashlib.sha256(payload).digest()

    hdr = _SLQW5_HDR_STRUCT.pack(
        SLQW_MAGIC, SLQW_VERSION_V5, SLQW_HEADER_BYTES, sku_id, flags,
        int(a["num_layers"]), int(a["hidden_size"]), int(a["vocab_size"]),
        int(a.get("num_experts", 0)), int(a.get("top_k", 0)), int(a.get("moe_intermediate_size", 0)),
        int(a.get("hc_count", 1)), int(a.get("hc_lowrank", 0)), max(0, int(a.get("ple_layer_idx", 0))),
        int(a.get("ple_num_heads", 0)), int(a.get("ple_head_dim", 0)),
        int(a.get("bos_token_id", 2)), int(a.get("eos_token_id", 1)),
        int(routed_vram_experts), int(routed_cpu_experts), len(tensors_meta),
        m_off, m_len, p_off, len(payload),
        p_crc, iris_fmix32_py(p_crc ^ m_crc), iris_fmix32_py(iris_fmix32_py(p_crc ^ m_crc) ^ len(payload)), m_crc,
        p_sha,
        family_id, attn_mask, ssm_kind, ffn_act,
        n_global_attn_layers, n_ssm_layers, swa_window, global_head_dim,
        b"\x00" * 60,
    )
    require(len(hdr) == SLQW_HEADER_BYTES, "SLQW_HDR_LEN", "header size != 256")
    tmp_path = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        for chunk in (hdr, manifest_raw, pad, payload):
            mv = memoryview(chunk)
            sent = 0
            while sent < len(mv):
                sent += os.write(fd, mv[sent:])
        os.fsync(fd)
    except Exception:
        os.close(fd)
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    os.close(fd)
    os.replace(tmp_path, path)
    return {
        "version": SLQW_VERSION_V5,
        "file_bytes": p_off + len(payload),
        "manifest_offset": m_off, "manifest_bytes": m_len,
        "payload_offset": p_off, "payload_bytes": len(payload),
        "manifest_crc32": m_crc, "payload_crc32": p_crc, "payload_sha256": p_sha.hex(),
    }


def write_slqw5_from_payload_file_py(
    path: Path,
    payload_path: Path,
    payload_bytes: int,
    payload_crc32: int,
    payload_sha256_bytes: bytes,
    tensors_meta: Sequence[Mapping[str, Any]],
    *,
    family_id: int,
    attn_mask: int,
    ssm_kind: int,
    ffn_act: int,
    n_global_attn_layers: int,
    n_ssm_layers: int,
    swa_window: int,
    global_head_dim: int,
    sku_id: int = SKU_ID_B2,
    flags: int = 0,
    arch: Mapping[str, Any] | None = None,
    routed_vram_experts: int = 0,
    routed_cpu_experts: int = 0,
    extra_manifest: Mapping[str, Any] | None = None,
    chunk_bytes: int = 16 * MIB,
) -> dict[str, Any]:
    """Stream-assemble a .slqw v5 archive from a disk payload file (bounded RAM, atomic O_EXCL)."""
    require(1 <= family_id <= max(FAMILY_IDS.values()), "SLQW5_BAD_FAMILY", f"invalid family_id={family_id}")
    require((attn_mask & ~ATTN_MASK_VALID) == 0, "SLQW5_BAD_ATTN_MASK", f"invalid attn_mask={attn_mask}")
    require(0 <= ssm_kind <= 2, "SLQW5_BAD_SSM", f"invalid ssm_kind={ssm_kind}")
    require(1 <= ffn_act <= 4, "SLQW5_BAD_ACT", f"invalid ffn_act={ffn_act}")
    if family_id == FAMILY_IDS["eka1_mla_latent_moe"] or (attn_mask & ATTN_MASK_MLA) != 0:
        req_mla = ATTN_MASK_GLOBAL | ATTN_MASK_K_EQ_V | ATTN_MASK_MLA
        require((attn_mask & req_mla) == req_mla, "SLQW5_BAD_ATTN_MASK", f"MLA archive attn_mask 0x{attn_mask:x} must set 0x25")
        require(global_head_dim > 0, "SLQW5_BAD_HEADER", f"MLA archive global_head_dim must be > 0, got {global_head_dim}")
        require(n_global_attn_layers > 0, "SLQW5_BAD_HEADER", f"MLA archive n_global_attn_layers must be > 0, got {n_global_attn_layers}")
    require(len(payload_sha256_bytes) == 32, "SLQW5_BAD_SHA", "payload_sha256_bytes must be 32 bytes")
    require(payload_bytes >= 0 and payload_bytes <= 32 * GIB, "SLQW5_BAD_LEN", f"invalid payload_bytes={payload_bytes}")
    a = dict(QWEN4_ARCH if arch is None else arch)
    num_layers_a = require_exact_int(a["num_layers"], "SLQW5_BAD_HEADER", "arch.num_layers")
    require(
        n_global_attn_layers >= 0 and n_ssm_layers >= 0 and n_global_attn_layers + n_ssm_layers <= num_layers_a,
        "SLQW5_BAD_HEADER",
        f"n_global ({n_global_attn_layers}) + n_ssm ({n_ssm_layers}) exceeds num_layers ({num_layers_a})",
    )
    require(type(sku_id) is int, "SLQW_BAD_SKU", f"sku_id must be exact int, got {type(sku_id).__name__}")
    sku_name = {SKU_ID_B1: "B1", SKU_ID_B2: "B2", SKU_ID_B2_MAX: "B2-Max"}.get(sku_id)
    require(sku_name is not None, "SLQW_BAD_SKU", f"invalid sku_id={sku_id}")
    derived_hist = _derive_codec_histogram(tensors_meta)

    manifest_obj: dict[str, Any] = {
        "schema": "sili_vertical_universal.v5",
        "sku": sku_name,
        "sku_id": sku_id,
        "family_id": family_id,
        "architecture": a,
        "v5_ext": {
            "family_id": family_id,
            "attn_mask": attn_mask,
            "ssm_kind": ssm_kind,
            "ffn_act": ffn_act,
            "n_global_attn_layers": n_global_attn_layers,
            "n_ssm_layers": n_ssm_layers,
            "swa_window": swa_window,
            "global_head_dim": global_head_dim,
        },
        "codec_histogram": derived_hist,
        "tensors": list(tensors_meta),
    }
    _merge_extra_manifest_v5(manifest_obj, extra_manifest, derived_hist)
    manifest_raw = canonical_json_bytes(manifest_obj)
    m_off = SLQW_HEADER_BYTES
    m_len = len(manifest_raw)
    p_off = ((m_off + m_len + 63) // 64) * 64
    pad = b"\x00" * (p_off - (m_off + m_len))
    m_crc = zlib.crc32(manifest_raw) & 0xFFFFFFFF
    p_crc = int(payload_crc32) & 0xFFFFFFFF
    iris_step = iris_fmix32_py(p_crc ^ m_crc)
    iris_full = iris_fmix32_py(iris_step ^ payload_bytes)

    hdr = _SLQW5_HDR_STRUCT.pack(
        SLQW_MAGIC, SLQW_VERSION_V5, SLQW_HEADER_BYTES, sku_id, flags,
        int(a["num_layers"]), int(a["hidden_size"]), int(a["vocab_size"]),
        int(a.get("num_experts", 0)), int(a.get("top_k", 0)), int(a.get("moe_intermediate_size", 0)),
        int(a.get("hc_count", 1)), int(a.get("hc_lowrank", 0)), max(0, int(a.get("ple_layer_idx", 0))),
        int(a.get("ple_num_heads", 0)), int(a.get("ple_head_dim", 0)),
        int(a.get("bos_token_id", 2)), int(a.get("eos_token_id", 1)),
        int(routed_vram_experts), int(routed_cpu_experts), len(tensors_meta),
        m_off, m_len, p_off, payload_bytes,
        p_crc, iris_step, iris_full, m_crc,
        payload_sha256_bytes,
        family_id, attn_mask, ssm_kind, ffn_act,
        n_global_attn_layers, n_ssm_layers, swa_window, global_head_dim,
        b"\x00" * 60,
    )
    require(len(hdr) == SLQW_HEADER_BYTES, "SLQW_HDR_LEN", "header size != 256")
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    file_hasher = hashlib.sha256()
    try:
        for chunk in (hdr, manifest_raw, pad):
            mv = memoryview(chunk)
            sent = 0
            while sent < len(mv):
                sent += os.write(fd, mv[sent:])
            file_hasher.update(chunk)
        copied = 0
        with open(payload_path, "rb") as pfh:
            while True:
                blk = pfh.read(chunk_bytes)
                if not blk:
                    break
                mv = memoryview(blk)
                sent = 0
                while sent < len(mv):
                    sent += os.write(fd, mv[sent:])
                file_hasher.update(blk)
                copied += len(blk)
        require(copied == payload_bytes, "SLQW5_PAYLOAD_LEN", f"copied {copied} != expected {payload_bytes}")
        os.fsync(fd)
    except Exception:
        os.close(fd)
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    os.close(fd)
    os.replace(tmp_path, path)
    return {
        "version": SLQW_VERSION_V5,
        "file_bytes": p_off + payload_bytes,
        "manifest_offset": m_off, "manifest_bytes": m_len,
        "payload_offset": p_off, "payload_bytes": payload_bytes,
        "manifest_crc32": m_crc, "payload_crc32": p_crc,
        "payload_sha256": payload_sha256_bytes.hex(),
        "archive_sha256": file_hasher.hexdigest(),
    }


# --- Pure-Python A1..A4 Adapter Reference Oracles ---

def geglu_mul_py(gate: Sequence[float], up: Sequence[float]) -> list[float]:
    require(len(gate) == len(up) and len(gate) > 0, "A1_LEN", "gate/up length mismatch")
    k = math.sqrt(2.0 / math.pi)
    out: list[float] = []
    for g_raw, u_raw in zip(gate, up):
        g = require_finite_float(g_raw, "A1_NAN_INPUT", "gate")
        u = require_finite_float(u_raw, "A1_NAN_INPUT", "up")
        out.append(0.5 * g * (1.0 + math.tanh(k * (g + 0.044715 * g * g * g))) * u)
    return out


def relu2_py(x: Sequence[float]) -> list[float]:
    require(len(x) > 0, "A1_LEN", "empty input")
    out: list[float] = []
    for v_raw in x:
        v = require_finite_float(v_raw, "A1_NAN_INPUT", "x")
        r = v if v > 0.0 else 0.0
        out.append(r * r)
    return out


def clamped_swiglu_py(
    gate: Sequence[float],
    up: Sequence[float],
    *,
    gate_bias: Sequence[float] | None = None,
    up_bias: Sequence[float] | None = None,
    interm: int | None = None,
    alpha: float = 1.702,
    limit: float = 7.0,
) -> list[float]:
    require(len(gate) == len(up) and len(gate) > 0, "A1_LEN", "gate/up length mismatch")
    a = require_finite_float(alpha, "A1_BAD_PARAM", "alpha")
    lim = require_finite_float(limit, "A1_BAD_PARAM", "limit")
    require(lim > 0.0, "A1_BAD_PARAM", "limit must be > 0")
    cols = len(gate) if interm is None else require_exact_int(interm, "A1_BAD_PARAM", "interm")
    require(cols > 0 and (len(gate) % cols) == 0, "A1_LEN", "len(gate) must be multiple of interm")
    if gate_bias is not None:
        require(len(gate_bias) == cols, "A1_LEN", "gate_bias len != interm")
    if up_bias is not None:
        require(len(up_bias) == cols, "A1_LEN", "up_bias len != interm")
    out: list[float] = []
    for idx, (g_raw, u_raw) in enumerate(zip(gate, up)):
        col = idx % cols
        g = require_finite_float(g_raw, "A1_NAN_INPUT", "gate")
        u = require_finite_float(u_raw, "A1_NAN_INPUT", "up")
        if gate_bias is not None:
            g += require_finite_float(gate_bias[col], "A1_NAN_INPUT", "gate_bias")
        if up_bias is not None:
            u += require_finite_float(up_bias[col], "A1_NAN_INPUT", "up_bias")
        gc = min(g, lim)
        uc = max(-lim, min(lim, u))
        z = max(-60.0, min(60.0, a * gc))
        out.append((gc / (1.0 + math.exp(-z))) * (uc + 1.0))
    return out


def logit_softcap_py(x: Sequence[float], cap: float) -> list[float]:
    c = require_finite_float(cap, "A1_BAD_SOFTCAP", "cap")
    require(c > 0.0 and len(x) > 0, "A1_BAD_SOFTCAP", "cap must be > 0 and x non-empty")
    return [c * math.tanh(require_finite_float(v, "A1_NAN_INPUT", "x") / c) for v in x]


def mamba2_recurrent_step_py(
    x: Sequence[float],
    b_in: Sequence[float],
    c_in: Sequence[float],
    dt: Sequence[float],
    a_diag: Sequence[float],
    d_skip: Sequence[float] | None,
    state: Sequence[float],
    *,
    B: int, H: int, ng: int, D: int, N: int,
) -> tuple[list[float], list[float]]:
    require(B > 0 and H > 0 and ng > 0 and D > 0 and N > 0 and (H % ng) == 0 and N <= 256, "A2_DIM", "invalid Mamba-2 dims")
    require(len(a_diag) == H and len(dt) == B * H and len(b_in) == B * ng * N and len(c_in) == B * ng * N, "A2_LEN", "Mamba-2 input len mismatch")
    require(len(x) == B * H * D and len(state) == B * H * D * N, "A2_LEN", "Mamba-2 x/state len mismatch")
    if d_skip is not None:
        require(len(d_skip) == H, "A2_LEN", "d_skip len mismatch")
    # Validate all finiteness first (-18 priority over -19 decay)
    a_f = [require_finite_float(a_diag[h], "A2_NAN_INPUT", "a_diag") for h in range(H)]
    d_f = [require_finite_float(d_skip[h], "A2_NAN_INPUT", "d_skip") for h in range(H)] if d_skip is not None else None
    dt_f = [require_finite_float(dt[bh], "A2_NAN_INPUT", "dt") for bh in range(B * H)]
    st_next = [require_finite_float(v, "A2_NAN_INPUT", "state") for v in state]
    b_f = [require_finite_float(v, "A2_NAN_INPUT", "b_in") for v in b_in]
    c_f = [require_finite_float(v, "A2_NAN_INPUT", "c_in") for v in c_in]
    x_f = [require_finite_float(v, "A2_NAN_INPUT", "x") for v in x]
    for h, av in enumerate(a_f):
        require(av <= 0.0, "A2_UNSTABLE_DECAY", f"a_diag[{h}]={av} > 0")
    for bh, dtv in enumerate(dt_f):
        require(dtv >= 0.0, "A2_UNSTABLE_DECAY", f"dt[{bh}]={dtv} < 0")
    out = [0.0] * (B * H * D)
    h_per_g = H // ng
    for b in range(B):
        for h in range(H):
            bh = b * H + h
            g = h // h_per_g
            dtv = dt_f[bh]
            decay = math.exp(dtv * a_f[h])
            dv = d_f[h] if d_f is not None else 0.0
            b_off = (b * ng + g) * N
            for d in range(D):
                xv = x_f[bh * D + d]
                s_off = (bh * D + d) * N
                acc = 0.0
                for n in range(N):
                    ns = decay * st_next[s_off + n] + (dtv * b_f[b_off + n]) * xv
                    require(math.isfinite(ns), "A2_NAN_INPUT", "state overflow")
                    st_next[s_off + n] = ns
                    acc += c_f[b_off + n] * ns
                    require(math.isfinite(acc), "A2_NAN_INPUT", "acc overflow")
                ov = acc + dv * xv
                require(math.isfinite(ov), "A2_NAN_INPUT", "out overflow")
                out[bh * D + d] = ov
    return out, st_next


def nvfp4_gqa_v5_decode_py(
    q: Sequence[float],
    k_q: bytes | memoryview,
    k_sc: bytes | memoryview,
    v_q: bytes | memoryview | None,
    v_sc: bytes | memoryview | None,
    *,
    n_q_heads: int,
    n_kv_heads: int,
    hd: int,
    start_pos: int,
    seq_len: int,
    kv_ring_cap: int = 0,
    k_eq_v: bool = False,
    k_bias: Sequence[float] | None = None,
    attn_sinks: Sequence[float] | None = None,
    rel_pos_bias: Sequence[float] | None = None,
    attn_scale: float | None = None,
    logit_softcap: float = 0.0,
) -> list[float]:
    require(
        type(n_q_heads) is int and type(n_kv_heads) is int and type(hd) is int
        and type(start_pos) is int and type(seq_len) is int and type(kv_ring_cap) is int,
        "A3_DIM",
        "A3 integer parameters must be exact ints",
    )
    require(hd > 0 and (hd % 16) == 0 and hd <= 1024 and seq_len > 0 and start_pos >= 0 and kv_ring_cap >= 0,
            "A3_DIM", "invalid A3 dims")
    require(not (kv_ring_cap > 0 and seq_len > kv_ring_cap), "A3_RING_OVERFLOW",
            f"seq_len={seq_len} exceeds kv_ring_cap={kv_ring_cap}")
    scale = (1.0 / math.sqrt(float(hd))) if attn_scale is None else require_finite_float(attn_scale, "A3_BAD_PARAM", "attn_scale")
    cap = require_finite_float(logit_softcap, "A3_BAD_PARAM", "logit_softcap")
    require(scale > 0.0 and cap >= 0.0, "A3_DIM", "invalid A3 scale/cap")
    require(n_q_heads > 0 and n_kv_heads > 0 and (n_q_heads % n_kv_heads) == 0, "A3_HEADS", "bad GQA heads")
    require(len(q) == n_q_heads * hd, "A3_LEN", "q len mismatch")
    if k_bias is not None:
        require(len(k_bias) == n_kv_heads * hd, "A3_LEN", "k_bias len mismatch")
    if attn_sinks is not None:
        require(len(attn_sinks) == n_q_heads, "A3_LEN", "attn_sinks len mismatch")
    if rel_pos_bias is not None:
        require(len(rel_pos_bias) == n_q_heads * seq_len, "A3_LEN", "rel_pos_bias len mismatch")
    q_f = [require_finite_float(v, "A3_NAN_INPUT", "q") for v in q]
    kb_f = [require_finite_float(v, "A3_NAN_INPUT", "k_bias") for v in k_bias] if k_bias is not None else None
    sk_f = [require_finite_float(v, "A3_NAN_INPUT", "attn_sinks") for v in attn_sinks] if attn_sinks is not None else None
    rb_f = [require_finite_float(v, "A3_NAN_INPUT", "rel_pos_bias") for v in rel_pos_bias] if rel_pos_bias is not None else None
    use_vq = k_q if k_eq_v else v_q
    use_vsc = k_sc if k_eq_v else v_sc
    require(use_vq is not None and use_vsc is not None, "A3_MISSING_V", "v_q/v_sc required when k_eq_v=False")

    hd2 = hd // 2
    n_sc = hd // 16
    stride_q = n_kv_heads * hd2
    stride_sc = n_kv_heads * n_sc
    min_slots = kv_ring_cap if kv_ring_cap > 0 else (start_pos + seq_len)
    require(len(k_q) >= min_slots * stride_q and len(k_sc) >= min_slots * stride_sc, "A3_LEN", "k_q/k_sc buffer too small")
    require(len(use_vq) >= min_slots * stride_q and len(use_vsc) >= min_slots * stride_sc, "A3_LEN", "v_q/v_sc buffer too small")
    q_per_kv = n_q_heads // n_kv_heads
    out = [0.0] * (n_q_heads * hd)

    for qh in range(n_q_heads):
        kvh = qh // q_per_kv
        q_sl = q_f[qh * hd : (qh + 1) * hd]
        kb_dot = sum(q_sl[d] * kb_f[kvh * hd + d] for d in range(hd)) if kb_f is not None else 0.0
        require(math.isfinite(kb_dot), "A3_NAN_INPUT", "k_bias dot overflow")
        logits: list[float] = []
        v_vecs: list[list[float]] = []
        for step in range(seq_len):
            t = (start_pos + step) % kv_ring_cap if kv_ring_cap > 0 else (start_pos + step)
            kq_off = t * stride_q + kvh * hd2
            ksc_off = t * stride_sc + kvh * n_sc
            k_vec = nvfp4_unpack_py(k_q[kq_off : kq_off + hd2], k_sc[ksc_off : ksc_off + n_sc], 1, hd)
            v_vec = k_vec if k_eq_v else nvfp4_unpack_py(use_vq[kq_off : kq_off + hd2], use_vsc[ksc_off : ksc_off + n_sc], 1, hd)
            dot = sum(q_sl[d] * k_vec[d] for d in range(hd)) + kb_dot
            l_val = dot * scale + (rb_f[qh * seq_len + step] if rb_f is not None else 0.0)
            require(math.isfinite(l_val), "A3_NAN_INPUT", "non-finite attention logit")
            if cap > 0.0:
                l_val = cap * math.tanh(l_val / cap)
                require(math.isfinite(l_val), "A3_NAN_INPUT", "non-finite softcapped logit")
            logits.append(l_val)
            v_vecs.append(v_vec)
        m_log = max(logits)
        if sk_f is not None:
            m_log = max(m_log, sk_f[qh])
        exps = [math.exp(v - m_log) for v in logits]
        denom = sum(exps) + (math.exp(sk_f[qh] - m_log) if sk_f is not None else 0.0)
        require(math.isfinite(denom) and denom > 0.0, "A3_NAN_INPUT", "non-finite softmax denom")
        o_off = qh * hd
        for e, vv in zip(exps, v_vecs):
            w = e / denom
            for d in range(hd):
                out[o_off + d] += w * vv[d]
    return out


def pack_d4_4d4star_h64_py(vals128: Sequence[float]) -> bytes:
    """Pack 128 floats into 25 bytes (1.5625 bpw: 1B FP8 scale + 32 x 6-bit D4/4D4* codes)."""
    require(len(vals128) == 128, "D4STAR_LEN", f"expected 128 values, got {len(vals128)}")
    v_chk = [require_finite_float(v, "D4STAR_NAN_INPUT", "vals128") for v in vals128]
    rot = fwht_orth_py(v_chk[:64]) + fwht_orth_py(v_chk[64:])
    rms = max(math.sqrt(sum(v * v for v in rot) / 128.0), 1e-8)
    best_mse = float("inf")
    best_sb = 1
    best_codes = [0] * 32
    for mult in (0.65, 0.90, 1.25):
        target = min(max(rms * mult, FP8_POS_1_126[0]), FP8_POS_1_126[-1])
        sb = _nearest_lut_idx(FP8_POS_1_126, target) + 1
        sc = FP8_E4M3FN_LUT[sb]
        inv_sc = 1.0 / sc
        codes = [0] * 32
        mse = 0.0
        for p in range(32):
            y0, y1, y2, y3 = (rot[4 * p + k] * inv_sc for k in range(4))
            best_c = 0
            best_d2 = float("inf")
            for c_idx, pt in enumerate(D4_4D4STAR_LUT):
                d2 = (y0 - pt[0]) ** 2 + (y1 - pt[1]) ** 2 + (y2 - pt[2]) ** 2 + (y3 - pt[3]) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_c = c_idx
            codes[p] = best_c
            pt = D4_4D4STAR_LUT[best_c]
            for k in range(4):
                diff = rot[4 * p + k] - pt[k] * sc
                mse += diff * diff
        if mse < best_mse:
            best_mse = mse
            best_sb = sb
            best_codes = codes
    out = bytearray([best_sb])
    for t in range(8):
        c0, c1, c2, c3 = best_codes[4 * t : 4 * t + 4]
        out.append((c0 & 0x3F) | ((c1 & 0x03) << 6))
        out.append(((c1 >> 2) & 0x0F) | ((c2 & 0x0F) << 4))
        out.append(((c2 >> 4) & 0x03) | ((c3 & 0x3F) << 2))
    return bytes(out)


def unpack_d4_4d4star_h64_py(buf25: bytes | memoryview) -> list[float]:
    require(len(buf25) == 25, "D4STAR_UNPACK_LEN", f"expected 25 B, got {len(buf25)}")
    require((buf25[0] & 0x7F) != 0x7F, "FP8_NAN_SCALE", f"FP8 E4M3FN NaN scale 0x{buf25[0]:02x} rejected")
    sc = FP8_E4M3FN_LUT[buf25[0]]
    rot: list[float] = []
    for t in range(8):
        b0, b1, b2 = buf25[1 + 3 * t], buf25[1 + 3 * t + 1], buf25[1 + 3 * t + 2]
        cs = (
            b0 & 0x3F,
            ((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2),
            ((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4),
            (b2 >> 2) & 0x3F,
        )
        for c in cs:
            pt = D4_4D4STAR_LUT[c]
            rot.extend((pt[0] * sc, pt[1] * sc, pt[2] * sc, pt[3] * sc))
    return fwht_orth_py(rot[:64]) + fwht_orth_py(rot[64:])


def gemv_d4_4d4star_h64_py(w_packed: bytes | memoryview, x: Sequence[float], M: int, K: int) -> list[float]:
    require(M > 0 and K > 0 and (K % 128) == 0, "GEMV_DIM", f"invalid dims M={M}, K={K}")
    n_grp = K // 128
    row_bytes = n_grp * 25
    require(len(w_packed) == M * row_bytes, "GEMV_LEN", "packed weight byte length mismatch")
    mv = memoryview(w_packed)
    out: list[float] = []
    for r in range(M):
        acc = 0.0
        base = r * row_bytes
        for g in range(n_grp):
            w128 = unpack_d4_4d4star_h64_py(mv[base + g * 25 : base + (g + 1) * 25])
            x_off = g * 128
            for k in range(128):
                acc += w128[k] * x[x_off + k]
        out.append(acc)
    return out


def pack_d4_shift256_h128_py(vals128: Sequence[float]) -> bytes:
    """Pack 128 floats into 33 bytes (2.0625 bpw: 1B FP8 scale + 32 x 8-bit D4_SHIFT256 codes)."""
    require(len(vals128) == 128, "D4H128_LEN", f"expected 128 values, got {len(vals128)}")
    v_chk = [require_finite_float(v, "D4H128_NAN_INPUT", "vals128") for v in vals128]
    rot = fwht_orth_py(v_chk[:64]) + fwht_orth_py(v_chk[64:])
    rms = max(math.sqrt(sum(v * v for v in rot) / 128.0), 1e-8)
    best_mse = float("inf")
    best_sb = 1
    best_codes = [0] * 32
    for mult in (0.55, 0.75, 1.00):
        target = min(max(rms * mult, FP8_POS_1_126[0]), FP8_POS_1_126[-1])
        sb = _nearest_lut_idx(FP8_POS_1_126, target) + 1
        sc = FP8_E4M3FN_LUT[sb]
        inv_sc = 1.0 / sc
        codes = [0] * 32
        mse = 0.0
        for p in range(32):
            y0, y1, y2, y3 = (rot[4 * p + k] * inv_sc for k in range(4))
            best_c = 0
            best_d2 = float("inf")
            for c_idx, pt in enumerate(D4_SHIFT256_LUT):
                d2 = (y0 - pt[0]) ** 2 + (y1 - pt[1]) ** 2 + (y2 - pt[2]) ** 2 + (y3 - pt[3]) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_c = c_idx
            codes[p] = best_c
            pt = D4_SHIFT256_LUT[best_c]
            for k in range(4):
                diff = rot[4 * p + k] - pt[k] * sc
                mse += diff * diff
        if mse < best_mse:
            best_mse = mse
            best_sb = sb
            best_codes = codes
    return bytes([best_sb] + best_codes)


def unpack_d4_shift256_h128_py(buf33: bytes | memoryview) -> list[float]:
    require(len(buf33) == 33, "D4H128_LEN", f"expected 33 bytes, got {len(buf33)}")
    require((buf33[0] & 0x7F) != 0x7F, "FP8_NAN_SCALE", f"FP8 E4M3FN NaN scale 0x{buf33[0]:02x} rejected")
    sc = FP8_E4M3FN_LUT[buf33[0]]
    rot: list[float] = []
    for p in range(32):
        pt = D4_SHIFT256_LUT[buf33[1 + p]]
        rot.extend((pt[0] * sc, pt[1] * sc, pt[2] * sc, pt[3] * sc))
    return fwht_orth_py(rot[:64]) + fwht_orth_py(rot[64:])


def gemv_d4_shift256_h128_py(w_packed: bytes | memoryview, x: Sequence[float], M: int, K: int) -> list[float]:
    require(M > 0 and K > 0 and (K % 128) == 0, "GEMV_DIM", f"invalid dims M={M}, K={K}")
    n_grp = K // 128
    row_bytes = n_grp * 33
    require(len(w_packed) == M * row_bytes, "GEMV_LEN", "packed weight byte length mismatch")
    mv = memoryview(w_packed)
    out: list[float] = []
    for r in range(M):
        acc = 0.0
        base = r * row_bytes
        for g in range(n_grp):
            blk = mv[base + g * 33 : base + (g + 1) * 33]
            require((blk[0] & 0x7F) != 0x7F, "FP8_NAN_SCALE", f"FP8 E4M3FN NaN scale 0x{blk[0]:02x} rejected")
            sc = FP8_E4M3FN_LUT[blk[0]]
            rot: list[float] = []
            for p in range(32):
                pt = D4_SHIFT256_LUT[blk[1 + p]]
                rot.extend((pt[0] * sc, pt[1] * sc, pt[2] * sc, pt[3] * sc))
            w128 = fwht_orth_py(rot[:64]) + fwht_orth_py(rot[64:])
            x_off = g * 128
            for k in range(128):
                acc += w128[k] * x[x_off + k]
        out.append(acc)
    return out


def pack_mxfp8_g32_py(vals: Sequence[float]) -> bytes:
    """Canonical pure-Python MXFP8_G32 packer (33 B / 32 elems: 1 B UE8M0 scale + 32 B FP8 E4M3FN)."""
    require(len(vals) > 0 and (len(vals) % 32) == 0, "MXFP8_LEN", "MXFP8_G32 requires positive multiple of 32")
    checked = [require_finite_float(v, "MXFP8_NAN_INPUT", "vals") for v in vals]
    out = bytearray()
    for g in range(len(checked) // 32):
        blk = checked[g * 32 : (g + 1) * 32]
        amax = max(abs(v) for v in blk)
        if amax == 0.0:
            exp_e = 127
            sc = 1.0
        else:
            raw_e = int(math.ceil(math.log2(max(amax / 448.0, 2.0 ** -126))))
            exp_e = max(0, min(254, raw_e + 127))
            sc = math.ldexp(1.0, exp_e - 127)
        out.append(exp_e)
        inv = 1.0 / sc
        for v in blk:
            s_v = max(-448.0, min(448.0, v * inv))
            sign = 0x80 if s_v < 0.0 else 0x00
            a = abs(s_v)
            if a == 0.0:
                out.append(0x00)
            elif a < 2.0 ** -6:
                mant = min(7, int(round(a / (2.0 ** -9))))
                out.append((sign | mant) if mant > 0 else 0x00)
            else:
                e = max(1, min(15, int(math.floor(math.log2(a))) + 7))
                mant = int(round((a / (2.0 ** (e - 7)) - 1.0) * 8.0))
                if mant >= 8:
                    mant, e = 0, e + 1
                if e >= 15 and mant >= 7:
                    e, mant = 15, 6
                out.append(sign | (e << 3) | mant)
    return bytes(out)


def unpack_mxfp8_g32_py(buf: bytes | memoryview) -> list[float]:
    """Canonical pure-Python MXFP8_G32 unpacker (rejects UE8M0 0xFF and FP8 E4M3FN NaN bytes)."""
    require((len(buf) % 33) == 0, "MXFP8_LEN", "MXFP8_G32 bytes must be multiple of 33")
    out: list[float] = []
    for off in range(0, len(buf), 33):
        exp_e = buf[off]
        require(exp_e != 255, "MXFP8_NAN_SCALE", "UE8M0 NaN exponent in MXFP8_G32")
        sc = math.ldexp(1.0, exp_e - 127)
        for j in range(32):
            b = buf[off + 1 + j]
            require((b & 0x7F) != 0x7F, "FP8_NAN_VALUE", "FP8 NaN value in MXFP8_G32")
            out.append(FP8_E4M3FN_LUT[b] * sc)
    return out
