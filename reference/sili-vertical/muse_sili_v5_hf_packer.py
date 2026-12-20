#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=2.0,<3",
#   "torch>=2.6",
#   "safetensors>=0.4.5,<1",
#   "huggingface_hub>=0.28,<3",
# ]
# ///
# SPDX-License-Identifier: Apache-2.0
"""Production Universal .slqw v5 Streaming GPU Packer & Fail-Closed HF Jobs Runner.

Self-contained PEP 723 UV script (`hf jobs uv run ... -- v5_hf_packer.py ...`) AND
importable `sili_vertical.v5_hf_packer` module. Pure Python stdlib at import time
(0 top-level numpy/torch imports, 0 bare asserts).

Implements:
  - Exact integer/Fraction VRAM, Host RAM, and timeout-inclusive HF Jobs budget oracle
    across 11 reference open-weight model specs spanning 10 family IDs (9 model lineages; timeout-inclusive pricing, 0 unpriced buffer).
  - Shard-by-shard streaming safetensors -> `.slqw v5` vectorized FP32 PyTorch/CUDA quantizer
    supporting F32/F16/BF16/F8_E4M3 (scalar, 2-D blockwise, and MXFP8 U8 UE8M0)/U8
    (MXFP4 & NVFP4 with per-expert amax/scale_2)/I64, cross-shard companion scale
    resolution via `model.safetensors.index.json` `weight_map` with safe HF cache
    containment and immediate eviction, companion-less 2D/3D/4D U8 rejection, 3-D MoE
    per-expert slicing, 30-prefix vision/audio/MM/MTP stripping, Qwen4 PLE routing
    (`D4_SHIFT256_H64`), exact 40-char pinned upstream SHAs, fail-closed CUDA
    availability/OOM guards, and bounded-RAM disk assembly.
  - Real private Hub staging upload (`HfApi.upload_folder`, preserving staging repo once
    upload begins), `cpu-basic` ($0.01/hr) Stage-2 Hub pull + streaming `.slqw v5`
    archive/manifest/SHA256SUMS verification + zero-shot dequantization SQNR parity
    against pinned upstream weights + safe promotion (`--live-stage2-verify`; full-model
    causal LM NLL/PPL and K=1 LoRA recovery are explicitly marked `NOT_RUN_IN_STAGE2`
    and deferred to a dedicated full-model transformers/Slqw4NativeRuntime Stage-3 job).
  - Fail-closed HF Jobs batch launcher using `hf jobs uv run --detach --format json` with
    `--` separator, resolved script paths, exact real CLI job-ID parsing, strict
    `hf jobs inspect` stage parsing, timeout/budget guards, and `hf jobs cancel` teardown.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import stat
import struct
import subprocess
import sys
import time
from typing import Any, Callable, Iterator, Mapping, Sequence
import zlib

try:
    from .codecs_ref import (
        ATTN_MASK_GLOBAL,
        ATTN_MASK_K_EQ_V,
        ATTN_MASK_KBIAS_SINK,
        ATTN_MASK_MLA,
        ATTN_MASK_NOPE,
        ATTN_MASK_SWA,
        ATTN_MASK_VALID,
        BANNED_OPERATORS,
        CODEC_D4_4D4STAR_H64,
        CODEC_D4_SHIFT256_H64,
        CODEC_D4_SHIFT256_H128,
        CODEC_E8_H64,
        CODEC_E8_PLE_OFFLINE,
        CODEC_FP32_RAW,
        CODEC_INT64_RAW,
        CODEC_MXFP8_G32,
        D4_4D4STAR_LUT,
        D4_SHIFT256_LUT,
        E2M1_SIGNED_LUT,
        E8_B,
        E8_SHIFT,
        FAMILY_IDS,
        FFN_ACT_IDS,
        FP8_E4M3FN_LUT,
        FP8_POS_1_126,
        GIB,
        MIB,
        SLQW_HEADER_BYTES,
        SLQW_MAGIC,
        SLQW_VERSION_V4,
        SLQW_VERSION_V5,
        SSM_KIND_IDS,
        SiliVerticalError,
        canonical_json_bytes,
        load_json_strict_bytes,
        pack_d4_4d4star_h64_py,
        pack_d4_shift256_h64_py,
        pack_d4_shift256_h128_py,
        pack_e8_h64_py,
        pack_mxfp8_g32_py,
        parse_slqw_header_py,
        require,
        require_exact_bool,
        require_exact_int,
        require_finite_float,
        unpack_d4_4d4star_h64_py,
        unpack_d4_shift256_h64_py,
        unpack_d4_shift256_h128_py,
        unpack_e8_h64_py,
        unpack_mxfp8_g32_py,
        validate_no_banned_operators,
        write_slqw5_from_payload_file_py,
    )
    _STANDALONE_MODE = False
except ImportError:
    _STANDALONE_MODE = True

    MIB = 1024 * 1024
    GIB = 1024 * 1024 * 1024
    SLQW_MAGIC = 0x534C5157
    SLQW_VERSION_V4 = 4
    SLQW_VERSION_V5 = 5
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

    FAMILY_IDS: dict[str, int] = {
        "qwen4_moe": 1, "gemma4_dense": 2, "gemma4_moe": 3, "gpt_oss_moe": 4,
        "muse_glimmer_dense": 5, "mistral_dense": 6, "nemotron_h_moe": 7,
        "inkling2_loop_moe": 8, "goedel_gdn_dense": 9, "eka1_mla_latent_moe": 10,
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
    BANNED_OPERATORS: dict[str, str] = {
        "QSI_MOE_ROUTER": "unilateral inhibition cannot boost starved Zipf-tail experts on a zero-sum simplex",
        "ZERO_SHOT_CATAGLYPHIS_QSA": "pretrained basis misalignment when injecting S^1/T^k ring zero-shot into QSA",
        "SINGLE_SHELL_D4_NAV": "single-shell D4 angular variance wall; require multi-shell shifted D4 or D4/4D4*",
        "COLD_START_JERK_BRAKE": "cold-start spike LR starvation and Parseval white-noise brake drag vs AdamW",
        "UNSEPARATED_K_BIAS_KV": "folding k_proj.bias into quantized KV saturates 4-bit range; use 0-bpw query-side separation",
        "NAIVE_L2_PURE_PLE": "cold siblings dilute hot 4 KiB pages; require L2_plus_tiered + R^2_adj >= 0.30 gate",
    }

    class SiliVerticalError(ValueError):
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
        require(type(val) in (int, float), code, f"{name} must be int/float, got {type(val).__name__}")
        try:
            f = float(val)
        except OverflowError as exc:
            raise SiliVerticalError(code, f"{name} overflows float64") from exc
        require(math.isfinite(f), code, f"{name} must be finite, got {val!r}")
        return f

    def validate_no_banned_operators(operators: Sequence[str]) -> None:
        for op in operators:
            require(type(op) is str and len(op) > 0, "BAD_OPERATOR", "operator name must be non-empty str")
            if op in BANNED_OPERATORS:
                raise SiliVerticalError("BANNED_OPERATOR", f"banned operator {op!r} rejected: {BANNED_OPERATORS[op]}")

    def canonical_json_bytes(obj: Any) -> bytes:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")

    def _reject_nonfinite_json(tok: str) -> Any:
        raise SiliVerticalError("JSON_BAD_CONST", f"non-finite JSON constant rejected: {tok!r}")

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
                parse_constant=_reject_nonfinite_json,
                parse_int=_parse_int_bounded,
                parse_float=_parse_float_finite,
            )
        except SiliVerticalError:
            raise
        except (ValueError, TypeError) as exc:
            raise SiliVerticalError("JSON_PARSE", str(exc)) from exc

    def _iris_fmix32_sa(h: int) -> int:
        h &= 0xFFFFFFFF
        h ^= (h >> 16)
        h = (h * 0x85EBCA6B) & 0xFFFFFFFF
        h ^= (h >> 13)
        h = (h * 0xC2B2AE35) & 0xFFFFFFFF
        h ^= (h >> 16)
        return h

    def _fp8_byte_sa(b: int) -> float:
        sign = -1.0 if ((b >> 7) & 1) else 1.0
        exp, mant = (b >> 3) & 0x0F, b & 0x07
        if exp == 0:
            return sign * (float(mant) / 8.0) * (2.0 ** -6)
        if exp == 15 and mant == 7:
            return float("nan")
        return sign * (1.0 + float(mant) / 8.0) * (2.0 ** (exp - 7))

    FP8_E4M3FN_LUT: tuple[float, ...] = tuple(_fp8_byte_sa(b) for b in range(256))
    FP8_POS_1_126: tuple[float, ...] = FP8_E4M3FN_LUT[1:127]
    D4_SHIFT256_LUT: tuple[tuple[float, float, float, float], ...] = tuple(
        (a, b, c, d)
        for a in (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)
        for b in (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)
        for c in (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)
        for d in (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)
        if (int(round(a + b + c + d)) % 2 == 0) and (a * a + b * b + c * c + d * d <= 9.0 + 1e-9)
    )

    def _build_d4_star_sa() -> tuple[tuple[float, float, float, float], ...]:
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
                        v[i], v[j] = float(si), float(sj)
                        pts.append((v[0], v[1], v[2], v[3]))
        return tuple(pts)

    D4_4D4STAR_LUT: tuple[tuple[float, float, float, float], ...] = _build_d4_star_sa()
    E2M1_SIGNED_LUT: tuple[float, ...] = (
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    )
    E8_SHIFT: tuple[float, ...] = tuple(
        (0.5 if i == 0 else 0.0) + 1.37e-6 * (0.31 + (0.66 * i) / 7.0) for i in range(8)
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

    def _fwht64_sa(vec: Sequence[float]) -> list[float]:
        out = [float(x) for x in vec]
        h = 1
        while h < 64:
            step = h * 2
            for i in range(0, 64, step):
                for j in range(i, i + h):
                    u, v = out[j], out[j + h]
                    out[j], out[j + h] = u + v, u - v
            h = step
        return [x * 0.125 for x in out]

    def _nearest_lut_sa(lut: Sequence[float], target: float) -> int:
        lo, hi = 0, len(lut) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if lut[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        i_hi = lo
        i_lo = max(0, i_hi - 1)
        return i_hi if (lut[i_hi] - target) < (target - lut[i_lo]) else i_lo

    def pack_d4_shift256_h64_py(vals64: Sequence[float]) -> bytes:
        rot = _fwht64_sa(vals64)
        rms = max(math.sqrt(sum(v * v for v in rot) / 64.0), 1e-8)
        best_mse, best_sb, best_codes = float("inf"), 1, [0] * 16
        for mult in (0.55, 0.75, 1.00):
            sb = _nearest_lut_sa(FP8_POS_1_126, min(max(rms * mult, FP8_POS_1_126[0]), FP8_POS_1_126[-1])) + 1
            sc = FP8_E4M3FN_LUT[sb]
            inv = 1.0 / sc
            codes = [0] * 16
            mse = 0.0
            for p in range(16):
                y0, y1, y2, y3 = (rot[4 * p + k] * inv for k in range(4))
                bc, bd = 0, float("inf")
                for ci, pt in enumerate(D4_SHIFT256_LUT):
                    d2 = (y0 - pt[0]) ** 2 + (y1 - pt[1]) ** 2 + (y2 - pt[2]) ** 2 + (y3 - pt[3]) ** 2
                    if d2 < bd:
                        bd, bc = d2, ci
                codes[p] = bc
                pt = D4_SHIFT256_LUT[bc]
                for k in range(4):
                    diff = rot[4 * p + k] - pt[k] * sc
                    mse += diff * diff
            if mse < best_mse:
                best_mse, best_sb, best_codes = mse, sb, codes
        return bytes([best_sb] + best_codes)

    def unpack_d4_shift256_h64_py(buf17: bytes | memoryview) -> list[float]:
        require(len(buf17) == 17 and (buf17[0] & 0x7F) != 0x7F, "FP8_NAN_SCALE", "bad D4_SHIFT256_H64 block")
        sc = FP8_E4M3FN_LUT[buf17[0]]
        rot: list[float] = []
        for p in range(16):
            pt = D4_SHIFT256_LUT[buf17[1 + p]]
            rot.extend((pt[0] * sc, pt[1] * sc, pt[2] * sc, pt[3] * sc))
        return _fwht64_sa(rot)

    def pack_d4_4d4star_h64_py(vals128: Sequence[float]) -> bytes:
        rot = _fwht64_sa(vals128[:64]) + _fwht64_sa(vals128[64:])
        rms = max(math.sqrt(sum(v * v for v in rot) / 128.0), 1e-8)
        best_mse, best_sb, best_codes = float("inf"), 1, [0] * 32
        for mult in (0.65, 0.90, 1.25):
            sb = _nearest_lut_sa(FP8_POS_1_126, min(max(rms * mult, FP8_POS_1_126[0]), FP8_POS_1_126[-1])) + 1
            sc = FP8_E4M3FN_LUT[sb]
            inv = 1.0 / sc
            codes = [0] * 32
            mse = 0.0
            for p in range(32):
                y0, y1, y2, y3 = (rot[4 * p + k] * inv for k in range(4))
                bc, bd = 0, float("inf")
                for ci, pt in enumerate(D4_4D4STAR_LUT):
                    d2 = (y0 - pt[0]) ** 2 + (y1 - pt[1]) ** 2 + (y2 - pt[2]) ** 2 + (y3 - pt[3]) ** 2
                    if d2 < bd:
                        bd, bc = d2, ci
                codes[p] = bc
                pt = D4_4D4STAR_LUT[bc]
                for k in range(4):
                    diff = rot[4 * p + k] - pt[k] * sc
                    mse += diff * diff
            if mse < best_mse:
                best_mse, best_sb, best_codes = mse, sb, codes
        out = bytearray([best_sb])
        for t in range(8):
            c0, c1, c2, c3 = best_codes[4 * t : 4 * t + 4]
            out.append((c0 & 0x3F) | ((c1 & 0x03) << 6))
            out.append(((c1 >> 2) & 0x0F) | ((c2 & 0x0F) << 4))
            out.append(((c2 >> 4) & 0x03) | ((c3 & 0x3F) << 2))
        return bytes(out)

    def unpack_d4_4d4star_h64_py(buf25: bytes | memoryview) -> list[float]:
        require(len(buf25) == 25 and (buf25[0] & 0x7F) != 0x7F, "FP8_NAN_SCALE", "bad D4_4D4STAR block")
        sc = FP8_E4M3FN_LUT[buf25[0]]
        rot: list[float] = []
        for t in range(8):
            b0, b1, b2 = buf25[1 + 3 * t], buf25[2 + 3 * t], buf25[3 + 3 * t]
            for c in (b0 & 0x3F, ((b0 >> 6) & 3) | ((b1 & 0x0F) << 2), ((b1 >> 4) & 0x0F) | ((b2 & 3) << 4), (b2 >> 2) & 0x3F):
                pt = D4_4D4STAR_LUT[c]
                rot.extend((pt[0] * sc, pt[1] * sc, pt[2] * sc, pt[3] * sc))
        return _fwht64_sa(rot[:64]) + _fwht64_sa(rot[64:])

    def pack_d4_shift256_h128_py(vals128: Sequence[float]) -> bytes:
        rot = _fwht64_sa(vals128[:64]) + _fwht64_sa(vals128[64:])
        rms = max(math.sqrt(sum(v * v for v in rot) / 128.0), 1e-8)
        best_mse, best_sb, best_codes = float("inf"), 1, [0] * 32
        for mult in (0.55, 0.75, 1.00):
            sb = _nearest_lut_sa(FP8_POS_1_126, min(max(rms * mult, FP8_POS_1_126[0]), FP8_POS_1_126[-1])) + 1
            sc = FP8_E4M3FN_LUT[sb]
            inv = 1.0 / sc
            codes = [0] * 32
            mse = 0.0
            for p in range(32):
                y0, y1, y2, y3 = (rot[4 * p + k] * inv for k in range(4))
                bc, bd = 0, float("inf")
                for ci, pt in enumerate(D4_SHIFT256_LUT):
                    d2 = (y0 - pt[0]) ** 2 + (y1 - pt[1]) ** 2 + (y2 - pt[2]) ** 2 + (y3 - pt[3]) ** 2
                    if d2 < bd:
                        bd, bc = d2, ci
                codes[p] = bc
                pt = D4_SHIFT256_LUT[bc]
                for k in range(4):
                    diff = rot[4 * p + k] - pt[k] * sc
                    mse += diff * diff
            if mse < best_mse:
                best_mse, best_sb, best_codes = mse, sb, codes
        return bytes([best_sb] + best_codes)

    def unpack_d4_shift256_h128_py(buf33: bytes | memoryview) -> list[float]:
        require(len(buf33) == 33 and (buf33[0] & 0x7F) != 0x7F, "FP8_NAN_SCALE", "bad D4_SHIFT256_H128 block")
        sc = FP8_E4M3FN_LUT[buf33[0]]
        rot: list[float] = []
        for p in range(32):
            pt = D4_SHIFT256_LUT[buf33[1 + p]]
            rot.extend((pt[0] * sc, pt[1] * sc, pt[2] * sc, pt[3] * sc))
        return _fwht64_sa(rot[:64]) + _fwht64_sa(rot[64:])

    def _decode_d8_sa(vec: Sequence[float]) -> list[float]:
        f = [float(int(math.floor(x + 0.5))) for x in vec]
        if (int(round(sum(f))) & 1) == 0:
            return f
        wi = max(range(8), key=lambda i: abs(vec[i] - f[i]))
        f[wi] += 1.0 if (vec[wi] - f[wi]) >= 0.0 else -1.0
        return f

    def _decode_e8_sa(vec: Sequence[float]) -> list[float]:
        c1 = _decode_d8_sa(vec)
        c2 = [v + 0.5 for v in _decode_d8_sa([x - 0.5 for x in vec])]
        return c2 if sum((x - b) ** 2 for x, b in zip(vec, c2)) < sum((x - a) ** 2 for x, a in zip(vec, c1)) else c1

    def pack_e8_h64_py(vals64: Sequence[float], *, apply_h64: bool = True) -> bytes:
        rot = _fwht64_sa(vals64) if apply_h64 else list(vals64)
        amax = max(abs(v) for v in rot)
        sb = _nearest_lut_sa(FP8_POS_1_126, min(max(amax / 5.5, FP8_POS_1_126[0]), FP8_POS_1_126[-1])) + 1
        inv = 1.0 / FP8_E4M3FN_LUT[sb]
        out = bytearray([sb])
        for blk in range(8):
            y8 = [rot[8 * blk + i] * inv + E8_SHIFT[i] for i in range(8)]
            c = _decode_e8_sa(y8)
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

    def unpack_e8_h64_py(buf33: bytes | memoryview, *, apply_h64: bool = True) -> list[float]:
        require(len(buf33) == 33 and (buf33[0] & 0x7F) != 0x7F, "FP8_NAN_SCALE", "bad E8 block")
        sc = FP8_E4M3FN_LUT[buf33[0]]
        dec: list[float] = []
        for blk in range(8):
            nibs: list[int] = []
            for j in range(4):
                bv = buf33[1 + 4 * blk + j]
                nibs.extend((bv & 15, (bv >> 4) & 15))
            x = [sum(float(nibs[r]) * E8_B[r][c] for r in range(8)) for c in range(8)]
            q = _decode_e8_sa([(x[i] - E8_SHIFT[i]) / 16.0 for i in range(8)])
            dec.extend(((x[i] - 16.0 * q[i]) - E8_SHIFT[i]) * sc for i in range(8))
        return _fwht64_sa(dec) if apply_h64 else dec

    def pack_mxfp8_g32_py(vals: Sequence[float]) -> bytes:
        require(len(vals) > 0 and (len(vals) % 32) == 0, "MXFP8_LEN", "MXFP8_G32 requires positive multiple of 32")
        v_chk = [require_finite_float(v, "MXFP8_NAN_INPUT", "vals") for v in vals]
        out = bytearray()
        for g in range(len(v_chk) // 32):
            blk = v_chk[g * 32 : (g + 1) * 32]
            amax = max(abs(v) for v in blk)
            if amax == 0.0:
                exp_e, sc = 127, 1.0
            else:
                raw_e = int(math.ceil(math.log2(max(amax / 448.0, 2.0 ** -126))))
                exp_e = max(0, min(254, raw_e + 127))
                sc = math.ldexp(1.0, exp_e - 127)
            out.append(exp_e)
            inv = 1.0 / sc
            for v in blk:
                scaled = max(-448.0, min(448.0, v * inv))
                sign = 0x80 if scaled < 0.0 else 0x00
                a = abs(scaled)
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

    def parse_slqw_header_py(hdr_bytes: bytes) -> dict[str, Any]:
        require(len(hdr_bytes) == SLQW_HEADER_BYTES, "SLQW_HDR_LEN", "expected 256 bytes")
        magic, version, hdr_sz = struct.unpack_from("<3I", hdr_bytes, 0)
        require(magic == SLQW_MAGIC, "SLQW_BAD_MAGIC", f"bad magic 0x{magic:08x}")
        require(version in (SLQW_VERSION_V4, SLQW_VERSION_V5), "SLQW_BAD_VERSION", f"bad version {version}")
        require(hdr_sz == SLQW_HEADER_BYTES, "SLQW_BAD_HDR_BYTES", f"bad header_bytes {hdr_sz}")
        if version == SLQW_VERSION_V4:
            vals = _SLQW4_HDR_STRUCT.unpack(hdr_bytes)
            require(1 <= vals[3] <= 3 and vals[30] == b"\x00" * 92, "SLQW_BAD_HEADER", "invalid v4 header")
            v5_ext = None
        else:
            vals = _SLQW5_HDR_STRUCT.unpack(hdr_bytes)
            require(1 <= vals[3] <= 3, "SLQW_BAD_SKU", f"bad sku_id {vals[3]}")
            num_layers = int(vals[5])
            fid, am, ssm, act = int(vals[30]), int(vals[31]), int(vals[32]), int(vals[33])
            n_global, n_ssm, swa_win, g_hd = int(vals[34]), int(vals[35]), int(vals[36]), int(vals[37])
            require(1 <= fid <= max(FAMILY_IDS.values()), "SLQW5_BAD_FAMILY", f"bad family_id {fid}")
            require((am & ~ATTN_MASK_VALID) == 0, "SLQW5_BAD_ATTN_MASK", f"bad attn_mask 0x{am:x}")
            require(0 <= ssm <= 2 and 1 <= act <= 4 and vals[38] == b"\x00" * 60, "SLQW5_BAD_HEADER", "invalid v5 fields")
            require(
                n_global + n_ssm <= num_layers,
                "SLQW5_BAD_HEADER",
                f"n_global ({n_global}) + n_ssm ({n_ssm}) exceeds num_layers ({num_layers})",
            )
            if fid == FAMILY_IDS["eka1_mla_latent_moe"] or (am & ATTN_MASK_MLA) != 0:
                req_mla = ATTN_MASK_GLOBAL | ATTN_MASK_K_EQ_V | ATTN_MASK_MLA
                require((am & req_mla) == req_mla, "SLQW5_BAD_ATTN_MASK", f"MLA archive attn_mask 0x{am:x} must set 0x25")
                require(g_hd > 0, "SLQW5_BAD_HEADER", f"MLA archive global_head_dim must be > 0, got {g_hd}")
                require(n_global > 0, "SLQW5_BAD_HEADER", f"MLA archive n_global_attn_layers must be > 0, got {n_global}")
            v5_ext = {
                "family_id": fid, "attn_mask": am, "ssm_kind": ssm, "ffn_act": act,
                "n_global_attn_layers": n_global, "n_ssm_layers": n_ssm,
                "swa_window": swa_win, "global_head_dim": g_hd,
            }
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
            "payload_sha256": vals[29].hex(), "v5_ext": v5_ext,
        }

    def _derive_codec_histogram_sa(tensors_meta: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        hist: dict[str, int] = {}
        for idx, t in enumerate(tensors_meta):
            require(isinstance(t, Mapping), "SLQW5_BAD_TENSOR", f"tensors_meta[{idx}] must be mapping")
            cname = t.get("codec")
            cid = t.get("codec_id")
            if cname is not None:
                require(type(cname) is str and cname in CODEC_NAME_TO_ID, "SLQW5_BAD_TENSOR", f"tensors_meta[{idx}] unknown codec {cname!r}")
                if cid is not None:
                    require(type(cid) is int and cid == CODEC_NAME_TO_ID[cname], "SLQW5_BAD_TENSOR", f"tensors_meta[{idx}] codec {cname!r} mismatches codec_id {cid!r}")
                resolved = cname
            elif cid is not None:
                require(type(cid) is int and cid in CODEC_ID_TO_NAME, "SLQW5_BAD_TENSOR", f"tensors_meta[{idx}] unknown codec_id {cid!r}")
                resolved = CODEC_ID_TO_NAME[cid]
            else:
                raise SiliVerticalError("SLQW5_BAD_TENSOR", f"tensors_meta[{idx}] missing both codec and codec_id")
            hist[resolved] = hist.get(resolved, 0) + 1
        return dict(sorted(hist.items()))

    def write_slqw5_from_payload_file_py(
        path: Path, payload_path: Path, payload_bytes: int, payload_crc32: int,
        payload_sha256_bytes: bytes, tensors_meta: Sequence[Mapping[str, Any]], *,
        family_id: int, attn_mask: int, ssm_kind: int, ffn_act: int,
        n_global_attn_layers: int, n_ssm_layers: int, swa_window: int, global_head_dim: int,
        sku_id: int = 2, flags: int = 0, arch: Mapping[str, Any] | None = None,
        routed_vram_experts: int = 0, routed_cpu_experts: int = 0,
        extra_manifest: Mapping[str, Any] | None = None, chunk_bytes: int = 16 * MIB,
    ) -> dict[str, Any]:
        require(1 <= family_id <= max(FAMILY_IDS.values()), "SLQW5_BAD_FAMILY", f"bad family_id={family_id}")
        require((attn_mask & ~ATTN_MASK_VALID) == 0, "SLQW5_BAD_ATTN_MASK", f"bad attn_mask={attn_mask}")
        require(0 <= ssm_kind <= 2 and 1 <= ffn_act <= 4, "SLQW5_BAD_HEADER", "bad ssm/act")
        if family_id == FAMILY_IDS["eka1_mla_latent_moe"] or (attn_mask & ATTN_MASK_MLA) != 0:
            req_mla = ATTN_MASK_GLOBAL | ATTN_MASK_K_EQ_V | ATTN_MASK_MLA
            require((attn_mask & req_mla) == req_mla, "SLQW5_BAD_ATTN_MASK", f"MLA archive attn_mask 0x{attn_mask:x} must set 0x25")
            require(global_head_dim > 0, "SLQW5_BAD_HEADER", f"MLA archive global_head_dim must be > 0, got {global_head_dim}")
            require(n_global_attn_layers > 0, "SLQW5_BAD_HEADER", f"MLA archive n_global_attn_layers must be > 0, got {n_global_attn_layers}")
        require(len(payload_sha256_bytes) == 32, "SLQW5_BAD_SHA", "payload_sha256_bytes must be 32 bytes")
        require(payload_bytes >= 0 and payload_bytes <= 32 * GIB, "SLQW5_BAD_LEN", f"invalid payload_bytes={payload_bytes}")
        a = dict(QWEN4_ARCH if arch is None else arch)
        require("num_layers" in a and "hidden_size" in a and "vocab_size" in a, "SLQW5_BAD_HEADER", "arch missing required dims")
        num_layers_a = require_exact_int(a["num_layers"], "SLQW5_BAD_HEADER", "arch.num_layers")
        require(
            n_global_attn_layers >= 0 and n_ssm_layers >= 0 and n_global_attn_layers + n_ssm_layers <= num_layers_a,
            "SLQW5_BAD_HEADER",
            f"n_global ({n_global_attn_layers}) + n_ssm ({n_ssm_layers}) exceeds num_layers ({num_layers_a})",
        )
        require(type(sku_id) is int, "SLQW_BAD_SKU", f"sku_id must be exact int, got {type(sku_id).__name__}")
        sku_name = {1: "B1", 2: "B2", 3: "B2-Max"}.get(sku_id)
        require(sku_name is not None, "SLQW_BAD_SKU", f"invalid sku_id={sku_id}")
        derived_hist = _derive_codec_histogram_sa(tensors_meta)
        manifest_obj: dict[str, Any] = {
            "schema": "sili_vertical_universal.v5", "sku": sku_name, "sku_id": sku_id,
            "family_id": family_id, "architecture": a,
            "v5_ext": {
                "family_id": family_id, "attn_mask": attn_mask, "ssm_kind": ssm_kind, "ffn_act": ffn_act,
                "n_global_attn_layers": n_global_attn_layers, "n_ssm_layers": n_ssm_layers,
                "swa_window": swa_window, "global_head_dim": global_head_dim,
            },
            "codec_histogram": derived_hist,
            "tensors": list(tensors_meta),
        }
        if extra_manifest is not None:
            for k, v in extra_manifest.items():
                ks = str(k)
                if ks == "codec_histogram":
                    require(
                        isinstance(v, dict)
                        and all(type(ck) is str and type(cv) is int and cv > 0 for ck, cv in v.items())
                        and v == derived_hist,
                        "SLQW5_BAD_MANIFEST",
                        f"extra_manifest codec_histogram {v!r} != derived {derived_hist!r}",
                    )
                elif ks in _V5_PROTECTED_MANIFEST_KEYS:
                    require(
                        v == manifest_obj[ks],
                        "SLQW5_BAD_MANIFEST",
                        f"extra_manifest cannot alter header-bound key {ks!r}",
                    )
                else:
                    manifest_obj[ks] = v
        manifest_raw = canonical_json_bytes(manifest_obj)
        m_off, m_len = SLQW_HEADER_BYTES, len(manifest_raw)
        p_off = ((m_off + m_len + 63) // 64) * 64
        pad = b"\x00" * (p_off - (m_off + m_len))
        m_crc = zlib.crc32(manifest_raw) & 0xFFFFFFFF
        p_crc = int(payload_crc32) & 0xFFFFFFFF
        iris_step = _iris_fmix32_sa(p_crc ^ m_crc)
        iris_full = _iris_fmix32_sa(iris_step ^ payload_bytes)
        hdr = _SLQW5_HDR_STRUCT.pack(
            SLQW_MAGIC, SLQW_VERSION_V5, SLQW_HEADER_BYTES, sku_id, flags,
            int(a.get("num_layers", 0)), int(a.get("hidden_size", 0)), int(a.get("vocab_size", 0)),
            int(a.get("num_experts", 0)), int(a.get("top_k", 0)), int(a.get("moe_intermediate_size", 0)),
            int(a.get("hc_count", 1)), int(a.get("hc_lowrank", 0)), max(0, int(a.get("ple_layer_idx", 0))),
            int(a.get("ple_num_heads", 0)), int(a.get("ple_head_dim", 0)),
            int(a.get("bos_token_id", 2)), int(a.get("eos_token_id", 1)),
            int(routed_vram_experts), int(routed_cpu_experts), len(tensors_meta),
            m_off, m_len, p_off, payload_bytes,
            p_crc, iris_step, iris_full, m_crc, payload_sha256_bytes,
            family_id, attn_mask, ssm_kind, ffn_act,
            n_global_attn_layers, n_ssm_layers, swa_window, global_head_dim, b"\x00" * 60,
        )
        tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
        fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0), 0o600)
        fh_sha = hashlib.sha256()
        try:
            for ch in (hdr, manifest_raw, pad):
                mv = memoryview(ch)
                s = 0
                while s < len(mv):
                    s += os.write(fd, mv[s:])
                fh_sha.update(ch)
            copied = 0
            with open(payload_path, "rb") as pf:
                while True:
                    blk = pf.read(chunk_bytes)
                    if not blk:
                        break
                    mv = memoryview(blk)
                    s = 0
                    while s < len(mv):
                        s += os.write(fd, mv[s:])
                    fh_sha.update(blk)
                    copied += len(blk)
            require(copied == payload_bytes, "SLQW5_PAYLOAD_LEN", f"copied {copied} != {payload_bytes}")
            os.fsync(fd)
        except Exception:
            os.close(fd)
            if tmp_path.exists():
                tmp_path.unlink()
            raise
        os.close(fd)
        os.replace(tmp_path, path)
        return {
            "version": SLQW_VERSION_V5, "file_bytes": p_off + payload_bytes,
            "manifest_offset": m_off, "manifest_bytes": m_len, "payload_offset": p_off,
            "payload_bytes": payload_bytes, "manifest_crc32": m_crc, "payload_crc32": p_crc,
            "payload_sha256": payload_sha256_bytes.hex(), "archive_sha256": fh_sha.hexdigest(),
        }


# Hardware envelopes & hard budget caps (exact integers / Fractions)
RTX3080_TOTAL_VRAM_BYTES = 8 * GIB
RTX3080_USABLE_VRAM_BYTES = (7700 * GIB) // 1000
HOST_USABLE_RAM_BYTES = 26 * GIB
DELTA_W_CTX_DBLBUF_BYTES = 11 * MIB
CUDA_SCRATCH_DEFAULT_BYTES = 320 * MIB
MAX_SAFETENSORS_SHARD_BYTES = 64 * GIB  # supports up to 64 GiB single shards (e.g. 46.53 GiB Goedel/Gemma)
MAX_SLQW_ARCHIVE_BYTES = 32 * GIB       # matches SV_SLQW_MAX_FILE_BYTES in sili_vertical.h

HF_JOB_PRICE_PER_HR: dict[str, Fraction] = {
    "cpu-basic": Fraction(1, 100),    # $0.01/hr (2 vCPU, 16 GB RAM, 50 GB disk)
    "rtx-pro-6000": Fraction(11, 4),  # $2.75/hr
    "h200": Fraction(5, 1),           # $5.00/hr
}
CORE8F_BUDGET_CAP_USD = Fraction(2999, 100)  # <= $29.99 (exact $29.985)
FULL10_BUDGET_CAP_USD = Fraction(3961, 100)  # <= $39.61 (exact $39.610; 10-spec baseline)
FULL11_BUDGET_CAP_USD = Fraction(2173, 50)   # <= $43.46 (exact $43.460; 11 specs / 10 family IDs)
PHASE1_HARD_BUDGET_CAP_USD = Fraction(60, 1)

ENERGY_DISCLAIMER_VERBATIM = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable "
    "variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

CODEC_RATES: dict[str, tuple[Fraction, int, int]] = {
    "D4_4D4STAR_H64": (Fraction(25, 128), 128, CODEC_D4_4D4STAR_H64),
    "D4_SHIFT256_H64": (Fraction(17, 64), 64, CODEC_D4_SHIFT256_H64),
    "D4_SHIFT256_H128": (Fraction(33, 128), 128, CODEC_D4_SHIFT256_H128),
    "E8_H64": (Fraction(33, 64), 64, CODEC_E8_H64),
    "MXFP8_G32": (Fraction(33, 32), 32, CODEC_MXFP8_G32),
    "FP32_RAW": (Fraction(4, 1), 1, CODEC_FP32_RAW),
    "INT64_RAW": (Fraction(8, 1), 1, CODEC_INT64_RAW),
}

KV_BYTES_PER_ELEM: dict[str, Fraction] = {
    "nvfp4": Fraction(9, 16),
    "had16_2p0625": Fraction(33, 128),
    "bf16": Fraction(2, 1),
}

# Path, credential, and unpublished-draft patterns checked against packed output directories.
_RX_LEAK_PATH_OR_SECRET = re.compile(
    r"(?:/ho" + r"me/|/Us" + r"ers/"
    r"|hf_[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}|gho_[A-Za-z0-9]{20}"
    r"|github_pat_[A-Za-z0-9_]{20}|sk-[A-Za-z0-9]{20}|AKIA[0-9A-Z]{16})"
)
_RX_DRAFT_MARKER = re.compile(
    r"(?:\bDO-NOT-" + r"PUBLISH\b"
    r"|\bINTERNAL-" + r"ONLY\b"
    r"|\bDRAFT-" + r"ONLY\b"
    r"|\bUNPUBLISHED-" + r"DRAFT\b)"
)
_RX_GENERIC_MARKETING_SLOP = re.compile(
    r"(?i:\b(?:game[- ]changing|revolutionary|groundbreaking|seamless synergy|delve into|unlock the full potential)\b)"
)
_RX_HF_NAMESPACE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _find_repo_root() -> Path | None:
    """Return the enclosing source repository root if present, else None."""
    here = Path(__file__).resolve().parent
    for cand in (here, *here.parents):
        if (cand / ".git").exists() or ((cand / "Makefile").is_file() and (cand / "csrc").is_dir()):
            return cand
    return None


def _is_within_dir(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False

_STRIP_PREFIXES = (
    "visual.",
    "vision_tower.",
    "vision_model.",
    "vision_adapter.",
    "vision_projection.",
    "embed_vision.",
    "multi_modal_projector.",
    "audio_tower.",
    "embed_audio.",
    "model.visual.",
    "model.vision_tower.",
    "model.vision_model.",
    "model.vision_adapter.",
    "model.vision_projection.",
    "model.embed_vision.",
    "model.multi_modal_projector.",
    "model.audio_tower.",
    "model.embed_audio.",
    "model.language_model.visual.",
    "model.language_model.vision_tower.",
    "model.language_model.vision_model.",
    "model.language_model.vision_adapter.",
    "model.language_model.vision_projection.",
    "model.language_model.embed_vision.",
    "model.language_model.multi_modal_projector.",
    "model.language_model.audio_tower.",
    "model.language_model.embed_audio.",
    "mtp.",
    "mtp_head.",
    "model.mtp.",
)
_RX_COMMIT_SHA40 = re.compile(r"^[0-9a-f]{40}$")
_RX_JOB_ID_TOKEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{3,80}$")


@dataclass(frozen=True)
class ModelFamilySpec:
    slug: str
    family_name: str
    family_id: int
    repo_id: str
    pinned_sha: str  # Exact 40-char upstream Hub commit SHA
    status: str  # "PHASE1_CORE", "PHASE1_SIBLING", or "PHASE1_EXTENSION"
    license: str
    license_name: str | None
    gated: bool
    is_moe: bool
    num_layers: int
    hidden_size: int
    vocab_size: int
    num_experts: int
    top_k: int
    vram_hot_experts: int
    params_total: int
    params_stripped_vis_mtp: int
    params_embed_cpu: int
    params_lm_head: int
    params_dense_sensitive: int
    params_dense_mlp: int
    params_moe_routed: int
    params_ple_cpu: int
    linear_gcd: int
    codec_sensitive: str
    codec_mlp: str
    codec_moe: str
    codec_lm_head: str
    n_global_attn_layers: int
    global_kv_heads: int
    global_head_dim: int
    global_k_eq_v: bool
    n_swa_layers: int
    swa_kv_heads: int
    swa_head_dim: int
    swa_window: int
    kv_mode: str
    extra_kv_bytes_per_tok: int
    const_recurrent_state_bytes: int
    gpu_ple_cache_bytes: int
    ple_cpu_bytes_v2: int
    target_ctx_tokens: int
    required_adapters: tuple[str, ...]
    hf_job_flavor: str
    hf_job_hours_num: int
    hf_job_hours_den: int
    n_ssm_layers: int = 0
    hf_job_stage2_flavor: str | None = None
    hf_job_stage2_hours_num: int = 0
    hf_job_stage2_hours_den: int = 1
    moe_intermediate_size: int = 0
    params_fp32_raw: int = 0
    notes: str = ""


PHASE1_FAMILIES: tuple[ModelFamilySpec, ...] = (
    ModelFamilySpec(
        slug="siliqwen4_v2_b2pro", family_name="SiliQwen-4 v2", family_id=FAMILY_IDS["qwen4_moe"],
        repo_id="Qwen/Qwen4-35B-A3B", pinned_sha="849378c8db0d4537b7c6731738147378729d8920", status="PHASE1_CORE",
        license="apache-2.0", license_name=None, gated=False, is_moe=True,
        num_layers=40, hidden_size=2048, vocab_size=248320, num_experts=256, top_k=8, vram_hot_experts=184,
        params_total=56_823_261_843, params_stripped_vis_mtp=1_305_196_016,
        params_embed_cpu=508_559_360, params_lm_head=508_559_360,
        params_dense_sensitive=1_806_417_920, params_dense_mlp=0,
        params_moe_routed=32_212_254_720, params_ple_cpu=20_480_458_752,
        linear_gcd=256, codec_sensitive="E8_H64", codec_mlp="D4_SHIFT256_H64",
        codec_moe="D4_SHIFT256_H64", codec_lm_head="E8_H64",
        n_global_attn_layers=10, global_kv_heads=2, global_head_dim=256, global_k_eq_v=False,
        n_swa_layers=0, swa_kv_heads=0, swa_head_dim=0, swa_window=0,
        kv_mode="nvfp4", extra_kv_bytes_per_tok=85, const_recurrent_state_bytes=65_028_096,
        gpu_ple_cache_bytes=167_759_744, ple_cpu_bytes_v2=5_440_121_856, target_ctx_tokens=32768,
        required_adapters=("TR_harmony_TokenPage_PLE", "packed_q5_QSA", "AsyncDeltaWCtx_5p5MiB"),
        hf_job_flavor="rtx-pro-6000", hf_job_hours_num=3, hf_job_hours_den=2,
        n_ssm_layers=30,
        hf_job_stage2_flavor="cpu-basic", hf_job_stage2_hours_num=1, hf_job_stage2_hours_den=1,
        moe_intermediate_size=512,
        notes="Bijective L2_plus_tiered PLE page permutation with R^2_adj >= 0.30 centroid gate, NVFP4 KV cache, and Block-4 QSA sparse indexer.",
    ),
    ModelFamilySpec(
        slug="siligemma4_31b_v2", family_name="SiliGemma-4 31B v2", family_id=FAMILY_IDS["gemma4_dense"],
        repo_id="google/gemma-4-31B-it", pinned_sha="842da3794eaa0b77d5f08bae87a17459d91ff475", status="PHASE1_CORE",
        license="apache-2.0", license_name=None, gated=False, is_moe=False,
        num_layers=60, hidden_size=5376, vocab_size=262144, num_experts=0, top_k=0, vram_hot_experts=0,
        params_total=31_273_088_876, params_stripped_vis_mtp=576_000_000,
        params_embed_cpu=1_409_286_144, params_lm_head=1_409_286_144,
        params_dense_sensitive=8_478_000_000, params_dense_mlp=20_809_000_000,
        params_moe_routed=0, params_ple_cpu=0,
        linear_gcd=256, codec_sensitive="D4_SHIFT256_H64", codec_mlp="D4_4D4STAR_H64",
        codec_moe="D4_SHIFT256_H64", codec_lm_head="E8_H64",
        n_global_attn_layers=10, global_kv_heads=4, global_head_dim=512, global_k_eq_v=True,
        n_swa_layers=50, swa_kv_heads=16, swa_head_dim=256, swa_window=1024,
        kv_mode="nvfp4", extra_kv_bytes_per_tok=0, const_recurrent_state_bytes=0,
        gpu_ple_cache_bytes=0, ple_cpu_bytes_v2=0, target_ctx_tokens=16384,
        required_adapters=("A1_GeGLU_Softcap", "A3_SWA_KeV_DualHD", "A4_D4_4D4Star_1p5625"),
        hf_job_flavor="rtx-pro-6000", hf_job_hours_num=9, hf_job_hours_den=5,
        n_ssm_layers=0,
        notes="Dense 31B using 1.5625 bpw D4/4D4* MLP, 2.125 bpw attention, and k_eq_v shared global KV.",
    ),
    ModelFamilySpec(
        slug="siligemma4_26b_a4b_v2", family_name="SiliGemma-4 26B-A4B v2", family_id=FAMILY_IDS["gemma4_moe"],
        repo_id="google/gemma-4-26B-A4B-it", pinned_sha="4d7ae4984b7db7de8f8457170b3f1a419ee76d52", status="PHASE1_SIBLING",
        license="apache-2.0", license_name=None, gated=False, is_moe=True,
        num_layers=30, hidden_size=2816, vocab_size=262144, num_experts=128, top_k=8, vram_hot_experts=128,
        params_total=25_805_936_206, params_stripped_vis_mtp=573_000_000,
        params_embed_cpu=738_197_504, params_lm_head=738_197_504,
        params_dense_sensitive=1_656_000_000, params_dense_mlp=0,
        params_moe_routed=22_838_000_000, params_ple_cpu=0,
        linear_gcd=64, codec_sensitive="E8_H64", codec_mlp="D4_SHIFT256_H64",
        codec_moe="D4_SHIFT256_H64", codec_lm_head="E8_H64",
        n_global_attn_layers=5, global_kv_heads=2, global_head_dim=512, global_k_eq_v=True,
        n_swa_layers=25, swa_kv_heads=8, swa_head_dim=256, swa_window=1024,
        kv_mode="nvfp4", extra_kv_bytes_per_tok=0, const_recurrent_state_bytes=0,
        gpu_ple_cache_bytes=0, ple_cpu_bytes_v2=0, target_ctx_tokens=32768,
        required_adapters=("A1_GeGLU_Softcap", "A3_SWA_KeV_DualHD"),
        hf_job_flavor="rtx-pro-6000", hf_job_hours_num=6, hf_job_hours_den=5,
        n_ssm_layers=0,
        moe_intermediate_size=704,
        notes="128/128 VRAM-resident MoE sibling at 2.125 bpw with k_eq_v shared global KV.",
    ),
    ModelFamilySpec(
        slug="silinemotron35_30b_v2", family_name="SiliNemotron-3.5 30B-A3B v2", family_id=FAMILY_IDS["nemotron_h_moe"],
        repo_id="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", pinned_sha="a9904d24bcc1d289a1950fa9d2b978c47cf903b9", status="PHASE1_CORE",
        license="other", license_name="openmdw-1.1", gated=False, is_moe=True,
        num_layers=52, hidden_size=2688, vocab_size=131072, num_experts=128, top_k=6, vram_hot_experts=96,
        params_total=31_577_937_344, params_stripped_vis_mtp=1_335_328_896,
        params_embed_cpu=352_321_536, params_lm_head=352_321_536,
        params_dense_sensitive=1_039_000_000, params_dense_mlp=0,
        params_moe_routed=29_834_000_000, params_ple_cpu=0,
        linear_gcd=64, codec_sensitive="E8_H64", codec_mlp="D4_SHIFT256_H64",
        codec_moe="D4_SHIFT256_H64", codec_lm_head="E8_H64",
        n_global_attn_layers=6, global_kv_heads=2, global_head_dim=128, global_k_eq_v=False,
        n_swa_layers=0, swa_kv_heads=0, swa_head_dim=0, swa_window=0,
        kv_mode="nvfp4", extra_kv_bytes_per_tok=0, const_recurrent_state_bytes=49_364_992,
        gpu_ple_cache_bytes=0, ple_cpu_bytes_v2=0, target_ctx_tokens=65536,
        required_adapters=("A1_ReLU2_2MatMoE", "A2_Mamba2_SSM_Step"),
        hf_job_flavor="rtx-pro-6000", hf_job_hours_num=8, hf_job_hours_den=5,
        n_ssm_layers=23,
        moe_intermediate_size=1856,
        notes="23 Mamba-2 + 23 ReLU^2 MoE + 6 GQA hybrid; carries upstream OpenMDW-1.1 license metadata, attribution notice, and canonical pinned LICENSE link.",
    ),
    ModelFamilySpec(
        slug="siligptoss_20b_v2", family_name="SiliGPT-OSS 20B v2", family_id=FAMILY_IDS["gpt_oss_moe"],
        repo_id="openai/gpt-oss-20b", pinned_sha="6cee5e81ee83917806bbde320786a8fb61efebee", status="PHASE1_CORE",
        license="apache-2.0", license_name=None, gated=False, is_moe=True,
        num_layers=24, hidden_size=2880, vocab_size=201088, num_experts=32, top_k=4, vram_hot_experts=32,
        params_total=20_914_757_184, params_stripped_vis_mtp=0,
        params_embed_cpu=579_133_440, params_lm_head=579_133_440,
        params_dense_sensitive=639_000_000, params_dense_mlp=0,
        params_moe_routed=19_117_000_000, params_ple_cpu=0,
        linear_gcd=64, codec_sensitive="E8_H64", codec_mlp="D4_SHIFT256_H64",
        codec_moe="D4_SHIFT256_H64", codec_lm_head="E8_H64",
        n_global_attn_layers=12, global_kv_heads=8, global_head_dim=64, global_k_eq_v=False,
        n_swa_layers=12, swa_kv_heads=8, swa_head_dim=64, swa_window=128,
        kv_mode="nvfp4", extra_kv_bytes_per_tok=0, const_recurrent_state_bytes=0,
        gpu_ple_cache_bytes=0, ple_cpu_bytes_v2=0, target_ctx_tokens=32768,
        required_adapters=("A1_ClampedSwiGLU_Bias", "A3_KBiasSep_AttnSink_SWA"),
        hf_job_flavor="rtx-pro-6000", hf_job_hours_num=6, hf_job_hours_den=5,
        n_ssm_layers=0,
        moe_intermediate_size=2880,
        notes="Separates k_proj.bias analytically on the query side at 0 bpw alongside per-head attention sinks.",
    ),
    ModelFamilySpec(
        slug="silimistral_24b_v2", family_name="SiliMistral Devstral-24B v2", family_id=FAMILY_IDS["mistral_dense"],
        repo_id="mistralai/Devstral-Small-2-24B-Instruct-2512", pinned_sha="d9ff3a2e073c5593f4d4fef4513eb067e862839f", status="PHASE1_CORE",
        license="apache-2.0", license_name=None, gated=False, is_moe=False,
        num_layers=40, hidden_size=5120, vocab_size=131072, num_experts=0, top_k=0, vram_hot_experts=0,
        params_total=24_011_361_280, params_stripped_vis_mtp=439_000_000,
        params_embed_cpu=671_088_640, params_lm_head=671_088_640,
        params_dense_sensitive=2_097_152_000, params_dense_mlp=20_132_659_200,
        params_moe_routed=0, params_ple_cpu=0,
        linear_gcd=1024, codec_sensitive="E8_H64", codec_mlp="D4_SHIFT256_H64",
        codec_moe="D4_SHIFT256_H64", codec_lm_head="E8_H64",
        n_global_attn_layers=40, global_kv_heads=8, global_head_dim=128, global_k_eq_v=False,
        n_swa_layers=0, swa_kv_heads=0, swa_head_dim=0, swa_window=0,
        kv_mode="nvfp4", extra_kv_bytes_per_tok=0, const_recurrent_state_bytes=0,
        gpu_ple_cache_bytes=0, ple_cpu_bytes_v2=0, target_ctx_tokens=16384,
        required_adapters=("ZeroNewKernels_DenseSwiGLU",),
        hf_job_flavor="rtx-pro-6000", hf_job_hours_num=7, hf_job_hours_den=5,
        n_ssm_layers=0,
        notes="Dense 40-layer GQA and SwiGLU reusing core kernels without additional adapters.",
    ),
    ModelFamilySpec(
        slug="siliministral_14b_v2", family_name="SiliMinistral-14B v2", family_id=FAMILY_IDS["mistral_dense"],
        repo_id="mistralai/Ministral-3-14B-Reasoning-2512", pinned_sha="5d85865c0abc856c74b7e34088d66660f3d6db40", status="PHASE1_SIBLING",
        license="apache-2.0", license_name=None, gated=False, is_moe=False,
        num_layers=40, hidden_size=5120, vocab_size=131072, num_experts=0, top_k=0, vram_hot_experts=0,
        params_total=13_945_031_680, params_stripped_vis_mtp=439_000_000,
        params_embed_cpu=671_088_640, params_lm_head=671_088_640,
        params_dense_sensitive=2_097_152_000, params_dense_mlp=10_066_329_600,
        params_moe_routed=0, params_ple_cpu=0,
        linear_gcd=1024, codec_sensitive="E8_H64", codec_mlp="E8_H64",
        codec_moe="D4_SHIFT256_H64", codec_lm_head="E8_H64",
        n_global_attn_layers=40, global_kv_heads=8, global_head_dim=128, global_k_eq_v=False,
        n_swa_layers=0, swa_kv_heads=0, swa_head_dim=0, swa_window=0,
        kv_mode="nvfp4", extra_kv_bytes_per_tok=0, const_recurrent_state_bytes=0,
        gpu_ple_cache_bytes=0, ple_cpu_bytes_v2=0, target_ctx_tokens=16384,
        required_adapters=("ZeroNewKernels_DenseSwiGLU",),
        hf_job_flavor="rtx-pro-6000", hf_job_hours_num=1, hf_job_hours_den=1,
        n_ssm_layers=0,
        notes="Full-model 4.125 bpw E8+H64 reasoning sibling fitting inside 8 GiB VRAM.",
    ),
    ModelFamilySpec(
        slug="silimuse_30b_v2", family_name="SiliMuse-Glimmer-30B v2", family_id=FAMILY_IDS["muse_glimmer_dense"],
        repo_id="meta-models/Muse-Glimmer-30B", pinned_sha="1297fd7dfeac4598948a5d15886968435c81c2b7", status="PHASE1_CORE",
        license="apache-2.0", license_name=None, gated=False, is_moe=False,
        num_layers=52, hidden_size=6656, vocab_size=202048, num_experts=0, top_k=0, vram_hot_experts=0,
        params_total=29_776_626_688, params_stripped_vis_mtp=1_922_000_000,
        params_embed_cpu=1_344_831_488, params_lm_head=1_344_831_488,
        params_dense_sensitive=4_430_000_000, params_dense_mlp=20_733_000_000,
        params_moe_routed=0, params_ple_cpu=0,
        linear_gcd=256, codec_sensitive="D4_SHIFT256_H64", codec_mlp="D4_SHIFT256_H64",
        codec_moe="D4_SHIFT256_H64", codec_lm_head="E8_H64",
        n_global_attn_layers=13, global_kv_heads=2, global_head_dim=128, global_k_eq_v=False,
        n_swa_layers=39, swa_kv_heads=2, swa_head_dim=128, swa_window=2048,
        kv_mode="nvfp4", extra_kv_bytes_per_tok=0, const_recurrent_state_bytes=0,
        gpu_ple_cache_bytes=0, ple_cpu_bytes_v2=0, target_ctx_tokens=32768,
        required_adapters=("A1_LogitSoftcap", "A3_SWA_NoPE_QKScale"),
        hf_job_flavor="rtx-pro-6000", hf_job_hours_num=8, hf_job_hours_den=5,
        n_ssm_layers=0,
        notes="Dense 52-layer 3:1 SWA-2048 and global NoPE with softcap.",
    ),
    ModelFamilySpec(
        slug="siliinkling2_mini_v2", family_name="SiliInkling-2-Mini v2", family_id=FAMILY_IDS["inkling2_loop_moe"],
        repo_id="thinkingmachines/Inkling-2-Mini", pinned_sha="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9", status="PHASE1_SIBLING",
        license="apache-2.0", license_name=None, gated=False, is_moe=True,
        num_layers=24, hidden_size=2304, vocab_size=201024, num_experts=128, top_k=8, vram_hot_experts=128,
        params_total=26_388_646_440, params_stripped_vis_mtp=318_000_000,
        params_embed_cpu=463_159_296, params_lm_head=463_159_296,
        params_dense_sensitive=668_000_000, params_dense_mlp=0,
        params_moe_routed=24_476_000_000, params_ple_cpu=0,
        linear_gcd=64, codec_sensitive="E8_H64", codec_mlp="D4_SHIFT256_H64",
        codec_moe="D4_SHIFT256_H64", codec_lm_head="E8_H64",
        n_global_attn_layers=4, global_kv_heads=8, global_head_dim=128, global_k_eq_v=False,
        n_swa_layers=20, swa_kv_heads=8, swa_head_dim=128, swa_window=1024,
        kv_mode="nvfp4", extra_kv_bytes_per_tok=0, const_recurrent_state_bytes=0,
        gpu_ple_cache_bytes=0, ple_cpu_bytes_v2=0, target_ctx_tokens=32768,
        required_adapters=("A1_LogitSoftcap", "A3_SWA_RelBias", "LoopScheduler_L6_18_3Pass"),
        hf_job_flavor="rtx-pro-6000", hf_job_hours_num=13, hf_job_hours_den=10,
        n_ssm_layers=0,
        moe_intermediate_size=1152,
        notes="Optional .slqw v5 unification sibling for Inkling-2-Mini looped MoE.",
    ),
    ModelFamilySpec(
        slug="siligoedel_v3_v2", family_name="SiliGoedel-V3 v2", family_id=FAMILY_IDS["goedel_gdn_dense"],
        repo_id="PrincetonPLI/Goedel-Prover-V3", pinned_sha="a3c768ef80fa584bee63777bc68eecaf6c0858ca", status="PHASE1_CORE",
        license="apache-2.0", license_name=None, gated=False, is_moe=False,
        num_layers=64, hidden_size=5120, vocab_size=248320, num_experts=0, top_k=0, vram_hot_experts=0,
        params_total=27_356_728_560, params_stripped_vis_mtp=460_730_096,
        params_embed_cpu=1_271_398_400, params_lm_head=1_271_398_400,
        params_dense_sensitive=5_956_083_712, params_dense_mlp=18_397_112_832,
        params_moe_routed=0, params_ple_cpu=0,
        linear_gcd=1024, codec_sensitive="D4_SHIFT256_H128", codec_mlp="D4_SHIFT256_H128",
        codec_moe="D4_SHIFT256_H64", codec_lm_head="E8_H64",
        n_global_attn_layers=16, global_kv_heads=4, global_head_dim=256, global_k_eq_v=False,
        n_swa_layers=0, swa_kv_heads=0, swa_head_dim=0, swa_window=0,
        kv_mode="had16_2p0625", extra_kv_bytes_per_tok=0, const_recurrent_state_bytes=153_942_016,
        gpu_ple_cache_bytes=0, ple_cpu_bytes_v2=0, target_ctx_tokens=32768,
        required_adapters=("ZeroNewKernels_GDN_DenseSwiGLU",),
        hf_job_flavor="rtx-pro-6000", hf_job_hours_num=9, hf_job_hours_den=5,
        n_ssm_layers=48,
        notes="48 GDN + 16 GQA formal prover packed at 2.0625 bpw (per-128 scale) with vision tower stripped.",
    ),
    ModelFamilySpec(
        slug="silieka1_26b_v2", family_name="SiliEKA-1 26B v2", family_id=FAMILY_IDS["eka1_mla_latent_moe"],
        repo_id="soketlabs/EKA-1", pinned_sha="f563592e4ddbbdb1ec87258392860a3d52348caf", status="PHASE1_EXTENSION",
        license="apache-2.0", license_name=None, gated=False, is_moe=True,
        num_layers=52, hidden_size=2688, vocab_size=256000, num_experts=128, top_k=6, vram_hot_experts=128,
        params_total=26_300_483_392, params_stripped_vis_mtp=1_028_334_208,
        params_embed_cpu=688_128_000, params_lm_head=688_128_000,
        params_dense_sensitive=1_855_856_640, params_dense_mlp=0,
        params_moe_routed=22_031_106_048, params_ple_cpu=0,
        linear_gcd=64, codec_sensitive="E8_H64", codec_mlp="E8_H64",
        codec_moe="D4_SHIFT256_H64", codec_lm_head="E8_H64",
        n_global_attn_layers=6, global_kv_heads=1, global_head_dim=320, global_k_eq_v=True,
        n_swa_layers=0, swa_kv_heads=0, swa_head_dim=0, swa_window=0,
        kv_mode="nvfp4", extra_kv_bytes_per_tok=0, const_recurrent_state_bytes=49_930_240,
        gpu_ple_cache_bytes=0, ple_cpu_bytes_v2=0, target_ctx_tokens=65536,
        required_adapters=("A2_Mamba2_SplitInProj", "A3_MLA_320Elem_YaRN_AbsorbedKV", "LatentMoE_2688_1344_FP32Router"),
        hf_job_flavor="rtx-pro-6000", hf_job_hours_num=7, hf_job_hours_den=5,
        n_ssm_layers=23,
        moe_intermediate_size=1856,
        params_fp32_raw=8_930_496,
        notes="23 Mamba-2 + 23 LatentMoE (128/128 VRAM hot, BF16->FP32_RAW router upcast) + 6 absorbed MLA (320-elem KV, NVFP4 64K).",
    ),
)

SLUG_TO_SPEC: dict[str, ModelFamilySpec] = {s.slug: s for s in PHASE1_FAMILIES}


def resolve_slug_or_family(name: str) -> str:
    """Resolve an exact slug or family alias (e.g. 'gemma4_dense' -> 'siligemma4_31b_v2')."""
    key = name.strip()
    if key in SLUG_TO_SPEC:
        return key
    low = key.lower()
    if low in FAMILY_IDS:
        fid = FAMILY_IDS[low]
        matches = [s.slug for s in PHASE1_FAMILIES if s.family_id == fid]
        if len(matches) == 1:
            return matches[0]
        core = [s.slug for s in PHASE1_FAMILIES if s.family_id == fid and s.status == "PHASE1_CORE"]
        if len(core) == 1:
            return core[0]
    raise SiliVerticalError("UNKNOWN_SLUG", f"unknown model slug or family {name!r}")


def _ceil_mul_frac(count: int, rate: Fraction) -> int:
    return (count * rate.numerator + rate.denominator - 1) // rate.denominator


def validate_license_inheritance(
    upstream_license: str,
    upstream_license_name: str | None,
    gated: bool,
    target_license: str,
    target_license_name: str | None,
    has_notice_file: bool,
) -> None:
    require(not gated, "LICENSE_OR_GATED_BLOCKED", "gated upstream weights cannot enter open pipeline")
    require(upstream_license in ("apache-2.0", "mit", "other"), "LICENSE_OR_GATED_BLOCKED", f"bad license {upstream_license!r}")
    if upstream_license == "other":
        require(
            upstream_license_name in ("openmdw-1.1", "nvidia-nemotron-open-model-license"),
            "LICENSE_OR_GATED_BLOCKED",
            f"unverified custom license {upstream_license_name!r}",
        )
    require(
        target_license == upstream_license and target_license_name == upstream_license_name,
        "LICENSE_INHERITANCE_VIOLATION",
        f"cannot relabel ({upstream_license}/{upstream_license_name}) as ({target_license}/{target_license_name})",
    )
    require(has_notice_file, "MISSING_UPSTREAM_NOTICE", "NOTICE_UPSTREAM_LICENSE.txt is mandatory")


def spec_stage_timeout_minutes(spec: ModelFamilySpec, stage: int = 1) -> int:
    """Exact priced timeout minutes (includes GPU packing overhead/padding INSIDE the priced cap; 0 unpriced buffer)."""
    if stage == 1:
        hrs = Fraction(spec.hf_job_hours_num, spec.hf_job_hours_den)
    elif stage == 2:
        require(spec.hf_job_stage2_flavor is not None and spec.hf_job_stage2_hours_num > 0, "NO_STAGE2", spec.slug)
        hrs = Fraction(spec.hf_job_stage2_hours_num, spec.hf_job_stage2_hours_den)
    else:
        raise SiliVerticalError("BAD_STAGE", f"stage must be 1 or 2, got {stage}")
    mins_frac = hrs * 60
    require(mins_frac > 0, "BAD_TIMEOUT", f"non-positive timeout for {spec.slug} stage {stage}")
    # Ceil to integer minutes so billed timeout ceiling NEVER exceeds priced cost
    return (mins_frac.numerator + mins_frac.denominator - 1) // mins_frac.denominator


def spec_stage_exact_cost_usd(spec: ModelFamilySpec, stage: int = 1) -> Fraction:
    """Exact worst-case billable USD ceiling priced directly from the hard `--timeout` minutes."""
    t_min = spec_stage_timeout_minutes(spec, stage=stage)
    flavor = spec.hf_job_flavor if stage == 1 else str(spec.hf_job_stage2_flavor)
    return Fraction(t_min, 60) * HF_JOB_PRICE_PER_HR[flavor]


def spec_exact_cost_usd(spec: ModelFamilySpec) -> Fraction:
    """Exact worst-case billable USD ceiling across all stages (priced strictly from `--timeout` minutes)."""
    cost = spec_stage_exact_cost_usd(spec, stage=1)
    if spec.hf_job_stage2_flavor is not None and spec.hf_job_stage2_hours_num > 0:
        cost += spec_stage_exact_cost_usd(spec, stage=2)
    return cost


def compute_exact_budget(spec: ModelFamilySpec, *, ctx_tokens: int | None = None) -> dict[str, Any]:
    T = spec.target_ctx_tokens if ctx_tokens is None else require_exact_int(ctx_tokens, "BAD_CTX", "ctx_tokens")
    require(T > 0, "BAD_CTX", "ctx_tokens must be positive")
    require(spec.linear_gcd > 0, "BAD_ALIGNMENT_H64", f"invalid linear_gcd={spec.linear_gcd}")
    require(_RX_COMMIT_SHA40.match(spec.pinned_sha) is not None, "UNPINNED_SHA", f"{spec.slug}: pinned_sha must be 40-char hex")

    for label, codec in (
        ("sensitive", spec.codec_sensitive),
        ("mlp", spec.codec_mlp),
        ("moe", spec.codec_moe),
        ("lm_head", spec.codec_lm_head),
    ):
        require(codec in CODEC_RATES, "UNKNOWN_CODEC", f"unknown codec {codec!r}")
        _, align, _ = CODEC_RATES[codec]
        if (label == "mlp" and spec.params_dense_mlp == 0) or (label == "moe" and spec.params_moe_routed == 0):
            continue
        require(
            (spec.linear_gcd % align) == 0,
            "BAD_ALIGNMENT_H64",
            f"{spec.slug}: {label} codec {codec} requires alignment {align}, gcd={spec.linear_gcd}",
        )

    gpu_sens = _ceil_mul_frac(spec.params_dense_sensitive, CODEC_RATES[spec.codec_sensitive][0])
    gpu_mlp = _ceil_mul_frac(spec.params_dense_mlp, CODEC_RATES[spec.codec_mlp][0])
    gpu_lmh = _ceil_mul_frac(spec.params_lm_head, CODEC_RATES[spec.codec_lm_head][0])
    gpu_raw = _ceil_mul_frac(spec.params_fp32_raw, CODEC_RATES["FP32_RAW"][0])
    if spec.is_moe and spec.num_experts > 0:
        require(0 <= spec.vram_hot_experts <= spec.num_experts, "BAD_HOT_SPLIT", spec.slug)
        moe_tot = _ceil_mul_frac(spec.params_moe_routed, CODEC_RATES[spec.codec_moe][0])
        gpu_moe = (moe_tot * spec.vram_hot_experts + spec.num_experts - 1) // spec.num_experts
        cpu_moe = moe_tot - gpu_moe
    else:
        gpu_moe, cpu_moe = 0, 0
    gpu_weights = gpu_sens + gpu_mlp + gpu_moe + gpu_lmh + gpu_raw

    kv_bpe = KV_BYTES_PER_ELEM[spec.kv_mode]
    g_el = spec.n_global_attn_layers * spec.global_kv_heads * spec.global_head_dim * (1 if spec.global_k_eq_v else 2)
    g_bpt = _ceil_mul_frac(g_el, kv_bpe) + spec.extra_kv_bytes_per_tok
    g_kv = g_bpt * T
    swa_eff = min(T, spec.swa_window) if spec.swa_window > 0 else 0
    swa_kv = _ceil_mul_frac(spec.n_swa_layers * spec.swa_kv_heads * spec.swa_head_dim * 2, kv_bpe) * swa_eff

    total_vram = (
        gpu_weights + spec.const_recurrent_state_bytes + swa_kv + g_kv
        + spec.gpu_ple_cache_bytes + DELTA_W_CTX_DBLBUF_BYTES + CUDA_SCRATCH_DEFAULT_BYTES
    )
    cpu_embed = _ceil_mul_frac(spec.params_embed_cpu, CODEC_RATES["MXFP8_G32"][0])
    host_ram = cpu_embed + cpu_moe + spec.ple_cpu_bytes_v2 + 512 * MIB
    cost_usd = spec_exact_cost_usd(spec)
    return {
        "slug": spec.slug,
        "repo_id": spec.repo_id,
        "pinned_sha": spec.pinned_sha,
        "status": spec.status,
        "ctx_tokens": T,
        "total_vram_bytes": total_vram,
        "fits_8gb_vram": total_vram <= RTX3080_USABLE_VRAM_BYTES,
        "host_ram_bytes": host_ram,
        "fits_31gb_ram": host_ram <= HOST_USABLE_RAM_BYTES,
        "global_kv_bytes_per_tok": g_bpt,
        "stage1_timeout_min": spec_stage_timeout_minutes(spec, stage=1),
        "stage2_timeout_min": spec_stage_timeout_minutes(spec, stage=2) if spec.hf_job_stage2_flavor else 0,
        "hf_job_cost_usd_exact": str(cost_usd),
        "hf_job_cost_cents": int(cost_usd * 100 + Fraction(1, 2)),
    }


def compute_cost_summary(*, include_siblings: bool = True) -> dict[str, Any]:
    specs = [s for s in PHASE1_FAMILIES if include_siblings or s.status == "PHASE1_CORE"]
    total_usd = Fraction(0, 1)
    total_rtx_hrs = Fraction(0, 1)
    total_h200_hrs = Fraction(0, 1)
    total_cpu_basic_hrs = Fraction(0, 1)
    items: list[dict[str, Any]] = []
    for s in specs:
        b = compute_exact_budget(s)
        h1 = Fraction(spec_stage_timeout_minutes(s, stage=1), 60)
        h2 = Fraction(spec_stage_timeout_minutes(s, stage=2), 60) if (s.hf_job_stage2_flavor and s.hf_job_stage2_hours_num > 0) else Fraction(0, 1)
        if s.hf_job_flavor == "rtx-pro-6000":
            total_rtx_hrs += h1
        elif s.hf_job_flavor == "h200":
            total_h200_hrs += h1
        elif s.hf_job_flavor == "cpu-basic":
            total_cpu_basic_hrs += h1
        if s.hf_job_stage2_flavor and s.hf_job_stage2_hours_num > 0:
            if s.hf_job_stage2_flavor == "rtx-pro-6000":
                total_rtx_hrs += h2
            elif s.hf_job_stage2_flavor == "h200":
                total_h200_hrs += h2
            elif s.hf_job_stage2_flavor == "cpu-basic":
                total_cpu_basic_hrs += h2
        c = spec_exact_cost_usd(s)
        total_usd += c
        items.append({
            "slug": s.slug,
            "repo_id": s.repo_id,
            "status": s.status,
            "flavor": s.hf_job_flavor + (f"+{s.hf_job_stage2_flavor}" if s.hf_job_stage2_flavor else ""),
            "hours": str(h1 + h2),
            "cost_usd_exact": str(c),
            "cost_cents": b["hf_job_cost_cents"],
            "fits_8gb_vram": b["fits_8gb_vram"],
            "fits_31gb_ram": b["fits_31gb_ram"],
        })
    cap = FULL11_BUDGET_CAP_USD if include_siblings else CORE8F_BUDGET_CAP_USD
    require(total_usd <= cap and total_usd <= PHASE1_HARD_BUDGET_CAP_USD, "BUDGET_CAP_EXCEEDED",
            f"timeout-ceiling total ${float(total_usd):.2f} exceeds cap ${float(cap):.2f}")
    core_specs = [s for s in PHASE1_FAMILIES if s.status == "PHASE1_CORE"]
    core_reuse_net = sum(
        (spec_exact_cost_usd(s) for s in core_specs if s.slug != "siligoedel_v3_v2"),
        Fraction(0, 1),
    )
    return {
        "include_siblings": include_siblings,
        "tier_label": "full11_11_specs_10_family_ids_9_lineages" if include_siblings else "core8f_7_paid_specs_plus_inkling_reuse_8_families",
        "model_count": len(items),
        "paid_specs_count": len(items),
        "families_covered": 9 if include_siblings else 8,
        "family_ids_covered": len({s.family_id for s in specs}),
        "standby_zero_cost_reuse": [] if include_siblings else ["siliinkling2_mini_v2"],
        "rtx_pro_6000_hours": str(total_rtx_hrs),
        "cpu_basic_hours": str(total_cpu_basic_hrs),
        "h200_hours": str(total_h200_hrs),
        "total_usd_exact": str(total_usd),
        "total_cents": int(total_usd * 100 + Fraction(1, 2)),
        "core8f_reuse_inkling_goedel_usd_exact": str(core_reuse_net),
        "core8f_reuse_inkling_goedel_cents": int(core_reuse_net * 100 + Fraction(1, 2)),
        "headroom_usd_exact": str(cap - total_usd),
        "tier_headroom_usd_exact": str(cap - total_usd),
        "hard_cap_headroom_usd_exact": str(PHASE1_HARD_BUDGET_CAP_USD - total_usd),
        "timeout_inclusive_pricing": True,
        "unpriced_buffer_usd": "0",
        "tier_cap_usd": str(cap),
        "budget_cap_usd": str(PHASE1_HARD_BUDGET_CAP_USD),
        "hard_cap_usd": str(PHASE1_HARD_BUDGET_CAP_USD),
        "items": items,
    }


# --- Fail-Closed O_NOFOLLOW Streaming File Primitives & Contained HF Cache Resolver ---

def _hf_cache_roots(
    env: Mapping[str, str] | None = None,
    extra_roots: Sequence[Path] | None = None,
) -> list[Path]:
    """Return canonicalized trusted Hugging Face Hub cache root directories."""
    eff_env = os.environ if env is None else env
    raw_roots: list[Path] = []
    if extra_roots:
        raw_roots.extend(Path(r) for r in extra_roots)
    hub_cache = str(eff_env.get("HF_HUB_CACHE", "")).strip()
    if hub_cache:
        raw_roots.append(Path(hub_cache))
    hf_home = str(eff_env.get("HF_HOME", "")).strip()
    if hf_home:
        raw_roots.append(Path(hf_home) / "hub")
        raw_roots.append(Path(hf_home))
    xdg = str(eff_env.get("XDG_CACHE_HOME", "")).strip()
    if xdg:
        raw_roots.append(Path(xdg) / "huggingface" / "hub")
        raw_roots.append(Path(xdg) / "huggingface")
    home_dir = str(eff_env.get("HOME", "")).strip()
    if home_dir:
        raw_roots.append(Path(home_dir) / ".cache" / "huggingface" / "hub")
        raw_roots.append(Path(home_dir) / ".cache" / "huggingface")
    else:
        raw_roots.append(Path.home() / ".cache" / "huggingface" / "hub")
        raw_roots.append(Path.home() / ".cache" / "huggingface")
    seen: set[str] = set()
    out: list[Path] = []
    for r in raw_roots:
        rp = os.path.realpath(str(r))
        if rp and rp not in seen:
            seen.add(rp)
            out.append(Path(rp))
    return out


def _is_strictly_within_roots(resolved_path: Path, roots: Sequence[Path]) -> bool:
    r_str = str(resolved_path)
    for root in roots:
        rt_str = str(root)
        try:
            if os.path.commonpath([rt_str, r_str]) == rt_str and r_str != rt_str:
                return True
        except ValueError:
            continue
    return False


def _resolve_hf_hub_cache_path(
    path: Path,
    *,
    env: Mapping[str, str] | None = None,
    allowed_roots: Sequence[Path] | None = None,
    max_bytes: int = MAX_SAFETENSORS_SHARD_BYTES,
) -> Path:
    """Resolve an `hf_hub_download` snapshot symlink into its blob strictly inside HF cache root.

    Verifies:
      1. `os.path.realpath` target lies strictly inside expected HF cache root (`HF_HUB_CACHE` / `HF_HOME`).
      2. Resolved path opens cleanly under `O_DIRECTORY|O_NOFOLLOW` + `O_RDONLY|O_NOFOLLOW|O_NONBLOCK`
         and passes `fstat S_ISREG` + size cap.
    User-supplied local manifest/config/archive/shard paths MUST NOT call this helper and remain
    subject to strict direct `_safe_open_regular_fd` (`O_NOFOLLOW`) symlink rejection.
    """
    roots = [Path(os.path.realpath(str(r))) for r in allowed_roots] if allowed_roots is not None else _hf_cache_roots(env)
    resolved = Path(os.path.realpath(str(path)))
    require(
        _is_strictly_within_roots(resolved, roots),
        "SAFE_OPEN_SYMLINK_ESCAPE",
        f"HF cache path {path.name!r} resolved outside trusted HF cache root",
    )
    fd_chk, _ = _safe_open_regular_fd(resolved, max_bytes=max_bytes)
    os.close(fd_chk)
    return resolved


def _evict_hf_hub_downloaded_file(
    raw_path: Path,
    resolved_path: Path,
    *,
    env: Mapping[str, str] | None = None,
    allowed_roots: Sequence[Path] | None = None,
) -> list[str]:
    """Delete a streamed HF Hub shard (snapshot symlink + underlying blob) from container disk."""
    roots = [Path(os.path.realpath(str(r))) for r in allowed_roots] if allowed_roots is not None else _hf_cache_roots(env)
    removed: list[str] = []
    # Unlink snapshot symlink first (checking parent containment so we never touch paths outside HF cache)
    raw_parent_real = Path(os.path.realpath(str(raw_path.parent)))
    if _is_strictly_within_roots(raw_parent_real / raw_path.name, roots):
        try:
            if raw_path.is_symlink() or (raw_path != resolved_path and raw_path.is_file()):
                raw_path.unlink()
                removed.append(f"evicted_snapshot:{raw_path.name}")
        except OSError:
            pass
    # Unlink resolved blob file strictly inside HF cache root
    if _is_strictly_within_roots(resolved_path, roots):
        try:
            if resolved_path.is_file() and not resolved_path.is_symlink():
                resolved_path.unlink()
                removed.append(f"evicted_blob:{resolved_path.name}")
        except OSError:
            pass
    return removed

def _safe_open_regular_fd(path: Path, max_bytes: int = MAX_SAFETENSORS_SHARD_BYTES) -> tuple[int, int]:
    """Open a regular non-symlink file via O_DIRECTORY|O_NOFOLLOW walk and verify fstat S_ISREG."""
    p_str = str(path)
    require(len(p_str) > 0, "BAD_PATH", "empty path")
    is_abs = p_str.startswith("/")
    parts = [seg for seg in p_str.split("/") if seg and seg != "."]
    require(len(parts) > 0, "BAD_PATH", "invalid path")
    flags_dir = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    flags_leaf = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    dirfd = os.open("/" if is_abs else ".", os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0))
    try:
        for seg in parts[:-1]:
            nxt = os.open(seg, flags_dir, dir_fd=dirfd)
            os.close(dirfd)
            dirfd = nxt
        leaf_fd = os.open(parts[-1], flags_leaf, dir_fd=dirfd)
        try:
            st = os.fstat(leaf_fd)
            require(stat.S_ISREG(st.st_mode), "SAFE_OPEN_NOT_REGULAR", f"{path.name} is not a regular file")
            require(0 <= st.st_size <= max_bytes, "FILE_TOO_LARGE", f"{path.name} ({st.st_size} B) exceeds {max_bytes} B")
            return leaf_fd, int(st.st_size)
        except Exception:
            os.close(leaf_fd)
            raise
    except OSError as exc:
        code = "SAFE_OPEN_SYMLINK" if exc.errno == 40 else "SAFE_OPEN_ERR"
        raise SiliVerticalError(code, f"fail-closed open rejected {path.name}: {exc}") from exc
    finally:
        if dirfd >= 0:
            os.close(dirfd)


def _safe_read_regular_bytes(path: Path, max_bytes: int = 64 * MIB) -> bytes:
    """Read small metadata/config/text files safely (never used for multi-GiB shards or .slqw archives)."""
    fd, _ = _safe_open_regular_fd(path, max_bytes=max_bytes)
    try:
        chunks: list[bytes] = []
        tot = 0
        while True:
            buf = os.read(fd, 4 * MIB)
            if not buf:
                break
            tot += len(buf)
            require(tot <= max_bytes, "FILE_TOO_LARGE", f"{path.name} read exceeded limit")
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _sha256_file_streaming(path: Path, max_bytes: int = MAX_SAFETENSORS_SHARD_BYTES, chunk_bytes: int = 16 * MIB) -> tuple[str, int]:
    """Stream-hash any file up to 64 GiB with O(chunk_bytes) RAM and O_NOFOLLOW verification."""
    fd, file_size = _safe_open_regular_fd(path, max_bytes=max_bytes)
    h = hashlib.sha256()
    tot = 0
    try:
        while True:
            buf = os.read(fd, chunk_bytes)
            if not buf:
                break
            h.update(buf)
            tot += len(buf)
            require(tot <= max_bytes, "FILE_TOO_LARGE", f"{path.name} grew past {max_bytes}")
    finally:
        os.close(fd)
    require(tot == file_size, "FILE_SIZE_CHANGED", f"{path.name} size changed during hash")
    return h.hexdigest(), tot


def verify_slqw_file_streaming(path: Path, max_bytes: int = MAX_SLQW_ARCHIVE_BYTES, chunk_bytes: int = 16 * MIB) -> dict[str, Any]:
    """Stream-verify a `.slqw v4/v5` archive up to 32 GiB without loading payload into RAM."""
    fd, file_size = _safe_open_regular_fd(path, max_bytes=max_bytes)
    try:
        require(file_size >= SLQW_HEADER_BYTES, "SLQW_TRUNC", f"{path.name} < 256 bytes")
        hdr_raw = os.pread(fd, SLQW_HEADER_BYTES, 0)
        require(len(hdr_raw) == SLQW_HEADER_BYTES, "SLQW_TRUNC", "truncated header")
        parsed = parse_slqw_header_py(hdr_raw)
        m_off = int(parsed["manifest_offset"])
        m_len = int(parsed["manifest_bytes"])
        p_off = int(parsed["payload_offset"])
        p_len = int(parsed["payload_bytes"])
        require(m_off == SLQW_HEADER_BYTES and 0 < m_len <= 64 * MIB, "SLQW_BAD_BOUNDS", "bad manifest bounds")
        require(p_off >= m_off + m_len and (p_off % 64) == 0 and (p_off - (m_off + m_len)) < 64, "SLQW_BAD_BOUNDS", "bad pad")
        require(p_off + p_len == file_size, "SLQW_BAD_BOUNDS", f"payload end {p_off + p_len} != file_size {file_size}")

        m_raw = os.pread(fd, m_len, m_off)
        require(len(m_raw) == m_len, "SLQW_TRUNC", "truncated manifest")
        require((zlib.crc32(m_raw) & 0xFFFFFFFF) == int(parsed["manifest_crc32"]), "SLQW_BAD_CRC32", "manifest CRC-32 mismatch")
        pad_len = p_off - (m_off + m_len)
        pad_raw = os.pread(fd, pad_len, m_off + m_len) if pad_len > 0 else b""
        require(len(pad_raw) == pad_len and all(b == 0 for b in pad_raw), "SLQW_BAD_PAD", "non-zero alignment padding")

        file_hasher = hashlib.sha256()
        file_hasher.update(hdr_raw)
        file_hasher.update(m_raw)
        file_hasher.update(pad_raw)

        p_crc = 0
        p_sha = hashlib.sha256()
        pos = p_off
        rem = p_len
        while rem > 0:
            blk = os.pread(fd, min(rem, chunk_bytes), pos)
            require(len(blk) > 0, "SLQW_EOF", "unexpected EOF in payload")
            p_crc = zlib.crc32(blk, p_crc) & 0xFFFFFFFF
            p_sha.update(blk)
            file_hasher.update(blk)
            pos += len(blk)
            rem -= len(blk)
        require(p_crc == int(parsed["payload_crc32"]), "SLQW_BAD_CRC32", "payload CRC-32 mismatch")
        require(p_sha.hexdigest() == str(parsed["payload_sha256"]), "SLQW_BAD_SHA256", "payload SHA-256 mismatch")
        manifest = load_json_strict_bytes(m_raw)
        return {
            "verified": True,
            "file_bytes": file_size,
            "archive_sha256": file_hasher.hexdigest(),
            "header": parsed,
            "manifest": manifest,
        }
    finally:
        os.close(fd)


def _safe_atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(str(tmp_path), flags, 0o600)
    try:
        mv = memoryview(data)
        sent = 0
        while sent < len(data):
            n = os.write(fd, mv[sent:])
            require(n > 0, "WRITE_SHORT", "short write")
            sent += n
        os.fsync(fd)
    except Exception:
        os.close(fd)
        try:
            os.unlink(str(tmp_path))
        except OSError:
            pass
        raise
    os.close(fd)
    os.replace(str(tmp_path), str(path))


# --- Config Normalization (`text_config` + `list[int]` `eos_token_id` + `rope_scaling`) ---

_ALLOWED_ROPE_SCALING_TYPES: frozenset[str] = frozenset({
    "yarn", "linear", "dynamic", "llama3", "longrope", "su", "default",
})
_ALLOWED_ROPE_SCALING_KEYS: frozenset[str] = frozenset({
    "type", "rope_type", "factor", "original_max_position_embeddings",
    "beta_fast", "beta_slow", "mscale", "mscale_all_dim",
    "attention_factor", "extrapolation_factor", "attn_factor",
    "truncate", "low_freq_factor", "high_freq_factor",
})


def _validate_rope_scaling_cfg(raw_rs: Any) -> dict[str, Any]:
    """Fail-closed validation for HF `rope_scaling` config objects."""
    if raw_rs is None:
        return {}
    require(isinstance(raw_rs, dict), "BAD_CONFIG", "rope_scaling must be object or null")
    for k in raw_rs.keys():
        require(type(k) is str and k in _ALLOWED_ROPE_SCALING_KEYS, "BAD_CONFIG", f"unsupported rope_scaling key {k!r}")
    has_type = "type" in raw_rs
    has_rtype = "rope_type" in raw_rs
    require(has_type or has_rtype, "BAD_CONFIG", "rope_scaling missing 'type'/'rope_type'")
    if has_type and has_rtype:
        require(raw_rs["type"] == raw_rs["rope_type"], "BAD_CONFIG", "rope_scaling 'type' != 'rope_type'")
    rs_type = raw_rs["type"] if has_type else raw_rs["rope_type"]
    require(
        type(rs_type) is str and rs_type in _ALLOWED_ROPE_SCALING_TYPES,
        "BAD_CONFIG",
        f"unsupported rope_scaling type {rs_type!r}",
    )

    def _req_num(val: Any, name: str, *, min_val: float = 0.0, strict_gt: bool = True) -> int | float:
        fv = require_finite_float(val, "BAD_CONFIG", name)
        require(
            (fv > min_val) if strict_gt else (fv >= min_val),
            "BAD_CONFIG",
            f"{name} out of range: {val!r}",
        )
        return val if type(val) is int else fv

    out: dict[str, Any] = {}
    if has_type:
        out["type"] = rs_type
    if has_rtype:
        out["rope_type"] = rs_type
    if "factor" in raw_rs or rs_type == "yarn":
        require("factor" in raw_rs, "BAD_CONFIG", "yarn rope_scaling requires 'factor'")
        out["factor"] = _req_num(raw_rs["factor"], "rope_scaling.factor", min_val=1.0, strict_gt=False)
    if "original_max_position_embeddings" in raw_rs:
        ompe = require_exact_int(
            raw_rs["original_max_position_embeddings"],
            "BAD_CONFIG",
            "rope_scaling.original_max_position_embeddings",
        )
        require(
            1 <= ompe <= 0xFFFFFFFF,
            "BAD_CONFIG",
            f"rope_scaling.original_max_position_embeddings out of u32 range: {ompe}",
        )
        out["original_max_position_embeddings"] = ompe
    if "beta_fast" in raw_rs:
        out["beta_fast"] = _req_num(raw_rs["beta_fast"], "rope_scaling.beta_fast", min_val=0.0, strict_gt=True)
    if "beta_slow" in raw_rs:
        out["beta_slow"] = _req_num(raw_rs["beta_slow"], "rope_scaling.beta_slow", min_val=0.0, strict_gt=True)
    if "beta_fast" in out and "beta_slow" in out:
        require(
            float(out["beta_fast"]) > float(out["beta_slow"]),
            "BAD_CONFIG",
            f"rope_scaling.beta_fast ({out['beta_fast']}) must be > beta_slow ({out['beta_slow']})",
        )
    for nk in ("mscale", "mscale_all_dim", "attention_factor", "attn_factor", "low_freq_factor", "high_freq_factor"):
        if nk in raw_rs:
            out[nk] = _req_num(raw_rs[nk], f"rope_scaling.{nk}", min_val=0.0, strict_gt=True)
    if "extrapolation_factor" in raw_rs:
        out["extrapolation_factor"] = _req_num(
            raw_rs["extrapolation_factor"],
            "rope_scaling.extrapolation_factor",
            min_val=0.0,
            strict_gt=False,
        )
    if "truncate" in raw_rs:
        out["truncate"] = require_exact_bool(raw_rs["truncate"], "BAD_CONFIG", "rope_scaling.truncate")
    return out


def _normalize_token_id(val: Any, default: int, field_name: str) -> int:
    if val is None:
        return default
    if type(val) is int:
        require(0 <= val <= 0xFFFFFFFF, "BAD_CONFIG", f"{field_name} must be u32 int, got {val}")
        return val
    if isinstance(val, list):
        require(len(val) > 0, "BAD_CONFIG", f"{field_name} list cannot be empty")
        first = val[0]
        require(type(first) is int and 0 <= first <= 0xFFFFFFFF, "BAD_CONFIG", f"{field_name}[0] must be u32 int, got {first!r}")
        return first
    raise SiliVerticalError("BAD_CONFIG", f"{field_name} must be int or list[int], got {type(val).__name__}")


def _require_u32_cfg_int(val: Any, field_name: str, *, positive: bool = False) -> int:
    iv = require_exact_int(val, "BAD_CONFIG", field_name)
    lo = 1 if positive else 0
    require(lo <= iv <= 0xFFFFFFFF, "BAD_CONFIG", f"{field_name} must be in [{lo}, 2^32-1], got {iv}")
    return iv


def extract_config_arch_fields(cfg_obj: Mapping[str, Any], spec: ModelFamilySpec) -> dict[str, Any]:
    """Extract normalized architecture metadata from `config.json` (handles `text_config` & list `eos_token_id`)."""
    tc = cfg_obj.get("text_config") if isinstance(cfg_obj.get("text_config"), Mapping) else {}
    def _pick(key: str, default: Any = None) -> Any:
        if key in tc and tc[key] is not None:
            return tc[key]
        if key in cfg_obj and cfg_obj[key] is not None:
            return cfg_obj[key]
        return default

    bos_id = _normalize_token_id(_pick("bos_token_id"), 2, "bos_token_id")
    eos_id = _normalize_token_id(_pick("eos_token_id"), 1, "eos_token_id")
    num_layers = _require_u32_cfg_int(_pick("num_hidden_layers", spec.num_layers), "num_hidden_layers", positive=True)
    hidden_size = _require_u32_cfg_int(_pick("hidden_size", spec.hidden_size), "hidden_size", positive=True)
    vocab_size = _require_u32_cfg_int(_pick("vocab_size", spec.vocab_size), "vocab_size", positive=True)
    num_experts = _require_u32_cfg_int(
        _pick("num_experts", _pick("num_local_experts", _pick("n_routed_experts", spec.num_experts))),
        "num_experts",
    )
    top_k = _require_u32_cfg_int(
        _pick("num_experts_per_tok", _pick("top_k_experts", _pick("experts_per_token", spec.top_k))),
        "num_experts_per_tok",
    )
    if num_experts > 0:
        require(top_k <= num_experts, "BAD_CONFIG", f"top_k ({top_k}) exceeds num_experts ({num_experts})")
    moe_raw = _pick("moe_intermediate_size", _pick("expert_intermediate_size"))
    if moe_raw is None and (spec.is_moe or num_experts > 0):
        # Prefer explicit spec.moe_intermediate_size on hybrid MoE configs lacking moe_intermediate_size
        # so dense `intermediate_size` never silently overrides the routed expert width.
        if spec.moe_intermediate_size > 0:
            moe_raw = spec.moe_intermediate_size
        else:
            moe_raw = _pick("intermediate_size", 0)
    moe_inter = (
        _require_u32_cfg_int(moe_raw, "moe_intermediate_size")
        if moe_raw is not None
        else (spec.moe_intermediate_size if spec.is_moe else 0)
    )
    return {
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "num_experts": num_experts,
        "top_k": top_k,
        "moe_intermediate_size": moe_inter,
        "hc_count": 4 if spec.family_id == FAMILY_IDS["qwen4_moe"] else 1,
        "hc_lowrank": 256 if spec.family_id == FAMILY_IDS["qwen4_moe"] else 0,
        "ple_layer_idx": 1 if spec.params_ple_cpu > 0 else 0,
        "ple_num_heads": 16 if spec.params_ple_cpu > 0 else 0,
        "ple_head_dim": 128 if spec.params_ple_cpu > 0 else 0,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
    }


# --- Shard Resolution (`model.safetensors.index.json`, skip duplicate consolidated*.safetensors) ---

def resolve_local_shards_with_index(model_dir: Path) -> tuple[list[tuple[Path, list[str] | None]], dict[str, str]]:
    """Resolve authoritative shards AND full `weight_map` from `model.safetensors.index.json`."""
    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.is_file() and not idx_path.is_symlink():
        idx_obj = load_json_strict_bytes(_safe_read_regular_bytes(idx_path, max_bytes=32 * MIB))
        require(isinstance(idx_obj, dict) and isinstance(idx_obj.get("weight_map"), dict),
                "ST_BAD_INDEX", "model.safetensors.index.json missing weight_map dict")
        raw_wm = idx_obj["weight_map"]
        weight_map: dict[str, str] = {}
        by_shard: dict[str, list[str]] = {}
        for tname, sfile in raw_wm.items():
            require(isinstance(tname, str) and isinstance(sfile, str) and "/" not in sfile and ".." not in sfile,
                    "ST_BAD_INDEX", f"unsafe shard reference {sfile!r}")
            weight_map[tname] = sfile
            by_shard.setdefault(sfile, []).append(tname)
        out: list[tuple[Path, list[str] | None]] = []
        for sfile in sorted(by_shard.keys()):
            sp = model_dir / sfile
            require(sp.is_file() and not sp.is_symlink(), "ST_MISSING_SHARD", f"indexed shard missing: {sfile}")
            out.append((sp, sorted(by_shard[sfile])))
        require(len(out) > 0, "NO_SAFETENSORS", "weight_map has 0 shards")
        return out, weight_map

    all_st = sorted(p for p in model_dir.iterdir() if p.is_file() and not p.is_symlink() and p.suffix == ".safetensors")
    require(len(all_st) > 0, "NO_SAFETENSORS", f"no .safetensors files in {model_dir.name}")
    non_consolidated = [p for p in all_st if not p.name.startswith("consolidated")]
    chosen = non_consolidated if non_consolidated else all_st
    non_mtp = [p for p in chosen if p.name != "mtp.safetensors"]
    if non_mtp:
        chosen = non_mtp
    return [(p, None) for p in chosen], {}


def resolve_local_shards(model_dir: Path) -> list[tuple[Path, list[str] | None]]:
    """Resolve authoritative shards from `model.safetensors.index.json` (skipping duplicate consolidated shards)."""
    shards, _ = resolve_local_shards_with_index(model_dir)
    return shards


# --- Vectorized PyTorch / CUDA GPU Quantizer ---

def _fwht_orth_torch(x: Any, block_size: int = 64) -> Any:
    import torch

    orig_shape = x.shape
    h = x.reshape(-1, block_size)
    step = 1
    while step < block_size:
        h = h.reshape(-1, block_size // (2 * step), 2, step)
        a = h[:, :, 0, :]
        b = h[:, :, 1, :]
        h = torch.stack((a + b, a - b), dim=2).reshape(-1, block_size)
        step *= 2
    return (h * (1.0 / math.sqrt(float(block_size)))).reshape(orig_shape)


def _quantize_pos_scales_fp8_torch(scales: Any, pos_lut: Any) -> tuple[Any, Any]:
    import torch

    clamped = scales.to(pos_lut.dtype).clamp(min=FP8_POS_1_126[0], max=FP8_POS_1_126[-1])
    idx_hi = torch.searchsorted(pos_lut, clamped).clamp(min=0, max=125)
    idx_lo = (idx_hi - 1).clamp(min=0)
    v_lo = pos_lut[idx_lo]
    v_hi = pos_lut[idx_hi]
    use_hi = (v_hi - clamped) < (clamped - v_lo)
    idx = torch.where(use_hi, idx_hi, idx_lo)
    return (idx + 1).to(torch.uint8), pos_lut[idx]


def _decode_dn_torch(x: Any) -> Any:
    import torch

    f = torch.floor(x + 0.5)
    parity = torch.round(f.sum(dim=-1)).to(torch.int64) & 1
    if not bool(parity.any()):
        return f
    diff = x - f
    worst_idx = diff.abs().argmax(dim=-1, keepdim=True)
    delta = torch.where(torch.gather(diff, -1, worst_idx) >= 0.0, 1.0, -1.0)
    odd_mask = parity.unsqueeze(-1).to(x.dtype)
    return f.scatter_add(-1, worst_idx, delta * odd_mask)


def _decode_e8_torch(x: Any) -> Any:
    import torch

    c1 = _decode_dn_torch(x)
    c2 = _decode_dn_torch(x - 0.5) + 0.5
    d1 = ((x - c1) ** 2).sum(dim=-1, keepdim=True)
    d2 = ((x - c2) ** 2).sum(dim=-1, keepdim=True)
    return torch.where(d2 < d1, c2, c1)


def _e8_encode_points_torch(c: Any) -> Any:
    import torch

    dt = c.dtype
    z7 = torch.round(2.0 * c[..., 7]).to(torch.int64)
    hz7 = 0.5 * z7.to(dt)
    z6 = torch.round(c[..., 6] - hz7).to(torch.int64)
    z5 = torch.round(c[..., 5] + z6.to(dt) - hz7).to(torch.int64)
    z4 = torch.round(c[..., 4] + z5.to(dt) - hz7).to(torch.int64)
    z3 = torch.round(c[..., 3] + z4.to(dt) - hz7).to(torch.int64)
    z2 = torch.round(c[..., 2] + z3.to(dt) - hz7).to(torch.int64)
    z1 = torch.round(c[..., 1] + z2.to(dt) - hz7).to(torch.int64)
    z0 = torch.round((c[..., 0] + z1.to(dt) - hz7) * 0.5).to(torch.int64)
    return (torch.stack((z0, z1, z2, z3, z4, z5, z6, z7), dim=-1) & 15).to(torch.uint8)


def _assert_cuda_guard_if_gpu_job(
    eff_env: Mapping[str, str],
    *,
    device: str | None = None,
    prefer_torch: bool = True,
    min_free_vram_bytes: int = 64 * MIB,
) -> dict[str, Any]:
    """Fail closed BEFORE downloading shards if a paid GPU job lacks a working CUDA device."""
    flavor = str(eff_env.get("HF_JOB_FLAVOR", "")).strip().lower()
    job_id = str(eff_env.get("HF_JOB_ID", "")).strip()
    dev_str = str(device).strip().lower() if device is not None else ""
    explicit_cuda = dev_str.startswith("cuda")
    explicit_cpu = dev_str == "cpu"
    flavor_is_gpu = bool(flavor) and not flavor.startswith("cpu")
    require_cuda = explicit_cuda or (prefer_torch and (not explicit_cpu) and bool(job_id) and (flavor_is_gpu or not flavor))
    if not require_cuda:
        return {"cuda_required": False, "cuda_available": False, "device": dev_str or "cpu"}
    try:
        import torch
    except ImportError as exc:
        raise SiliVerticalError("CUDA_UNAVAILABLE_ON_GPU_JOB", "PyTorch not installed on GPU job") from exc
    require(
        bool(torch.cuda.is_available()) and int(torch.cuda.device_count()) > 0,
        "CUDA_UNAVAILABLE_ON_GPU_JOB",
        f"Refusing silent CPU fallback on GPU job (flavor={flavor or 'unspecified'}, device={device!r})",
    )
    dev_obj = torch.device(device if explicit_cuda else "cuda:0")
    try:
        free_b, total_b = torch.cuda.mem_get_info(dev_obj)
    except Exception as exc:
        raise SiliVerticalError("CUDA_OOM_GUARD", f"failed to query CUDA memory on {dev_obj}: {exc}") from exc
    require(
        int(free_b) >= int(min_free_vram_bytes),
        "CUDA_OOM_GUARD",
        f"CUDA device {dev_obj} free VRAM {free_b} B < required minimum {min_free_vram_bytes} B",
    )
    cap = torch.cuda.get_device_capability(dev_obj)
    return {
        "cuda_required": True,
        "cuda_available": True,
        "device": str(dev_obj),
        "compute_capability": f"{cap[0]}.{cap[1]}",
        "free_vram_bytes": int(free_b),
        "total_vram_bytes": int(total_b),
    }


def pack_tensor_vectorized_torch(
    tensor: Any,
    codec_name: str,
    *,
    device: str | None = None,
    chunk_groups: int = 32768,
) -> tuple[int, bytes]:
    """Vectorized FP32 PyTorch/CUDA tensor quantizer matching libsili_vertical.so .slqw v5 codecs.

    Enforces explicit CUDA device/OOM guards, runs ALL codecs (including E8_H64) in fast FP32
    with masked Voronoi search, and preserves bit-exact parity on degenerate -0.0 / 1e-12 inputs.
    """
    import torch

    require(codec_name in CODEC_RATES, "UNKNOWN_CODEC", f"unsupported codec {codec_name!r}")
    if codec_name == "INT64_RAW":
        t64 = tensor.detach().to(device="cpu", dtype=torch.int64).contiguous()
        return CODEC_INT64_RAW, bytes(t64.numpy().tobytes())

    t_det = tensor.detach()
    if t_det.is_floating_point():
        require(bool(torch.isfinite(t_det).all().item()), "WEIGHT_NONFINITE", "tensor contains non-finite weights")
    if codec_name == "FP32_RAW":
        t32 = t_det.to(device="cpu", dtype=torch.float32).contiguous()
        require(bool(torch.isfinite(t32).all().item()), "WEIGHT_NONFINITE", "FP32_RAW non-finite")
        return CODEC_FP32_RAW, bytes(t32.numpy().tobytes())

    if device is not None and str(device).lower().startswith("cuda"):
        require(bool(torch.cuda.is_available()), "CUDA_UNAVAILABLE_ON_GPU_JOB", f"requested {device!r} but CUDA unavailable")
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cuda":
        try:
            free_b, _ = torch.cuda.mem_get_info(dev)
        except Exception as exc:
            raise SiliVerticalError("CUDA_OOM_GUARD", f"CUDA mem_get_info failed on {dev}: {exc}") from exc
        require(int(free_b) >= 64 * MIB, "CUDA_OOM_GUARD", f"insufficient free VRAM {free_b} B on {dev}")

    flat_src = t_det.reshape(-1)
    n_el = int(flat_src.numel())
    _, grp_size, cid = CODEC_RATES[codec_name]
    require(n_el > 0 and (n_el % grp_size) == 0, "BAD_N_EL", f"{codec_name}: numel {n_el} not divisible by {grp_size}")
    total_groups = n_el // grp_size

    # Fast FP32 across ALL codecs (including E8_H64) for 64x GPU throughput vs FP64
    w_dt = torch.float32
    pos_lut_1_126 = torch.tensor(FP8_POS_1_126, dtype=w_dt, device=dev)
    pos_lut_0_126 = torch.tensor(FP8_E4M3FN_LUT[:127], dtype=w_dt, device=dev)

    cb = None
    cb_sq = None
    if codec_name in ("D4_SHIFT256_H64", "D4_SHIFT256_H128"):
        cb = torch.tensor(D4_SHIFT256_LUT, dtype=w_dt, device=dev)
        cb_sq = (cb * cb).sum(dim=-1)
    elif codec_name == "D4_4D4STAR_H64":
        cb = torch.tensor(D4_4D4STAR_LUT, dtype=w_dt, device=dev)
        cb_sq = (cb * cb).sum(dim=-1)
    e8_shift = torch.tensor(E8_SHIFT, dtype=w_dt, device=dev) if codec_name == "E8_H64" else None

    parts: list[bytes] = []
    cur_chunk = max(256, int(chunk_groups))
    g0 = 0
    with torch.no_grad():
        while g0 < total_groups:
            g1 = min(total_groups, g0 + cur_chunk)
            n_grp = g1 - g0
            try:
                w_chunk = flat_src[g0 * grp_size : g1 * grp_size].to(device=dev, dtype=w_dt)
                require(bool(torch.isfinite(w_chunk).all().item()), "WEIGHT_NONFINITE", "non-finite chunk weight")

                if codec_name == "MXFP8_G32":
                    wg = w_chunk.reshape(n_grp, 32)
                    amax = wg.abs().amax(dim=-1, keepdim=True)
                    e_exp = torch.where(
                        amax > 0.0,
                        torch.ceil(torch.log2((amax / 448.0).clamp_min(2.0 ** -126))),
                        torch.tensor(0.0, dtype=w_dt, device=dev),
                    ).clamp(min=-127.0, max=127.0)
                    ue8m0 = (e_exp.squeeze(-1).to(torch.int64) + 127).to(torch.uint8)
                    sc = torch.pow(2.0, e_exp)
                    scaled = wg / sc
                    abs_s = scaled.abs().clamp(max=448.0)
                    idx_hi = torch.searchsorted(pos_lut_0_126, abs_s).clamp(min=0, max=126)
                    idx_lo = (idx_hi - 1).clamp(min=0)
                    v_lo, v_hi = pos_lut_0_126[idx_lo], pos_lut_0_126[idx_hi]
                    d_lo, d_hi = abs_s - v_lo, v_hi - abs_s
                    use_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi & 1) == 0))
                    mag_idx = torch.where(use_hi, idx_hi, idx_lo).to(torch.uint8)
                    sign_bit = torch.where(
                        (scaled < 0.0) & (mag_idx > 0),
                        torch.tensor(0x80, dtype=torch.uint8, device=dev),
                        torch.tensor(0, dtype=torch.uint8, device=dev),
                    )
                    packed = torch.cat((ue8m0.unsqueeze(-1), (mag_idx | sign_bit).to(torch.uint8)), dim=-1).cpu().contiguous()

                elif codec_name in ("D4_SHIFT256_H64", "D4_SHIFT256_H128", "D4_4D4STAR_H64"):
                    # H128 is block-diagonal H64 (+) H64 matching C11/CUDA/Python refs identically
                    rot = _fwht_orth_torch(w_chunk.reshape(-1, 64), 64).reshape(n_grp, grp_size)
                    rms = torch.sqrt((rot * rot).mean(dim=-1)).clamp_min(1e-8)
                    n_quads = grp_size // 4
                    mults = (0.65, 0.90, 1.25) if codec_name == "D4_4D4STAR_H64" else (0.55, 0.75, 1.00)
                    best_mse = torch.full((n_grp,), float("inf"), dtype=w_dt, device=dev)
                    best_sb = torch.ones((n_grp,), dtype=torch.uint8, device=dev)
                    best_codes = torch.zeros((n_grp, n_quads), dtype=torch.uint8, device=dev)
                    for mult in mults:
                        sb, sc = _quantize_pos_scales_fp8_torch(rms * mult, pos_lut_1_126)
                        y = (rot / sc.unsqueeze(-1)).reshape(-1, 4)
                        dists = (y * y).sum(dim=-1, keepdim=True) - 2.0 * (y @ cb.t()) + cb_sq.unsqueeze(0)
                        codes_i = torch.argmin(dists, dim=-1)
                        # exact FP64 tie-break on degenerate near-zero quads (e.g. uniform 1e-12)
                        tiny_mask = y.abs().amax(dim=-1) < 1e-4
                        if bool(tiny_mask.any()):
                            yt = y[tiny_mask].to(torch.float64)
                            cbt = cb.to(torch.float64)
                            dt_exact = ((yt.unsqueeze(1) - cbt.unsqueeze(0)) ** 2).sum(dim=-1)
                            codes_i = codes_i.clone()
                            codes_i[tiny_mask] = torch.argmin(dt_exact, dim=-1)
                        codes = codes_i.reshape(n_grp, n_quads).to(torch.uint8)
                        dec_rot = (cb[codes.to(torch.int64)] * sc.unsqueeze(-1).unsqueeze(-1)).reshape(n_grp, grp_size)
                        mse = ((rot - dec_rot) ** 2).sum(dim=-1)
                        better = mse < best_mse
                        best_mse = torch.where(better, mse, best_mse)
                        best_sb = torch.where(better, sb, best_sb)
                        best_codes = torch.where(better.unsqueeze(-1), codes, best_codes)
                    if codec_name == "D4_4D4STAR_H64":
                        c4 = best_codes.reshape(n_grp, 8, 4)
                        b0 = (c4[:, :, 0] & 0x3F) | ((c4[:, :, 1] & 0x03) << 6)
                        b1 = ((c4[:, :, 1] >> 2) & 0x0F) | ((c4[:, :, 2] & 0x0F) << 4)
                        b2 = ((c4[:, :, 2] >> 4) & 0x03) | ((c4[:, :, 3] & 0x3F) << 2)
                        c_packed = torch.stack((b0, b1, b2), dim=-1).reshape(n_grp, 24)
                        packed = torch.cat((best_sb.unsqueeze(-1), c_packed), dim=-1).cpu().contiguous()
                    else:
                        packed = torch.cat((best_sb.unsqueeze(-1), best_codes), dim=-1).cpu().contiguous()

                else:  # E8_H64 (fast FP32 + masked Voronoi binary search)
                    rot = _fwht_orth_torch(w_chunk.reshape(n_grp, 64), 64)
                    amax = rot.abs().amax(dim=-1)
                    sb, sc = _quantize_pos_scales_fp8_torch(amax / 5.5, pos_lut_1_126)
                    y = (rot / sc.unsqueeze(-1)).reshape(n_grp, 8, 8)
                    c = _decode_e8_torch(y + e8_shift)
                    in_v = _decode_e8_torch((c - e8_shift) / 16.0).abs().amax(dim=-1) < 0.25
                    if not bool(in_v.all()):
                        bad_mask = ~in_v
                        yb = y[bad_mask]
                        lo = torch.zeros((yb.shape[0], 1), dtype=w_dt, device=dev)
                        hi = torch.ones((yb.shape[0], 1), dtype=w_dt, device=dev)
                        c_ok = torch.zeros_like(yb)
                        for _ in range(14):
                            mid = 0.5 * (lo + hi)
                            cm = _decode_e8_torch(mid * yb + e8_shift)
                            ok = (_decode_e8_torch((cm - e8_shift) / 16.0).abs().amax(dim=-1) < 0.25).unsqueeze(-1)
                            c_ok = torch.where(ok, cm, c_ok)
                            lo = torch.where(ok, mid, lo)
                            hi = torch.where(ok, hi, mid)
                        c = c.clone()
                        c[bad_mask] = c_ok
                    nibs = _e8_encode_points_torch(c)
                    nib_bytes = (nibs[:, :, 0::2] | (nibs[:, :, 1::2] << 4)).reshape(n_grp, 32)
                    packed = torch.cat((sb.unsqueeze(-1), nib_bytes), dim=-1).cpu().contiguous()

                parts.append(bytes(packed.numpy().tobytes()))
                del w_chunk, packed
                g0 = g1
            except RuntimeError as exc:
                is_oom = "out of memory" in str(exc).lower() or isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", ()))
                if dev.type == "cuda" and is_oom:
                    torch.cuda.empty_cache()
                    if cur_chunk > 256:
                        cur_chunk = max(256, cur_chunk // 2)
                        continue
                    raise SiliVerticalError("CUDA_OOM_GUARD", f"CUDA OOM quantizing {codec_name} even at chunk={cur_chunk}: {exc}") from exc
                raise

    return cid, b"".join(parts)


# --- Pure-Stdlib Fallback Decoders & Streaming Safetensors Reader (All Real Dtypes + 3-D MoE Slicing) ---

def _decode_bf16_bytes(raw: bytes) -> list[float]:
    n = len(raw) // 2
    out: list[float] = []
    for i in range(n):
        u16 = raw[2 * i] | (raw[2 * i + 1] << 8)
        out.append(struct.unpack("<f", struct.pack("<I", u16 << 16))[0])
    return out


def _decode_fp8_e4m3_bytes(raw: bytes, scale_inv: float = 1.0) -> list[float]:
    require(math.isfinite(scale_inv), "WEIGHT_NONFINITE", "non-finite scale_inv")
    out: list[float] = []
    for b in raw:
        require((b & 0x7F) != 0x7F, "FP8_NAN_SCALE", f"F8_E4M3 NaN byte 0x{b:02x} rejected")
        v = FP8_E4M3FN_LUT[b] * scale_inv
        require(math.isfinite(v), "WEIGHT_NONFINITE", "FP8 dequant overflow")
        out.append(v)
    return out


def _decode_mxfp4_u8_stdlib(blocks_raw: bytes, scales_raw: bytes, rows: int, n_blk32: int) -> list[float]:
    """Unpack MXFP4 (blocks [rows, n_blk32, 16] U8 + scales [rows, n_blk32] UE8M0) to FP32."""
    require(len(blocks_raw) == rows * n_blk32 * 16, "MXFP4_LEN", "blocks byte length mismatch")
    require(len(scales_raw) == rows * n_blk32, "MXFP4_LEN", "scales byte length mismatch")
    out: list[float] = []
    for bi in range(rows * n_blk32):
        sb = scales_raw[bi]
        require(sb != 255, "MXFP4_NAN_SCALE", f"MXFP4 UE8M0 NaN scale 0xFF at block {bi}")
        sc = math.ldexp(1.0, sb - 127)
        base = bi * 16
        for j in range(16):
            bv = blocks_raw[base + j]
            out.append(E2M1_SIGNED_LUT[bv & 0x0F] * sc)
            out.append(E2M1_SIGNED_LUT[(bv >> 4) & 0x0F] * sc)
    return out


def _decode_nvfp4_u8_stdlib(
    weight_raw: bytes,
    scale_raw: bytes,
    rows: int,
    k_bytes: int,
    outer_denom: float = 1.0,
    global_mult: float = 1.0,
) -> list[float]:
    """Unpack NVFP4 (weight [rows, K/2] U8 + scale [rows, K/16] F8_E4M3 + amax/scale_2/outer_denom) to FP32."""
    require(math.isfinite(outer_denom) and outer_denom > 0.0, "NVFP4_BAD_DENOM", f"bad outer_denom={outer_denom}")
    require(math.isfinite(global_mult) and global_mult >= 0.0, "NVFP4_BAD_SCALE", f"bad global_mult={global_mult}")
    require(len(weight_raw) == rows * k_bytes and (k_bytes % 8) == 0, "NVFP4_LEN", "weight byte len mismatch")
    n_blk16 = k_bytes // 8
    require(len(scale_raw) == rows * n_blk16, "NVFP4_LEN", "scale byte len mismatch")
    g_scale = float(global_mult) / float(outer_denom)
    require(math.isfinite(g_scale), "NVFP4_BAD_SCALE", "non-finite NVFP4 global scale")
    out: list[float] = []
    for bi in range(rows * n_blk16):
        sb = scale_raw[bi]
        require((sb & 0x7F) != 0x7F, "FP8_NAN_SCALE", f"NVFP4 FP8 scale NaN 0x{sb:02x}")
        sc = FP8_E4M3FN_LUT[sb] * g_scale
        base = bi * 8
        for j in range(8):
            bv = weight_raw[base + j]
            out.append(E2M1_SIGNED_LUT[bv & 0x0F] * sc)
            out.append(E2M1_SIGNED_LUT[(bv >> 4) & 0x0F] * sc)
    return out


def _decode_mxfp8_u8_stdlib(weight_raw: bytes, scale_raw: bytes, shape: tuple[int, ...], sc_shape: tuple[int, ...]) -> list[float]:
    """Unpack MXFP8 (F8_E4M3 weight + U8 UE8M0 group-32 scale along last axis) to FP32."""
    require(len(shape) >= 1 and len(sc_shape) == len(shape), "MXFP8_SCALE_SHAPE", f"rank mismatch {shape} vs {sc_shape}")
    require(shape[:-1] == sc_shape[:-1] and shape[-1] == sc_shape[-1] * 32, "MXFP8_SCALE_SHAPE", f"shape mismatch {shape} vs {sc_shape}")
    n_el = 1
    for d in shape:
        n_el *= d
    n_blk = n_el // 32
    require(len(weight_raw) == n_el and len(scale_raw) == n_blk, "MXFP8_LEN", "MXFP8 byte len mismatch")
    out: list[float] = []
    for bi in range(n_blk):
        sb = scale_raw[bi]
        require(sb != 255, "MXFP8_NAN_SCALE", f"MXFP8 UE8M0 NaN scale 0xFF at block {bi}")
        sc = math.ldexp(1.0, sb - 127)
        base = bi * 32
        for j in range(32):
            wb = weight_raw[base + j]
            require((wb & 0x7F) != 0x7F, "FP8_NAN_SCALE", f"MXFP8 F8_E4M3 NaN byte 0x{wb:02x}")
            v = FP8_E4M3FN_LUT[wb] * sc
            require(math.isfinite(v), "WEIGHT_NONFINITE", "MXFP8 dequant non-finite")
            out.append(v)
    return out


def _decode_mxfp4_torch(blocks_u8: Any, scales_u8: Any) -> Any:
    import torch

    require(bool((scales_u8 != 255).all().item()), "MXFP4_NAN_SCALE", "MXFP4 UE8M0 0xFF scale rejected")
    lut = torch.tensor(E2M1_SIGNED_LUT, dtype=torch.float32, device=blocks_u8.device)
    lo = lut[(blocks_u8 & 0x0F).to(torch.int64)]
    hi = lut[((blocks_u8 >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(*blocks_u8.shape[:-1], 32)
    sc = torch.pow(2.0, scales_u8.to(torch.float32) - 127.0).unsqueeze(-1)
    out = (vals * sc).reshape(*blocks_u8.shape[:-2], blocks_u8.shape[-2] * 32)
    require(bool(torch.isfinite(out).all().item()), "WEIGHT_NONFINITE", "MXFP4 dequant non-finite")
    return out


def _decode_nvfp4_torch(weight_u8: Any, scale_u8: Any, outer_denom: float = 1.0, global_mult: float = 1.0) -> Any:
    import torch

    require(math.isfinite(outer_denom) and outer_denom > 0.0, "NVFP4_BAD_DENOM", f"bad outer_denom={outer_denom}")
    require(math.isfinite(global_mult) and global_mult >= 0.0, "NVFP4_BAD_SCALE", f"bad global_mult={global_mult}")
    g_scale = float(global_mult) / float(outer_denom)
    require(math.isfinite(g_scale), "NVFP4_BAD_SCALE", "non-finite NVFP4 global scale")
    sc_u8 = scale_u8.view(torch.uint8)
    require(bool(((sc_u8 & 0x7F) != 0x7F).all().item()), "FP8_NAN_SCALE", "NVFP4 FP8 NaN scale rejected")
    fp8_lut = torch.tensor([0.0 if math.isnan(v) else v for v in FP8_E4M3FN_LUT], dtype=torch.float32, device=weight_u8.device)
    e2m1_lut = torch.tensor(E2M1_SIGNED_LUT, dtype=torch.float32, device=weight_u8.device)
    lo = e2m1_lut[(weight_u8 & 0x0F).to(torch.int64)]
    hi = e2m1_lut[((weight_u8 >> 4) & 0x0F).to(torch.int64)]
    k_full = weight_u8.shape[-1] * 2
    vals = torch.stack((lo, hi), dim=-1).reshape(*weight_u8.shape[:-1], k_full // 16, 16)
    sc = (fp8_lut[sc_u8.to(torch.int64)] * g_scale).unsqueeze(-1)
    out = (vals * sc).reshape(*weight_u8.shape[:-1], k_full)
    require(bool(torch.isfinite(out).all().item()), "WEIGHT_NONFINITE", "NVFP4 dequant non-finite")
    return out


def _decode_mxfp8_torch(weight_f8: Any, scale_u8: Any) -> Any:
    """Dequantize MXFP8 (F8_E4M3 + U8 UE8M0 group-32 scale along last axis) to FP32."""
    import torch

    w_u8 = weight_f8.view(torch.uint8)
    s_u8 = scale_u8.view(torch.uint8)
    require(w_u8.ndim == s_u8.ndim and tuple(w_u8.shape[:-1]) == tuple(s_u8.shape[:-1]) and int(w_u8.shape[-1]) == int(s_u8.shape[-1]) * 32,
            "MXFP8_SCALE_SHAPE", f"MXFP8 shape mismatch {tuple(w_u8.shape)} vs {tuple(s_u8.shape)}")
    require(bool(((w_u8 & 0x7F) != 0x7F).all().item()), "FP8_NAN_SCALE", "MXFP8 F8_E4M3 NaN rejected")
    require(bool((s_u8 != 255).all().item()), "MXFP8_NAN_SCALE", "MXFP8 UE8M0 0xFF scale rejected")
    fp8_lut = torch.tensor([0.0 if math.isnan(v) else v for v in FP8_E4M3FN_LUT], dtype=torch.float32, device=w_u8.device)
    vals = fp8_lut[w_u8.to(torch.int64)].reshape(*w_u8.shape[:-1], int(s_u8.shape[-1]), 32)
    sc = torch.pow(2.0, s_u8.to(torch.float32) - 127.0).unsqueeze(-1)
    out = (vals * sc).reshape(w_u8.shape)
    require(bool(torch.isfinite(out).all().item()), "WEIGHT_NONFINITE", "MXFP8 dequant non-finite")
    return out


_RX_WEIGHT_SCALE_COMPANION = re.compile(
    r"^(.*(?:_weight|\.weight|_proj))_(?:scale(?:_[A-Za-z0-9]+)?|scales|amax(?:_[A-Za-z0-9]+)?|outer_scale_denominator)$"
)


def _can_use_torch_safetensors(prefer_torch: bool) -> bool:
    """Return True iff prefer_torch is set AND both `torch` and `safetensors` are importable."""
    if not prefer_torch:
        return False
    try:
        import torch  # noqa: F401
        from safetensors import safe_open  # noqa: F401
        return True
    except ImportError:
        return False


def _find_companion_base(key: str, all_names: Mapping[str, Any] | set[str]) -> tuple[str | None, str]:
    """Identify whether `key` is a companion scale for a base tensor in `all_names`.

    Returns `(base_name, kind)` where `kind` is `"supported"` for dequantizer-handled suffixes,
    `"unsupported_regex"` for unrecognized scale suffixes matching `_RX_WEIGHT_SCALE_COMPANION`,
    or `""` when `key` is not a companion scale.
    """
    if key.endswith("_scales"):
        cand = key[:-7] + "_blocks"
        if cand in all_names:
            return cand, "supported"
    for suf in ("_outer_scale_denominator", "_scale_inv", "_scale_2", "_scale", "_amax"):
        if key.endswith(suf):
            cand = key[: -len(suf)]
            if cand in all_names:
                return cand, "supported"
    m = _RX_WEIGHT_SCALE_COMPANION.match(key)
    if m is not None:
        cand = m.group(1)
        if cand in all_names:
            return cand, "unsupported_regex"
    return None, ""


def _read_safetensors_subset_raw(
    st_path: Path,
    keys: Sequence[str],
) -> dict[str, tuple[dict[str, Any], bytes]]:
    """Read ONLY the requested tensor metadata + raw bytes from a safetensors file via O_NOFOLLOW os.pread."""
    fd, file_size = _safe_open_regular_fd(st_path, max_bytes=MAX_SAFETENSORS_SHARD_BYTES)
    try:
        require(file_size >= 8, "ST_TRUNCATED", f"{st_path.name} < 8 bytes")
        (hdr_len,) = struct.unpack("<Q", os.pread(fd, 8, 0))
        require(0 < hdr_len <= file_size - 8 and hdr_len <= 64 * MIB, "ST_BAD_HDR", f"bad header len {hdr_len}")
        hdr = load_json_strict_bytes(os.pread(fd, hdr_len, 8))
        require(isinstance(hdr, dict), "ST_BAD_HDR", "safetensors header must be dict")
        data_base = 8 + hdr_len
        out: dict[str, tuple[dict[str, Any], bytes]] = {}
        for k in keys:
            require(k in hdr and isinstance(hdr[k], dict), "ST_MISSING_COMPANION", f"companion tensor {k!r} missing in {st_path.name}")
            m = hdr[k]
            sh = tuple(require_exact_int(d, "ST_BAD_SHAPE", f"{k}.shape") for d in m["shape"])
            for d in sh:
                require(d > 0, "ST_BAD_SHAPE", f"{k}: non-positive dim")
            s0 = require_exact_int(m["data_offsets"][0], "ST_BAD_OFF", "start")
            s1 = require_exact_int(m["data_offsets"][1], "ST_BAD_OFF", "end")
            require(0 <= s0 <= s1 and data_base + s1 <= file_size, "ST_BOUNDS", f"{k} OOB in {st_path.name}")
            buf = bytearray()
            pos = data_base + s0
            rem = s1 - s0
            while rem > 0:
                ch = os.pread(fd, min(rem, 16 * MIB), pos)
                require(len(ch) > 0, "ST_TRUNCATED", f"{k} short read in {st_path.name}")
                buf.extend(ch)
                pos += len(ch)
                rem -= len(ch)
            out[k] = (dict(m), bytes(buf))
        return out
    finally:
        os.close(fd)


def _raw_bytes_to_torch_tensor(meta: Mapping[str, Any], raw: bytes) -> Any:
    """Convert raw safetensors bytes to a writable CPU PyTorch tensor with zero warnings under -W error."""
    import torch

    dt = str(meta["dtype"])
    sh = tuple(int(d) for d in meta["shape"])
    dtype_map = {
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F8_E4M3": torch.uint8,
        "U8": torch.uint8,
        "I64": torch.int64,
    }
    require(dt in dtype_map, "ST_UNSUPPORTED_DTYPE", f"unsupported companion dtype {dt!r}")
    t_dt = dtype_map[dt]
    if len(raw) == 0:
        return torch.empty(sh, dtype=t_dt)
    # Use writable bytearray so torch.frombuffer emits zero UserWarning under `python3 -W error`
    return torch.frombuffer(bytearray(raw), dtype=t_dt).reshape(sh).clone()


class CrossShardScaleResolver:
    """Resolve and evict cross-shard companion scale tensors using `model.safetensors.index.json` `weight_map`."""

    def __init__(
        self,
        weight_map: Mapping[str, str],
        *,
        shard_fetcher: Callable[[str], tuple[Path, Path | None]] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.weight_map: dict[str, str] = {str(k): str(v) for k, v in weight_map.items()}
        self.shard_fetcher = shard_fetcher
        self.env = env
        self.deferred_cross_shard_aux: dict[str, str] = {}
        self.aux_keys_by_shard: dict[str, list[str]] = {}
        self.consumed_cross_shard_aux: set[str] = set()
        self.prefetched_raw: dict[str, tuple[dict[str, Any], bytes]] = {}
        self.aux_shard_fetch_count: dict[str, int] = {}
        self.resolved_cross_shard_count: int = 0
        self.evicted_aux_shards: int = 0
        self.eviction_events: list[str] = []

        # Pre-plan all recognized companion scale keys whose base weight lives in a DIFFERENT shard;
        # immediately reject unsupported regex-only scale companions fail-closed.
        for k, sf_k in sorted(self.weight_map.items()):
            if k.startswith(_STRIP_PREFIXES):
                continue
            base_k, kind = _find_companion_base(k, self.weight_map)
            if base_k is None or base_k.startswith(_STRIP_PREFIXES):
                continue
            if kind == "unsupported_regex":
                raise SiliVerticalError(
                    "UNCONSUMED_WEIGHT_SCALE",
                    f"unsupported weight scale companion suffix {k!r} for base tensor {base_k!r}",
                )
            if kind == "supported":
                sf_base = self.weight_map.get(base_k)
                if sf_base is not None and sf_base != sf_k:
                    self.deferred_cross_shard_aux[k] = base_k
                    self.aux_keys_by_shard.setdefault(sf_k, []).append(k)

    def cache_prefetched(self, key: str, meta: Mapping[str, Any], raw: bytes) -> None:
        if key in self.consumed_cross_shard_aux or key in self.prefetched_raw:
            return
        self.prefetched_raw[key] = (dict(meta), raw)

    def fetch_companions(self, companion_keys: Sequence[str]) -> dict[str, tuple[dict[str, Any], bytes]]:
        out: dict[str, tuple[dict[str, Any], bytes]] = {}
        by_shard: dict[str, list[str]] = {}
        for ck in companion_keys:
            if ck in self.prefetched_raw:
                out[ck] = self.prefetched_raw.pop(ck)
                continue
            sf_name = self.weight_map.get(ck)
            require(sf_name is not None, "ST_MISSING_COMPANION", f"cross-shard companion {ck!r} not in weight_map")
            by_shard.setdefault(sf_name, []).append(ck)

        for sf_name, req_keys in sorted(by_shard.items()):
            require(
                self.shard_fetcher is not None,
                "ST_SCALE_COMPANION_CROSS_SHARD",
                f"companion scale(s) {req_keys} live in shard {sf_name!r} without a cross-shard fetcher",
            )
            # Batch-read all remaining unconsumed aux keys living in `sf_name` in ONE fetch
            # so multiple primary shards referencing the same aux shard never re-download it.
            req_set = set(req_keys)
            batch_keys = list(req_keys)
            for sibling_k in self.aux_keys_by_shard.get(sf_name, ()):
                if (
                    sibling_k not in req_set
                    and sibling_k not in self.consumed_cross_shard_aux
                    and sibling_k not in self.prefetched_raw
                ):
                    batch_keys.append(sibling_k)
            resolved_path, raw_dl_path = self.shard_fetcher(sf_name)
            self.aux_shard_fetch_count[sf_name] = self.aux_shard_fetch_count.get(sf_name, 0) + 1
            try:
                loaded = _read_safetensors_subset_raw(resolved_path, batch_keys)
                for lk, lv in loaded.items():
                    if lk in req_set:
                        out[lk] = lv
                    else:
                        self.cache_prefetched(lk, lv[0], lv[1])
            finally:
                if raw_dl_path is not None:
                    ev = _evict_hf_hub_downloaded_file(raw_dl_path, resolved_path, env=self.env)
                    if ev:
                        self.evicted_aux_shards += 1
                        self.eviction_events.extend(ev)
        return out

    def mark_consumed(self, key: str) -> None:
        self.prefetched_raw.pop(key, None)
        if key not in self.consumed_cross_shard_aux:
            self.consumed_cross_shard_aux.add(key)
            self.resolved_cross_shard_count += 1

    def verify_all_consumed(self) -> None:
        unconsumed = sorted(k for k in self.deferred_cross_shard_aux if k not in self.consumed_cross_shard_aux)
        if unconsumed:
            sample = unconsumed[0]
            raise SiliVerticalError(
                "UNCONSUMED_WEIGHT_SCALE",
                f"cross-shard weight scale companion {sample!r} was never consumed by {self.deferred_cross_shard_aux[sample]!r}",
            )
        unconsumed_prefetched = sorted(self.prefetched_raw.keys())
        if unconsumed_prefetched:
            sample = unconsumed_prefetched[0]
            raise SiliVerticalError(
                "UNCONSUMED_WEIGHT_SCALE",
                f"prefetched weight scale companion {sample!r} remained unconsumed in cache",
            )


def _expand_fp8_blockwise_scale_stdlib(
    w_raw: bytes,
    w_shape: tuple[int, ...],
    sc_vals: Sequence[float],
    sc_shape: tuple[int, ...],
    *,
    row_offset: int = 0,
    full_rows: int | None = None,
) -> list[float]:
    """Dequantize F8_E4M3 with scalar or N-D blockwise FP32 scale_inv in pure stdlib (with strided row slicing)."""
    for sv in sc_vals:
        require(math.isfinite(sv), "WEIGHT_NONFINITE", "non-finite scale_inv")
    n_el = 1
    for d in w_shape:
        n_el *= d
    require(len(w_raw) == n_el, "ST_LEN", "F8_E4M3 byte len mismatch")
    if len(sc_vals) == 1:
        s0 = float(sc_vals[0])
        return _decode_fp8_e4m3_bytes(w_raw, scale_inv=s0)
    require(len(sc_shape) == len(w_shape), "FP8_SCALE_SHAPE", f"rank mismatch {w_shape} vs {sc_shape}")
    eff_shape = (full_rows, *w_shape[1:]) if (full_rows is not None and len(w_shape) >= 1) else w_shape
    blk_dims = []
    for wd, sd in zip(eff_shape, sc_shape):
        require(sd > 0 and (wd % sd) == 0, "FP8_SCALE_SHAPE", f"non-divisible blockwise scale {eff_shape} vs {sc_shape}")
        blk_dims.append(wd // sd)
    # Compute row-major strides for sc_shape
    sc_strides = [1] * len(sc_shape)
    for i in range(len(sc_shape) - 2, -1, -1):
        sc_strides[i] = sc_strides[i + 1] * sc_shape[i + 1]
    w_strides = [1] * len(w_shape)
    for i in range(len(w_shape) - 2, -1, -1):
        w_strides[i] = w_strides[i + 1] * w_shape[i + 1]
    out: list[float] = []
    for idx, b in enumerate(w_raw):
        require((b & 0x7F) != 0x7F, "FP8_NAN_SCALE", f"F8_E4M3 NaN byte 0x{b:02x}")
        rem = idx
        sc_idx = 0
        for d_i in range(len(w_shape)):
            coord = rem // w_strides[d_i]
            rem = rem % w_strides[d_i]
            if d_i == 0 and row_offset > 0:
                coord += row_offset
            sc_idx += (coord // blk_dims[d_i]) * sc_strides[d_i]
        v = FP8_E4M3FN_LUT[b] * float(sc_vals[sc_idx])
        require(math.isfinite(v), "WEIGHT_NONFINITE", "FP8 blockwise dequant non-finite")
        out.append(v)
    return out


def _is_moe_3d_tensor(name: str, shape: tuple[int, ...], spec: ModelFamilySpec) -> bool:
    if len(shape) != 3:
        return False
    low = name.lower()
    if "experts" in low or ".expert" in low:
        return True
    return bool(spec.is_moe and spec.num_experts > 0 and shape[0] == spec.num_experts and shape[1] >= 16 and shape[2] >= 16)


def _iter_safetensors_streaming(
    st_path: Path,
    spec: ModelFamilySpec,
    *,
    allowed_names: Sequence[str] | None = None,
    prefer_torch: bool = True,
    cross_shard_resolver: CrossShardScaleResolver | None = None,
    weight_map: Mapping[str, str] | None = None,
    only_emit_names: set[str] | None = None,
    row_slices_by_name: Mapping[str, Sequence[tuple[int, int]]] | None = None,
    observed_dtypes: dict[str, str] | None = None,
) -> Iterator[tuple[str, tuple[int, ...], str, Any]]:
    """Stream tensors shard-by-shard from a safetensors file (up to 64 GiB) with bounded RAM.

    Yields `(emit_name, norm_shape, kind, data)` where:
      - `kind == "torch_f32"` | `"torch_i64"` (when PyTorch + safetensors available)
      - `kind == "py_f32"` | `"py_i64"` (pure-stdlib fallback when torch/safetensors absent)
    Handles:
      - F32, F16, BF16, I64, F8_E4M3 (+ `*_scale_inv` / MXFP8 U8 `*_scale`), U8 (MXFP4
        `*_blocks`/`*_scales`, NVFP4 `*_weight`/`*_weight_scale`/`*_amax`/`*_scale_2`/
        `*_outer_scale_denominator`), rejecting companion-less 2D/3D/4D U8 weights fail-closed
      - Cross-shard companion scales via `cross_shard_resolver` (or failing closed
        `ST_SCALE_COMPANION_CROSS_SHARD` if `weight_map` shows a cross-shard companion without fetcher)
      - 3-D `[E, out, in]` MoE expert tensors sliced one expert at a time (`<name>.expert_{e}`)
      - 0-D scalar tensors normalized to shape `(1,)`
    """
    eff_resolver = cross_shard_resolver
    if eff_resolver is None and weight_map:
        eff_resolver = CrossShardScaleResolver(weight_map, shard_fetcher=None)

    # Validate O_NOFOLLOW regular file & size cap before opening
    fd_chk, file_size = _safe_open_regular_fd(st_path, max_bytes=MAX_SAFETENSORS_SHARD_BYTES)
    try:
        require(file_size >= 8, "ST_TRUNCATED", f"{st_path.name} < 8 bytes")
        (hdr_len,) = struct.unpack("<Q", os.pread(fd_chk, 8, 0))
        require(0 < hdr_len <= file_size - 8 and hdr_len <= 64 * MIB, "ST_BAD_HDR", f"bad header len {hdr_len}")
        hdr = load_json_strict_bytes(os.pread(fd_chk, hdr_len, 8))
        require(isinstance(hdr, dict), "ST_BAD_HDR", "safetensors header must be dict")
        data_base = 8 + hdr_len
    finally:
        os.close(fd_chk)

    all_keys = sorted(k for k in hdr.keys() if k != "__metadata__")
    target_set = set(allowed_names) if allowed_names is not None else set(all_keys)
    keys_in_shard = [k for k in all_keys if k in target_set]
    if observed_dtypes is not None:
        for k_obs in keys_in_shard:
            if isinstance(hdr.get(k_obs), Mapping) and "dtype" in hdr[k_obs]:
                observed_dtypes[k_obs] = str(hdr[k_obs]["dtype"])
    key_set = set(all_keys)
    global_key_set = set(eff_resolver.weight_map.keys()) | key_set if eff_resolver is not None else key_set

    # Prefetch any unconsumed cross-shard companion scale keys living in THIS shard for later shards
    deferred_in_this_shard: set[str] = set()
    if eff_resolver is not None:
        deferred_in_this_shard = {k for k in keys_in_shard if k in eff_resolver.deferred_cross_shard_aux}
        to_prefetch = [
            k for k in keys_in_shard
            if k in deferred_in_this_shard
            and k not in eff_resolver.consumed_cross_shard_aux
            and k not in eff_resolver.prefetched_raw
        ]
        if to_prefetch:
            prefetched_map = _read_safetensors_subset_raw(st_path, to_prefetch)
            for pk, (pm, praw) in prefetched_map.items():
                eff_resolver.cache_prefetched(pk, pm, praw)

    # Discover and fetch any companion scales living in OTHER shards for weights in THIS shard
    ext_needed: list[str] = []
    ext_needed_set: set[str] = set()
    if eff_resolver is not None:
        for k in keys_in_shard:
            if k.startswith(_STRIP_PREFIXES) or k in deferred_in_this_shard:
                continue
            dt = str(hdr[k]["dtype"])
            cands: list[str] = []
            if dt == "F8_E4M3":
                cands = [f"{k}_scale_inv", f"{k}_scale"]
            elif dt == "U8":
                if k.endswith("_blocks"):
                    cands.append(k[:-7] + "_scales")
                cands.extend([f"{k}_scale", f"{k}_outer_scale_denominator", f"{k}_amax", f"{k}_scale_2"])
            for ck in cands:
                if ck not in key_set and ck in eff_resolver.weight_map and ck not in ext_needed_set:
                    ext_needed.append(ck)
                    ext_needed_set.add(ck)

    ext_loaded: dict[str, tuple[dict[str, Any], bytes]] = (
        eff_resolver.fetch_companions(ext_needed) if (eff_resolver is not None and ext_needed) else {}
    )
    ext_hdr: dict[str, dict[str, Any]] = {k: v[0] for k, v in ext_loaded.items()}
    avail_keys = key_set | set(ext_hdr.keys())

    def _meta_of(k: str) -> Mapping[str, Any]:
        return hdr[k] if k in hdr else ext_hdr[k]

    # Identify companion scale tensors consumed by F8_E4M3 / MXFP8 / MXFP4 / NVFP4 weights (same-shard + cross-shard)
    consumed_aux: set[str] = set()
    consumed_ext_aux: set[str] = set()

    def _mark_aux(ak: str) -> None:
        consumed_aux.add(ak)
        if ak in ext_hdr:
            consumed_ext_aux.add(ak)

    for k in keys_in_shard:
        if k.startswith(_STRIP_PREFIXES) or k in deferred_in_this_shard:
            continue
        dt = str(hdr[k]["dtype"])
        if dt == "F8_E4M3":
            has_sc_inv = f"{k}_scale_inv" in avail_keys
            has_u8_sc = f"{k}_scale" in avail_keys and str(_meta_of(f"{k}_scale")["dtype"]) == "U8"
            require(
                not (has_sc_inv and has_u8_sc),
                "FP8_AMBIGUOUS_SCALE",
                f"{k} carries both _scale_inv and U8 _scale; refusing ambiguous dual-scale F8 dequantization",
            )
            if has_sc_inv:
                _mark_aux(f"{k}_scale_inv")
            elif has_u8_sc:
                _mark_aux(f"{k}_scale")
        elif dt == "U8" and k.endswith("_blocks"):
            sc_k = k[:-7] + "_scales"
            if sc_k in avail_keys and str(_meta_of(sc_k)["dtype"]) == "U8":
                _mark_aux(sc_k)
        elif dt == "U8" and f"{k}_scale" in avail_keys and str(_meta_of(f"{k}_scale")["dtype"]) == "F8_E4M3":
            _mark_aux(f"{k}_scale")
            has_amax = f"{k}_amax" in avail_keys
            has_sc2 = f"{k}_scale_2" in avail_keys
            require(not (has_amax and has_sc2), "NVFP4_AMBIGUOUS_GLOBAL_SCALE", f"{k} has both _amax and _scale_2")
            if f"{k}_outer_scale_denominator" in avail_keys:
                _mark_aux(f"{k}_outer_scale_denominator")
            if has_amax:
                _mark_aux(f"{k}_amax")
            if has_sc2:
                _mark_aux(f"{k}_scale_2")

    if eff_resolver is not None:
        for ak in consumed_ext_aux:
            eff_resolver.mark_consumed(ak)

    # Fail closed if any weight-scale companion remains unconsumed for a non-stripped weight tensor (repo-wide!)
    for k in keys_in_shard:
        if k in consumed_aux or k in deferred_in_this_shard or k.startswith(_STRIP_PREFIXES):
            continue
        base_k, _ = _find_companion_base(k, global_key_set)
        if base_k is not None and not base_k.startswith(_STRIP_PREFIXES):
            raise SiliVerticalError(
                "UNCONSUMED_WEIGHT_SCALE",
                f"unrecognized/unconsumed weight scale companion {k!r} for base tensor {base_k!r}",
            )

    use_torch = _can_use_torch_safetensors(prefer_torch)

    if use_torch:
        import torch
        from safetensors import safe_open

        fp8_lut_cpu = torch.tensor([0.0 if math.isnan(v) else v for v in FP8_E4M3FN_LUT], dtype=torch.float32)
        ext_torch: dict[str, Any] = {
            ek: _raw_bytes_to_torch_tensor(em, eraw) for ek, (em, eraw) in ext_loaded.items()
        }

        def _load_f8_as_f32(t_raw: Any, sc_tensor: Any | None) -> Any:
            u8 = t_raw.view(torch.uint8)
            require(bool(((u8 & 0x7F) != 0x7F).all().item()), "FP8_NAN_SCALE", "F8_E4M3 NaN byte rejected")
            val = fp8_lut_cpu[u8.to(torch.int64)]
            if sc_tensor is not None:
                sc_f = sc_tensor.to(torch.float32)
                require(bool(torch.isfinite(sc_f).all().item()), "WEIGHT_NONFINITE", "non-finite scale_inv")
                if sc_f.numel() == 1:
                    val = val * sc_f.reshape(())
                elif tuple(sc_f.shape) == tuple(val.shape):
                    val = val * sc_f
                else:
                    require(sc_f.ndim == val.ndim, "FP8_SCALE_SHAPE", f"scale_inv rank {sc_f.ndim} != weight rank {val.ndim}")
                    sc_exp = sc_f
                    for ax in range(val.ndim):
                        vd, sd = int(val.shape[ax]), int(sc_f.shape[ax])
                        require(sd > 0 and (vd % sd) == 0, "FP8_SCALE_SHAPE", f"non-divisible FP8 blockwise scale {tuple(val.shape)} vs {tuple(sc_f.shape)}")
                        if vd != sd:
                            sc_exp = sc_exp.repeat_interleave(vd // sd, dim=ax)
                    val = val * sc_exp
            require(bool(torch.isfinite(val).all().item()), "WEIGHT_NONFINITE", "FP8 dequant non-finite")
            return val

        def _load_f8_rows_torch(sl_w_obj: Any, sc_tensor: Any | None, full_rows: int, ranges: Sequence[tuple[int, int]]) -> Any:
            parts = []
            if sc_tensor is None or sc_tensor.numel() == 1 or sc_tensor.ndim == 0 or int(sc_tensor.shape[0]) == 1:
                for r0, r1 in ranges:
                    parts.append(_load_f8_as_f32(sl_w_obj[r0:r1], sc_tensor))
            else:
                sd0 = int(sc_tensor.shape[0])
                require(sd0 > 0 and (full_rows % sd0) == 0, "FP8_SCALE_SHAPE", f"non-divisible FP8 row scale {full_rows} vs {sd0}")
                blk_r = full_rows // sd0
                for r0, r1 in ranges:
                    r_idx = torch.arange(r0, r1, dtype=torch.int64) // blk_r
                    parts.append(_load_f8_as_f32(sl_w_obj[r0:r1], sc_tensor[r_idx]))
            return torch.cat(parts, dim=0)

        with safe_open(str(st_path), framework="pt", device="cpu") as sf:
            def _get_t(tk: str) -> Any:
                return sf.get_tensor(tk) if tk in hdr else ext_torch[tk]

            def _get_sl(tk: str) -> Any:
                return sf.get_slice(tk) if tk in hdr else ext_torch[tk]

            for name in keys_in_shard:
                if name in consumed_aux or name in deferred_in_this_shard:
                    continue
                meta = hdr[name]
                dtype = str(meta["dtype"])
                shape = tuple(require_exact_int(d, "ST_BAD_SHAPE", f"{name}.shape") for d in meta["shape"])
                for d in shape:
                    require(d > 0, "ST_BAD_SHAPE", f"{name}: non-positive dim")

                if name.startswith(_STRIP_PREFIXES):
                    yield (name, shape if shape else (1,), "stripped", None)
                    continue

                # Case 1: MXFP4 U8 (*_blocks + *_scales)
                if dtype == "U8" and name.endswith("_blocks") and (name[:-7] + "_scales") in avail_keys:
                    sc_name = name[:-7] + "_scales"
                    base_name = name[:-7]
                    sl_b = _get_sl(name)
                    sl_s = _get_sl(sc_name)
                    if len(shape) == 4:
                        for e in range(shape[0]):
                            ename = f"{base_name}.expert_{e}"
                            if only_emit_names is not None and ename not in only_emit_names:
                                continue
                            rr = row_slices_by_name.get(ename) if row_slices_by_name else None
                            if rr:
                                deq = torch.cat([_decode_mxfp4_torch(sl_b[e, r0:r1], sl_s[e, r0:r1]) for r0, r1 in rr], dim=0)
                            else:
                                deq = _decode_mxfp4_torch(sl_b[e], sl_s[e])
                            yield (ename, tuple(int(x) for x in deq.shape), "torch_f32", deq)
                            del deq
                    else:
                        if only_emit_names is not None and base_name not in only_emit_names:
                            continue
                        rr = row_slices_by_name.get(base_name) if row_slices_by_name else None
                        if rr:
                            deq = torch.cat([_decode_mxfp4_torch(sl_b[r0:r1], sl_s[r0:r1]) for r0, r1 in rr], dim=0)
                        else:
                            deq = _decode_mxfp4_torch(_get_t(name), _get_t(sc_name))
                        yield (base_name, tuple(int(x) for x in deq.shape), "torch_f32", deq)
                        del deq
                    continue

                # Case 2: NVFP4 U8 (weight + weight_scale F8_E4M3 + amax/scale_2 + outer_scale_denominator)
                if dtype == "U8" and f"{name}_scale" in avail_keys and str(_meta_of(f"{name}_scale")["dtype"]) == "F8_E4M3":
                    sc_name = f"{name}_scale"
                    od_name = f"{name}_outer_scale_denominator"
                    amax_name = f"{name}_amax"
                    sc2_name = f"{name}_scale_2"
                    has_amax = amax_name in avail_keys
                    has_sc2 = sc2_name in avail_keys
                    if od_name in avail_keys:
                        outer_d = float(_get_t(od_name).to(torch.float32).reshape(-1)[0].item())
                    else:
                        outer_d = 2688.0 if has_amax else 1.0
                    g_mult_t = None
                    if has_amax:
                        g_mult_t = _get_t(amax_name).to(torch.float32).reshape(-1)
                    elif has_sc2:
                        g_mult_t = _get_t(sc2_name).to(torch.float32).reshape(-1)
                    sl_w = _get_sl(name)
                    sl_s = _get_sl(sc_name)
                    if len(shape) == 3:
                        if g_mult_t is not None:
                            require(int(g_mult_t.numel()) in (1, shape[0]), "NVFP4_BAD_SCALE", f"{name}: amax/scale_2 len {int(g_mult_t.numel())} != 1 or {shape[0]}")
                        for e in range(shape[0]):
                            ename = f"{name}.expert_{e}"
                            if only_emit_names is not None and ename not in only_emit_names:
                                continue
                            gm_e = float(g_mult_t[0 if int(g_mult_t.numel()) == 1 else e].item()) if g_mult_t is not None else 1.0
                            rr = row_slices_by_name.get(ename) if row_slices_by_name else None
                            if rr:
                                deq = torch.cat([
                                    _decode_nvfp4_torch(sl_w[e, r0:r1], sl_s[e, r0:r1], outer_denom=outer_d, global_mult=gm_e)
                                    for r0, r1 in rr
                                ], dim=0)
                            else:
                                deq = _decode_nvfp4_torch(sl_w[e], sl_s[e], outer_denom=outer_d, global_mult=gm_e)
                            yield (ename, tuple(int(x) for x in deq.shape), "torch_f32", deq)
                            del deq
                    else:
                        if only_emit_names is not None and name not in only_emit_names:
                            continue
                        gm_0 = float(g_mult_t[0].item()) if g_mult_t is not None else 1.0
                        rr = row_slices_by_name.get(name) if row_slices_by_name else None
                        if rr:
                            deq = torch.cat([
                                _decode_nvfp4_torch(sl_w[r0:r1], sl_s[r0:r1], outer_denom=outer_d, global_mult=gm_0)
                                for r0, r1 in rr
                            ], dim=0)
                        else:
                            deq = _decode_nvfp4_torch(_get_t(name), _get_t(sc_name), outer_denom=outer_d, global_mult=gm_0)
                        yield (name, tuple(int(x) for x in deq.shape), "torch_f32", deq)
                        del deq
                    continue

                # Case 2b: MXFP8 F8_E4M3 + U8 UE8M0 group-32 *_scale
                if dtype == "F8_E4M3" and f"{name}_scale" in avail_keys and str(_meta_of(f"{name}_scale")["dtype"]) == "U8":
                    sc_name = f"{name}_scale"
                    sl_w = _get_sl(name)
                    sl_s = _get_sl(sc_name)
                    if _is_moe_3d_tensor(name, shape, spec):
                        for e in range(shape[0]):
                            ename = f"{name}.expert_{e}"
                            if only_emit_names is not None and ename not in only_emit_names:
                                continue
                            rr = row_slices_by_name.get(ename) if row_slices_by_name else None
                            if rr:
                                deq = torch.cat([_decode_mxfp8_torch(sl_w[e, r0:r1], sl_s[e, r0:r1]) for r0, r1 in rr], dim=0)
                            else:
                                deq = _decode_mxfp8_torch(sl_w[e], sl_s[e])
                            yield (ename, tuple(int(x) for x in deq.shape), "torch_f32", deq)
                            del deq
                    else:
                        if only_emit_names is not None and name not in only_emit_names:
                            continue
                        rr = row_slices_by_name.get(name) if row_slices_by_name else None
                        if rr:
                            deq = torch.cat([_decode_mxfp8_torch(sl_w[r0:r1], sl_s[r0:r1]) for r0, r1 in rr], dim=0)
                            yield (name, tuple(int(x) for x in deq.shape), "torch_f32", deq)
                        else:
                            deq = _decode_mxfp8_torch(_get_t(name), _get_t(sc_name))
                            norm_shape = shape if shape else (1,)
                            yield (name, norm_shape, "torch_f32", deq.reshape(norm_shape))
                        del deq
                    continue

                # Case 3: I64 exact raw
                if dtype == "I64":
                    if only_emit_names is not None and name not in only_emit_names:
                        continue
                    t = sf.get_tensor(name).to(torch.int64)
                    norm_shape = shape if shape else (1,)
                    yield (name, norm_shape, "torch_i64", t.reshape(norm_shape))
                    del t
                    continue

                # Case 4: 3-D MoE expert tensor -> slice one expert at a time!
                if _is_moe_3d_tensor(name, shape, spec) and dtype in ("F32", "F16", "BF16", "F8_E4M3"):
                    sl = sf.get_slice(name)
                    sc_t = _get_t(f"{name}_scale_inv") if (dtype == "F8_E4M3" and f"{name}_scale_inv" in avail_keys) else None
                    for e in range(shape[0]):
                        ename = f"{name}.expert_{e}"
                        if only_emit_names is not None and ename not in only_emit_names:
                            continue
                        rr = row_slices_by_name.get(ename) if row_slices_by_name else None
                        if rr:
                            if dtype == "F8_E4M3":
                                sc_e = sc_t[e] if (sc_t is not None and sc_t.ndim >= 1 and sc_t.shape[0] == shape[0]) else sc_t
                                t_f = torch.cat([
                                    _load_f8_rows_torch(sl[e], sc_e, shape[1], [(r0, r1)]) for r0, r1 in rr
                                ], dim=0)
                            else:
                                t_f = torch.cat([sl[e, r0:r1].to(torch.float32) for r0, r1 in rr], dim=0)
                                require(bool(torch.isfinite(t_f).all().item()), "WEIGHT_NONFINITE", f"{ename} non-finite")
                            yield (ename, tuple(int(x) for x in t_f.shape), "torch_f32", t_f)
                            del t_f
                        else:
                            t_e = sl[e]
                            if dtype == "F8_E4M3":
                                sc_e = sc_t[e] if (sc_t is not None and sc_t.ndim >= 1 and sc_t.shape[0] == shape[0]) else sc_t
                                t_f = _load_f8_as_f32(t_e, sc_e)
                            else:
                                t_f = t_e.to(torch.float32)
                                require(bool(torch.isfinite(t_f).all().item()), "WEIGHT_NONFINITE", f"{ename} non-finite")
                            yield (ename, (shape[1], shape[2]), "torch_f32", t_f)
                            del t_e, t_f
                    continue

                if only_emit_names is not None and name not in only_emit_names:
                    continue
                rr = row_slices_by_name.get(name) if row_slices_by_name else None

                # Case 5: Standard F32 / F16 / BF16 / F8_E4M3 / 0D-1D U8 (2D+ companion-less U8 rejected fail-closed!)
                if dtype in ("F32", "F16", "BF16"):
                    if rr:
                        sl = sf.get_slice(name)
                        t = torch.cat([sl[r0:r1].to(torch.float32) for r0, r1 in rr], dim=0)
                        require(bool(torch.isfinite(t).all().item()), "WEIGHT_NONFINITE", f"{name} contains non-finite weight")
                        yield (name, tuple(int(x) for x in t.shape), "torch_f32", t)
                    else:
                        t = sf.get_tensor(name).to(torch.float32)
                        require(bool(torch.isfinite(t).all().item()), "WEIGHT_NONFINITE", f"{name} contains non-finite weight")
                        norm_shape = shape if shape else (1,)
                        yield (name, norm_shape, "torch_f32", t.reshape(norm_shape))
                    del t
                elif dtype == "F8_E4M3":
                    sc_t = _get_t(f"{name}_scale_inv") if f"{name}_scale_inv" in avail_keys else None
                    if rr:
                        t = _load_f8_rows_torch(sf.get_slice(name), sc_t, shape[0], rr)
                        yield (name, tuple(int(x) for x in t.shape), "torch_f32", t)
                    else:
                        t = _load_f8_as_f32(sf.get_tensor(name), sc_t)
                        norm_shape = shape if shape else (1,)
                        yield (name, norm_shape, "torch_f32", t.reshape(norm_shape))
                    del t
                elif dtype == "U8":
                    require(
                        len(shape) < 2,
                        "UNSCALED_U8_WEIGHT",
                        f"{name}: U8 weight tensor shape {shape} lacks MXFP4/NVFP4 companion scales; refusing raw U8->FP32 cast",
                    )
                    if rr:
                        sl = sf.get_slice(name)
                        t = torch.cat([sl[r0:r1].to(torch.float32) for r0, r1 in rr], dim=0)
                        yield (name, tuple(int(x) for x in t.shape), "torch_f32", t)
                    else:
                        t = sf.get_tensor(name).to(torch.float32)
                        norm_shape = shape if shape else (1,)
                        yield (name, norm_shape, "torch_f32", t.reshape(norm_shape))
                    del t
                else:
                    raise SiliVerticalError("ST_UNSUPPORTED_DTYPE", f"{name}: unsupported dtype {dtype!r}")
        return

    # Pure-stdlib streaming fallback (offset-seeking os.pread; zero whole-file read cap!)
    fd, _ = _safe_open_regular_fd(st_path, max_bytes=MAX_SAFETENSORS_SHARD_BYTES)
    try:
        def _pread_exact(pos: int, want: int, tname: str) -> bytes:
            buf = bytearray()
            rem = want
            cur = pos
            while rem > 0:
                ch = os.pread(fd, min(rem, 16 * MIB), cur)
                require(len(ch) > 0, "ST_TRUNCATED", f"{tname} short read")
                buf.extend(ch)
                cur += len(ch)
                rem -= len(ch)
            return bytes(buf)

        def _tensor_span(tname: str) -> tuple[str, tuple[int, ...], int, int]:
            m = hdr[tname]
            dt = str(m["dtype"])
            sh = tuple(require_exact_int(d, "ST_BAD_SHAPE", f"{tname}.shape") for d in m["shape"])
            for d in sh:
                require(d > 0, "ST_BAD_SHAPE", f"{tname}: non-positive dim")
            s0 = require_exact_int(m["data_offsets"][0], "ST_BAD_OFF", "start")
            s1 = require_exact_int(m["data_offsets"][1], "ST_BAD_OFF", "end")
            require(0 <= s0 <= s1 and data_base + s1 <= file_size, "ST_BOUNDS", f"{tname} OOB")
            return dt, sh, s0, s1

        def _read_slice_raw(tname: str) -> tuple[str, tuple[int, ...], bytes]:
            if tname not in hdr and tname in ext_loaded:
                em, eraw = ext_loaded[tname]
                dt = str(em["dtype"])
                sh = tuple(require_exact_int(d, "ST_BAD_SHAPE", f"{tname}.shape") for d in em["shape"])
                return dt, sh, eraw
            dt, sh, s0, s1 = _tensor_span(tname)
            return dt, sh, _pread_exact(data_base + s0, s1 - s0, tname)

        def _read_subslice_raw(tname: str, rel_off: int, want: int) -> bytes:
            if tname not in hdr and tname in ext_loaded:
                _, eraw = ext_loaded[tname]
                require(0 <= rel_off and rel_off + want <= len(eraw), "ST_BOUNDS", f"{tname} subslice OOB")
                return eraw[rel_off : rel_off + want]
            _, _, s0, s1 = _tensor_span(tname)
            require(0 <= rel_off and rel_off + want <= (s1 - s0), "ST_BOUNDS", f"{tname} subslice OOB")
            return _pread_exact(data_base + s0 + rel_off, want, tname)

        def _decode_raw_to_f32_list(tname: str, dt: str, sh: tuple[int, ...], sl: bytes, scale_inv: float = 1.0) -> list[float]:
            n_el = 1
            for d in sh:
                n_el *= d
            if dt == "F32":
                require(len(sl) == n_el * 4, "ST_LEN", tname)
                vals = list(struct.unpack(f"<{n_el}f", sl))
            elif dt == "F16":
                require(len(sl) == n_el * 2, "ST_LEN", tname)
                vals = list(struct.unpack(f"<{n_el}e", sl))
            elif dt == "BF16":
                require(len(sl) == n_el * 2, "ST_LEN", tname)
                vals = _decode_bf16_bytes(sl)
            elif dt == "F8_E4M3":
                require(len(sl) == n_el, "ST_LEN", tname)
                vals = _decode_fp8_e4m3_bytes(sl, scale_inv=scale_inv)
            elif dt == "U8":
                require(len(sl) == n_el, "ST_LEN", tname)
                vals = [float(b) for b in sl]
            else:
                raise SiliVerticalError("ST_UNSUPPORTED_DTYPE", f"{tname}: unsupported dtype {dt!r}")
            for v in vals:
                require(math.isfinite(v), "WEIGHT_NONFINITE", f"{tname} contains non-finite weight {v!r}")
            return vals

        for name in keys_in_shard:
            if name in consumed_aux or name in deferred_in_this_shard:
                continue
            meta = hdr[name]
            dtype = str(meta["dtype"])
            shape = tuple(require_exact_int(d, "ST_BAD_SHAPE", f"{name}.shape") for d in meta["shape"])
            for d in shape:
                require(d > 0, "ST_BAD_SHAPE", f"{name}: non-positive dim")
            if name.startswith(_STRIP_PREFIXES):
                yield (name, shape if shape else (1,), "stripped", None)
                continue

            if dtype == "U8" and name.endswith("_blocks") and (name[:-7] + "_scales") in avail_keys:
                sc_name = name[:-7] + "_scales"
                base_name = name[:-7]
                if len(shape) == 4:
                    E, M, n_blk, b16 = shape
                    require(b16 == 16, "MXFP4_SHAPE", f"expected last dim 16, got {b16}")
                    _, _, b_s0, b_s1 = _tensor_span(name)
                    eb = M * n_blk * 16
                    es = M * n_blk
                    require((b_s1 - b_s0) == E * eb, "MXFP4_LEN", name)
                    for e in range(E):
                        ename = f"{base_name}.expert_{e}"
                        if only_emit_names is not None and ename not in only_emit_names:
                            continue
                        rr = row_slices_by_name.get(ename) if row_slices_by_name else None
                        if rr:
                            vals = []
                            tot_r = 0
                            rb, rs = n_blk * 16, n_blk
                            for r0, r1 in rr:
                                b_sl = _read_subslice_raw(name, e * eb + r0 * rb, (r1 - r0) * rb)
                                s_sl = _read_subslice_raw(sc_name, e * es + r0 * rs, (r1 - r0) * rs)
                                vals.extend(_decode_mxfp4_u8_stdlib(b_sl, s_sl, r1 - r0, n_blk))
                                tot_r += r1 - r0
                            yield (ename, (tot_r, n_blk * 32), "py_f32", vals)
                        else:
                            b_e = _read_subslice_raw(name, e * eb, eb)
                            s_e = _read_subslice_raw(sc_name, e * es, es)
                            vals = _decode_mxfp4_u8_stdlib(b_e, s_e, M, n_blk)
                            yield (ename, (M, n_blk * 32), "py_f32", vals)
                else:
                    if only_emit_names is not None and base_name not in only_emit_names:
                        continue
                    M, n_blk, b16 = shape
                    require(b16 == 16, "MXFP4_SHAPE", f"expected last dim 16, got {b16}")
                    rr = row_slices_by_name.get(base_name) if row_slices_by_name else None
                    if rr:
                        vals = []
                        tot_r = 0
                        rb, rs = n_blk * 16, n_blk
                        for r0, r1 in rr:
                            b_sl = _read_subslice_raw(name, r0 * rb, (r1 - r0) * rb)
                            s_sl = _read_subslice_raw(sc_name, r0 * rs, (r1 - r0) * rs)
                            vals.extend(_decode_mxfp4_u8_stdlib(b_sl, s_sl, r1 - r0, n_blk))
                            tot_r += r1 - r0
                        yield (base_name, (tot_r, n_blk * 32), "py_f32", vals)
                    else:
                        _, _, b_raw = _read_slice_raw(name)
                        _, _, s_raw = _read_slice_raw(sc_name)
                        vals = _decode_mxfp4_u8_stdlib(b_raw, s_raw, M, n_blk)
                        yield (base_name, (M, n_blk * 32), "py_f32", vals)
                continue

            if dtype == "U8" and f"{name}_scale" in avail_keys and str(_meta_of(f"{name}_scale")["dtype"]) == "F8_E4M3":
                sc_name = f"{name}_scale"
                od_name = f"{name}_outer_scale_denominator"
                amax_name = f"{name}_amax"
                sc2_name = f"{name}_scale_2"
                has_amax = amax_name in avail_keys
                has_sc2 = sc2_name in avail_keys
                if od_name in avail_keys:
                    od_dt, od_sh, od_raw = _read_slice_raw(od_name)
                    outer_d = _decode_raw_to_f32_list(od_name, od_dt, od_sh, od_raw)[0]
                else:
                    outer_d = 2688.0 if has_amax else 1.0
                g_mults: list[float] | None = None
                if has_amax:
                    g_mults = _decode_raw_to_f32_list(amax_name, *_read_slice_raw(amax_name))
                elif has_sc2:
                    g_mults = _decode_raw_to_f32_list(sc2_name, *_read_slice_raw(sc2_name))
                if len(shape) == 3:
                    E, M, k_half = shape
                    if g_mults is not None:
                        require(len(g_mults) in (1, E), "NVFP4_BAD_SCALE", f"{name}: amax/scale_2 len {len(g_mults)} != 1 or {E}")
                    _, _, w_s0, w_s1 = _tensor_span(name)
                    ew = M * k_half
                    es = M * (k_half // 8)
                    require((w_s1 - w_s0) == E * ew, "NVFP4_LEN", name)
                    for e in range(E):
                        ename = f"{name}.expert_{e}"
                        if only_emit_names is not None and ename not in only_emit_names:
                            continue
                        gm_e = g_mults[0 if len(g_mults) == 1 else e] if g_mults is not None else 1.0
                        rr = row_slices_by_name.get(ename) if row_slices_by_name else None
                        if rr:
                            vals = []
                            tot_r = 0
                            rw, rs = k_half, k_half // 8
                            for r0, r1 in rr:
                                w_sl = _read_subslice_raw(name, e * ew + r0 * rw, (r1 - r0) * rw)
                                s_sl = _read_subslice_raw(sc_name, e * es + r0 * rs, (r1 - r0) * rs)
                                vals.extend(_decode_nvfp4_u8_stdlib(w_sl, s_sl, r1 - r0, k_half, outer_d, global_mult=gm_e))
                                tot_r += r1 - r0
                            yield (ename, (tot_r, k_half * 2), "py_f32", vals)
                        else:
                            w_e = _read_subslice_raw(name, e * ew, ew)
                            s_e = _read_subslice_raw(sc_name, e * es, es)
                            vals = _decode_nvfp4_u8_stdlib(w_e, s_e, M, k_half, outer_d, global_mult=gm_e)
                            yield (ename, (M, k_half * 2), "py_f32", vals)
                else:
                    if only_emit_names is not None and name not in only_emit_names:
                        continue
                    M, k_half = shape
                    gm_0 = g_mults[0] if g_mults is not None else 1.0
                    rr = row_slices_by_name.get(name) if row_slices_by_name else None
                    if rr:
                        vals = []
                        tot_r = 0
                        rw, rs = k_half, k_half // 8
                        for r0, r1 in rr:
                            w_sl = _read_subslice_raw(name, r0 * rw, (r1 - r0) * rw)
                            s_sl = _read_subslice_raw(sc_name, r0 * rs, (r1 - r0) * rs)
                            vals.extend(_decode_nvfp4_u8_stdlib(w_sl, s_sl, r1 - r0, k_half, outer_d, global_mult=gm_0))
                            tot_r += r1 - r0
                        yield (name, (tot_r, k_half * 2), "py_f32", vals)
                    else:
                        _, _, w_raw = _read_slice_raw(name)
                        _, _, s_raw = _read_slice_raw(sc_name)
                        vals = _decode_nvfp4_u8_stdlib(w_raw, s_raw, M, k_half, outer_d, global_mult=gm_0)
                        yield (name, (M, k_half * 2), "py_f32", vals)
                continue

            if dtype == "F8_E4M3" and f"{name}_scale" in avail_keys and str(_meta_of(f"{name}_scale")["dtype"]) == "U8":
                sc_name = f"{name}_scale"
                if _is_moe_3d_tensor(name, shape, spec):
                    E, M, K = shape
                    s_meta = _meta_of(sc_name)
                    s_sh = tuple(require_exact_int(d, "ST_BAD_SHAPE", f"{sc_name}.shape") for d in s_meta["shape"])
                    require(len(s_sh) == 3 and s_sh[0] == E and s_sh[1] == M and s_sh[2] * 32 == K, "MXFP8_SCALE_SHAPE", name)
                    _, _, w_s0, w_s1 = _tensor_span(name)
                    ew, es = M * K, M * s_sh[2]
                    require((w_s1 - w_s0) == E * ew, "MXFP8_LEN", name)
                    for e in range(E):
                        ename = f"{name}.expert_{e}"
                        if only_emit_names is not None and ename not in only_emit_names:
                            continue
                        rr = row_slices_by_name.get(ename) if row_slices_by_name else None
                        if rr:
                            vals = []
                            tot_r = 0
                            for r0, r1 in rr:
                                w_sl = _read_subslice_raw(name, e * ew + r0 * K, (r1 - r0) * K)
                                s_sl = _read_subslice_raw(sc_name, e * es + r0 * s_sh[2], (r1 - r0) * s_sh[2])
                                vals.extend(_decode_mxfp8_u8_stdlib(w_sl, s_sl, (r1 - r0, K), (r1 - r0, s_sh[2])))
                                tot_r += r1 - r0
                            yield (ename, (tot_r, K), "py_f32", vals)
                        else:
                            w_e = _read_subslice_raw(name, e * ew, ew)
                            s_e = _read_subslice_raw(sc_name, e * es, es)
                            vals = _decode_mxfp8_u8_stdlib(w_e, s_e, (M, K), (M, s_sh[2]))
                            yield (ename, (M, K), "py_f32", vals)
                else:
                    if only_emit_names is not None and name not in only_emit_names:
                        continue
                    rr = row_slices_by_name.get(name) if row_slices_by_name else None
                    if rr:
                        s_meta = _meta_of(sc_name)
                        s_sh = tuple(require_exact_int(d, "ST_BAD_SHAPE", f"{sc_name}.shape") for d in s_meta["shape"])
                        require(len(s_sh) == len(shape) and s_sh[0] == shape[0], "MXFP8_SCALE_SHAPE", name)
                        rw = 1
                        for d in shape[1:]:
                            rw *= d
                        rs = 1
                        for d in s_sh[1:]:
                            rs *= d
                        vals = []
                        tot_r = 0
                        for r0, r1 in rr:
                            w_sl = _read_subslice_raw(name, r0 * rw, (r1 - r0) * rw)
                            s_sl = _read_subslice_raw(sc_name, r0 * rs, (r1 - r0) * rs)
                            vals.extend(_decode_mxfp8_u8_stdlib(w_sl, s_sl, (r1 - r0, *shape[1:]), (r1 - r0, *s_sh[1:])))
                            tot_r += r1 - r0
                        yield (name, (tot_r, *shape[1:]), "py_f32", vals)
                    else:
                        _, w_sh, w_raw = _read_slice_raw(name)
                        _, s_sh, s_raw = _read_slice_raw(sc_name)
                        vals = _decode_mxfp8_u8_stdlib(w_raw, s_raw, w_sh, s_sh)
                        norm_shape = w_sh if w_sh else (1,)
                        yield (name, norm_shape, "py_f32", vals)
                continue

            if dtype == "I64":
                if only_emit_names is not None and name not in only_emit_names:
                    continue
                _, _, raw_b = _read_slice_raw(name)
                n_el = 1
                for d in shape:
                    n_el *= d
                require(len(raw_b) == n_el * 8, "ST_LEN", name)
                norm_shape = shape if shape else (1,)
                yield (name, norm_shape, "py_i64", raw_b)
                continue

            if dtype == "U8":
                require(
                    len(shape) < 2,
                    "UNSCALED_U8_WEIGHT",
                    f"{name}: U8 weight tensor shape {shape} lacks MXFP4/NVFP4 companion scales; refusing raw U8->FP32 cast",
                )

            # Bounded-RAM per-expert os.pread slicing for 3-D MoE tensors in pure-stdlib fallback
            if _is_moe_3d_tensor(name, shape, spec):
                E, M, K = shape
                item_sz_map = {"F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1}
                require(dtype in item_sz_map, "ST_UNSUPPORTED_DTYPE", f"{name}: unsupported 3-D MoE dtype {dtype!r}")
                _, _, w_s0, w_s1 = _tensor_span(name)
                item_sz = item_sz_map[dtype]
                exp_bytes = M * K * item_sz
                require((w_s1 - w_s0) == E * exp_bytes, "ST_LEN", name)
                has_sc_inv = dtype == "F8_E4M3" and f"{name}_scale_inv" in avail_keys
                sc_vals_3d: list[float] | None = None
                sc_sh_3d: tuple[int, ...] = ()
                if has_sc_inv:
                    sd, sc_sh_3d, sraw = _read_slice_raw(f"{name}_scale_inv")
                    sc_vals_3d = _decode_raw_to_f32_list(f"{name}_scale_inv", sd, sc_sh_3d, sraw)
                    if len(sc_vals_3d) > 1:
                        require(
                            len(sc_sh_3d) == 3 and sc_sh_3d[0] > 0 and (E % sc_sh_3d[0]) == 0,
                            "FP8_SCALE_SHAPE",
                            f"{name}: incompatible 3-D scale_inv shape {sc_sh_3d} for {shape}",
                        )
                for e in range(E):
                    ename = f"{name}.expert_{e}"
                    if only_emit_names is not None and ename not in only_emit_names:
                        continue
                    rr = row_slices_by_name.get(ename) if row_slices_by_name else None
                    if rr:
                        vals_e = []
                        tot_r = 0
                        row_b = K * item_sz
                        for r0, r1 in rr:
                            raw_sl = _read_subslice_raw(name, e * exp_bytes + r0 * row_b, (r1 - r0) * row_b)
                            if has_sc_inv and sc_vals_3d is not None:
                                if len(sc_vals_3d) == 1:
                                    vals_e.extend(_decode_raw_to_f32_list(ename, dtype, (r1 - r0, K), raw_sl, scale_inv=float(sc_vals_3d[0])))
                                else:
                                    e_blk = E // sc_sh_3d[0]
                                    s_idx = e // e_blk
                                    s_stride = sc_sh_3d[1] * sc_sh_3d[2]
                                    vals_e.extend(_expand_fp8_blockwise_scale_stdlib(
                                        raw_sl, (r1 - r0, K),
                                        sc_vals_3d[s_idx * s_stride : (s_idx + 1) * s_stride],
                                        (sc_sh_3d[1], sc_sh_3d[2]),
                                        row_offset=r0, full_rows=M,
                                    ))
                            else:
                                vals_e.extend(_decode_raw_to_f32_list(ename, dtype, (r1 - r0, K), raw_sl, scale_inv=1.0))
                            tot_r += r1 - r0
                        yield (ename, (tot_r, K), "py_f32", vals_e)
                    else:
                        raw_e = _read_subslice_raw(name, e * exp_bytes, exp_bytes)
                        if has_sc_inv and sc_vals_3d is not None:
                            if len(sc_vals_3d) == 1:
                                vals_e = _decode_raw_to_f32_list(ename, dtype, (M, K), raw_e, scale_inv=float(sc_vals_3d[0]))
                            else:
                                e_blk = E // sc_sh_3d[0]
                                s_idx = e // e_blk
                                s_stride = sc_sh_3d[1] * sc_sh_3d[2]
                                vals_e = _expand_fp8_blockwise_scale_stdlib(
                                    raw_e,
                                    (M, K),
                                    sc_vals_3d[s_idx * s_stride : (s_idx + 1) * s_stride],
                                    (sc_sh_3d[1], sc_sh_3d[2]),
                                )
                        else:
                            vals_e = _decode_raw_to_f32_list(ename, dtype, (M, K), raw_e, scale_inv=1.0)
                        yield (ename, (M, K), "py_f32", vals_e)
                continue

            if only_emit_names is not None and name not in only_emit_names:
                continue
            rr = row_slices_by_name.get(name) if row_slices_by_name else None
            if rr:
                item_sz_map = {"F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "U8": 1}
                require(dtype in item_sz_map, "ST_UNSUPPORTED_DTYPE", f"{name}: unsupported dtype {dtype!r}")
                _, _, w_s0, w_s1 = _tensor_span(name)
                row_stride = 1
                for d in shape[1:]:
                    row_stride *= d
                row_bytes = row_stride * item_sz_map[dtype]
                require((w_s1 - w_s0) == shape[0] * row_bytes, "ST_LEN", name)
                has_sc_inv = dtype == "F8_E4M3" and f"{name}_scale_inv" in avail_keys
                sc_vals_r: list[float] | None = None
                sc_sh_r: tuple[int, ...] = ()
                if has_sc_inv:
                    sd, sc_sh_r, sraw = _read_slice_raw(f"{name}_scale_inv")
                    sc_vals_r = _decode_raw_to_f32_list(f"{name}_scale_inv", sd, sc_sh_r, sraw)
                vals = []
                tot_r = 0
                for r0, r1 in rr:
                    sl_part = _read_subslice_raw(name, r0 * row_bytes, (r1 - r0) * row_bytes)
                    part_sh = (r1 - r0, *shape[1:])
                    if has_sc_inv and sc_vals_r is not None:
                        vals.extend(_expand_fp8_blockwise_scale_stdlib(
                            sl_part, part_sh, sc_vals_r, sc_sh_r, row_offset=r0, full_rows=shape[0],
                        ))
                    else:
                        vals.extend(_decode_raw_to_f32_list(name, dtype, part_sh, sl_part, scale_inv=1.0))
                    tot_r += r1 - r0
                yield (name, (tot_r, *shape[1:]), "py_f32", vals)
                continue

            dt_r, sh_r, sl_r = _read_slice_raw(name)
            if dt_r == "F8_E4M3" and f"{name}_scale_inv" in avail_keys:
                sd, ssh, sraw = _read_slice_raw(f"{name}_scale_inv")
                sc_vals = _decode_raw_to_f32_list(f"{name}_scale_inv", sd, ssh, sraw)
                vals = _expand_fp8_blockwise_scale_stdlib(sl_r, sh_r, sc_vals, ssh)
            else:
                vals = _decode_raw_to_f32_list(name, dt_r, sh_r, sl_r, scale_inv=1.0)
            norm_shape = sh_r if sh_r else (1,)
            yield (name, norm_shape, "py_f32", vals)
    finally:
        os.close(fd)


def _select_codec_for_tensor(name: str, shape: tuple[int, ...], spec: ModelFamilySpec, *, is_int64: bool = False) -> str:
    if is_int64:
        return "INT64_RAW"
    if len(shape) != 2:
        return "FP32_RAW"
    k_dim = shape[-1]
    low = name.lower()
    if spec.family_id == FAMILY_IDS["eka1_mla_latent_moe"]:
        if low.endswith("word_embeddings.weight") or "embed_tokens" in low:
            return "MXFP8_G32" if (k_dim % 32) == 0 else "FP32_RAW"
        if low == "output_layer.weight" or low.endswith(".output_layer.weight") or "lm_head" in low:
            return spec.codec_lm_head if (k_dim % 64) == 0 else "FP32_RAW"
        if low.endswith(".mlp.router.weight") or low.endswith(".mlp.gate.weight"):
            return "FP32_RAW"
        if ".mlp.experts." in low:
            req = CODEC_RATES[spec.codec_moe][1]
            return spec.codec_moe if (k_dim % req) == 0 else "FP32_RAW"
        req = CODEC_RATES[spec.codec_sensitive][1]
        return spec.codec_sensitive if (k_dim % req) == 0 else "FP32_RAW"
    if "ple_embedding" in low or "ngram_embedding" in low:
        # Qwen4 20.48B PLE n-gram tables route to 2.125 bpw D4_SHIFT256_H64 (5,440,121,856 B exact, matches sv_gather_ple_d4_cpu)
        return "D4_SHIFT256_H64" if (k_dim % 64) == 0 else "FP32_RAW"
    if "embed_tokens" in low or low.endswith(".embed.weight"):
        return "MXFP8_G32" if (k_dim % 32) == 0 else "FP32_RAW"
    if "lm_head" in low:
        return spec.codec_lm_head if (k_dim % 64) == 0 else "FP32_RAW"
    if ("experts" in low or ".expert_" in low) and spec.is_moe:
        req = CODEC_RATES[spec.codec_moe][1]
        return spec.codec_moe if (k_dim % req) == 0 else "FP32_RAW"
    if any(tok in low for tok in ("mlp.", "gate_proj", "up_proj", "down_proj", "fc1", "fc2")):
        req = CODEC_RATES[spec.codec_mlp][1]
        if (k_dim % req) == 0:
            return spec.codec_mlp
        return "D4_SHIFT256_H64" if (k_dim % 64) == 0 else "FP32_RAW"
    req = CODEC_RATES[spec.codec_sensitive][1]
    if (k_dim % req) == 0:
        return spec.codec_sensitive
    return "D4_SHIFT256_H64" if (k_dim % 64) == 0 else "FP32_RAW"


def _select_placement_for_tensor(name: str, spec: ModelFamilySpec) -> str:
    """Return canonical tensor residency placement ('GPU' or 'CPU') matching budget model."""
    low = name.lower()
    if spec.params_embed_cpu > 0 and (
        "embed_tokens" in low or "word_embeddings" in low or low.endswith(".embed.weight")
    ):
        return "CPU"
    if spec.params_ple_cpu > 0 and ("ple_embedding" in low or "ngram_embedding" in low):
        return "CPU"
    if spec.is_moe and spec.num_experts > 0 and spec.vram_hot_experts < spec.num_experts:
        m_exp = re.search(r"(?:\.experts\.|\.expert_)(\d+)(?:\.|$)", low)
        if m_exp is not None and int(m_exp.group(1)) >= spec.vram_hot_experts:
            return "CPU"
    return "GPU"


_pack_mxfp8_g32_py = pack_mxfp8_g32_py


def _quantize_tensor_bytes(vals: Sequence[float], codec_name: str) -> tuple[int, bytes]:
    if codec_name == "FP32_RAW":
        for v in vals:
            require(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v),
                "WEIGHT_NONFINITE",
                f"FP32_RAW non-finite value {v!r}",
            )
        return CODEC_FP32_RAW, struct.pack(f"<{len(vals)}f", *vals)
    if codec_name == "MXFP8_G32":
        return CODEC_MXFP8_G32, pack_mxfp8_g32_py(vals)
    if codec_name == "D4_SHIFT256_H64":
        chunks = [pack_d4_shift256_h64_py(vals[i : i + 64]) for i in range(0, len(vals), 64)]
        return CODEC_D4_SHIFT256_H64, b"".join(chunks)
    if codec_name == "D4_4D4STAR_H64":
        chunks = [pack_d4_4d4star_h64_py(vals[i : i + 128]) for i in range(0, len(vals), 128)]
        return CODEC_D4_4D4STAR_H64, b"".join(chunks)
    if codec_name == "D4_SHIFT256_H128":
        chunks = [pack_d4_shift256_h128_py(vals[i : i + 128]) for i in range(0, len(vals), 128)]
        return CODEC_D4_SHIFT256_H128, b"".join(chunks)
    if codec_name == "E8_H64":
        chunks = [pack_e8_h64_py(vals[i : i + 64], apply_h64=True) for i in range(0, len(vals), 64)]
        return CODEC_E8_H64, b"".join(chunks)
    raise SiliVerticalError("UNKNOWN_CODEC", f"unsupported codec {codec_name!r}")


def build_v5_routing_fields(spec: ModelFamilySpec) -> dict[str, int]:
    """Single canonical `.slqw v5` routing-metadata builder (unified across all packers)."""
    ssm_kind = (
        SSM_KIND_IDS["mamba2"] if spec.family_id in (FAMILY_IDS["nemotron_h_moe"], FAMILY_IDS["eka1_mla_latent_moe"])
        else (SSM_KIND_IDS["gdn"] if spec.family_id in (FAMILY_IDS["qwen4_moe"], FAMILY_IDS["goedel_gdn_dense"])
              else SSM_KIND_IDS["none"])
    )
    ffn_act = (
        FFN_ACT_IDS["relu2"] if spec.family_id == FAMILY_IDS["nemotron_h_moe"]
        else (FFN_ACT_IDS["gelu_pytorch_tanh"] if spec.family_id in (FAMILY_IDS["gemma4_dense"], FAMILY_IDS["gemma4_moe"])
              else (FFN_ACT_IDS["clamped_swiglu"] if spec.family_id == FAMILY_IDS["gpt_oss_moe"]
                    else FFN_ACT_IDS["silu"]))
    )
    attn_mask = (
        (ATTN_MASK_GLOBAL if spec.n_global_attn_layers > 0 else 0)
        | (ATTN_MASK_SWA if spec.n_swa_layers > 0 else 0)
        | (ATTN_MASK_K_EQ_V if spec.global_k_eq_v else 0)
        | (ATTN_MASK_KBIAS_SINK if spec.family_id == FAMILY_IDS["gpt_oss_moe"] else 0)
        | (ATTN_MASK_NOPE if spec.family_id == FAMILY_IDS["muse_glimmer_dense"] else 0)
        | (ATTN_MASK_MLA if spec.family_id == FAMILY_IDS["eka1_mla_latent_moe"] else 0)
    )
    require((attn_mask & ~ATTN_MASK_VALID) == 0, "SLQW5_BAD_ATTN_MASK", f"invalid attn_mask 0x{attn_mask:x}")
    return {
        "family_id": spec.family_id,
        "attn_mask": attn_mask,
        "ssm_kind": ssm_kind,
        "ffn_act": ffn_act,
        "n_global_attn_layers": spec.n_global_attn_layers,
        "n_ssm_layers": spec.n_ssm_layers,
        "swa_window": spec.swa_window,
        "global_head_dim": spec.global_head_dim,
    }


_v5_routing_fields = build_v5_routing_fields


def scan_dir_release_hygiene(root_dir: Path) -> dict[str, Any]:
    """Fail-closed scan enforcing 0 secrets, 0 host paths, 0 draft markers, and clean model-card prose."""
    binary_exts = {".slqw", ".slqi", ".slgb", ".slhs", ".safetensors", ".bin", ".pt", ".so", ".o"}
    scanned = 0
    for cur_root, dirs, files in os.walk(str(root_dir)):
        dirs[:] = sorted(d for d in dirs if d not in (".git", ".cache", "__pycache__"))
        for fn in sorted(files):
            fp = Path(cur_root) / fn
            if fp.suffix.lower() in binary_exts:
                continue
            raw = _safe_read_regular_bytes(fp, max_bytes=16 * MIB)
            text = raw.decode("utf-8")
            scanned += 1
            m_leak = _RX_LEAK_PATH_OR_SECRET.search(text)
            if m_leak is not None:
                raise SiliVerticalError("RELEASE_HYGIENE_VIOLATION", f"{fn}: leak pattern {m_leak.group(0)!r}")
            m_draft = _RX_DRAFT_MARKER.search(text)
            if m_draft is not None:
                raise SiliVerticalError("RELEASE_HYGIENE_VIOLATION", f"{fn}: draft marker {m_draft.group(0)!r}")
            if fn.lower() == "readme.md":
                m_slop = _RX_GENERIC_MARKETING_SLOP.search(text)
                if m_slop is not None:
                    raise SiliVerticalError("PROSE_HYGIENE_GATE_FAILED", f"{fn}: generic hype phrase {m_slop.group(0)!r}")
    return {"files_scanned": scanned, "leaks": 0, "draft_markers": 0, "prose_hygiene_clean": True}


STAGE2_CODEC_MIN_SQNR_DB: dict[str, float] = {
    "D4_4D4STAR_H64": 6.0,
    "D4_SHIFT256_H128": 8.0,
    "D4_SHIFT256_H64": 8.0,
    "E8_H64": 14.0,
    "E8_PLE_OFFLINE": 14.0,
    "MXFP8_G32": 20.0,
    "FP32_RAW": 60.0,
}


def evaluate_stage2_sqnr_gate(
    sqnr_verify: Mapping[str, Any] | None,
    *,
    codec_histogram: Mapping[str, int] | None = None,
    min_sqnr_floor_db: float | None = None,
    mean_sqnr_floor_db: float | None = None,
    require_upstream_sqnr: bool = True,
) -> dict[str, Any]:
    """Fail-closed Stage-2 SQNR acceptance gate enforcing finite positive per-codec floors & full codec_histogram coverage."""
    if min_sqnr_floor_db is not None:
        if type(min_sqnr_floor_db) is bool or not isinstance(min_sqnr_floor_db, (int, float)) or not math.isfinite(float(min_sqnr_floor_db)) or float(min_sqnr_floor_db) <= 0.0:
            return {
                "status": "FAIL",
                "passed": False,
                "error_code": "STAGE2_BAD_SQNR_FLOOR",
                "reason": f"invalid min_sqnr_floor_db={min_sqnr_floor_db!r} (must be finite > 0)",
            }
    if mean_sqnr_floor_db is not None:
        if type(mean_sqnr_floor_db) is bool or not isinstance(mean_sqnr_floor_db, (int, float)) or not math.isfinite(float(mean_sqnr_floor_db)) or float(mean_sqnr_floor_db) <= 0.0:
            return {
                "status": "FAIL",
                "passed": False,
                "error_code": "STAGE2_BAD_SQNR_FLOOR",
                "reason": f"invalid mean_sqnr_floor_db={mean_sqnr_floor_db!r} (must be finite > 0)",
            }
    if not isinstance(sqnr_verify, Mapping):
        return {
            "status": "FAIL",
            "passed": False,
            "error_code": "STAGE2_SQNR_REQUIRED_FOR_PROMOTION",
            "reason": "missing Stage-2 SQNR verification payload",
        }
    st = str(sqnr_verify.get("status", ""))
    if require_upstream_sqnr and st != "VERIFIED":
        return {
            "status": "FAIL",
            "passed": False,
            "error_code": "STAGE2_SQNR_REQUIRED_FOR_PROMOTION",
            "reason": f"Stage-2 upstream SQNR status is {st!r} (expected 'VERIFIED')",
        }
    eff_hist: Any = codec_histogram if codec_histogram is not None else sqnr_verify.get("codec_histogram")
    required_codecs: set[str] | None = None
    if eff_hist is not None:
        if not isinstance(eff_hist, Mapping) or len(eff_hist) == 0:
            return {
                "status": "FAIL",
                "passed": False,
                "error_code": "STAGE2_SQNR_CODEC_COVERAGE_INCOMPLETE",
                "reason": "Stage-2 archive codec_histogram is empty or malformed",
            }
        required_codecs = set()
        for ck, cv in eff_hist.items():
            if type(cv) is not int or cv < 0:
                return {
                    "status": "FAIL",
                    "passed": False,
                    "error_code": "STAGE2_BAD_SQNR_FLOOR",
                    "reason": f"invalid codec_histogram count for {ck!r}: {cv!r}",
                }
            if cv == 0:
                continue
            cname_h = str(ck)
            if cname_h == "INT64_RAW":
                continue
            if cname_h not in STAGE2_CODEC_MIN_SQNR_DB:
                return {
                    "status": "FAIL",
                    "passed": False,
                    "error_code": "STAGE2_BAD_SQNR_FLOOR",
                    "reason": f"unknown codec {cname_h!r} in archive codec_histogram",
                }
            required_codecs.add(cname_h)
        if not required_codecs:
            return {
                "status": "FAIL",
                "passed": False,
                "error_code": "STAGE2_SQNR_CODEC_COVERAGE_INCOMPLETE",
                "reason": "archive codec_histogram contains 0 SQNR-verifiable non-integer codecs",
            }

    per_tensor = sqnr_verify.get("per_tensor")
    num_checked = sqnr_verify.get("tensors_verified_count")
    if (
        not isinstance(per_tensor, Sequence)
        or isinstance(per_tensor, (str, bytes))
        or len(per_tensor) == 0
        or type(num_checked) is not int
        or num_checked <= 0
        or num_checked != len(per_tensor)
    ):
        return {
            "status": "FAIL",
            "passed": False,
            "error_code": "STAGE2_SQNR_EMPTY",
            "reason": f"Stage-2 SQNR checked 0 tensors (count={num_checked!r}, entries={len(per_tensor) if isinstance(per_tensor, Sequence) else 'invalid'})",
        }

    min_v = sqnr_verify.get("min_sqnr_db")
    mean_v = sqnr_verify.get("mean_sqnr_db")
    if (
        type(min_v) is bool
        or type(mean_v) is bool
        or not isinstance(min_v, (int, float))
        or not isinstance(mean_v, (int, float))
        or not math.isfinite(float(min_v))
        or not math.isfinite(float(mean_v))
    ):
        return {
            "status": "FAIL",
            "passed": False,
            "error_code": "STAGE2_NONFINITE_METRIC",
            "reason": f"non-finite aggregate SQNR metrics: min_sqnr_db={min_v!r}, mean_sqnr_db={mean_v!r}",
        }

    codec_floors: list[float] = []
    failed_tensors: list[dict[str, Any]] = []
    codecs_covered: set[str] = set()
    tensor_sqnrs: list[float] = []
    for ent in per_tensor:
        if not isinstance(ent, Mapping):
            return {
                "status": "FAIL",
                "passed": False,
                "error_code": "STAGE2_NONFINITE_METRIC",
                "reason": "malformed per_tensor SQNR entry",
            }
        cname = str(ent.get("codec", ""))
        if cname not in STAGE2_CODEC_MIN_SQNR_DB:
            return {
                "status": "FAIL",
                "passed": False,
                "error_code": "STAGE2_BAD_SQNR_FLOOR",
                "reason": f"unknown codec {cname!r} in Stage-2 SQNR summary",
            }
        sv = ent.get("sqnr_db")
        if type(sv) is bool or not isinstance(sv, (int, float)) or not math.isfinite(float(sv)):
            return {
                "status": "FAIL",
                "passed": False,
                "error_code": "STAGE2_NONFINITE_METRIC",
                "reason": f"non-finite tensor SQNR for {ent.get('name')!r}: {sv!r}",
            }
        sv_f = float(sv)
        c_floor = STAGE2_CODEC_MIN_SQNR_DB[cname]
        eff_t_floor = max(c_floor, float(min_sqnr_floor_db)) if min_sqnr_floor_db is not None else c_floor
        codec_floors.append(eff_t_floor)
        codecs_covered.add(cname)
        tensor_sqnrs.append(sv_f)
        if sv_f <= 0.0 or sv_f < eff_t_floor:
            failed_tensors.append({
                "name": str(ent.get("name", "")),
                "codec": cname,
                "sqnr_db": round(sv_f, 4),
                "required_floor_db": round(eff_t_floor, 4),
            })

    eff_min_floor = max(min(codec_floors), float(min_sqnr_floor_db)) if min_sqnr_floor_db is not None else min(codec_floors)
    eff_mean_floor = max(sum(codec_floors) / float(len(codec_floors)), float(mean_sqnr_floor_db)) if mean_sqnr_floor_db is not None else (sum(codec_floors) / float(len(codec_floors)))
    actual_min = min(float(min_v), min(tensor_sqnrs))
    actual_mean = min(float(mean_v), sum(tensor_sqnrs) / float(len(tensor_sqnrs)))
    missing_codecs = sorted(required_codecs - codecs_covered) if required_codecs is not None else []
    req_codecs_list = sorted(required_codecs) if required_codecs is not None else sorted(codecs_covered)

    if failed_tensors or actual_min <= 0.0 or actual_mean <= 0.0 or actual_min < eff_min_floor or actual_mean < eff_mean_floor:
        return {
            "status": "FAIL",
            "passed": False,
            "error_code": "STAGE2_SQNR_BELOW_THRESHOLD",
            "min_sqnr_db": round(actual_min, 4),
            "mean_sqnr_db": round(actual_mean, 4),
            "min_sqnr_floor_db": round(eff_min_floor, 4),
            "mean_sqnr_floor_db": round(eff_mean_floor, 4),
            "tensors_checked": num_checked,
            "required_codecs": req_codecs_list,
            "codecs_covered": sorted(codecs_covered),
            "missing_codecs": missing_codecs,
            "failed_tensors": failed_tensors,
            "reason": (
                f"Stage-2 SQNR below calibrated positive floor: min_sqnr_db={actual_min:.4f} "
                f"(floor >= {eff_min_floor:.2f} dB), mean_sqnr_db={actual_mean:.4f} "
                f"(floor >= {eff_mean_floor:.2f} dB), failed_tensors={len(failed_tensors)}"
            ),
        }

    if missing_codecs:
        return {
            "status": "FAIL",
            "passed": False,
            "error_code": "STAGE2_SQNR_CODEC_COVERAGE_INCOMPLETE",
            "min_sqnr_db": round(actual_min, 4),
            "mean_sqnr_db": round(actual_mean, 4),
            "min_sqnr_floor_db": round(eff_min_floor, 4),
            "mean_sqnr_floor_db": round(eff_mean_floor, 4),
            "tensors_checked": num_checked,
            "required_codecs": req_codecs_list,
            "codecs_covered": sorted(codecs_covered),
            "missing_codecs": missing_codecs,
            "failed_tensors": [],
            "reason": (
                f"Stage-2 SQNR missing active codec(s) from archive codec_histogram: "
                f"missing={missing_codecs}, covered={sorted(codecs_covered)}"
            ),
        }

    return {
        "status": "PASS",
        "passed": True,
        "error_code": None,
        "min_sqnr_db": round(actual_min, 4),
        "mean_sqnr_db": round(actual_mean, 4),
        "min_sqnr_floor_db": round(eff_min_floor, 4),
        "mean_sqnr_floor_db": round(eff_mean_floor, 4),
        "tensors_checked": num_checked,
        "required_codecs": req_codecs_list,
        "codecs_covered": sorted(codecs_covered),
        "missing_codecs": [],
        "failed_tensors": [],
    }


def render_hf_model_card(
    spec: ModelFamilySpec,
    *,
    namespace: str,
    repo_name: str,
    archive_filename: str,
    archive_sha256: str,
    archive_bytes: int,
    nvml_receipt: Mapping[str, Any],
    stage2_verified: bool = False,
    stage2_sqnr_summary: Mapping[str, Any] | None = None,
    codec_histogram: Mapping[str, int] | None = None,
) -> str:
    """Render a public Hugging Face model card with truthful conditional Stage-1/Stage-2 verification scope."""
    has_planned_stage2 = spec.hf_job_stage2_flavor is not None and spec.hf_job_stage2_hours_num > 0
    if stage2_verified:
        sqnr_gate = evaluate_stage2_sqnr_gate(
            stage2_sqnr_summary,
            codec_histogram=codec_histogram,
            require_upstream_sqnr=True,
        )
        require(
            sqnr_gate["status"] == "PASS",
            "CARD_UNVERIFIED_STAGE2_CLAIM",
            f"refusing Stage-2 verified model card without passing SQNR gate: {sqnr_gate.get('reason')}",
        )
        verification_scope_md = (
            f"Stage-1 packing and Stage-2 standalone verification checked `.slqw v5` header routing metadata, "
            f"payload CRC-32, `SHA256SUMS` file parity, and zero-shot dequantization SQNR against pinned upstream "
            f"weights ({sqnr_gate['tensors_checked']} tensors verified; min SQNR `{sqnr_gate['min_sqnr_db']:.2f} dB`, "
            f"mean SQNR `{sqnr_gate['mean_sqnr_db']:.2f} dB`, calibrated floor `>= {sqnr_gate['min_sqnr_floor_db']:.1f} dB`). "
            f"Full-model causal LM perplexity (NLL/PPL) and `K=1` LoRA recovery are `NOT_RUN_IN_STAGE2` and deferred "
            f"to dedicated full-model evaluation."
        )
    elif has_planned_stage2:
        verification_scope_md = (
            "Stage-1 packing verified `.slqw v5` header routing metadata, payload CRC-32, and `SHA256SUMS` file parity "
            "during archive assembly. `Stage-2 standalone verify: PENDING_STAGE2` (upstream zero-shot dequantization SQNR "
            "has not run yet for this Stage-1 staging upload). Full-model causal LM perplexity (NLL/PPL) and `K=1` LoRA "
            "recovery are `NOT_RUN_IN_STAGE1` and deferred to dedicated full-model evaluation."
        )
    else:
        verification_scope_md = (
            "Stage-1 packing verified `.slqw v5` header routing metadata, payload CRC-32, and `SHA256SUMS` file parity "
            "during archive assembly. `Stage-2 standalone verify: NOT_RUN` (no standalone Stage-2 upstream SQNR "
            "verification job is scheduled for this archive). Full-model causal LM perplexity (NLL/PPL) and `K=1` LoRA "
            "recovery are `NOT_RUN_IN_STAGE1` and deferred to dedicated full-model evaluation."
        )

    lic_lines = [f"license: {spec.license}"]
    if spec.license_name:
        lic_lines.append(f"license_name: {spec.license_name}")
    lic_lines.append(f"license_link: https://huggingface.co/{spec.repo_id}/blob/{spec.pinned_sha}/LICENSE")
    fm = "\n".join([
        "---",
        *lic_lines,
        "base_model:",
        f"- {spec.repo_id}",
        "library_name: custom-cuda",
        "pipeline_tag: text-generation",
        "tags:",
        "- sili-vertical",
        "- slqw-v5",
        "- quantized",
        "- 8gb-vram",
        "---",
    ])
    full_repo = f"{namespace}/{repo_name}"
    pwr = nvml_receipt.get("nvml_avg_power_w")
    jpt = nvml_receipt.get("energy_j_per_tok")
    tpj = nvml_receipt.get("energy_tok_per_j")
    ewh = nvml_receipt.get("energy_wh_run")
    fmt_val = lambda v, u: f"{v} {u}" if v is not None else "Not recorded (NVML telemetry absent)"

    body = f"""{fm}

# {spec.family_name} (`.slqw v5`)

This repository packages `{spec.repo_id}` (pinned commit `{spec.pinned_sha}`) into a single `.slqw v5` container built for 8 GiB Ampere GPUs and 31 GiB host memory. {spec.notes}

## Archive Specification

| Field | Value |
| --- | --- |
| Base model | `{spec.repo_id}` (`{spec.pinned_sha}`) |
| Archive file | `{archive_filename}` (`{archive_bytes:,} B`) |
| Archive SHA-256 | `{archive_sha256}` |
| Layers / Hidden / Vocab | `{spec.num_layers}` / `{spec.hidden_size}` / `{spec.vocab_size}` |
| Quantization codecs (Sens / MLP / MoE / LM head) | `{spec.codec_sensitive}` / `{spec.codec_mlp}` / `{spec.codec_moe}` / `{spec.codec_lm_head}` |
| Target context / KV mode | `{spec.target_ctx_tokens}` tokens / `{spec.kv_mode}` |
| Inherited license | `{spec.license}`{f" (`{spec.license_name}`)" if spec.license_name else ""} |

## Getting Started

Pull the complete repository so `config.json`, checksums, and upstream license notice stay alongside the binary archive:

```bash
hf download {full_repo} --local-dir ./{repo_name}
sha256sum -c ./{repo_name}/SHA256SUMS
```

## Energy Efficiency & Power Profile

**Provisional Uncontrolled Telemetry (Not a Controlled Efficiency Claim).**

- Average GPU power: {fmt_val(pwr, "W")}
- Energy per token: {fmt_val(jpt, "J/tok")}
- Tokens per joule: {fmt_val(tpj, "tok/J")}
- Run energy: {fmt_val(ewh, "Wh")}
- Status: `{nvml_receipt.get("energy_power_status", "UNCONTROLLED_LAPTOP_NOT_CLAIMED")}`

> {ENERGY_DISCLAIMER_VERBATIM}

## Verification & Evaluation Scope

{verification_scope_md}

## Scope & Limitations

Weight quantization compresses parameter precision to fit an 8 GiB VRAM ceiling; downstream perplexity and task accuracy depend on the prompt distribution and remain subject to the upstream base model license in `NOTICE_UPSTREAM_LICENSE.txt`.
"""
    return body


def validate_lora_sidecar_contract(
    target_names: Sequence[str],
    manifest_tensors: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate LoRA sidecar targets match Slqw4NativeRuntime._load_lora_sidecar + _linear_packed exclusively."""
    by_name = {str(e["name"]): e for e in manifest_tensors}
    checked: list[dict[str, Any]] = []
    for target in target_names:
        require(target in by_name, "LORA_UNKNOWN_TARGET", f"LoRA target {target!r} not present in .slqw manifest")
        low_t = target.lower()
        require(
            not (
                low_t == "lm_head.weight"
                or low_t.endswith(".lm_head.weight")
                or low_t == "output_layer.weight"
                or low_t.endswith(".output_layer.weight")
                or low_t.endswith("embed_tokens.weight")
                or low_t.endswith("word_embeddings.weight")
                or low_t.endswith(".embed.weight")
                or "ple_embedding" in low_t
                or "ngram_embedding" in low_t
            ),
            "LORA_UNSUPPORTED_TARGET",
            f"LoRA target {target!r} is not routed through Slqw4NativeRuntime._linear_packed",
        )
        sh = [int(d) for d in by_name[target].get("shape", [])]
        require(len(sh) == 2 and sh[0] > 0 and sh[1] > 0, "LORA_NON_2D", f"LoRA target {target!r} shape {sh} is not 2-D")
        checked.append({
            "target": target,
            "shape": sh,
            "keys": [f"{target}.lora_A", f"{target}.lora_B", f"{target}.lora_scale"],
        })
    return {"status": "PASS", "targets_validated": len(checked), "targets": checked}


def compute_nvml_energy_fields(
    *,
    avg_power_w: float | None,
    elapsed_s: float,
    tokens_processed: int,
    temp_c: int | None = None,
    throttle_mask: str = "0x0",
    status_tag: str = "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
) -> dict[str, Any]:
    """Compute exact energy fields without fabricating missing NVML measurements."""
    if avg_power_w is None or not math.isfinite(avg_power_w) or avg_power_w <= 0.0 or elapsed_s <= 0.0:
        return {
            "nvml_avg_power_w": None,
            "energy_j_per_tok": None,
            "energy_tok_per_j": None,
            "energy_wh_run": None,
            "gpu_temp_c": temp_c,
            "throttle_mask": throttle_mask,
            "energy_power_status": status_tag,
            "energy_disclaimer": ENERGY_DISCLAIMER_VERBATIM,
        }
    total_j = avg_power_w * elapsed_s
    wh_run = total_j / 3600.0
    j_per_tok = (total_j / tokens_processed) if tokens_processed > 0 else None
    tok_per_j = (tokens_processed / total_j) if (tokens_processed > 0 and total_j > 0.0) else None
    return {
        "nvml_avg_power_w": round(avg_power_w, 3),
        "energy_j_per_tok": round(j_per_tok, 6) if j_per_tok is not None else None,
        "energy_tok_per_j": round(tok_per_j, 6) if tok_per_j is not None else None,
        "energy_wh_run": round(wh_run, 6),
        "gpu_temp_c": temp_c,
        "throttle_mask": throttle_mask,
        "energy_power_status": status_tag,
        "energy_disclaimer": ENERGY_DISCLAIMER_VERBATIM,
    }


def _collect_nvml_snapshot(nvml_provider: Any | None, *, started: bool = False) -> tuple[float | None, int | None, str]:
    if nvml_provider is None:
        return None, None, "0x0"
    if started and hasattr(nvml_provider, "stop_sampling"):
        if hasattr(nvml_provider, "sample_once"):
            nvml_provider.sample_once()
        summary = nvml_provider.stop_sampling()
        pwr = summary.get("nvml_avg_power_w")
        return (float(pwr) if pwr and float(pwr) > 0 else None,
                summary.get("gpu_temp_c"),
                str(summary.get("throttle_mask", "0x0")))
    if hasattr(nvml_provider, "sample_once"):
        smp = nvml_provider.sample_once()
        if smp is not None:
            pwr = getattr(smp, "power_w", None)
            temp_c = getattr(smp, "temp_c", None)
            thr = getattr(smp, "throttle_mask", getattr(smp, "throttle_reasons", 0))
            return (float(pwr) if pwr is not None and float(pwr) > 0 else None,
                    int(temp_c) if temp_c is not None else None,
                    hex(int(thr)))
    return None, None, "0x0"


def _resolve_hub_client(hub_client: Any | None, eff_env: Mapping[str, str]) -> Any:
    if hub_client is not None:
        return hub_client
    token = str(eff_env.get("HF_TOKEN", "")).strip()
    require(bool(token), "MISSING_HF_TOKEN", "HF_TOKEN secret is required for Hub staging/upload")
    from huggingface_hub import HfApi

    return HfApi(token=token)


def _write_safetensors_stdlib(tensors: Mapping[str, tuple[tuple[int, ...], Sequence[float]]], out_path: Path) -> tuple[str, int]:
    """Write F32 tensors into a standard `.safetensors` file atomically (0 external deps)."""
    header: dict[str, Any] = {}
    body = bytearray()
    for name in sorted(tensors.keys()):
        shape, vals = tensors[name]
        raw = struct.pack(f"<{len(vals)}f", *(float(v) for v in vals))
        start = len(body)
        body.extend(raw)
        header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [start, len(body)]}
    hdr_b = canonical_json_bytes(header)
    blob = struct.pack("<Q", len(hdr_b)) + hdr_b + bytes(body)
    _safe_atomic_write_bytes(out_path, blob)
    return hashlib.sha256(blob).hexdigest(), len(blob)


MAX_STDLIB_DEQUANT_ELEMS = 4 * 1024 * 1024  # 4M elems cap prevents multi-GiB Python list allocation


def _codec_group_layout(cid: int) -> tuple[int, int]:
    """Return `(group_elems, group_bytes)` for a `.slqw v5` codec_id."""
    if cid == CODEC_FP32_RAW:
        return (1, 4)
    if cid == CODEC_INT64_RAW:
        return (1, 8)
    if cid == CODEC_MXFP8_G32:
        return (32, 33)
    if cid == CODEC_D4_SHIFT256_H64:
        return (64, 17)
    if cid == CODEC_D4_SHIFT256_H128:
        return (128, 33)
    if cid == CODEC_D4_4D4STAR_H64:
        return (128, 25)
    if cid in (CODEC_E8_H64, CODEC_E8_PLE_OFFLINE):
        return (64, 33)
    raise SiliVerticalError("UNKNOWN_CODEC", f"unsupported codec_id={cid}")


def _compute_sqnr_slice_plan(
    shape: Sequence[int],
    cid: int,
    *,
    max_elems: int = 4_000_000,
    target_sample_elems: int = 262_144,
) -> list[tuple[int, int]] | None:
    """Return `None` for full verification (`numel <= max_elems`), or sorted disjoint first/middle/last row slices (`<= 1M` elems) for `>4M` tensors."""
    sh = tuple(int(d) for d in shape)
    require(len(sh) >= 1 and all(d > 0 for d in sh), "STAGE2_MANIFEST_MISMATCH", f"invalid shape {sh}")
    n_el = 1
    for d in sh:
        n_el *= d
    if n_el <= max_elems:
        return None
    grp_w, _ = _codec_group_layout(cid)
    rows = sh[0]
    row_stride = n_el // rows
    row_align = grp_w // math.gcd(row_stride, grp_w)
    require((rows % row_align) == 0, "STAGE2_MANIFEST_NBYTES_MISMATCH", f"shape {sh} misaligned with codec group {grp_w}")
    budget_elems = min(int(target_sample_elems), 1_000_000, int(max_elems))
    budget_rows = ((budget_elems // row_stride) // row_align) * row_align
    if budget_rows < row_align:
        require(row_align * row_stride <= max_elems, "STAGE2_SLICE_TOO_WIDE", f"single aligned row {row_align * row_stride} > {max_elems}")
        budget_rows = min(rows, row_align)
    if budget_rows >= rows:
        return [(0, rows)]
    raw_win: list[tuple[int, int]]
    if budget_rows >= 3 * row_align:
        n_first = ((budget_rows // 3) // row_align) * row_align
        n_last = n_first
        n_mid = ((budget_rows - n_first - n_last) // row_align) * row_align
        last_start = rows - n_last
        mid_start = (((rows - n_mid) // 2) // row_align) * row_align
        mid_start = max(n_first, min(mid_start, last_start - n_mid))
        raw_win = [(0, n_first), (mid_start, mid_start + n_mid), (last_start, rows)]
    elif budget_rows >= 2 * row_align:
        n_first = ((budget_rows // 2) // row_align) * row_align
        n_last = ((budget_rows - n_first) // row_align) * row_align
        raw_win = [(0, n_first), (rows - n_last, rows)]
    else:
        raw_win = [(0, budget_rows)]
    merged: list[tuple[int, int]] = []
    for a, b in raw_win:
        if a >= b:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    require(len(merged) > 0, "STAGE2_SLICE_EMPTY", f"empty slice plan for shape={sh}")
    return merged


def _dequant_slqw_entry_from_fd(
    fd: int,
    p_off: int,
    entry: Mapping[str, Any],
    *,
    row_ranges: Sequence[tuple[int, int]] | None = None,
) -> tuple[tuple[int, ...], list[float]]:
    """Stdlib `.slqw` tensor dequantizer supporting exact `os.pread` strided row slices for `>4M` tensors."""
    off = int(entry["offset"])
    nb = int(entry["nbytes"])
    cid = int(entry["codec_id"])
    shape = tuple(int(d) for d in entry["shape"])
    n_el = 1
    for d in shape:
        n_el *= d
    grp_w, grp_b = _codec_group_layout(cid)
    row_stride = n_el // shape[0]

    def _pread_exact_slqw(rel_off: int, count: int) -> bytes:
        require(0 <= rel_off and rel_off + count <= nb, "SLQW_TRUNC", f"OOB read for {entry['name']}")
        out_b = bytearray()
        pos = p_off + off + rel_off
        rem = count
        while rem > 0:
            ch = os.pread(fd, min(rem, 16 * MIB), pos)
            require(len(ch) > 0, "SLQW_TRUNC", f"short read for {entry['name']}")
            out_b.extend(ch)
            pos += len(ch)
            rem -= len(ch)
        return bytes(out_b)

    if row_ranges is None:
        require(
            n_el <= MAX_STDLIB_DEQUANT_ELEMS,
            "STAGE2_TORCH_REQUIRED",
            f"{entry['name']} has {n_el} elems (> {MAX_STDLIB_DEQUANT_ELEMS}); PyTorch vectorized dequant required",
        )
        eff_ranges: list[tuple[int, int]] = [(0, shape[0])]
        out_shape = shape
        target_el = n_el
    else:
        eff_ranges = [(int(r0), int(r1)) for r0, r1 in row_ranges]
        tot_rows = 0
        for r0, r1 in eff_ranges:
            require(0 <= r0 < r1 <= shape[0], "STAGE2_BAD_SLICE", f"{entry['name']}: bad row range {(r0, r1)} for rows={shape[0]}")
            require(((r0 * row_stride) % grp_w) == 0 and (((r1 - r0) * row_stride) % grp_w) == 0,
                    "STAGE2_BAD_SLICE", f"{entry['name']}: unaligned slice {(r0, r1)} for grp_w={grp_w}")
            tot_rows += r1 - r0
        out_shape = (tot_rows, *shape[1:])
        target_el = tot_rows * row_stride
        require(target_el <= MAX_STDLIB_DEQUANT_ELEMS, "STAGE2_TORCH_REQUIRED", f"{entry['name']}: slice {target_el} > {MAX_STDLIB_DEQUANT_ELEMS}")

    vals: list[float] = []
    for r0, r1 in eff_ranges:
        g0 = (r0 * row_stride) // grp_w
        g1 = (r1 * row_stride) // grp_w
        ng = g1 - g0
        buf = _pread_exact_slqw(g0 * grp_b, ng * grp_b)
        if cid == CODEC_FP32_RAW:
            vals.extend(struct.unpack(f"<{ng}f", buf))
        elif cid == CODEC_INT64_RAW:
            vals.extend(float(v) for v in struct.unpack(f"<{ng}q", buf))
        elif cid == CODEC_MXFP8_G32:
            vals.extend(unpack_mxfp8_g32_py(buf))
        elif cid == CODEC_D4_SHIFT256_H64:
            for g in range(ng):
                vals.extend(unpack_d4_shift256_h64_py(buf[g * 17 : (g + 1) * 17]))
        elif cid == CODEC_D4_4D4STAR_H64:
            for g in range(ng):
                vals.extend(unpack_d4_4d4star_h64_py(buf[g * 25 : (g + 1) * 25]))
        elif cid == CODEC_D4_SHIFT256_H128:
            for g in range(ng):
                vals.extend(unpack_d4_shift256_h128_py(buf[g * 33 : (g + 1) * 33]))
        elif cid in (CODEC_E8_H64, CODEC_E8_PLE_OFFLINE):
            for g in range(ng):
                vals.extend(unpack_e8_h64_py(buf[g * 33 : (g + 1) * 33], apply_h64=(cid == CODEC_E8_H64)))
        else:
            raise SiliVerticalError("UNKNOWN_CODEC", f"unsupported codec_id={cid}")
    return out_shape, vals


def _dequant_slqw_entry_torch_from_fd(
    fd: int,
    p_off: int,
    entry: Mapping[str, Any],
    *,
    device: str = "cpu",
    out_dtype: Any | None = None,
    chunk_groups: int = 32768,
    row_ranges: Sequence[tuple[int, int]] | None = None,
) -> tuple[tuple[int, ...], Any]:
    """Vectorized chunked PyTorch `.slqw` tensor dequantizer directly from fd, supporting bounded row slices."""
    import torch

    off = int(entry["offset"])
    nb = int(entry["nbytes"])
    cid = int(entry["codec_id"])
    shape = tuple(int(d) for d in entry["shape"])
    n_el = 1
    for d in shape:
        n_el *= d
    grp_w, grp_b = _codec_group_layout(cid)
    row_stride = n_el // shape[0]
    dev = torch.device(device)
    dst_dt = torch.float32 if out_dtype is None else out_dtype

    if row_ranges is None:
        eff_ranges: list[tuple[int, int]] = [(0, shape[0])]
        out_shape = shape
        out_el = n_el
    else:
        eff_ranges = [(int(r0), int(r1)) for r0, r1 in row_ranges]
        tot_rows = 0
        for r0, r1 in eff_ranges:
            require(0 <= r0 < r1 <= shape[0], "STAGE2_BAD_SLICE", f"{entry['name']}: bad row range {(r0, r1)} for rows={shape[0]}")
            require(((r0 * row_stride) % grp_w) == 0 and (((r1 - r0) * row_stride) % grp_w) == 0,
                    "STAGE2_BAD_SLICE", f"{entry['name']}: unaligned slice {(r0, r1)} for grp_w={grp_w}")
            tot_rows += r1 - r0
        out_shape = (tot_rows, *shape[1:])
        out_el = tot_rows * row_stride

    def _pread_exact(rel_off: int, count: int) -> bytes:
        require(0 <= rel_off and rel_off + count <= nb, "SLQW_TRUNC", f"OOB read for {entry['name']}")
        out_b = bytearray()
        pos = p_off + off + rel_off
        rem = count
        while rem > 0:
            ch = os.pread(fd, min(rem, 16 * MIB), pos)
            require(len(ch) > 0, "SLQW_TRUNC", f"short read for {entry['name']}")
            out_b.extend(ch)
            pos += len(ch)
            rem -= len(ch)
        return bytes(out_b)

    if cid == CODEC_FP32_RAW:
        require(nb == n_el * 4, "SLQW_TRUNC", str(entry["name"]))
        parts_f: list[Any] = []
        for r0, r1 in eff_ranges:
            el0, el1 = r0 * row_stride, r1 * row_stride
            raw = bytearray(_pread_exact(el0 * 4, (el1 - el0) * 4))
            t_p = torch.frombuffer(raw, dtype=torch.float32).clone().to(device=dev, dtype=dst_dt)
            require(bool(torch.isfinite(t_p).all().item()), "WEIGHT_NONFINITE", str(entry["name"]))
            parts_f.append(t_p)
        t = torch.cat(parts_f, dim=0).reshape(out_shape)
        return out_shape, t
    if cid == CODEC_INT64_RAW:
        require(nb == n_el * 8, "SLQW_TRUNC", str(entry["name"]))
        parts_i: list[Any] = []
        for r0, r1 in eff_ranges:
            el0, el1 = r0 * row_stride, r1 * row_stride
            raw = bytearray(_pread_exact(el0 * 8, (el1 - el0) * 8))
            parts_i.append(torch.frombuffer(raw, dtype=torch.int64).clone().to(device=dev))
        return out_shape, torch.cat(parts_i, dim=0).reshape(out_shape)

    total_grp_full = n_el // grp_w
    require(nb == total_grp_full * grp_b, "SLQW_TRUNC", str(entry["name"]))
    fp8_lut = torch.tensor([0.0 if math.isnan(v) else v for v in FP8_E4M3FN_LUT], dtype=torch.float32, device=dev)
    out_flat = torch.empty((out_el,), dtype=dst_dt, device=dev)
    write_pos = 0

    if cid == CODEC_MXFP8_G32:
        for r0, r1 in eff_ranges:
            g_start, g_end = (r0 * row_stride) // 32, (r1 * row_stride) // 32
            for g0 in range(g_start, g_end, chunk_groups):
                g1 = min(g_end, g0 + chunk_groups)
                ng = g1 - g0
                raw = bytearray(_pread_exact(g0 * 33, ng * 33))
                u8 = torch.frombuffer(raw, dtype=torch.uint8).reshape(ng, 33).to(device=dev)
                sc_b = u8[:, 0]
                w_b = u8[:, 1:]
                require(bool((sc_b != 255).all().item()), "MXFP8_NAN_SCALE", str(entry["name"]))
                require(bool(((w_b & 0x7F) != 0x7F).all().item()), "FP8_NAN_SCALE", str(entry["name"]))
                sc = torch.pow(2.0, sc_b.to(torch.float32) - 127.0).unsqueeze(-1)
                vals = fp8_lut[w_b.to(torch.int64)] * sc
                out_flat[write_pos : write_pos + ng * 32] = vals.reshape(-1).to(dst_dt)
                write_pos += ng * 32
        return out_shape, out_flat.reshape(out_shape)

    if cid in (CODEC_D4_SHIFT256_H64, CODEC_D4_SHIFT256_H128):
        cb = torch.tensor(D4_SHIFT256_LUT, dtype=torch.float32, device=dev)
        for r0, r1 in eff_ranges:
            g_start, g_end = (r0 * row_stride) // grp_w, (r1 * row_stride) // grp_w
            for g0 in range(g_start, g_end, chunk_groups):
                g1 = min(g_end, g0 + chunk_groups)
                ng = g1 - g0
                raw = bytearray(_pread_exact(g0 * grp_b, ng * grp_b))
                u8 = torch.frombuffer(raw, dtype=torch.uint8).reshape(ng, grp_b).to(device=dev)
                sb = u8[:, 0]
                require(bool(((sb & 0x7F) != 0x7F).all().item()), "FP8_NAN_SCALE", str(entry["name"]))
                sc = fp8_lut[sb.to(torch.int64)].unsqueeze(-1)
                rot = cb[u8[:, 1:].to(torch.int64)].reshape(ng, grp_w) * sc
                deq = _fwht_orth_torch(rot.reshape(-1, 64), 64).reshape(-1)
                out_flat[write_pos : write_pos + ng * grp_w] = deq.to(dst_dt)
                write_pos += ng * grp_w
        return out_shape, out_flat.reshape(out_shape)

    if cid == CODEC_D4_4D4STAR_H64:
        cb = torch.tensor(D4_4D4STAR_LUT, dtype=torch.float32, device=dev)
        for r0, r1 in eff_ranges:
            g_start, g_end = (r0 * row_stride) // 128, (r1 * row_stride) // 128
            for g0 in range(g_start, g_end, chunk_groups):
                g1 = min(g_end, g0 + chunk_groups)
                ng = g1 - g0
                raw = bytearray(_pread_exact(g0 * 25, ng * 25))
                u8 = torch.frombuffer(raw, dtype=torch.uint8).reshape(ng, 25).to(device=dev)
                sb = u8[:, 0]
                require(bool(((sb & 0x7F) != 0x7F).all().item()), "FP8_NAN_SCALE", str(entry["name"]))
                sc = fp8_lut[sb.to(torch.int64)].unsqueeze(-1)
                tri = u8[:, 1:].reshape(ng, 8, 3).to(torch.int64)
                b0, b1, b2 = tri[:, :, 0], tri[:, :, 1], tri[:, :, 2]
                c0 = b0 & 0x3F
                c1 = ((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2)
                c2 = ((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4)
                c3 = (b2 >> 2) & 0x3F
                codes = torch.stack((c0, c1, c2, c3), dim=-1).reshape(ng, 32)
                rot = cb[codes].reshape(ng, 128) * sc
                deq = _fwht_orth_torch(rot.reshape(-1, 64), 64).reshape(-1)
                out_flat[write_pos : write_pos + ng * 128] = deq.to(dst_dt)
                write_pos += ng * 128
        return out_shape, out_flat.reshape(out_shape)

    if cid in (CODEC_E8_H64, CODEC_E8_PLE_OFFLINE):
        e8_b_t = torch.tensor(E8_B, dtype=torch.float32, device=dev)
        e8_sh = torch.tensor(E8_SHIFT, dtype=torch.float32, device=dev)
        for r0, r1 in eff_ranges:
            g_start, g_end = (r0 * row_stride) // 64, (r1 * row_stride) // 64
            for g0 in range(g_start, g_end, chunk_groups):
                g1 = min(g_end, g0 + chunk_groups)
                ng = g1 - g0
                raw = bytearray(_pread_exact(g0 * 33, ng * 33))
                u8 = torch.frombuffer(raw, dtype=torch.uint8).reshape(ng, 33).to(device=dev)
                sb = u8[:, 0]
                require(bool(((sb & 0x7F) != 0x7F).all().item()), "FP8_NAN_SCALE", str(entry["name"]))
                sc = fp8_lut[sb.to(torch.int64)].unsqueeze(-1)
                nb_u8 = u8[:, 1:].reshape(ng, 8, 4)
                lo_n = (nb_u8 & 0x0F).to(torch.float32)
                hi_n = ((nb_u8 >> 4) & 0x0F).to(torch.float32)
                z = torch.stack((lo_n, hi_n), dim=-1).reshape(ng, 8, 8)
                x = torch.matmul(z, e8_b_t)
                c = x - 16.0 * _decode_e8_torch((x - e8_sh) / 16.0)
                rot = (c - e8_sh).reshape(ng, 64) * sc
                deq = _fwht_orth_torch(rot, 64).reshape(-1) if cid == CODEC_E8_H64 else rot.reshape(-1)
                out_flat[write_pos : write_pos + ng * 64] = deq.to(dst_dt)
                write_pos += ng * 64
        return out_shape, out_flat.reshape(out_shape)

    raise SiliVerticalError("UNKNOWN_CODEC", f"unsupported codec_id={cid}")


# --- Stage 1: Real Streaming GPU `.slqw v5` Packer + Hub Staging Upload ---

def run_live_pack(
    *,
    slug: str,
    model_dir: Path | None,
    out_dir: Path,
    namespace: str = "M-Labs",
    confirm_paid_run: bool = False,
    max_budget_usd: Fraction | None = None,
    timeout_min: int | None = None,
    revision: str | None = None,
    staging_repo: str | None = None,
    target_repo: str | None = None,
    cleanup_staging_repo_on_error: bool = False,
    hub_client: Any | None = None,
    hf_download_fn: Callable[..., str] | None = None,
    device: str | None = None,
    prefer_torch: bool = True,
    env: Mapping[str, str] | None = None,
    nvml_monitor: Any | None = None,
    calib_tokens: int = 0,
    teardown_hook: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Production fail-closed streaming GPU packer (HF Jobs ONLY; Hub upload & automatic teardown)."""
    eff_env = os.environ if env is None else env
    teardown_events: list[str] = []
    mon = nvml_monitor
    mon_started = False
    t_start = time.monotonic()
    pack_failed = True
    out_dir_resolved = out_dir.resolve()
    canonical_slug = resolve_slug_or_family(slug) if slug else ""
    archive_path = out_dir_resolved / f"{canonical_slug}.slqw"
    payload_tmp_path = out_dir_resolved / f".{canonical_slug}.payload.{os.getpid()}.tmp"
    created_staging_repo = False
    upload_started = False
    upload_repo: str | None = None
    hub_upload_info: dict[str, Any] = {"uploaded": False, "repo_id": None, "commit_sha": None}
    active_hub_api: Any | None = None
    evicted_remote_shards = 0
    cross_shard_scales_resolved = 0

    try:
        # 1. Fail-closed spend & environment guard
        job_id = str(eff_env.get("HF_JOB_ID", "")).strip()
        require(
            confirm_paid_run and bool(job_id),
            "LIVE_SPEND_GUARD_BLOCKED",
            "Refusing --live-pack without both --confirm-paid-run and active HF_JOB_ID.",
        )
        require(_RX_HF_NAMESPACE.match(namespace) is not None, "BAD_NAMESPACE", f"unsupported namespace {namespace!r}")
        require(canonical_slug in SLUG_TO_SPEC, "UNKNOWN_SLUG", f"unknown model slug {slug!r}")
        repo_root = _find_repo_root()
        require(
            repo_root is None or not _is_within_dir(out_dir_resolved, repo_root),
            "REPO_TREE_WEIGHTS_FORBIDDEN",
            "refusing to write model weight artifacts inside the source repository tree",
        )

        require(
            not (staging_repo and target_repo and staging_repo != target_repo),
            "AMBIGUOUS_STAGE1_REPO",
            f"Stage-1 received both distinct staging_repo={staging_repo!r} and target_repo={target_repo!r}",
        )
        upload_repo = staging_repo or target_repo
        spec = SLUG_TO_SPEC[canonical_slug]
        eff_rev = spec.pinned_sha if not revision else revision.strip()
        require(eff_rev == spec.pinned_sha and _RX_COMMIT_SHA40.match(eff_rev) is not None,
                "PINNED_SHA_MISMATCH", f"revision {eff_rev!r} != exact pinned 40-char SHA {spec.pinned_sha!r}")
        validate_no_banned_operators(spec.required_adapters)
        # Pre-flight upstream license & gated gate (notice existence verified AFTER writing NOTICE file)
        require(not spec.gated, "LICENSE_OR_GATED_BLOCKED", "gated upstream weights cannot enter open pipeline")
        require(spec.license in ("apache-2.0", "mit", "other"), "LICENSE_OR_GATED_BLOCKED", f"bad license {spec.license!r}")

        # 2. Hard timeout-inclusive per-family & global budget + timeout caps
        est_cost = spec_exact_cost_usd(spec)
        hard_timeout = spec_stage_timeout_minutes(spec, stage=1)
        require(est_cost <= PHASE1_HARD_BUDGET_CAP_USD, "BUDGET_CAP_EXCEEDED", f"{spec.slug} exceeds hard cap")
        if max_budget_usd is not None:
            require(max_budget_usd > 0 and max_budget_usd <= PHASE1_HARD_BUDGET_CAP_USD,
                    "BUDGET_CAP_EXCEEDED", f"invalid max_budget_usd={max_budget_usd}")
            require(est_cost <= max_budget_usd, "BUDGET_CAP_EXCEEDED",
                    f"{spec.slug} estimated cost ${float(est_cost):.2f} exceeds cap ${float(max_budget_usd):.2f}")
        if timeout_min is not None:
            t_req = require_exact_int(timeout_min, "BAD_TIMEOUT", "timeout_min")
            require(0 < t_req <= hard_timeout, "TIMEOUT_CAP_EXCEEDED",
                    f"timeout_min={t_req} exceeds hard per-family cap {hard_timeout}m")

        # 2b. Fail-closed CUDA device/OOM guard BEFORE downloading any shards on GPU HF Jobs
        cuda_guard_info = _assert_cuda_guard_if_gpu_job(eff_env, device=device, prefer_torch=prefer_torch)

        # 3. Resolve upstream config.json & shards (local --model-dir OR exact pinned-SHA Hub pull with safe cache symlink resolution)
        remote_hub_pull = model_dir is None or (not model_dir.exists())
        weight_map: dict[str, str] = {}
        if remote_hub_pull:
            active_hub_api = _resolve_hub_client(hub_client, eff_env)
            if hf_download_fn is None:
                from huggingface_hub import hf_hub_download as _dl_fn
            else:
                _dl_fn = hf_download_fn

            token = str(eff_env.get("HF_TOKEN", "")).strip() or None
            cfg_raw_dl = Path(_dl_fn(repo_id=spec.repo_id, revision=eff_rev, filename="config.json", token=token))
            cfg_local = _resolve_hf_hub_cache_path(cfg_raw_dl, env=eff_env, max_bytes=4 * MIB)
            cfg_raw = _safe_read_regular_bytes(cfg_local, max_bytes=4 * MIB)
            shard_plan: list[tuple[str, Path | None, list[str] | None]] = []
            try:
                idx_raw_dl = Path(_dl_fn(
                    repo_id=spec.repo_id, revision=eff_rev, filename="model.safetensors.index.json", token=token
                ))
                idx_local = _resolve_hf_hub_cache_path(idx_raw_dl, env=eff_env, max_bytes=32 * MIB)
                idx_obj = load_json_strict_bytes(_safe_read_regular_bytes(idx_local, max_bytes=32 * MIB))
                require(isinstance(idx_obj, dict) and isinstance(idx_obj.get("weight_map"), dict),
                        "ST_BAD_INDEX", "model.safetensors.index.json missing weight_map dict")
                by_sh: dict[str, list[str]] = {}
                for tn, sf_name in idx_obj["weight_map"].items():
                    require(isinstance(tn, str) and isinstance(sf_name, str) and "/" not in sf_name and ".." not in sf_name,
                            "ST_BAD_INDEX", f"unsafe shard reference {sf_name!r}")
                    weight_map[tn] = sf_name
                    by_sh.setdefault(sf_name, []).append(tn)
                for sf_name in sorted(by_sh.keys()):
                    shard_plan.append((sf_name, None, sorted(by_sh[sf_name])))
            except SiliVerticalError:
                raise
            except Exception:
                repo_files = active_hub_api.list_repo_files(repo_id=spec.repo_id, revision=eff_rev)
                st_names = sorted(fn for fn in repo_files if fn.endswith(".safetensors") and "/" not in fn)
                non_cons = [fn for fn in st_names if not fn.startswith("consolidated")]
                chosen = non_cons if non_cons else st_names
                non_mtp = [fn for fn in chosen if fn != "mtp.safetensors"]
                if non_mtp:
                    chosen = non_mtp
                for sf_name in chosen:
                    shard_plan.append((sf_name, None, None))
            require(len(shard_plan) > 0, "NO_SAFETENSORS", f"no shards found on Hub for {spec.repo_id}@{eff_rev}")
        else:
            _dl_fn = hf_download_fn
            cfg_raw = _safe_read_regular_bytes(model_dir / "config.json", max_bytes=4 * MIB)
            local_shards, weight_map = resolve_local_shards_with_index(model_dir)
            shard_plan = [(p.name, p, names) for p, names in local_shards]

        def _fetch_aux_shard(aux_sf_name: str) -> tuple[Path, Path | None]:
            require("/" not in aux_sf_name and ".." not in aux_sf_name, "ST_BAD_INDEX", f"unsafe aux shard {aux_sf_name!r}")
            if remote_hub_pull:
                token_aux = str(eff_env.get("HF_TOKEN", "")).strip() or None
                raw_aux = Path(_dl_fn(repo_id=spec.repo_id, revision=eff_rev, filename=aux_sf_name, token=token_aux))
                res_aux = _resolve_hf_hub_cache_path(raw_aux, env=eff_env)
                return res_aux, raw_aux
            require(model_dir is not None, "ST_MISSING_SHARD", "model_dir required for local aux shard fetch")
            aux_p = model_dir / aux_sf_name
            require(aux_p.is_file() and not aux_p.is_symlink(), "ST_MISSING_SHARD", f"indexed aux shard missing: {aux_sf_name}")
            return aux_p, None

        cross_resolver: CrossShardScaleResolver | None = (
            CrossShardScaleResolver(weight_map, shard_fetcher=_fetch_aux_shard, env=eff_env) if weight_map else None
        )

        cfg_obj = load_json_strict_bytes(cfg_raw)
        require(isinstance(cfg_obj, dict), "BAD_CONFIG", "config.json must be JSON object")
        has_mt = isinstance(cfg_obj.get("model_type"), str) and bool(cfg_obj["model_type"].strip())
        arch_l = cfg_obj.get("architectures")
        has_arch = isinstance(arch_l, list) and len(arch_l) > 0
        require(has_mt or has_arch, "BAD_CONFIG", "config.json must declare model_type or architectures")
        arch_meta = extract_config_arch_fields(cfg_obj, spec)

        if mon is not None and hasattr(mon, "start_sampling"):
            mon.start_sampling(interval_s=0.05)
            mon_started = True

        # 4. Stream shard-by-shard -> vectorized FP32 GPU/CPU quantize -> direct disk payload file (< 32 GiB RAM, bounded disk!)
        out_dir_resolved.mkdir(parents=True, exist_ok=True)
        payload_crc = 0
        payload_sha = hashlib.sha256()
        payload_written = 0
        tensors_meta: list[dict[str, Any]] = []
        codec_hist: dict[str, int] = {}
        observed_dtypes: dict[str, str] = {}
        stripped_tensors = 0
        total_params_packed = 0
        quant_backend = "stdlib"
        seen_names: set[str] = set()

        pf_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
        pfd = os.open(str(payload_tmp_path), pf_flags, 0o600)
        try:
            def _append_payload(chunk: bytes) -> None:
                nonlocal payload_crc, payload_written
                mv = memoryview(chunk)
                sent = 0
                while sent < len(mv):
                    n = os.write(pfd, mv[sent:])
                    require(n > 0, "WRITE_SHORT", "short payload write")
                    sent += n
                payload_crc = zlib.crc32(chunk, payload_crc) & 0xFFFFFFFF
                payload_sha.update(chunk)
                payload_written += len(chunk)
                require(payload_written <= MAX_SLQW_ARCHIVE_BYTES, "ARCHIVE_TOO_LARGE",
                        f"payload exceeded {MAX_SLQW_ARCHIVE_BYTES} B")

            for sf_name, sf_local_path, allowed_names in shard_plan:
                raw_dl_path: Path | None = None
                resolved_dl_path: Path | None = None
                if sf_local_path is None:
                    token = str(eff_env.get("HF_TOKEN", "")).strip() or None
                    raw_dl_path = Path(_dl_fn(repo_id=spec.repo_id, revision=eff_rev, filename=sf_name, token=token))
                    resolved_dl_path = _resolve_hf_hub_cache_path(raw_dl_path, env=eff_env)
                    sf_path = resolved_dl_path
                else:
                    sf_path = sf_local_path

                try:
                    for t_name, shape, kind, data in _iter_safetensors_streaming(
                        sf_path,
                        spec,
                        allowed_names=allowed_names,
                        prefer_torch=prefer_torch,
                        cross_shard_resolver=cross_resolver,
                        observed_dtypes=observed_dtypes,
                    ):
                        if kind == "stripped":
                            stripped_tensors += 1
                            continue
                        require(t_name not in seen_names, "DUPLICATE_TENSOR", f"duplicate tensor {t_name!r}")
                        seen_names.add(t_name)
                        is_i64 = kind in ("torch_i64", "py_i64")
                        codec_name = _select_codec_for_tensor(t_name, shape, spec, is_int64=is_i64)
                        placement = _select_placement_for_tensor(t_name, spec)
                        if kind in ("torch_f32", "torch_i64"):
                            quant_backend = "torch_cuda" if (device == "cuda" or (device is None and "torch" in sys.modules and sys.modules["torch"].cuda.is_available())) else "torch_cpu"
                            cid, qbytes = pack_tensor_vectorized_torch(data, codec_name, device=device)
                            n_el = int(data.numel())
                        elif kind == "py_i64":
                            cid, qbytes = CODEC_INT64_RAW, data
                            n_el = len(data) // 8
                        else:
                            cid, qbytes = _quantize_tensor_bytes(data, codec_name)
                            n_el = len(data)
                        off = payload_written
                        _append_payload(qbytes)
                        pad_len = (-payload_written) % 64
                        if pad_len:
                            _append_payload(b"\x00" * pad_len)
                        raw_dt = observed_dtypes.get(t_name)
                        if raw_dt is None and ".expert_" in t_name:
                            base_t_name = t_name.rsplit(".expert_", 1)[0]
                            raw_dt = observed_dtypes.get(base_t_name)
                            if raw_dt is None:
                                raw_dt = observed_dtypes.get(f"{base_t_name}_blocks")
                        if raw_dt is None:
                            raw_dt = observed_dtypes.get(f"{t_name}_blocks")
                        t_entry: dict[str, Any] = {
                            "name": t_name,
                            "offset": off,
                            "nbytes": len(qbytes),
                            "codec": codec_name,
                            "codec_id": cid,
                            "placement": placement,
                            "shape": list(shape),
                        }
                        if raw_dt is not None:
                            t_entry["upstream_dtype"] = raw_dt
                        tensors_meta.append(t_entry)
                        codec_hist[codec_name] = codec_hist.get(codec_name, 0) + 1
                        total_params_packed += n_el
                        del data, qbytes
                finally:
                    # Evict downloaded HF shard immediately after streaming so disk cache stays bounded (<< 106 GiB)
                    if raw_dl_path is not None and resolved_dl_path is not None:
                        ev_ev = _evict_hf_hub_downloaded_file(raw_dl_path, resolved_dl_path, env=eff_env)
                        if ev_ev:
                            evicted_remote_shards += 1
                            teardown_events.extend(ev_ev)
                gc.collect()
                if "torch" in sys.modules:
                    try:
                        _t = sys.modules["torch"]
                        if hasattr(_t, "cuda") and _t.cuda.is_available():
                            _t.cuda.empty_cache()
                    except Exception:
                        pass
            if cross_resolver is not None:
                cross_resolver.verify_all_consumed()
                cross_shard_scales_resolved = cross_resolver.resolved_cross_shard_count
                evicted_remote_shards += cross_resolver.evicted_aux_shards
                teardown_events.extend(cross_resolver.eviction_events)
            os.fsync(pfd)
        finally:
            os.close(pfd)

        require(len(tensors_meta) > 0, "EMPTY_PACK", "no packable tensors found after stripping")

        # 5. Stream-assemble verified .slqw v5 container directly from disk payload file
        v5_fields = build_v5_routing_fields(spec)
        extra_manifest: dict[str, Any] = {
            "slug": spec.slug,
            "base_model": spec.repo_id,
            "base_model_sha": spec.pinned_sha,
            "license": spec.license,
            "license_name": spec.license_name,
            "codec_histogram": dict(sorted(codec_hist.items())),
        }
        if spec.family_id == FAMILY_IDS["eka1_mla_latent_moe"]:
            raw_ri = cfg_obj.get("rotary_interleaved", False)
            rotary_interleaved = require_exact_bool(raw_ri, "BAD_CONFIG", "rotary_interleaved")
            kv_lora_rank = require_exact_int(cfg_obj.get("kv_lora_rank", 256), "BAD_CONFIG", "kv_lora_rank")
            qk_rope_hd = require_exact_int(cfg_obj.get("qk_rope_head_dim", 64), "BAD_CONFIG", "qk_rope_head_dim")
            qk_nope_hd = require_exact_int(cfg_obj.get("qk_nope_head_dim", 128), "BAD_CONFIG", "qk_nope_head_dim")
            q_lora_rank = require_exact_int(cfg_obj.get("q_lora_rank", 512), "BAD_CONFIG", "q_lora_rank")
            v_hd = require_exact_int(cfg_obj.get("v_head_dim", 128), "BAD_CONFIG", "v_head_dim")
            mla_g_hd = kv_lora_rank + qk_rope_hd
            require(
                kv_lora_rank > 0 and qk_rope_hd > 0 and qk_nope_hd > 0 and q_lora_rank > 0 and v_hd > 0 and mla_g_hd > 0,
                "BAD_CONFIG",
                "invalid MLA dims",
            )
            rope_theta = require_finite_float(cfg_obj.get("rope_theta", 10000.0), "BAD_CONFIG", "rope_theta")
            require(rope_theta > 0.0, "BAD_CONFIG", f"rope_theta must be > 0, got {rope_theta}")
            rope_scaling_obj = _validate_rope_scaling_cfg(cfg_obj.get("rope_scaling"))

            raw_pat = cfg_obj.get("hybrid_override_pattern")
            if raw_pat is None:
                if int(arch_meta["num_layers"]) == 52:
                    raw_pat = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
                else:
                    raise SiliVerticalError(
                        "BAD_CONFIG",
                        "hybrid_override_pattern required for non-52-layer EKA-1 config",
                    )
            require(
                type(raw_pat) is str
                and len(raw_pat) == int(arch_meta["num_layers"])
                and all(ch in ("M", "E", "*") for ch in raw_pat),
                "BAD_CONFIG",
                f"invalid EKA-1 hybrid_override_pattern for num_layers={arch_meta['num_layers']}",
            )
            mla_layer_indices = [i for i, ch in enumerate(raw_pat) if ch == "*"]
            moe_layer_indices = [i for i, ch in enumerate(raw_pat) if ch == "E"]
            mamba_layer_indices = [i for i, ch in enumerate(raw_pat) if ch == "M"]
            require(len(mla_layer_indices) > 0, "BAD_CONFIG", "EKA-1 hybrid_override_pattern must contain >= 1 MLA '*' layer")

            v5_fields = dict(v5_fields)
            v5_fields["n_global_attn_layers"] = len(mla_layer_indices)
            v5_fields["n_ssm_layers"] = len(mamba_layer_indices)
            v5_fields["global_head_dim"] = mla_g_hd
            extra_manifest["mla_ext"] = {
                "layer_indices": mla_layer_indices,
                "q_lora_rank": q_lora_rank,
                "kv_lora_rank": kv_lora_rank,
                "qk_nope_head_dim": qk_nope_hd,
                "qk_rope_head_dim": qk_rope_hd,
                "q_head_dim": qk_nope_hd + qk_rope_hd,
                "v_head_dim": v_hd,
                "global_kv_heads": 1,
                "global_head_dim": mla_g_hd,
                "compressed_kv_elems_per_tok_per_layer": mla_g_hd,
                "global_k_eq_v": True,
                "rotary_interleaved": rotary_interleaved,
                "rope_theta": rope_theta,
                "rope_scaling": rope_scaling_obj,
                "recommended_64k_kv_mode": "nvfp4",
            }
            n_sh_exp = require_exact_int(cfg_obj.get("n_shared_experts", 2), "BAD_CONFIG", "n_shared_experts")
            moe_lat = require_exact_int(cfg_obj.get("moe_latent_size", 1344), "BAD_CONFIG", "moe_latent_size")
            moe_inter_val = int(arch_meta["moe_intermediate_size"])
            sh_inter_default = n_sh_exp * moe_inter_val if moe_inter_val > 0 else 3712
            sh_inter_val = require_exact_int(
                cfg_obj.get("moe_shared_expert_intermediate_size", sh_inter_default),
                "BAD_CONFIG",
                "shared_intermediate_size",
            )
            require(
                n_sh_exp >= 0 and moe_lat > 0 and sh_inter_val >= 0,
                "BAD_CONFIG",
                "invalid LatentMoE dims",
            )
            router_w_dtypes = sorted({
                dt for tn, dt in observed_dtypes.items()
                if tn.lower().endswith(".mlp.router.weight") or tn.lower().endswith(".mlp.gate.weight")
            })
            router_b_dtypes = sorted({
                dt for tn, dt in observed_dtypes.items()
                if tn.lower().endswith(".mlp.router.e_score_correction_bias")
                or tn.lower().endswith(".mlp.gate.e_score_correction_bias")
            })
            if len(router_w_dtypes) == 1:
                rw_dt_obs = router_w_dtypes[0]
                if rw_dt_obs == "BF16":
                    rw_promo = "BF16_to_FP32_RAW_lossless_upcast"
                elif rw_dt_obs == "F32":
                    rw_promo = "F32_to_FP32_RAW_exact_copy"
                else:
                    rw_promo = f"{rw_dt_obs}_to_FP32_RAW"
            elif len(router_w_dtypes) > 1:
                rw_dt_obs = "|".join(router_w_dtypes)
                rw_promo = f"{rw_dt_obs}_to_FP32_RAW"
            else:
                rw_dt_obs = "NOT_OBSERVED"
                rw_promo = "NOT_OBSERVED"
            rb_dt_obs = (
                router_b_dtypes[0]
                if len(router_b_dtypes) == 1
                else ("|".join(router_b_dtypes) if router_b_dtypes else "NOT_OBSERVED")
            )
            extra_manifest["latent_moe_ext"] = {
                "layer_indices": moe_layer_indices,
                "hidden_size": int(arch_meta["hidden_size"]),
                "moe_latent_size": moe_lat,
                "n_routed_experts": int(arch_meta["num_experts"]),
                "num_experts_per_tok": int(arch_meta["top_k"]),
                "n_shared_experts": n_sh_exp,
                "moe_intermediate_size": moe_inter_val,
                "shared_intermediate_size": sh_inter_val,
                "router_weight_upstream_dtype": rw_dt_obs,
                "router_weight_codec": "FP32_RAW",
                "router_weight_promotion": rw_promo,
                "router_bias_upstream_dtype": rb_dt_obs,
                "router_bias_codec": "FP32_RAW",
                "upstream_config_has_moe_router_dtype": "moe_router_dtype" in cfg_obj,
            }
            m_nh = require_exact_int(cfg_obj.get("mamba_num_heads", 64), "BAD_CONFIG", "mamba_num_heads")
            m_hd = require_exact_int(cfg_obj.get("mamba_head_dim", 64), "BAD_CONFIG", "mamba_head_dim")
            m_sd = require_exact_int(
                cfg_obj.get("mamba_state_dim", cfg_obj.get("ssm_state_size", 128)),
                "BAD_CONFIG",
                "mamba_state_dim",
            )
            m_ng = require_exact_int(
                cfg_obj.get("mamba_num_groups", cfg_obj.get("n_groups", 8)),
                "BAD_CONFIG",
                "mamba_num_groups",
            )
            m_dc = require_exact_int(
                cfg_obj.get("mamba_d_conv", cfg_obj.get("conv_kernel", 4)),
                "BAD_CONFIG",
                "mamba_d_conv",
            )
            require(
                m_nh > 0 and m_hd > 0 and m_sd > 0 and m_ng > 0 and m_dc > 0,
                "BAD_CONFIG",
                "invalid Mamba-2 dims",
            )
            extra_manifest["mamba2_ext"] = {
                "layer_indices": mamba_layer_indices,
                "split_in_proj_layout": ["z", "x", "B", "C", "dt"],
                "mamba_num_heads": m_nh,
                "mamba_head_dim": m_hd,
                "mamba_state_dim": m_sd,
                "mamba_num_groups": m_ng,
                "mamba_d_conv": m_dc,
            }
            sv_family_max = max(FAMILY_IDS.values())
            extra_manifest["header_contract"] = {
                "sv_family_max": sv_family_max,
                "sv_attn_mask_valid": ATTN_MASK_VALID,
                "sv_attn_mask_valid_hex": f"0x{ATTN_MASK_VALID:02x}",
                "legacy_sv_family_max": 9,
                "legacy_sv_attn_mask_valid": 0x1F,
                "legacy_sv_attn_mask_valid_hex": "0x1f",
                "eka1_family_id": FAMILY_IDS["eka1_mla_latent_moe"],
                "eka1_attn_mask": int(v5_fields["attn_mask"]),
                "eka1_attn_mask_hex": f"0x{int(v5_fields['attn_mask']):02x}",
                "header_abi_synced": (
                    sv_family_max >= FAMILY_IDS["eka1_mla_latent_moe"]
                    and (int(v5_fields["attn_mask"]) & ~ATTN_MASK_VALID) == 0
                ),
            }
        write_res = write_slqw5_from_payload_file_py(
            archive_path,
            payload_tmp_path,
            payload_written,
            payload_crc,
            payload_sha.digest(),
            tensors_meta,
            family_id=v5_fields["family_id"],
            attn_mask=v5_fields["attn_mask"],
            ssm_kind=v5_fields["ssm_kind"],
            ffn_act=v5_fields["ffn_act"],
            n_global_attn_layers=v5_fields["n_global_attn_layers"],
            n_ssm_layers=v5_fields["n_ssm_layers"],
            swa_window=v5_fields["swa_window"],
            global_head_dim=v5_fields["global_head_dim"],
            arch=arch_meta,
            routed_vram_experts=spec.vram_hot_experts if spec.is_moe else 0,
            routed_cpu_experts=(spec.num_experts - spec.vram_hot_experts) if spec.is_moe else 0,
            extra_manifest=extra_manifest,
        )
        # Remove payload temp file immediately after atomic archive assembly
        if payload_tmp_path.exists():
            payload_tmp_path.unlink()

        # Stream-verify written archive header, CRC-32, SHA-256 (0 whole-file RAM read!)
        ver_res = verify_slqw_file_streaming(archive_path)
        parsed_hdr = ver_res["header"]
        require(parsed_hdr["version"] == SLQW_VERSION_V5 and parsed_hdr["v5_ext"]["family_id"] == spec.family_id,
                "PACK_VERIFY_FAIL", "v5 header round-trip verification failed")
        archive_sha = str(ver_res["archive_sha256"])
        archive_bytes = int(ver_res["file_bytes"])

        # 6. Collect NVML energy telemetry (never fabricate)
        elapsed_s = max(time.monotonic() - t_start, 1e-6)
        avg_pwr, temp_c, thr_mask = _collect_nvml_snapshot(mon, started=mon_started)
        mon_started = False
        nvml_receipt = compute_nvml_energy_fields(
            avg_power_w=avg_pwr,
            elapsed_s=elapsed_s,
            tokens_processed=calib_tokens,
            temp_c=temp_c,
            throttle_mask=thr_mask,
            status_tag="UNCONTROLLED_LAPTOP_NOT_CLAIMED",
        )

        # 7. Emit root config.json, NOTICE_UPSTREAM_LICENSE.txt (then verify!), README.md, verification_receipt.json
        out_cfg = dict(cfg_obj)
        out_cfg["sili_vertical_format"] = "slqw_v5"
        out_cfg["sili_vertical_archive"] = archive_path.name
        out_cfg["sili_vertical_family_id"] = spec.family_id
        _safe_atomic_write_bytes(out_dir_resolved / "config.json", canonical_json_bytes(out_cfg) + b"\n")

        notice_path = out_dir_resolved / "NOTICE_UPSTREAM_LICENSE.txt"
        expected_lic_url = f"https://huggingface.co/{spec.repo_id}/blob/{spec.pinned_sha}/LICENSE"
        notice_txt = (
            f"Upstream base model: {spec.repo_id} (pinned commit {spec.pinned_sha})\n"
            f"Upstream license: {spec.license}"
            + (f" ({spec.license_name})" if spec.license_name else "")
            + f"\nUpstream license URL: {expected_lic_url}\n"
            + "All downstream use remains bound by the upstream license terms.\n"
        )
        _safe_atomic_write_bytes(notice_path, notice_txt.encode("utf-8"))

        repo_name = re.sub(r"[^A-Za-z0-9._-]+", "-", spec.slug.replace("_", "-")).strip("-")
        has_stage2 = spec.hf_job_stage2_flavor is not None and spec.hf_job_stage2_hours_num > 0
        readme_md = render_hf_model_card(
            spec,
            namespace=namespace,
            repo_name=repo_name,
            archive_filename=archive_path.name,
            archive_sha256=archive_sha,
            archive_bytes=archive_bytes,
            nvml_receipt=nvml_receipt,
            stage2_verified=False,
            stage2_sqnr_summary=None,
        )
        readme_path = out_dir_resolved / "README.md"
        _safe_atomic_write_bytes(readme_path, readme_md.encode("utf-8"))

        # Post-write check against the emitted model-card frontmatter and NOTICE_UPSTREAM_LICENSE.txt
        emitted_card_lines = _safe_read_regular_bytes(readme_path, max_bytes=2 * MIB).decode("utf-8").splitlines()
        card_lic = ""
        card_lic_name: str | None = None
        if emitted_card_lines and emitted_card_lines[0].strip() == "---":
            for fm_line in emitted_card_lines[1:]:
                if fm_line.strip() == "---":
                    break
                if fm_line.startswith("license: "):
                    card_lic = fm_line.split(": ", 1)[1].strip()
                elif fm_line.startswith("license_name: "):
                    card_lic_name = fm_line.split(": ", 1)[1].strip()
        notice_emitted = _safe_read_regular_bytes(notice_path, max_bytes=MIB).decode("utf-8") if notice_path.is_file() else ""
        notice_ok = (
            notice_path.is_file()
            and f"Upstream license: {spec.license}" in notice_emitted
            and expected_lic_url in notice_emitted
        )
        validate_license_inheritance(
            spec.license, spec.license_name, spec.gated, card_lic, card_lic_name, notice_ok
        )

        receipt_obj: dict[str, Any] = {
            "schema": "sili_vertical.v5_pack_receipt.v2",
            "slug": spec.slug,
            "base_model": spec.repo_id,
            "base_model_sha": spec.pinned_sha,
            "license": spec.license,
            "license_name": spec.license_name,
            "archive_file": archive_path.name,
            "archive_bytes": archive_bytes,
            "archive_sha256": archive_sha,
            "payload_sha256": write_res["payload_sha256"],
            "tensor_count": len(tensors_meta),
            "stripped_tensors": stripped_tensors,
            "total_params_packed": total_params_packed,
            "evicted_remote_shards": evicted_remote_shards,
            "cross_shard_scales_resolved": cross_shard_scales_resolved,
            "quant_backend": quant_backend,
            "cuda_guard": cuda_guard_info,
            "v5_ext": v5_fields,
            "architecture": arch_meta,
            "budget_usd_exact": str(est_cost),
            "delivery_mode": "stage1_plus_stage2_promote" if has_stage2 else "stage1_direct_private_target",
            "stage2_standalone_verify_status": "PENDING_STAGE2" if has_stage2 else "NOT_RUN",
            "nvml_telemetry": nvml_receipt,
            "prose_hygiene_gate": {
                "template_compliant": True,
                "requires_editorial_review_before_public_upload": True,
            },
        }
        _safe_atomic_write_bytes(
            out_dir_resolved / "verification_receipt.json",
            json.dumps(receipt_obj, sort_keys=True, indent=2).encode("utf-8") + b"\n",
        )

        # 8. Fail-closed zero-leak / prose hygiene gate BEFORE sealing SHA256SUMS
        hygiene = scan_dir_release_hygiene(out_dir_resolved)

        # 9. Emit exact streaming SHA256SUMS covering every staged file (0 whole-file RAM cap!)
        sum_lines: list[str] = []
        for fn in sorted(p.name for p in out_dir_resolved.iterdir() if p.is_file() and p.name != "SHA256SUMS" and not p.name.startswith(".")):
            digest, _ = _sha256_file_streaming(out_dir_resolved / fn)
            sum_lines.append(f"{digest}  {fn}\n")
        _safe_atomic_write_bytes(out_dir_resolved / "SHA256SUMS", "".join(sum_lines).encode("utf-8"))

        # 10. Real private Hub staging/target upload
        if upload_repo:
            active_hub_api = _resolve_hub_client(hub_client, eff_env)
            active_hub_api.create_repo(repo_id=upload_repo, repo_type="model", private=True, exist_ok=True)
            created_staging_repo = True
            upload_started = True
            commit_res = active_hub_api.upload_folder(
                repo_id=upload_repo,
                repo_type="model",
                folder_path=str(out_dir_resolved),
                commit_message=f"Stage-1 verified .slqw v5 pack for {spec.slug} ({spec.pinned_sha[:12]})",
            )
            commit_oid = getattr(commit_res, "oid", None)
            if commit_oid is None and isinstance(commit_res, Mapping):
                commit_oid = commit_res.get("oid") or commit_res.get("commit_sha")
            hub_upload_info = {
                "uploaded": True,
                "repo_id": upload_repo,
                "private": True,
                "commit_sha": str(commit_oid) if commit_oid else None,
            }

        pack_failed = False
        receipt_obj["hygiene"] = hygiene
        receipt_obj["sha256sums_entries"] = len(sum_lines)
        receipt_obj["hub_staging"] = hub_upload_info
        receipt_obj["teardown_events"] = teardown_events
        return receipt_obj
    finally:
        if mon is not None:
            if mon_started and hasattr(mon, "stop_sampling"):
                try:
                    mon.stop_sampling()
                    teardown_events.append("nvml_stop_sampling")
                except Exception:
                    pass
            if hasattr(mon, "close"):
                try:
                    mon.close()
                    teardown_events.append("nvml_close")
                except Exception:
                    pass
        if payload_tmp_path.is_file():
            try:
                payload_tmp_path.unlink()
                teardown_events.append(f"removed_payload_tmp:{payload_tmp_path.name}")
            except OSError:
                pass
        if out_dir_resolved.is_dir():
            for tmp_f in list(out_dir_resolved.glob(".*.tmp*")):
                try:
                    tmp_f.unlink()
                    teardown_events.append(f"removed_tmp:{tmp_f.name}")
                except OSError:
                    pass
            if pack_failed and archive_path.is_file():
                try:
                    archive_path.unlink()
                    teardown_events.append(f"removed_partial_archive:{archive_path.name}")
                except OSError:
                    pass
        # NEVER delete upload_repo once upload_folder has started (a timeout/network error may occur AFTER commit landed!)
        if (
            pack_failed
            and created_staging_repo
            and (not upload_started)
            and (not hub_upload_info["uploaded"])
            and cleanup_staging_repo_on_error
            and upload_repo
            and active_hub_api is not None
        ):
            try:
                active_hub_api.delete_repo(repo_id=upload_repo, repo_type="model", missing_ok=True)
                teardown_events.append(f"deleted_staging_repo:{upload_repo}")
            except Exception:
                pass
        elif pack_failed and created_staging_repo and upload_started and upload_repo:
            teardown_events.append(f"preserved_staging_repo_after_upload_start:{upload_repo}")
        gc.collect()
        if "torch" in sys.modules:
            try:
                _t = sys.modules["torch"]
                if hasattr(_t, "cuda") and _t.cuda.is_available():
                    _t.cuda.empty_cache()
                    teardown_events.append("torch_cuda_empty_cache")
            except Exception:
                pass
        teardown_events.append("teardown_complete")
        if teardown_hook is not None:
            teardown_hook({"slug": canonical_slug or slug, "failed": pack_failed, "events": list(teardown_events)})


# --- Stage 2: cpu-basic Streaming Verify, Manifest Audit, Zero-Shot Dequant SQNR & Safe Promotion ---

_QUANT_CODEC_ID_TO_NAME: dict[int, str] = {
    CODEC_D4_4D4STAR_H64: "D4_4D4STAR_H64",
    CODEC_D4_SHIFT256_H64: "D4_SHIFT256_H64",
    CODEC_D4_SHIFT256_H128: "D4_SHIFT256_H128",
    CODEC_E8_H64: "E8_H64",
    CODEC_MXFP8_G32: "MXFP8_G32",
}
_ALL_VALID_CODEC_IDS: set[int] = {v[2] for v in CODEC_RATES.values()}


def _expected_codec_nbytes(cid: int, shape: Sequence[int], tensor_name: str) -> int:
    """Return exact encoded byte size for `(codec_id, shape)` and fail closed on misalignment."""
    n_el = 1
    for d in shape:
        n_el *= int(d)
    if cid == CODEC_FP32_RAW:
        return n_el * 4
    if cid == CODEC_INT64_RAW:
        return n_el * 8
    if cid == CODEC_MXFP8_G32:
        require((n_el % 32) == 0, "STAGE2_MANIFEST_NBYTES_MISMATCH", f"{tensor_name}: MXFP8_G32 numel {n_el} not divisible by 32")
        return (n_el // 32) * 33
    if cid == CODEC_D4_SHIFT256_H64:
        require((n_el % 64) == 0, "STAGE2_MANIFEST_NBYTES_MISMATCH", f"{tensor_name}: D4_SHIFT256_H64 numel {n_el} not divisible by 64")
        return (n_el // 64) * 17
    if cid == CODEC_D4_SHIFT256_H128:
        require((n_el % 128) == 0, "STAGE2_MANIFEST_NBYTES_MISMATCH", f"{tensor_name}: D4_SHIFT256_H128 numel {n_el} not divisible by 128")
        return (n_el // 128) * 33
    if cid == CODEC_D4_4D4STAR_H64:
        require((n_el % 128) == 0, "STAGE2_MANIFEST_NBYTES_MISMATCH", f"{tensor_name}: D4_4D4STAR_H64 numel {n_el} not divisible by 128")
        return (n_el // 128) * 25
    if cid in (CODEC_E8_H64, CODEC_E8_PLE_OFFLINE):
        require((n_el % 64) == 0, "STAGE2_MANIFEST_NBYTES_MISMATCH", f"{tensor_name}: E8 numel {n_el} not divisible by 64")
        return (n_el // 64) * 33
    raise SiliVerticalError("STAGE2_MANIFEST_MISMATCH", f"{tensor_name}: unsupported codec_id={cid}")


def _verify_slqw_manifest_integrity(
    manifest: Mapping[str, Any],
    parsed_hdr: Mapping[str, Any],
    spec: ModelFamilySpec,
) -> dict[str, Any]:
    """Verify `.slqw v5` header routing metadata, license metadata, exact per-codec nbytes(shape), and non-overlapping payload spans."""
    require(
        parsed_hdr.get("version") == SLQW_VERSION_V5
        and isinstance(parsed_hdr.get("v5_ext"), Mapping)
        and int(parsed_hdr["v5_ext"].get("family_id", -1)) == spec.family_id,
        "STAGE2_ARCHIVE_MISMATCH",
        "staged .slqw v5 archive family mismatch",
    )
    tensors_list = manifest.get("tensors")
    require(isinstance(tensors_list, list) and len(tensors_list) > 0, "STAGE2_EMPTY", "archive manifest has 0 tensors")
    if "base_model" in manifest:
        require(manifest["base_model"] == spec.repo_id, "STAGE2_MANIFEST_MISMATCH", f"base_model {manifest['base_model']!r} != {spec.repo_id!r}")
    if "base_model_sha" in manifest:
        require(manifest["base_model_sha"] == spec.pinned_sha, "STAGE2_MANIFEST_MISMATCH", "base_model_sha mismatch")
    if "license" in manifest:
        require(manifest["license"] == spec.license, "STAGE2_MANIFEST_MISMATCH", "license mismatch")
    if "license_name" in manifest:
        require(manifest["license_name"] == spec.license_name, "STAGE2_MANIFEST_MISMATCH", "license_name mismatch")

    payload_bytes = require_exact_int(parsed_hdr["payload_bytes"], "STAGE2_MANIFEST_MISMATCH", "payload_bytes")
    seen_names: set[str] = set()
    codec_hist: dict[str, int] = {}
    cid_to_name = {v[2]: k for k, v in CODEC_RATES.items()}
    spans: list[tuple[int, int, str]] = []
    for ent in tensors_list:
        require(isinstance(ent, Mapping), "STAGE2_MANIFEST_MISMATCH", "tensor entry must be mapping")
        nm = str(ent.get("name", ""))
        require(bool(nm) and nm not in seen_names, "STAGE2_MANIFEST_MISMATCH", f"invalid/duplicate tensor {nm!r}")
        seen_names.add(nm)
        cid = require_exact_int(ent.get("codec_id"), "STAGE2_MANIFEST_MISMATCH", f"{nm}.codec_id")
        require(cid in _ALL_VALID_CODEC_IDS, "STAGE2_MANIFEST_MISMATCH", f"{nm}: unknown codec_id={cid}")
        off = require_exact_int(ent.get("offset"), "STAGE2_MANIFEST_MISMATCH", f"{nm}.offset")
        nb = require_exact_int(ent.get("nbytes"), "STAGE2_MANIFEST_MISMATCH", f"{nm}.nbytes")
        require(off >= 0 and (off % 64) == 0 and nb > 0 and off + nb <= payload_bytes,
                "STAGE2_MANIFEST_MISMATCH", f"{nm}: invalid bounds off={off} nbytes={nb} payload={payload_bytes}")
        sh = ent.get("shape")
        require(isinstance(sh, list) and len(sh) >= 1, "STAGE2_MANIFEST_MISMATCH", f"{nm}: missing shape")
        for d in sh:
            require(type(d) is int and d > 0, "STAGE2_MANIFEST_MISMATCH", f"{nm}: non-positive dim {d!r}")
        exp_nb = _expected_codec_nbytes(cid, sh, nm)
        require(
            nb == exp_nb,
            "STAGE2_MANIFEST_NBYTES_MISMATCH",
            f"{nm}: nbytes={nb} != expected {exp_nb} for codec {cid_to_name[cid]} shape={sh}",
        )
        spans.append((off, off + nb, nm))
        cname = cid_to_name[cid]
        codec_hist[cname] = codec_hist.get(cname, 0) + 1

    spans.sort(key=lambda t: (t[0], t[1]))
    prev_end = 0
    prev_nm = ""
    for s0, s1, nm in spans:
        require(s0 >= prev_end, "STAGE2_MANIFEST_OVERLAP", f"tensor {nm!r} [{s0}, {s1}) overlaps {prev_nm!r} ending at {prev_end}")
        prev_end = s1
        prev_nm = nm

    return {
        "status": "PASS",
        "version": SLQW_VERSION_V5,
        "family_id": spec.family_id,
        "tensor_count": len(tensors_list),
        "codec_histogram": codec_hist,
    }


def _select_sqnr_candidates(
    tensors_list: Sequence[Mapping[str, Any]],
    *,
    max_tensors: int = 4,
    max_elems: int = 4_000_000,
    prefer_names: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically pick >= 1 representative per active non-INT64 codec (never dropping `>4M` tensors)."""
    def _numel(ent: Mapping[str, Any]) -> int:
        n = 1
        for d in ent["shape"]:
            n *= int(d)
        return n

    pool = [dict(e) for e in tensors_list if int(e["codec_id"]) != CODEC_INT64_RAW]
    if not pool:
        return []

    def _rank_key(ent: Mapping[str, Any]) -> tuple[int, int, int, int, str]:
        nm = str(ent["name"])
        in_pref = 0 if (prefer_names is None or nm in prefer_names) else 1
        over_cap = 1 if _numel(ent) > max_elems else 0
        is_exp = 1 if ".expert_" in nm else 0
        return (in_pref, over_cap, is_exp, _numel(ent), nm)

    by_codec: dict[int, list[dict[str, Any]]] = {}
    for ent in pool:
        by_codec.setdefault(int(ent["codec_id"]), []).append(ent)

    # Guarantee >= 1 representative per active non-INT64 codec in the archive (including >4M MXFP8_G32 & FP32_RAW!)
    chosen: list[dict[str, Any]] = []
    chosen_names: set[str] = set()
    for cid in sorted(by_codec.keys()):
        best = sorted(by_codec[cid], key=_rank_key)[0]
        chosen.append(best)
        chosen_names.add(str(best["name"]))

    eff_max = max(max_tensors, len(chosen))
    if len(chosen) < eff_max:
        # Fill remaining slots preferring quantized codecs in `prefer_names` so remote mode never pulls extra shards
        extras = [e for e in pool if str(e["name"]) not in chosen_names]
        if prefer_names is not None:
            extras_pref = [e for e in extras if str(e["name"]) in prefer_names]
            extras = extras_pref
        extras.sort(key=lambda e: (int(e["codec_id"]) == CODEC_FP32_RAW, *_rank_key(e)))
        for ent in extras:
            chosen.append(ent)
            chosen_names.add(str(ent["name"]))
            if len(chosen) >= eff_max:
                break
    return chosen


def _upstream_base_name(packed_name: str) -> str:
    m = re.match(r"^(.*)\.expert_\d+$", packed_name)
    return m.group(1) if m is not None else packed_name


def _run_zeroshot_dequant_sqnr_verify(
    *,
    archive_path: Path,
    manifest: Mapping[str, Any],
    p_off: int,
    model_dir: Path | None,
    spec: ModelFamilySpec,
    eff_rev: str,
    eff_env: Mapping[str, str],
    prefer_torch: bool = True,
    device: str | None = None,
    verify_upstream_sqnr: bool = True,
    max_sqnr_tensors: int = 4,
    max_sqnr_elems: int = 4_000_000,
    hub_client: Any | None = None,
    hf_download_fn: Callable[..., str] | None = None,
    codec_histogram: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Honest Stage-2 zero-shot `.slqw v5` dequantization SQNR parity verification on `cpu-basic`.

    Covers EVERY active non-INT64 codec in `codec_histogram` (evaluating deterministic first/middle/last
    strided row slices `<= 1M` elems on `>4M`-element tensors like `embed_tokens`/`lm_head`, and pulling
    & immediately evicting the minimal multi-shard remote cover one shard at a time).
    """
    tensors_list = manifest.get("tensors", [])
    require(isinstance(tensors_list, list) and len(tensors_list) > 0, "STAGE2_EMPTY", "archive has 0 tensors")
    entry_by_name: dict[str, Mapping[str, Any]] = {str(e["name"]): e for e in tensors_list}
    cid_to_name = {v[2]: k for k, v in CODEC_RATES.items()}
    archive_codec_hist: dict[str, int] = dict(codec_histogram) if codec_histogram is not None else {}
    if not archive_codec_hist:
        for ent in tensors_list:
            cname_h = cid_to_name[int(ent["codec_id"])]
            archive_codec_hist[cname_h] = archive_codec_hist.get(cname_h, 0) + 1
    use_torch = _can_use_torch_safetensors(prefer_torch)

    def _entry_numel(ent: Mapping[str, Any]) -> int:
        n = 1
        for d in ent["shape"]:
            n *= int(d)
        return n

    def _build_row_slices(sel_list: Sequence[Mapping[str, Any]]) -> dict[str, list[tuple[int, int]]]:
        r_map: dict[str, list[tuple[int, int]]] = {}
        for ent in sel_list:
            plan = _compute_sqnr_slice_plan(ent["shape"], int(ent["codec_id"]), max_elems=max_sqnr_elems)
            if plan is not None:
                r_map[str(ent["name"])] = plan
        return r_map

    if not verify_upstream_sqnr:
        selected = _select_sqnr_candidates(tensors_list, max_tensors=max_sqnr_tensors, max_elems=max_sqnr_elems)
        row_slices_local = _build_row_slices(selected)
        checked_local: list[dict[str, Any]] = []
        fd, _ = _safe_open_regular_fd(archive_path, max_bytes=MAX_SLQW_ARCHIVE_BYTES)
        try:
            for ent in selected:
                nm = str(ent["name"])
                rr = row_slices_local.get(nm)
                if use_torch:
                    import torch
                    dev_s = device if device is not None else "cpu"
                    sh_dq, t_dq = _dequant_slqw_entry_torch_from_fd(fd, p_off, ent, device=dev_s, out_dtype=torch.float32, row_ranges=rr)
                    require(bool(torch.isfinite(t_dq).all().item()), "WEIGHT_NONFINITE", f"dequant {nm} non-finite")
                    rms = float(torch.sqrt((t_dq.to(torch.float64) ** 2).mean()).item())
                    del t_dq
                else:
                    sh_dq, v_dq = _dequant_slqw_entry_from_fd(fd, p_off, ent, row_ranges=rr)
                    for x in v_dq:
                        require(math.isfinite(x), "WEIGHT_NONFINITE", f"dequant {nm} non-finite")
                    rms = math.sqrt(sum(x * x for x in v_dq) / float(max(1, len(v_dq))))
                require(math.isfinite(rms), "STAGE2_NONFINITE_METRIC", f"non-finite rms for {nm}")
                checked_local.append({"name": nm, "shape": list(sh_dq), "codec_id": int(ent["codec_id"]), "dequant_rms": round(rms, 6)})
        finally:
            os.close(fd)
        return {
            "status": "LOCAL_DEQUANT_FINITE_ONLY",
            "sqnr_vs_upstream_status": "SKIPPED_BY_FLAG",
            "backend": "torch_cpu" if use_torch else "stdlib_cpu",
            "codec_histogram": archive_codec_hist,
            "tensors_verified_count": len(checked_local),
            "per_tensor": checked_local,
        }

    # Load exact upstream reference weights for selected tensors covering EVERY active codec (local --model-dir OR multi-shard Hub cover)
    ref_torch: dict[str, Any] = {}
    ref_py: dict[str, tuple[tuple[int, ...], list[float]]] = {}
    ref_source = ""
    evicted_ref_shards = 0
    ref_cross_scales = 0
    remote_shards_checked: list[str] = []
    row_slices_by_name: dict[str, list[tuple[int, int]]] = {}

    if model_dir is not None and model_dir.is_dir():
        try:
            local_shards, weight_map = resolve_local_shards_with_index(model_dir)
        except SiliVerticalError as exc:
            raise SiliVerticalError("STAGE2_UPSTREAM_REF_UNAVAILABLE", f"upstream shards unavailable in {model_dir.name}: {exc}") from exc

        def _fetch_local_aux(aux_sf: str) -> tuple[Path, Path | None]:
            require("/" not in aux_sf and ".." not in aux_sf, "ST_BAD_INDEX", f"unsafe aux shard {aux_sf!r}")
            ap = model_dir / aux_sf
            require(ap.is_file() and not ap.is_symlink(), "ST_MISSING_SHARD", f"aux shard missing: {aux_sf}")
            return ap, None

        ref_resolver = CrossShardScaleResolver(weight_map, shard_fetcher=_fetch_local_aux, env=eff_env) if weight_map else None
        selected = _select_sqnr_candidates(tensors_list, max_tensors=max_sqnr_tensors, max_elems=max_sqnr_elems)
        row_slices_by_name = _build_row_slices(selected)
        selected_names = {str(e["name"]) for e in selected}
        needed_upstream = {_upstream_base_name(nm) for nm in selected_names}
        mxfp4_block_cands = {f"{ub}_blocks" for ub in needed_upstream}
        all_req_upstream = needed_upstream | mxfp4_block_cands

        for sp, allowed in local_shards:
            req_in_sh = [nm for nm in all_req_upstream if allowed is None or nm in allowed]
            if not req_in_sh:
                continue
            for tn, sh, kind, data in _iter_safetensors_streaming(
                sp, spec, allowed_names=req_in_sh, prefer_torch=use_torch, cross_shard_resolver=ref_resolver,
                only_emit_names=selected_names, row_slices_by_name=row_slices_by_name,
            ):
                if tn in selected_names:
                    if use_torch and kind == "torch_f32":
                        ref_torch[tn] = data
                    elif kind == "py_f32":
                        ref_py[tn] = (sh, data)
        if ref_resolver is not None:
            ref_cross_scales = ref_resolver.resolved_cross_shard_count
        ref_source = f"local_upstream_ref:{model_dir.name}"
    else:
        # Remote Hub Stage-2 on cpu-basic: select MINIMAL multi-shard cover spanning EVERY active non-INT64 codec,
        # fetching & immediately evicting ONE shard at a time so disk stays bounded (<= 1 shard resident!).
        _dl = hf_download_fn
        if _dl is None:
            from huggingface_hub import hf_hub_download as _dl
        token = str(eff_env.get("HF_TOKEN", "")).strip() or None
        weight_map_rem: dict[str, str] = {}
        chosen_shards: list[str] = []
        selected = _select_sqnr_candidates(tensors_list, max_tensors=max_sqnr_tensors, max_elems=max_sqnr_elems)
        try:
            idx_dl = Path(_dl(repo_id=spec.repo_id, revision=eff_rev, filename="model.safetensors.index.json", token=token))
            idx_res = _resolve_hf_hub_cache_path(idx_dl, env=eff_env, max_bytes=32 * MIB)
            idx_obj = load_json_strict_bytes(_safe_read_regular_bytes(idx_res, max_bytes=32 * MIB))
            require(isinstance(idx_obj, dict) and isinstance(idx_obj.get("weight_map"), dict),
                    "ST_BAD_INDEX", "model.safetensors.index.json missing weight_map")
            weight_map_rem = {str(k): str(v) for k, v in idx_obj["weight_map"].items()}
            by_shard_cands: dict[str, set[str]] = {}
            by_shard_codecs: dict[str, set[int]] = {}
            by_shard_compact_codecs: dict[str, set[int]] = {}
            all_active_cids: set[int] = set()
            for ent in tensors_list:
                cid_e = int(ent["codec_id"])
                if cid_e == CODEC_INT64_RAW:
                    continue
                all_active_cids.add(cid_e)
                nm = str(ent["name"])
                ub = _upstream_base_name(nm)
                sf_hit = weight_map_rem.get(ub) or weight_map_rem.get(f"{ub}_blocks")
                if sf_hit is not None:
                    require("/" not in sf_hit and ".." not in sf_hit, "ST_BAD_INDEX", f"unsafe ref shard {sf_hit!r}")
                    by_shard_cands.setdefault(sf_hit, set()).add(nm)
                    by_shard_codecs.setdefault(sf_hit, set()).add(cid_e)
                    if _entry_numel(ent) <= max_sqnr_elems:
                        by_shard_compact_codecs.setdefault(sf_hit, set()).add(cid_e)
            if by_shard_cands:
                uncovered = set(all_active_cids)
                chosen_set: set[str] = set()
                while uncovered:
                    avail_sfs = [sf for sf in by_shard_codecs if sf not in chosen_set and (by_shard_codecs[sf] & uncovered)]
                    if not avail_sfs:
                        break
                    best_sf = sorted(
                        avail_sfs,
                        key=lambda sf: (
                            -len(by_shard_codecs[sf] & uncovered),
                            -len(by_shard_compact_codecs.get(sf, set()) & uncovered),
                            -len(by_shard_cands[sf]),
                            sf,
                        ),
                    )[0]
                    chosen_shards.append(best_sf)
                    chosen_set.add(best_sf)
                    uncovered -= by_shard_codecs[best_sf]
                cover_names: set[str] = set()
                for sf in chosen_shards:
                    cover_names.update(by_shard_cands.get(sf, set()))
                selected = _select_sqnr_candidates(
                    tensors_list, max_tensors=max_sqnr_tensors, max_elems=max_sqnr_elems, prefer_names=cover_names
                )
        except SiliVerticalError:
            raise
        except Exception:
            api = _resolve_hub_client(hub_client, eff_env)
            rfs = sorted(
                fn for fn in api.list_repo_files(repo_id=spec.repo_id, revision=eff_rev)
                if fn.endswith(".safetensors") and "/" not in fn and not fn.startswith("consolidated") and fn != "mtp.safetensors"
            )
            chosen_shards = rfs

        require(len(chosen_shards) > 0, "STAGE2_UPSTREAM_REF_UNAVAILABLE", f"no upstream ref shard found for {spec.repo_id}@{eff_rev}")
        row_slices_by_name = _build_row_slices(selected)
        selected_names = {str(e["name"]) for e in selected}

        def _fetch_remote_aux(aux_sf: str) -> tuple[Path, Path | None]:
            require("/" not in aux_sf and ".." not in aux_sf, "ST_BAD_INDEX", f"unsafe aux shard {aux_sf!r}")
            raw_a = Path(_dl(repo_id=spec.repo_id, revision=eff_rev, filename=aux_sf, token=token))
            res_a = _resolve_hf_hub_cache_path(raw_a, env=eff_env)
            return res_a, raw_a

        ref_resolver = CrossShardScaleResolver(weight_map_rem, shard_fetcher=_fetch_remote_aux, env=eff_env) if weight_map_rem else None
        # Partition selected candidates by shard when weight_map exists; iterate & evict ONE shard at a time!
        if weight_map_rem:
            shard_to_sel: dict[str, set[str]] = {}
            for nm in sorted(selected_names):
                ub = _upstream_base_name(nm)
                sf_hit = weight_map_rem.get(ub) or weight_map_rem.get(f"{ub}_blocks")
                if sf_hit is not None:
                    require("/" not in sf_hit and ".." not in sf_hit, "ST_BAD_INDEX", f"unsafe ref shard {sf_hit!r}")
                    shard_to_sel.setdefault(sf_hit, set()).add(nm)
            fetch_plan: list[tuple[str, set[str]]] = [(sf, shard_to_sel[sf]) for sf in sorted(shard_to_sel.keys())]
        else:
            fetch_plan = [(sf, set(selected_names)) for sf in chosen_shards]

        for sf_name, sf_sel_names in fetch_plan:
            remaining_needed = {nm for nm in sf_sel_names if nm not in (ref_torch if use_torch else ref_py)}
            if not remaining_needed:
                continue
            req_up = sorted({_upstream_base_name(nm) for nm in remaining_needed} | {f"{_upstream_base_name(nm)}_blocks" for nm in remaining_needed})
            raw_sf = Path(_dl(repo_id=spec.repo_id, revision=eff_rev, filename=sf_name, token=token))
            res_sf = _resolve_hf_hub_cache_path(raw_sf, env=eff_env)
            remote_shards_checked.append(sf_name)
            try:
                for tn, sh, kind, data in _iter_safetensors_streaming(
                    res_sf, spec, allowed_names=req_up, prefer_torch=use_torch, cross_shard_resolver=ref_resolver,
                    only_emit_names=remaining_needed, row_slices_by_name=row_slices_by_name,
                ):
                    if tn in remaining_needed:
                        if use_torch and kind == "torch_f32":
                            ref_torch[tn] = data
                        elif kind == "py_f32":
                            ref_py[tn] = (sh, data)
            finally:
                ev = _evict_hf_hub_downloaded_file(raw_sf, res_sf, env=eff_env)
                if ev:
                    evicted_ref_shards += 1
        if ref_resolver is not None:
            ref_cross_scales = ref_resolver.resolved_cross_shard_count
            evicted_ref_shards += ref_resolver.evicted_aux_shards
        ref_source = f"hub_upstream_ref:{spec.repo_id}@{eff_rev[:12]}:{','.join(remote_shards_checked)}"

    selected_names_list = [str(e["name"]) for e in selected]
    if use_torch:
        missing_ref = sorted(nm for nm in selected_names_list if nm not in ref_torch)
    else:
        missing_ref = sorted(nm for nm in selected_names_list if nm not in ref_py)
    require(
        len(missing_ref) == 0,
        "STAGE2_UPSTREAM_REF_UNAVAILABLE",
        f"upstream reference missing required SQNR tensors: {missing_ref}",
    )

    per_tensor: list[dict[str, Any]] = []
    fd, _ = _safe_open_regular_fd(archive_path, max_bytes=MAX_SLQW_ARCHIVE_BYTES)
    try:
        if use_torch:
            import torch
            if device is not None and str(device).lower().startswith("cuda"):
                require(bool(torch.cuda.is_available()), "CUDA_UNAVAILABLE_ON_GPU_JOB", f"Stage-2 requested {device!r} without CUDA")
            dev_s = device if device is not None else "cpu"
            backend = "torch_cuda" if str(dev_s).lower().startswith("cuda") else "torch_cpu"
            for nm in selected_names_list:
                ent = entry_by_name[nm]
                rr = row_slices_by_name.get(nm)
                sh_dq, t_dq = _dequant_slqw_entry_torch_from_fd(fd, p_off, ent, device=dev_s, out_dtype=torch.float32, row_ranges=rr)
                t_ref = ref_torch[nm].to(device=t_dq.device, dtype=torch.float32)
                require(tuple(t_ref.shape) == tuple(sh_dq), "STAGE2_SHAPE_MISMATCH", f"{nm}: ref {tuple(t_ref.shape)} != deq {sh_dq}")
                require(bool(torch.isfinite(t_dq).all().item()) and bool(torch.isfinite(t_ref).all().item()),
                        "WEIGHT_NONFINITE", f"{nm}: non-finite dequant/ref weight")
                ref64 = t_ref.to(torch.float64)
                diff64 = ref64 - t_dq.to(torch.float64)
                sig_pow = float((ref64 * ref64).sum().item())
                err_pow = float((diff64 * diff64).sum().item())
                max_ae = float(diff64.abs().max().item())
                rmse = math.sqrt(err_pow / float(max(1, int(ref64.numel()))))
                sqnr_db = 99.0 if err_pow <= 0.0 else (10.0 * math.log10(max(sig_pow, 1e-30) / err_pow))
                require(math.isfinite(sqnr_db) and math.isfinite(max_ae) and math.isfinite(rmse),
                        "STAGE2_NONFINITE_METRIC", f"{nm}: non-finite SQNR metric")
                ent_rec: dict[str, Any] = {
                    "name": nm,
                    "shape": list(sh_dq),
                    "codec": cid_to_name[int(ent["codec_id"])],
                    "sqnr_db": round(sqnr_db, 4),
                    "max_abs_err": round(max_ae, 6),
                    "rmse": round(rmse, 6),
                    "sampling_mode": "strided_first_mid_last" if rr is not None else "full",
                }
                if rr is not None:
                    ent_rec["full_shape"] = [int(d) for d in ent["shape"]]
                    ent_rec["sampled_row_ranges"] = [[int(a), int(b)] for a, b in rr]
                    ent_rec["sampled_elems"] = int(ref64.numel())
                per_tensor.append(ent_rec)
                del t_dq, t_ref, ref64, diff64
        else:
            backend = "stdlib_cpu"
            for nm in selected_names_list:
                ent = entry_by_name[nm]
                rr = row_slices_by_name.get(nm)
                sh_dq, v_dq = _dequant_slqw_entry_from_fd(fd, p_off, ent, row_ranges=rr)
                sh_ref, v_ref = ref_py[nm]
                require(tuple(sh_ref) == tuple(sh_dq) and len(v_ref) == len(v_dq),
                        "STAGE2_SHAPE_MISMATCH", f"{nm}: ref {sh_ref} != deq {sh_dq}")
                sig_pow = 0.0
                err_pow = 0.0
                max_ae = 0.0
                for a, b in zip(v_ref, v_dq):
                    require(math.isfinite(a) and math.isfinite(b), "WEIGHT_NONFINITE", f"{nm}: non-finite weight")
                    d = a - b
                    sig_pow += a * a
                    err_pow += d * d
                    ad = abs(d)
                    if ad > max_ae:
                        max_ae = ad
                rmse = math.sqrt(err_pow / float(max(1, len(v_ref))))
                sqnr_db = 99.0 if err_pow <= 0.0 else (10.0 * math.log10(max(sig_pow, 1e-30) / err_pow))
                require(math.isfinite(sqnr_db) and math.isfinite(max_ae) and math.isfinite(rmse),
                        "STAGE2_NONFINITE_METRIC", f"{nm}: non-finite SQNR metric")
                ent_rec = {
                    "name": nm,
                    "shape": list(sh_dq),
                    "codec": cid_to_name[int(ent["codec_id"])],
                    "sqnr_db": round(sqnr_db, 4),
                    "max_abs_err": round(max_ae, 6),
                    "rmse": round(rmse, 6),
                    "sampling_mode": "strided_first_mid_last" if rr is not None else "full",
                }
                if rr is not None:
                    ent_rec["full_shape"] = [int(d) for d in ent["shape"]]
                    ent_rec["sampled_row_ranges"] = [[int(a), int(b)] for a, b in rr]
                    ent_rec["sampled_elems"] = len(v_ref)
                per_tensor.append(ent_rec)
    finally:
        os.close(fd)

    return {
        "status": "VERIFIED",
        "backend": backend,
        "upstream_ref_source": ref_source,
        "codec_histogram": archive_codec_hist,
        "tensors_verified_count": len(per_tensor),
        "min_sqnr_db": round(min(t["sqnr_db"] for t in per_tensor), 4),
        "mean_sqnr_db": round(sum(t["sqnr_db"] for t in per_tensor) / float(len(per_tensor)), 4),
        "max_abs_err": round(max(t["max_abs_err"] for t in per_tensor), 6),
        "per_tensor": per_tensor,
        "remote_ref_shards_checked": remote_shards_checked,
        "evicted_remote_ref_shards": evicted_ref_shards,
        "cross_shard_scales_resolved": ref_cross_scales,
    }


def run_live_stage2_verify(
    *,
    slug: str,
    model_dir: Path | None,
    out_dir: Path,
    namespace: str = "M-Labs",
    confirm_paid_run: bool = False,
    max_budget_usd: Fraction | None = None,
    timeout_min: int | None = None,
    staging_repo: str | None = None,
    staging_revision: str | None = None,
    target_repo: str | None = None,
    cleanup_staging_repo: bool = False,
    hub_client: Any | None = None,
    hf_download_fn: Callable[..., str] | None = None,
    verify_upstream_sqnr: bool = True,
    max_sqnr_tensors: int = 4,
    min_sqnr_floor_db: float | None = None,
    mean_sqnr_floor_db: float | None = None,
    prefer_torch: bool = True,
    device: str | None = None,
    env: Mapping[str, str] | None = None,
    nvml_monitor: Any | None = None,
    teardown_hook: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Fail-closed `cpu-basic` Stage-2 Hub pull, streaming `.slqw v5` verify, manifest integrity, zero-shot dequant SQNR & safe promotion.

    Verification Scope:
      - Stage-2 runs on `cpu-basic` ($0.01/hr) and verifies container integrity, SHA256SUMS,
        manifest metadata, and zero-shot dequantization SQNR against pinned upstream weights.
      - Real full-model causal LM NLL/PPL and K=1 LoRA recovery are explicitly marked
        `NOT_RUN_IN_STAGE2` (deferred to a dedicated full-model transformers/Slqw4NativeRuntime
        Stage-3 job, NEVER fabricated from a proxy or rolling-mean surrogate).
    Invariant: NEVER deletes a completed Stage-1 `staging_repo` on Stage-2 failure/abort!
    Staging cleanup runs ONLY after final promotion to a distinct `target_repo` succeeds AND
    `cleanup_staging_repo=True` is explicitly set.
    """
    eff_env = os.environ if env is None else env
    teardown_events: list[str] = []
    mon = nvml_monitor
    mon_started = False
    t_start = time.monotonic()
    stage_failed = True
    out_dir_resolved = out_dir.resolve()
    canonical_slug = resolve_slug_or_family(slug) if slug else ""
    archive_path = out_dir_resolved / f"{canonical_slug}.slqw"
    active_hub_api: Any | None = None
    upload_dest: str | None = None
    hub_upload_info: dict[str, Any] = {"uploaded": False, "repo_id": None, "commit_sha": None}
    try:
        job_id = str(eff_env.get("HF_JOB_ID", "")).strip()
        require(
            confirm_paid_run and bool(job_id),
            "LIVE_SPEND_GUARD_BLOCKED",
            "Refusing --live-stage2-verify without both --confirm-paid-run and active HF_JOB_ID.",
        )
        require(_RX_HF_NAMESPACE.match(namespace) is not None, "BAD_NAMESPACE", f"unsupported namespace {namespace!r}")
        require(canonical_slug in SLUG_TO_SPEC, "UNKNOWN_SLUG", f"unknown model slug {slug!r}")
        repo_root = _find_repo_root()
        require(
            repo_root is None or not _is_within_dir(out_dir_resolved, repo_root),
            "REPO_TREE_WEIGHTS_FORBIDDEN",
            "refusing to stage verify artifacts inside the source repository tree",
        )
        spec = SLUG_TO_SPEC[canonical_slug]
        validate_no_banned_operators(spec.required_adapters)
        # Reject slugs without a configured Stage-2 job fail-closed (never fall back to Stage-1 timeout or fabricated flavor)
        require(
            spec.hf_job_stage2_flavor is not None and spec.hf_job_stage2_hours_num > 0,
            "STAGE2_NOT_CONFIGURED_FOR_SPEC",
            f"spec {spec.slug!r} has no configured Stage-2 verification job (hf_job_stage2_flavor={spec.hf_job_stage2_flavor!r})",
        )
        # Never allow promotion/upload when --skip-upstream-sqnr is set; write local FAIL receipt cleanly before raising!
        if (target_repo or staging_repo) and not verify_upstream_sqnr:
            out_dir_resolved.mkdir(parents=True, exist_ok=True)
            skip_reason = "refusing Stage-2 Hub promotion/upload with --skip-upstream-sqnr"
            skip_gate = evaluate_stage2_sqnr_gate(None, require_upstream_sqnr=True)
            fail_skip_rec: dict[str, Any] = {
                "schema": "sili_vertical.stage2_verify_receipt.v4",
                "status": "FAIL",
                "error_code": "STAGE2_SQNR_REQUIRED_FOR_PROMOTION",
                "failure_reason": skip_reason,
                "stage2_mode": "cpu_verify_sqnr_promote",
                "stage2_hardware_flavor": str(spec.hf_job_stage2_flavor),
                "real_causal_lm_nll_ppl_status": "NOT_RUN_IN_STAGE2",
                "lora_k1_recovery_status": "NOT_RUN_IN_STAGE2",
                "slug": spec.slug,
                "namespace": namespace,
                "pulled_from_staging_repo": None,
                "staging_revision": staging_revision.strip() if isinstance(staging_revision, str) and staging_revision.strip() else None,
                "verified_sha256sums_entries": 0,
                "archive_sha256": None,
                "manifest_integrity": None,
                "zeroshot_dequant_sqnr": {"status": "SKIPPED_BY_FLAG", "sqnr_vs_upstream_status": "SKIPPED_BY_FLAG"},
                "sqnr_gate": skip_gate,
                "hub_upload": hub_upload_info,
            }
            _safe_atomic_write_bytes(
                out_dir_resolved / "stage2_verify_receipt.json",
                json.dumps(fail_skip_rec, sort_keys=True, indent=2).encode("utf-8") + b"\n",
            )
            raise SiliVerticalError("STAGE2_SQNR_REQUIRED_FOR_PROMOTION", skip_reason)
        eff_staging_rev: str | None = staging_revision.strip() if isinstance(staging_revision, str) and staging_revision.strip() else None
        if eff_staging_rev is not None:
            require(
                _RX_COMMIT_SHA40.match(eff_staging_rev) is not None,
                "UNPINNED_STAGING_REVISION",
                f"staging_revision {eff_staging_rev!r} must be an exact 40-char commit SHA",
            )
        est_cost = spec_exact_cost_usd(spec)
        hard_timeout = spec_stage_timeout_minutes(spec, stage=2)
        if max_budget_usd is not None:
            require(0 < est_cost <= max_budget_usd <= PHASE1_HARD_BUDGET_CAP_USD, "BUDGET_CAP_EXCEEDED", "stage-2 budget exceeded")
        if timeout_min is not None:
            t_req = require_exact_int(timeout_min, "BAD_TIMEOUT", "timeout_min")
            require(0 < t_req <= hard_timeout, "TIMEOUT_CAP_EXCEEDED", f"timeout_min={t_req} exceeds cap {hard_timeout}m")

        stage2_flavor = str(spec.hf_job_stage2_flavor)
        eff_device = device if device is not None else ("cpu" if stage2_flavor.startswith("cpu") else None)
        cuda_guard_info = _assert_cuda_guard_if_gpu_job(eff_env, device=eff_device, prefer_torch=prefer_torch)

        out_dir_resolved.mkdir(parents=True, exist_ok=True)
        # 1. Pull Stage-1 artifacts from private staging Hub repo pinned to exact 40-char commit SHA
        pulled_from_hub = False
        if not archive_path.is_file() and staging_repo:
            require(
                eff_staging_rev is not None and _RX_COMMIT_SHA40.match(eff_staging_rev) is not None,
                "UNPINNED_STAGING_REVISION",
                f"refusing unpinned Stage-2 snapshot_download of {staging_repo!r}; exact 40-char --staging-revision is required",
            )
            active_hub_api = _resolve_hub_client(hub_client, eff_env)
            active_hub_api.snapshot_download(
                repo_id=staging_repo,
                revision=eff_staging_rev,
                local_dir=str(out_dir_resolved),
            )
            pulled_from_hub = True

        if model_dir is not None and model_dir.is_dir() and (model_dir / "config.json").is_file():
            _ = _safe_read_regular_bytes(model_dir / "config.json", max_bytes=4 * MIB)
        else:
            _ = _safe_read_regular_bytes(out_dir_resolved / "config.json", max_bytes=4 * MIB)

        if mon is not None and hasattr(mon, "start_sampling"):
            mon.start_sampling(interval_s=0.05)
            mon_started = True

        # 2. Stream-verify `.slqw v5` archive, manifest integrity, Stage-1 receipt anchor, and every SHA256SUMS entry
        ver_res = verify_slqw_file_streaming(archive_path)
        parsed = ver_res["header"]
        manifest_integrity = _verify_slqw_manifest_integrity(ver_res["manifest"], parsed, spec)

        # Require Stage-1 provenance receipt cleanly (never silently skip missing verification_receipt.json!)
        s1_rec_path = out_dir_resolved / "verification_receipt.json"
        require(
            s1_rec_path.is_file() and not s1_rec_path.is_symlink(),
            "STAGE2_MISSING_STAGE1_RECEIPT",
            f"required Stage-1 provenance receipt missing: {s1_rec_path.name}",
        )
        s1_rec = load_json_strict_bytes(_safe_read_regular_bytes(s1_rec_path, max_bytes=4 * MIB))
        require(isinstance(s1_rec, dict), "STAGE2_RECEIPT_MISMATCH", "verification_receipt.json must be dict")
        require(s1_rec.get("slug") == spec.slug, "STAGE2_RECEIPT_MISMATCH", f"Stage-1 receipt slug {s1_rec.get('slug')!r} != {spec.slug!r}")
        require(s1_rec.get("base_model") == spec.repo_id, "STAGE2_RECEIPT_MISMATCH", "Stage-1 receipt base_model mismatch")
        require(s1_rec.get("base_model_sha") == spec.pinned_sha, "STAGE2_RECEIPT_MISMATCH", "Stage-1 receipt base_model_sha mismatch")
        require(s1_rec.get("archive_sha256") == ver_res["archive_sha256"], "STAGE2_RECEIPT_MISMATCH", "Stage-1 receipt archive_sha256 mismatch")
        stage1_nvml_receipt: Mapping[str, Any] | None = (
            s1_rec["nvml_telemetry"] if isinstance(s1_rec.get("nvml_telemetry"), Mapping) else None
        )

        sums_raw = _safe_read_regular_bytes(out_dir_resolved / "SHA256SUMS", max_bytes=4 * MIB).decode("utf-8")
        verified_files = 0
        verified_filenames: set[str] = set()
        for line in sums_raw.splitlines():
            if not line.strip():
                continue
            parts = line.split("  ", 1)
            require(len(parts) == 2, "SHA256SUMS_MALFORMED", "malformed SHA256SUMS entry")
            exp_h, fn = parts
            got_h, _ = _sha256_file_streaming(out_dir_resolved / fn)
            require(got_h == exp_h, "SHA256SUMS_MISMATCH", f"digest mismatch for {fn}")
            verified_filenames.add(fn)
            verified_files += 1
        require(
            verified_files >= 5 and "verification_receipt.json" in verified_filenames and archive_path.name in verified_filenames,
            "SHA256SUMS_INCOMPLETE",
            f"expected >= 5 files incl. verification_receipt.json and {archive_path.name}, got {verified_files}",
        )

        # 3. Run honest zero-shot `.slqw v5` dequantization SQNR parity verification (ZERO surrogate!)
        sqnr_verify = _run_zeroshot_dequant_sqnr_verify(
            archive_path=archive_path,
            manifest=ver_res["manifest"],
            p_off=int(parsed["payload_offset"]),
            model_dir=model_dir,
            spec=spec,
            eff_rev=spec.pinned_sha,
            eff_env=eff_env,
            prefer_torch=prefer_torch,
            device=eff_device,
            verify_upstream_sqnr=verify_upstream_sqnr,
            max_sqnr_tensors=max_sqnr_tensors,
            hub_client=hub_client,
            hf_download_fn=hf_download_fn,
            codec_histogram=manifest_integrity["codec_histogram"],
        )

        elapsed_s = max(time.monotonic() - t_start, 1e-6)
        avg_pwr, temp_c, thr_mask = _collect_nvml_snapshot(mon, started=mon_started)
        mon_started = False
        nvml_receipt = compute_nvml_energy_fields(
            avg_power_w=avg_pwr, elapsed_s=elapsed_s, tokens_processed=0,
            temp_c=temp_c, throttle_mask=thr_mask, status_tag="UNCONTROLLED_LAPTOP_NOT_CLAIMED",
        )

        # 3b. Fail-closed calibrated positive SQNR acceptance gate + FULL codec_histogram coverage BEFORE PASS, card update, or promotion
        sqnr_gate = evaluate_stage2_sqnr_gate(
            sqnr_verify,
            codec_histogram=manifest_integrity["codec_histogram"],
            min_sqnr_floor_db=min_sqnr_floor_db,
            mean_sqnr_floor_db=mean_sqnr_floor_db,
            require_upstream_sqnr=verify_upstream_sqnr or bool(target_repo or staging_repo),
        )
        if verify_upstream_sqnr and sqnr_gate["status"] != "PASS":
            fail_receipt: dict[str, Any] = {
                "schema": "sili_vertical.stage2_verify_receipt.v4",
                "status": "FAIL",
                "error_code": sqnr_gate["error_code"],
                "failure_reason": sqnr_gate["reason"],
                "stage2_mode": "cpu_verify_sqnr_promote",
                "stage2_hardware_flavor": stage2_flavor,
                "real_causal_lm_nll_ppl_status": "NOT_RUN_IN_STAGE2",
                "lora_k1_recovery_status": "NOT_RUN_IN_STAGE2",
                "slug": spec.slug,
                "namespace": namespace,
                "pulled_from_staging_repo": staging_repo if pulled_from_hub else None,
                "staging_revision": eff_staging_rev,
                "verified_sha256sums_entries": verified_files,
                "archive_sha256": ver_res["archive_sha256"],
                "manifest_integrity": manifest_integrity,
                "zeroshot_dequant_sqnr": sqnr_verify,
                "sqnr_gate": sqnr_gate,
                "hub_upload": hub_upload_info,
            }
            _safe_atomic_write_bytes(
                out_dir_resolved / "stage2_verify_receipt.json",
                json.dumps(fail_receipt, sort_keys=True, indent=2).encode("utf-8") + b"\n",
            )
            raise SiliVerticalError(str(sqnr_gate["error_code"]), str(sqnr_gate["reason"]))

        # Re-render README.md ONLY after Stage-2 upstream SQNR gate passes
        if verify_upstream_sqnr:
            repo_name = re.sub(r"[^A-Za-z0-9._-]+", "-", spec.slug.replace("_", "-")).strip("-")
            card_nvml = stage1_nvml_receipt if (nvml_receipt.get("nvml_avg_power_w") is None and stage1_nvml_receipt is not None) else nvml_receipt
            verified_card = render_hf_model_card(
                spec,
                namespace=namespace,
                repo_name=repo_name,
                archive_filename=archive_path.name,
                archive_sha256=str(ver_res["archive_sha256"]),
                archive_bytes=int(ver_res["file_bytes"]),
                nvml_receipt=card_nvml,
                stage2_verified=True,
                stage2_sqnr_summary=sqnr_verify,
                codec_histogram=manifest_integrity["codec_histogram"],
            )
            _safe_atomic_write_bytes(out_dir_resolved / "README.md", verified_card.encode("utf-8"))

        stage2_receipt: dict[str, Any] = {
            "schema": "sili_vertical.stage2_verify_receipt.v4",
            "status": "PASS" if verify_upstream_sqnr else "LOCAL_DEQUANT_ONLY",
            "stage2_mode": "cpu_verify_sqnr_promote" if verify_upstream_sqnr else "local_dequant_finite_only",
            "stage2_hardware_flavor": stage2_flavor,
            "real_causal_lm_nll_ppl_status": "NOT_RUN_IN_STAGE2",
            "lora_k1_recovery_status": "NOT_RUN_IN_STAGE2",
            "deferred_stage3_scope": (
                "Full-model causal LM NLL/PPL and K=1 LoRA recovery (targeting _linear_packed projections only) "
                "are deferred to a dedicated full-model transformers/Slqw4NativeRuntime Stage-3 job and are never fabricated in Stage-2."
            ),
            "slug": spec.slug,
            "namespace": namespace,
            "pulled_from_staging_repo": staging_repo if pulled_from_hub else None,
            "staging_revision": eff_staging_rev,
            "verified_sha256sums_entries": verified_files,
            "archive_sha256": ver_res["archive_sha256"],
            "cuda_guard": cuda_guard_info,
            "manifest_integrity": manifest_integrity,
            "zeroshot_dequant_sqnr": sqnr_verify,
            "sqnr_gate": sqnr_gate,
            "nvml_telemetry": nvml_receipt,
        }
        _safe_atomic_write_bytes(
            out_dir_resolved / "stage2_verify_receipt.json",
            json.dumps(stage2_receipt, sort_keys=True, indent=2).encode("utf-8") + b"\n",
        )
        hygiene = scan_dir_release_hygiene(out_dir_resolved)

        # Re-seal SHA256SUMS to cover updated README.md and stage2_verify_receipt.json
        new_sums: list[str] = []
        for fn in sorted(p.name for p in out_dir_resolved.iterdir() if p.is_file() and p.name != "SHA256SUMS" and not p.name.startswith(".")):
            d_h, _ = _sha256_file_streaming(out_dir_resolved / fn)
            new_sums.append(f"{d_h}  {fn}\n")
        _safe_atomic_write_bytes(out_dir_resolved / "SHA256SUMS", "".join(new_sums).encode("utf-8"))

        # 4. Promote verified Stage-2 bundle to target/staging Hub repo ONLY when SQNR gate passed
        upload_dest = target_repo or staging_repo
        if upload_dest:
            require(
                verify_upstream_sqnr and sqnr_gate["status"] == "PASS",
                "STAGE2_SQNR_REQUIRED_FOR_PROMOTION",
                "cannot promote unverified Stage-2 bundle",
            )
            active_hub_api = _resolve_hub_client(hub_client, eff_env)
            active_hub_api.create_repo(repo_id=upload_dest, repo_type="model", private=True, exist_ok=True)
            c_res = active_hub_api.upload_folder(
                repo_id=upload_dest,
                repo_type="model",
                folder_path=str(out_dir_resolved),
                commit_message=f"Stage-2 verified .slqw v5 manifest, SHA-256, and zero-shot dequant SQNR for {spec.slug}",
            )
            c_oid = getattr(c_res, "oid", None)
            if c_oid is None and isinstance(c_res, Mapping):
                c_oid = c_res.get("oid") or c_res.get("commit_sha")
            hub_upload_info = {"uploaded": True, "repo_id": upload_dest, "commit_sha": str(c_oid) if c_oid else None}

        stage_failed = False
        stage2_receipt["hygiene"] = hygiene
        stage2_receipt["sha256sums_entries_after_stage2"] = len(new_sums)
        stage2_receipt["hub_upload"] = hub_upload_info
        stage2_receipt["teardown_events"] = teardown_events
        return stage2_receipt
    finally:
        if mon is not None:
            if mon_started and hasattr(mon, "stop_sampling"):
                try:
                    mon.stop_sampling()
                    teardown_events.append("nvml_stop_sampling")
                except Exception:
                    pass
            if hasattr(mon, "close"):
                try:
                    mon.close()
                    teardown_events.append("nvml_close")
                except Exception:
                    pass
        # NEVER delete Stage-1 staging repo on Stage-2 abort! Clean up ONLY after verified promotion to a distinct target_repo!
        if cleanup_staging_repo and staging_repo and (not stage_failed) and bool(hub_upload_info.get("uploaded")) and bool(upload_dest) and upload_dest != staging_repo:
            try:
                api_del = active_hub_api if active_hub_api is not None else _resolve_hub_client(hub_client, eff_env)
                api_del.delete_repo(repo_id=staging_repo, repo_type="model", missing_ok=True)
                teardown_events.append(f"deleted_staging_repo:{staging_repo}")
            except Exception:
                pass
        elif stage_failed and staging_repo:
            teardown_events.append(f"preserved_staging_repo_on_abort:{staging_repo}@{staging_revision or 'unpinned'}")
        gc.collect()
        teardown_events.append("teardown_complete")
        if teardown_hook is not None:
            teardown_hook({
                "slug": canonical_slug or slug,
                "stage": 2,
                "failed": stage_failed,
                "preserved_staging_repo": staging_repo if (stage_failed and staging_repo) else None,
                "staging_revision": staging_revision,
                "events": list(teardown_events),
            })


# --- Detached HF Jobs UV Launcher, Real CLI Job-ID Parser, Polling & Cancel Teardown ---

def parse_hf_job_id(stdout: str, stderr: str = "") -> str | None:
    """Parse real `hf jobs [uv] run --detach` job IDs across JSON, quiet, human, agent, URL & legacy formats."""
    # 1. JSON format (`--format json`): {"id": "...", ...} or [{"id": "..."}]
    s_out = stdout.strip()
    if s_out.startswith("{") or s_out.startswith("["):
        try:
            obj = json.loads(s_out)
            if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                obj = obj[0]
            if isinstance(obj, dict):
                cand = obj.get("id") or (obj.get("job", {}).get("id") if isinstance(obj.get("job"), dict) else None)
                if isinstance(cand, str) and cand.strip():
                    return cand.strip().split("/")[-1]
        except Exception:
            pass

    combined = f"{stdout}\n{stderr}"
    # 2. URL format: https://huggingface.co/jobs/<ns>/<id>
    m_url = re.search(r"https?://huggingface\.co/jobs/[A-Za-z0-9._-]+/([A-Za-z0-9_-]{6,80})", combined)
    if m_url is not None:
        return m_url.group(1)

    # 3. Real `out.result("Job started", id=job.id, ...)` formats (`id: <id>`, `"id": "<id>"`, `job_id=<id>`)
    for pat in (
        r"(?:^|[\s,{])[\"']?(?:job[_-])?id[\"']?\s*[:=]\s*[\"']?(?:[A-Za-z0-9._-]+/)?([A-Za-z0-9_-]{4,80})[\"']?",
        r"Job\s+started\b.*?\bid\s*[:=]\s*(?:[A-Za-z0-9._-]+/)?([A-Za-z0-9_-]{4,80})",
    ):
        m = re.search(pat, combined, re.IGNORECASE | re.MULTILINE)
        if m is not None:
            return m.group(1)

    # 4. Quiet mode (`-q` / `--format quiet`): single bare job ID line (optional `ns/id`)
    lines = [ln.strip() for ln in s_out.splitlines() if ln.strip()]
    if len(lines) == 1:
        tok = lines[0].split("/")[-1]
        if _RX_JOB_ID_TOKEN.match(tok) and " " not in lines[0]:
            return tok
    return None


def parse_hf_job_stage(stdout: str, stderr: str = "") -> str | None:
    """Parse job stage strictly from `hf jobs inspect --format json` output (never scanning stderr prose)."""
    _ = stderr  # intentionally unused: unstructured stderr logs must never trigger false ERROR cancellation
    s_out = stdout.strip()
    if s_out.startswith("{") or s_out.startswith("["):
        try:
            obj = json.loads(s_out)
            if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                obj = obj[0]
            if isinstance(obj, dict):
                st = obj.get("status")
                if isinstance(st, dict) and isinstance(st.get("stage"), str):
                    return st["stage"].strip().upper()
                if isinstance(st, str) and st.strip():
                    return st.strip().upper()
                if isinstance(obj.get("stage"), str):
                    return obj["stage"].strip().upper()
        except Exception:
            pass
    m = re.search(
        r"(?im)^\s*(?:status|stage|state)\s*[:=]\s*[\"']?(COMPLETED|RUNNING|PENDING|SCHEDULED|ERROR|CANCELED|CANCELLED|FAILED|DELETED)[\"']?\s*$",
        stdout,
    )
    return m.group(1).upper() if m else None


def _default_resolved_script_path(*, portable_home: bool = False) -> str:
    p_str = str(Path(__file__).resolve())
    if portable_home:
        home_str = str(Path.home().resolve())
        if p_str.startswith(home_str + "/"):
            return "$HOME" + p_str[len(home_str):]
    return p_str


def expand_plan_command_argv(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Expand portable `$HOME/...` or `${HOME}/...` prefixes in serialized plan argv without invoking a shell."""
    eff_env = os.environ if env is None else env
    home_dir = str(eff_env.get("HOME", "")).strip() or str(Path.home().resolve())
    out: list[str] = []
    for tok in argv:
        s = str(tok)
        if s.startswith("$HOME/"):
            out.append(home_dir + s[len("$HOME"):])
        elif s.startswith("${HOME}/"):
            out.append(home_dir + s[len("${HOME}"):])
        elif s in ("$HOME", "${HOME}"):
            out.append(home_dir)
        else:
            out.append(s)
    return out


def parse_hf_jobs_ps_active_ids(stdout: str, *, expected_name: str | None = None) -> list[str]:
    """Parse active (non-terminal) job IDs from `hf jobs ps --format json` output for submit-timeout cancel recovery."""
    s_out = stdout.strip()
    if not (s_out.startswith("[") or s_out.startswith("{")):
        return []
    try:
        parsed = json.loads(s_out)
    except Exception:
        return []
    rows = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) else [])
    terminal = {"COMPLETED", "CANCELED", "CANCELLED", "ERROR", "FAILED", "DELETED"}
    ids: list[str] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        st_obj = row.get("status")
        stage = ""
        if isinstance(st_obj, Mapping) and isinstance(st_obj.get("stage"), str):
            stage = st_obj["stage"].strip().upper()
        elif isinstance(st_obj, str):
            stage = st_obj.strip().upper()
        elif isinstance(row.get("stage"), str):
            stage = row["stage"].strip().upper()
        if stage in terminal:
            continue
        if expected_name is not None:
            r_name = row.get("name")
            if r_name is None and isinstance(row.get("labels"), Mapping):
                r_name = row["labels"].get("name")
            if not isinstance(r_name, str) or not r_name.strip() or r_name.strip() != expected_name:
                continue
        jid = row.get("id")
        if isinstance(jid, str) and jid.strip():
            tok = jid.strip().split("/")[-1]
            if tok and tok not in ids:
                ids.append(tok)
    return ids


def build_hf_job_command(
    spec: ModelFamilySpec,
    *,
    stage: int = 1,
    namespace: str = "M-Labs",
    dry_run: bool = True,
    script_path: str | None = None,
    portable_home: bool = False,
    staging_repo: str | None = None,
    staging_revision: str | None = None,
    target_repo: str | None = None,
) -> list[str]:
    """Build a self-contained `hf jobs uv run --detach ... -- <script> <args>` command."""
    require(_RX_HF_NAMESPACE.match(namespace) is not None, "BAD_NAMESPACE", f"unsupported namespace {namespace!r}")
    require(_RX_COMMIT_SHA40.match(spec.pinned_sha) is not None, "UNPINNED_SHA", f"{spec.slug} missing 40-char SHA")
    require(not spec.gated and spec.license in ("apache-2.0", "mit", "other"), "LICENSE_OR_GATED_BLOCKED", spec.slug)
    validate_no_banned_operators(spec.required_adapters)

    has_stage2 = spec.hf_job_stage2_flavor is not None and spec.hf_job_stage2_hours_num > 0
    if stage == 2:
        require(has_stage2, "STAGE2_NOT_CONFIGURED_FOR_SPEC", f"{spec.slug} has no configured Stage-2 job")
    flavor = spec.hf_job_flavor if stage == 1 else str(spec.hf_job_stage2_flavor)
    t_min = spec_stage_timeout_minutes(spec, stage=stage)
    mode_flag = "--live-pack" if stage == 1 else "--live-stage2-verify"
    eff_script = script_path if script_path is not None else _default_resolved_script_path(portable_home=portable_home)
    repo_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", spec.slug.replace("_", "-")).strip("-")
    eff_staging = staging_repo if staging_repo is not None else f"{namespace}/{repo_slug}-staging"
    eff_target = target_repo if target_repo is not None else f"{namespace}/{repo_slug}"

    cmd = ["hf", "jobs", "uv", "run", "--detach"]
    if dry_run:
        cmd.append("--dry-run")
    else:
        cmd.extend(["--format", "json"])
    cmd.extend([
        "--flavor", flavor,
        "--timeout", f"{t_min}m",
        "--namespace", namespace,
        "--name", f"sili-v5-{spec.slug}-s{stage}",
        "--secrets", "HF_TOKEN",
        "--",
        eff_script,
        mode_flag,
        "--confirm-paid-run",
        "--slug", spec.slug,
        "--revision", spec.pinned_sha,
        "--out-dir", f"/outputs/{spec.slug}",
        "--namespace", namespace,
    ])
    if stage == 1:
        # Stage-1-only specs deliver directly to private `{namespace}/{repo_slug}` (zero orphaned -staging repos!).
        if has_stage2 or staging_repo is not None:
            cmd.extend(["--staging-repo", eff_staging])
        else:
            cmd.extend(["--target-repo", eff_target])
    else:
        cmd.extend(["--staging-repo", eff_staging])
        if flavor.startswith("cpu"):
            cmd.extend(["--device", "cpu"])
        # Always pin Stage-2 pull to exact 40-char Stage-1 commit SHA (template token in static/dry-run plans)
        eff_s_rev = staging_revision.strip() if isinstance(staging_revision, str) and staging_revision.strip() else "${STAGE1_COMMIT_SHA40}"
        if eff_s_rev != "${STAGE1_COMMIT_SHA40}":
            require(_RX_COMMIT_SHA40.match(eff_s_rev) is not None, "UNPINNED_STAGING_REVISION", f"bad staging_revision {eff_s_rev!r}")
        cmd.extend(["--staging-revision", eff_s_rev])
        cmd.extend(["--target-repo", eff_target, "--cleanup-staging-repo"])
    return cmd


def launch_hf_jobs_batch(
    slugs: Sequence[str],
    *,
    namespace: str = "M-Labs",
    dry_run: bool = True,
    confirm_paid_run: bool = False,
    max_total_budget_usd: Fraction | None = None,
    script_path: str | None = None,
    poll_interval_s: float = 15.0,
    submit_timeout_s: float = 120.0,
    poll_for_completion: bool = True,
    runner: Callable[[list[str]], tuple[int, str, str]] | None = None,
    resolve_staging_revision_fn: Callable[[str], str] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    monotonic_fn: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Fail-closed detached HF Jobs batch launcher with inspect polling, pinned Stage-2 SHA handoff, budget guard & cancel teardown."""
    if not dry_run:
        require(confirm_paid_run, "LIVE_SPEND_GUARD_BLOCKED", "refusing non-dry-run HF Jobs launch without --confirm-paid-run")
    require(_RX_HF_NAMESPACE.match(namespace) is not None, "BAD_NAMESPACE", f"unsupported namespace {namespace!r}")
    require(len(slugs) > 0, "EMPTY_SLUGS", "must provide at least one slug")
    specs = []
    for sl in slugs:
        c_sl = resolve_slug_or_family(sl)
        specs.append(SLUG_TO_SPEC[c_sl])

    # Exact timeout-inclusive worst-case cost ceiling (0 unpriced buffer!)
    total_cost = sum((spec_exact_cost_usd(s) for s in specs), Fraction(0, 1))
    all_core = all(s.status == "PHASE1_CORE" for s in specs)
    has_ext = any(s.status == "PHASE1_EXTENSION" for s in specs)
    tier_cap = CORE8F_BUDGET_CAP_USD if all_core else (FULL11_BUDGET_CAP_USD if has_ext else FULL10_BUDGET_CAP_USD)
    eff_cap = min(tier_cap, PHASE1_HARD_BUDGET_CAP_USD)
    if max_total_budget_usd is not None:
        eff_cap = min(eff_cap, max_total_budget_usd)
    require(
        total_cost <= eff_cap,
        "BUDGET_CAP_EXCEEDED",
        f"timeout-ceiling batch cost ${float(total_cost):.2f} exceeds cap ${float(eff_cap):.2f}",
    )

    eff_script = expand_plan_command_argv([script_path])[0] if script_path is not None else str(Path(__file__).resolve())
    _sleep = time.sleep if sleep_fn is None else sleep_fn
    _now = time.monotonic if monotonic_fn is None else monotonic_fn

    def _default_resolve_staging_sha(repo_id: str) -> str:
        api = _resolve_hub_client(None, os.environ)
        info = api.repo_info(repo_id=repo_id, repo_type="model")
        sha_val = getattr(info, "sha", None)
        if sha_val is None and isinstance(info, Mapping):
            sha_val = info.get("sha")
        sha_str = str(sha_val or "").strip()
        require(_RX_COMMIT_SHA40.match(sha_str) is not None, "UNPINNED_STAGING_REVISION", f"could not resolve 40-char commit SHA for {repo_id!r}")
        return sha_str

    resolve_sha_fn = _default_resolve_staging_sha if resolve_staging_revision_fn is None else resolve_staging_revision_fn

    def _default_runner(argv: list[str]) -> tuple[int, str, str]:
        try:
            cp = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=submit_timeout_s)
            return cp.returncode, cp.stdout, cp.stderr
        except subprocess.TimeoutExpired as exc:
            out_p = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, (bytes, bytearray)) else str(exc.stdout or "")
            err_p = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, (bytes, bytearray)) else str(exc.stderr or "")
            partial_jid = parse_hf_job_id(out_p, err_p)
            extra = f" (partial_job_id={partial_jid})" if partial_jid else ""
            raise SiliVerticalError("HF_JOB_SUBMIT_TIMEOUT", f"CLI call timed out after {submit_timeout_s}s: {argv[:4]}{extra}") from exc

    exec_fn = _default_runner if runner is None else runner
    active_job_ids: list[str] = []
    cancelled_job_ids: list[str] = []
    results: list[dict[str, Any]] = []
    failed = True
    billed_usd_running = Fraction(0, 1)
    pending_submit_name: str | None = None

    try:
        for spec in specs:
            has_stage2 = spec.hf_job_stage2_flavor is not None and spec.hf_job_stage2_hours_num > 0
            stages = [1] + ([2] if has_stage2 else [])
            stage1_resolved_sha: str | None = None
            repo_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", spec.slug.replace("_", "-")).strip("-")
            eff_staging_repo = f"{namespace}/{repo_slug}-staging"
            for st in stages:
                if st == 2 and not dry_run:
                    stage1_resolved_sha = str(resolve_sha_fn(eff_staging_repo)).strip()
                    require(
                        _RX_COMMIT_SHA40.match(stage1_resolved_sha) is not None,
                        "UNPINNED_STAGING_REVISION",
                        f"Stage-1 staging repo {eff_staging_repo!r} returned invalid commit SHA {stage1_resolved_sha!r}",
                    )
                argv = build_hf_job_command(
                    spec,
                    stage=st,
                    namespace=namespace,
                    dry_run=dry_run,
                    script_path=eff_script,
                    staging_revision=stage1_resolved_sha if st == 2 else None,
                )
                job_name = f"sili-v5-{spec.slug}-s{st}"
                pending_submit_name = None if dry_run else job_name
                rc, stdout, stderr = exec_fn(argv)
                jid = parse_hf_job_id(stdout, stderr)
                if not dry_run and jid:
                    active_job_ids.append(jid)
                    pending_submit_name = None
                elif dry_run:
                    pending_submit_name = None
                require(rc == 0, "HF_JOB_EXEC_FAILED", f"{spec.slug} stage {st} failed rc={rc}: {stderr.strip()}")
                stage_state = "DRY_RUN"
                if not dry_run:
                    require(jid is not None, "HF_JOB_ID_PARSE_FAILED", f"could not parse job ID from stdout={stdout!r}")
                    stage_state = "SUBMITTED"
                    if poll_for_completion:
                        t_limit_s = float(spec_stage_timeout_minutes(spec, stage=st) * 60)
                        flavor = spec.hf_job_flavor if st == 1 else str(spec.hf_job_stage2_flavor)
                        rate = HF_JOB_PRICE_PER_HR[flavor]
                        t0 = _now()
                        while True:
                            elapsed_s = max(0.0, _now() - t0)
                            est_so_far = billed_usd_running + Fraction(int(math.ceil(elapsed_s)), 3600) * rate
                            require(est_so_far <= eff_cap, "BUDGET_CAP_EXCEEDED",
                                    f"live elapsed spend ${float(est_so_far):.2f} breached cap ${float(eff_cap):.2f}")
                            require(elapsed_s <= t_limit_s, "HF_JOB_TIMEOUT",
                                    f"{spec.slug} stage {st} job {jid} exceeded {t_limit_s}s timeout")
                            irc, iout, ierr = exec_fn(["hf", "jobs", "inspect", "--format", "json", "--namespace", namespace, jid])
                            require(irc == 0, "HF_JOB_INSPECT_FAILED", f"inspect {jid} failed rc={irc}: {ierr.strip()}")
                            cur_stage = parse_hf_job_stage(iout, ierr) or "RUNNING"
                            if cur_stage == "COMPLETED":
                                stage_state = "COMPLETED"
                                billed_usd_running = est_so_far
                                if jid in active_job_ids:
                                    active_job_ids.remove(jid)
                                break
                            if cur_stage in ("ERROR", "FAILED", "CANCELED", "CANCELLED", "DELETED"):
                                raise SiliVerticalError("HF_JOB_EXEC_FAILED", f"{spec.slug} stage {st} job {jid} ended in {cur_stage}")
                            _sleep(poll_interval_s)
                results.append({
                    "slug": spec.slug, "stage": st, "dry_run": dry_run,
                    "rc": rc, "job_id": jid, "state": stage_state, "argv": argv,
                })
        failed = False
        return {
            "status": "PASS",
            "dry_run": dry_run,
            "jobs_executed": len(results),
            "total_usd_exact": str(total_cost),
            "budget_cap_usd": str(eff_cap),
            "results": results,
            "cancelled_jobs": cancelled_job_ids,
        }
    finally:
        if failed and not dry_run:
            # Reconcile & cancel any orphaned remote job whose submit CLI call timed out before returning a job ID
            if pending_submit_name:
                try:
                    prc, pout, _ = exec_fn(["hf", "jobs", "ps", "--name", pending_submit_name, "--format", "json", "--namespace", namespace])
                    if prc == 0:
                        for orphan_id in parse_hf_jobs_ps_active_ids(pout, expected_name=pending_submit_name):
                            if orphan_id not in active_job_ids:
                                active_job_ids.append(orphan_id)
                except Exception:
                    pass
            if active_job_ids:
                for jid in list(active_job_ids):
                    try:
                        exec_fn(["hf", "jobs", "cancel", "--namespace", namespace, jid])
                        cancelled_job_ids.append(jid)
                    except Exception:
                        pass


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Universal .slqw v5 GPU Packer & HF Jobs Runner")
    parser.add_argument("--plan-hf-jobs", action="store_true")
    parser.add_argument("--dry-run-all", action="store_true")
    parser.add_argument("--live-pack", action="store_true")
    parser.add_argument("--live-stage2-verify", "--live-verify-promote", dest="live_stage2_verify", action="store_true",
                        help="Stage-2 cpu-basic archive/manifest/SHA256SUMS/zero-shot SQNR verify & promotion (HF Jobs ONLY)")
    parser.add_argument("--live-batch", default="", choices=("", "core8", "full10", "full11"))
    parser.add_argument("--confirm-paid-run", action="store_true")
    parser.add_argument("--core-only", action="store_true")
    parser.add_argument("--namespace", default="M-Labs", help="Target Hugging Face user or organisation namespace")
    parser.add_argument("--slug", default="")
    parser.add_argument("--family", default="", help="Alias for --slug (accepts slug or family name)")
    parser.add_argument("--revision", default="", help="Exact 40-char pinned upstream commit SHA")
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--staging-repo", default="")
    parser.add_argument("--staging-revision", default="")
    parser.add_argument("--target-repo", default="")
    parser.add_argument("--cleanup-staging-repo", "--cleanup-staging", dest="cleanup_staging_repo", action="store_true")
    parser.add_argument("--device", default="", help="Optional device override (cuda, cpu)")
    parser.add_argument("--skip-upstream-sqnr", action="store_true",
                        help="Skip upstream BF16/FP32 SQNR download in Stage-2 (runs local finite dequant & manifest checks only)")
    parser.add_argument("--portable-home", action="store_true",
                        help="Emit portable $HOME/... plan templates (requires shell expansion or expand_plan_command_argv before subprocess.run)")
    parser.add_argument("--max-budget-usd", default="")
    parser.add_argument("--timeout-min", type=int, default=0)
    args = parser.parse_args(list(argv) if argv is not None else None)

    eff_slug = args.slug or args.family

    if args.live_pack:
        max_b = Fraction(args.max_budget_usd) if args.max_budget_usd else None
        t_lim = args.timeout_min if args.timeout_min > 0 else None
        require(bool(eff_slug) and bool(args.out_dir), "BAD_ARGS", "--slug/--family and --out-dir are required for --live-pack")
        res = run_live_pack(
            slug=eff_slug,
            model_dir=Path(args.model_dir) if args.model_dir else None,
            out_dir=Path(args.out_dir),
            namespace=args.namespace,
            confirm_paid_run=args.confirm_paid_run,
            max_budget_usd=max_b,
            timeout_min=t_lim,
            revision=args.revision or None,
            staging_repo=args.staging_repo or None,
            target_repo=args.target_repo or None,
            device=args.device or None,
        )
        sys.stdout.write(json.dumps(res, sort_keys=True, indent=2) + "\n")
        return 0

    if args.live_stage2_verify:
        max_b = Fraction(args.max_budget_usd) if args.max_budget_usd else None
        t_lim = args.timeout_min if args.timeout_min > 0 else None
        require(bool(eff_slug) and bool(args.out_dir), "BAD_ARGS", "--slug/--family and --out-dir are required for --live-stage2-verify")
        res = run_live_stage2_verify(
            slug=eff_slug,
            model_dir=Path(args.model_dir) if args.model_dir else None,
            out_dir=Path(args.out_dir),
            namespace=args.namespace,
            confirm_paid_run=args.confirm_paid_run,
            max_budget_usd=max_b,
            timeout_min=t_lim,
            staging_repo=args.staging_repo or None,
            staging_revision=args.staging_revision or None,
            target_repo=args.target_repo or None,
            cleanup_staging_repo=args.cleanup_staging_repo,
            device=args.device or None,
            verify_upstream_sqnr=not args.skip_upstream_sqnr,
        )
        sys.stdout.write(json.dumps(res, sort_keys=True, indent=2) + "\n")
        return 0

    if args.live_batch:
        max_b = Fraction(args.max_budget_usd) if args.max_budget_usd else None
        if args.live_batch == "core8":
            slugs = [s.slug for s in PHASE1_FAMILIES if s.status == "PHASE1_CORE"]
        elif args.live_batch == "full10":
            slugs = [s.slug for s in PHASE1_FAMILIES if s.status != "PHASE1_EXTENSION"]
        else:
            slugs = [s.slug for s in PHASE1_FAMILIES]
        res = launch_hf_jobs_batch(
            slugs,
            namespace=args.namespace,
            dry_run=False,
            confirm_paid_run=args.confirm_paid_run,
            max_total_budget_usd=max_b,
        )
        sys.stdout.write(json.dumps(res, sort_keys=True, indent=2) + "\n")
        return 0

    if args.dry_run_all:
        slugs = [s.slug for s in PHASE1_FAMILIES if (not args.core_only or s.status == "PHASE1_CORE")]
        res = launch_hf_jobs_batch(slugs, namespace=args.namespace, dry_run=True)
        sys.stdout.write(json.dumps(res, sort_keys=True, indent=2) + "\n")
        return 0

    if args.plan_hf_jobs:
        specs = [s for s in PHASE1_FAMILIES if (not args.core_only or s.status == "PHASE1_CORE")]
        dry_cmds = []
        live_cmds = []
        for s in specs:
            repo_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", s.slug.replace("_", "-")).strip("-")
            has_s2 = bool(s.hf_job_stage2_flavor and s.hf_job_stage2_hours_num > 0)
            delivery_meta = {
                "delivery_repo": f"{args.namespace}/{repo_slug}",
                "delivery_mode": "stage1_plus_stage2_promote" if has_s2 else "stage1_direct_private_target",
            }
            d_e: dict[str, Any] = {
                "slug": s.slug, "repo_id": s.repo_id, "pinned_sha": s.pinned_sha, **delivery_meta,
                "stage1_cmd": build_hf_job_command(s, stage=1, namespace=args.namespace, dry_run=True, portable_home=args.portable_home),
            }
            l_e: dict[str, Any] = {
                "slug": s.slug, "repo_id": s.repo_id, "pinned_sha": s.pinned_sha, **delivery_meta,
                "stage1_cmd": build_hf_job_command(s, stage=1, namespace=args.namespace, dry_run=False, portable_home=args.portable_home),
            }
            if has_s2:
                d_e["stage2_cmd"] = build_hf_job_command(s, stage=2, namespace=args.namespace, dry_run=True, portable_home=args.portable_home)
                l_e["stage2_cmd"] = build_hf_job_command(s, stage=2, namespace=args.namespace, dry_run=False, portable_home=args.portable_home)
            dry_cmds.append(d_e)
            live_cmds.append(l_e)
        plan = {
            "schema": "sili_vertical.v5_hf_jobs_plan.v5",
            "namespace": args.namespace,
            "command_argv_mode": "portable_home_template" if args.portable_home else "resolved_absolute_argv",
            "portable_home_note": (
                "Commands use $HOME/... placeholders for leak-free portability; expand $HOME via shell or "
                "expand_plan_command_argv() before subprocess.run(argv)."
                if args.portable_home
                else "Commands carry resolved absolute script paths suitable for direct subprocess.run(argv)."
            ),
            "staging_revision_note": (
                "Stage-2 commands require an exact 40-char --staging-revision SHA; launch_hf_jobs_batch resolves "
                "the Stage-1 commit SHA automatically after Stage-1 completes."
            ),
            "cost_summary": compute_cost_summary(include_siblings=not args.core_only),
            "dry_run_commands": dry_cmds,
            "live_commands": live_cmds,
        }
        sys.stdout.write(json.dumps(plan, sort_keys=True, indent=2) + "\n")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
