#!/usr/bin/env python3
"""Real layers 0-3 frozen-text calibration/Hessian pilot for Muse Glimmer 1.5 30B (BF16).

Generalizes the verified layer-0 pilot (scripts/calibrate_hessian.py, left
unmodified) to real decoder layers 0, 1, 2, 3 with the same 16 frozen WikiText
validation passages and the same prereg SHA-256 checks (verified BEFORE any
data is read; held-out data is never read).

Hidden-state flow: the genuine layer-0 input embed_norm(embed_tokens(ids)) is
carried through layers 0 -> 1 -> 2 -> 3 sequentially. Exactly ONE real
strict-loaded DecoderLayer is resident at a time; each is released (del +
gc.collect() + mx.clear_cache()) before the next is loaded. For every passage
at every layer, the tapped forward (replicating the installed
Attention/DecoderLayer order exactly) must match the untouched installed
layer output with EXACT equality before that output is used as the next
hidden state; any mismatch halts the run.

Config facts verified from models/bf16/config.json and per instantiated layer:
  layers 0,1,2: layer_types = sliding_attention, layer_rope_theta = 500000.0
                -> sliding mask path create_attention_mask(h, None,
                   window_size=sliding_window) and EagerRoPE applied to q/k.
  layer 3:      layer_types = full_attention, layer_rope_theta = 0
                -> full mask path create_attention_mask(h, None) and NO RoPE
                   (use_rope=False; rope module initialized but never called).

Same four linear-input taps per layer (A post-input_layernorm, B post-sigmoid-
gate attention output, C post-pre_feedforward_layernorm, D post-swiglu), full
FP32 H = X^T X / N per tap per layer (N = 1384) with output-row tiles and
bounded buffers, stored as on-disk FP32 .npy via numpy open_memmap in
per-layer subdirectories (~2 GB per layer, ~8 GB total). Each H is verified:
SHA-256, finite check, symmetry error, independent small-block float64
reference. Peak RSS must stay below 8589934592 bytes (Darwin RUSAGE_SELF
high-water mark) or the run fails.

Exclusions: no cloud, no uploads, no commits, no builds (no Metal / Tier 1
build), no held-out data, no full-model instantiation, never more than one
DecoderLayer resident. Receipt status is PASS_CALIBRATION_LAYERS0_3_TEXT_PILOT
on success; this pilot never claims full calibration, gauge parity, Pareto,
DRQ, Tier 1, or any quality/publish gate. Refuses to overwrite existing
output/receipt; failed artifacts are preserved for diagnosis.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import os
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

from mlx_vlm.models.activations import swiglu
from mlx_vlm.models.base import create_attention_mask, scaled_dot_product_attention
from mlx_vlm.models.muse_glimmer.config import TextConfig
from mlx_vlm.models.muse_glimmer.language import (
    DecoderLayer,
    RMSNormNoScale,
    _finish_mlp,
    _prepare_mlp_input,
)

ROOT = Path(__file__).resolve().parents[1]
PREREG_PATH = ROOT / "prereg_muse_glimmer_15_m1max.json"
MODEL_DIR = ROOT / "models" / "bf16"
CAL_PATH = ROOT / "eval" / "data" / "calibration" / "wikitext.jsonl"
CAL_DIR = ROOT / "eval" / "data" / "calibration"
DEFAULT_OUTPUT_DIR = ROOT / "quant" / "calibration-layers0-3-text"
DEFAULT_RECEIPT_PATH = ROOT / "receipts" / "calibrate-layers0-3-text.json"

PEAK_RSS_LIMIT_BYTES = 8589934592  # 8 GiB, from prereg memory_safety
LAYERS = [0, 1, 2, 3]
EMBED_KEY = "model.language_model.embed_tokens.weight"

# Config facts to verify (from models/bf16/config.json, frozen in prereg).
EXPECTED_LAYER_TYPES = {0: "sliding_attention", 1: "sliding_attention", 2: "sliding_attention", 3: "full_attention"}
EXPECTED_ROPE_THETA = {0: 500000.0, 1: 500000.0, 2: 500000.0, 3: 0.0}  # 0.0 -> NoPE (use_rope=False)
EXPECTED_USE_ROPE = {L: bool(EXPECTED_ROPE_THETA[L]) for L in LAYERS}

H_TILE_ROWS = 256       # output-row tiles for H construction
H_N_CHUNK = 512         # bounded row-chunks over N during accumulation
SYM_TILE_ROWS = 1024    # row tiles for the streamed symmetry check
SHA_CHUNK_BYTES = 4 * 1024 * 1024
REF_BLOCK = 64          # small-block float64 reference size
EMBED_SPOTCHECK_ROWS = 32
HASH_ROW_CHUNK = 2048
ACTIVE_MEMORY_GUARD_BYTES = 512 * 1024 * 1024  # post-release MLX active-memory guard

EXPECTED_SHAPES = {
    "input_layernorm.weight": (6656,),
    "post_attention_layernorm.weight": (6656,),
    "pre_feedforward_layernorm.weight": (6656,),
    "post_feedforward_layernorm.weight": (6656,),
    "self_attn.q_proj.weight": (4096, 6656),
    "self_attn.k_proj.weight": (256, 6656),
    "self_attn.v_proj.weight": (256, 6656),
    "self_attn.gate_proj.weight": (4096, 6656),
    "self_attn.o_proj.weight": (6656, 4096),
    "mlp.gate_proj.weight": (19968, 6656),
    "mlp.up_proj.weight": (19968, 6656),
    "mlp.down_proj.weight": (6656, 19968),
}

TAP_SPECS = {
    "A": {
        "file": "hessian_tapA_post_input_layernorm.npy",
        "description": "post-input_layernorm activation shared by self_attn.q_proj/k_proj/v_proj/gate_proj",
        "consumed_by": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj"],
        "width": 6656,
    },
    "B": {
        "file": "hessian_tapB_post_sigmoid_gate_attn_output.npy",
        "description": "attention output after * sigmoid(attn.gate_proj(x)), consumed by self_attn.o_proj",
        "consumed_by": ["self_attn.o_proj"],
        "width": 4096,
    },
    "C": {
        "file": "hessian_tapC_post_pre_feedforward_layernorm.npy",
        "description": "post-pre_feedforward_layernorm activation shared by mlp.gate_proj/up_proj",
        "consumed_by": ["mlp.gate_proj", "mlp.up_proj"],
        "width": 6656,
    },
    "D": {
        "file": "hessian_tapD_post_swiglu.npy",
        "description": "post-swiglu silu(gate_proj(x)) * up_proj(x), consumed by mlp.down_proj",
        "consumed_by": ["mlp.down_proj"],
        "width": 19968,
    },
}

T0 = time.time()


def log(message: str) -> None:
    elapsed = time.time() - T0
    print(f"[{elapsed:8.1f}s][peak {peak_rss_bytes() / 2**30:6.3f} GiB] {message}", flush=True)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def peak_rss_bytes() -> int:
    """Darwin RUSAGE_SELF high-water mark (ru_maxrss is bytes on Darwin)."""
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def check_peak(phase: str) -> int:
    peak = peak_rss_bytes()
    require(
        peak < PEAK_RSS_LIMIT_BYTES,
        f"peak RSS {peak} bytes at phase {phase} reaches/exceeds limit {PEAK_RSS_LIMIT_BYTES}",
    )
    return peak


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(SHA_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_torch_bf16_chunked(tensor: torch.Tensor) -> str:
    """SHA-256 of the raw BF16 bytes, hashed in bounded row chunks."""
    require(tensor.dtype == torch.bfloat16, f"expected BF16, got {tensor.dtype}")
    view = tensor.view(torch.uint16).numpy()
    digest = hashlib.sha256()
    if view.ndim == 1:
        digest.update(view.tobytes())
        return digest.hexdigest()
    for r0 in range(0, view.shape[0], HASH_ROW_CHUNK):
        digest.update(view[r0 : r0 + HASH_ROW_CHUNK].tobytes())
    return digest.hexdigest()


def torch_bf16_to_mlx(tensor: torch.Tensor) -> mx.array:
    """BF16 uint16-view handoff: torch BF16 -> uint16 numpy -> mx -> BF16 view."""
    require(tensor.dtype == torch.bfloat16, f"expected BF16, got {tensor.dtype}")
    require(tensor.is_contiguous(), "source tensor is not contiguous")
    bits = mx.array(tensor.view(torch.uint16).numpy())
    return bits.view(mx.bfloat16)


def write_json_exclusive(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def rel_or_abs(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def release_mlx_memory() -> None:
    """Return freed MLX buffers to the OS so later phases do not stack on them."""
    gc.collect()
    mx.clear_cache()


def check_active_memory_guard(phase: str) -> int:
    """After a release, MLX active memory must be small (no accidental pinning)."""
    active = int(mx.get_active_memory())
    require(
        active < ACTIVE_MEMORY_GUARD_BYTES,
        f"MLX active memory {active} bytes at phase {phase} exceeds guard {ACTIVE_MEMORY_GUARD_BYTES}",
    )
    return active


# ---------------------------------------------------------------------------
# Prereg verification (before any data is read)
# ---------------------------------------------------------------------------

def load_and_verify_prereg() -> dict:
    prereg_bytes = PREREG_PATH.read_bytes()
    prereg = json.loads(prereg_bytes.decode("utf-8"))
    require(prereg.get("schema") == "muse-glimmer-15-prereg-v1", "unexpected prereg schema")
    require(prereg.get("status") == "FROZEN_BEFORE_QUANTIZATION", "prereg not frozen")
    require(prereg.get("local_only") is True, "prereg is not local-only")
    require(prereg.get("paid_cloud_runs_allowed") is False, "prereg allows cloud")

    tokenizer_sha = sha256_file(MODEL_DIR / "tokenizer.json")
    require(
        tokenizer_sha == prereg["tokenizer_sha256"],
        f"tokenizer SHA-256 {tokenizer_sha} != prereg {prereg['tokenizer_sha256']}",
    )
    cal_entry = next(
        (f for f in prereg["files"] if f["path"] == "eval/data/calibration/wikitext.jsonl"),
        None,
    )
    require(cal_entry is not None, "prereg has no wikitext.jsonl entry")
    cal_sha = sha256_file(CAL_PATH)
    require(
        cal_sha == cal_entry["sha256"],
        f"calibration SHA-256 {cal_sha} != prereg {cal_entry['sha256']}",
    )
    require(CAL_PATH.parent == CAL_DIR, "calibration path escapes calibration dir")
    log("prereg verified: tokenizer + wikitext.jsonl SHA-256 match (data not yet read)")
    return {
        "prereg": prereg,
        "prereg_sha256": hashlib.sha256(prereg_bytes).hexdigest(),
        "tokenizer_sha256": tokenizer_sha,
        "calibration_sha256": cal_sha,
        "calibration_bytes": cal_entry["bytes"],
    }


# ---------------------------------------------------------------------------
# Frozen calibration data (read only after hashes verify)
# ---------------------------------------------------------------------------

def load_frozen_passages() -> tuple[Tokenizer, list[dict], list[list[int]]]:
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    rows = []
    with CAL_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    require(len(rows) == 16, f"expected 16 frozen passages, got {len(rows)}")
    all_ids: list[list[int]] = []
    for row in rows:
        require(set(row) >= {"source_row", "text", "tokens"}, f"bad row keys: {set(row)}")
        ids = tokenizer.encode(row["text"]).ids
        require(
            len(ids) == row["tokens"],
            f"token count mismatch for source_row {row['source_row']}: "
            f"measured {len(ids)} != frozen {row['tokens']}",
        )
        all_ids.append(ids)
    log(f"16 frozen passages tokenized; all token counts match frozen rows; N={sum(len(i) for i in all_ids)}")
    return tokenizer, rows, all_ids


# ---------------------------------------------------------------------------
# Config facts + safe_open per-key location of layers 0-3 tensors + embed
# ---------------------------------------------------------------------------

def verify_config_facts(text_json: dict) -> dict:
    layer_types = text_json["layer_types"]
    rope_thetas = text_json["layer_rope_theta"]
    actual_types = [layer_types[L] for L in LAYERS]
    actual_thetas = [float(rope_thetas[L]) for L in LAYERS]
    require(
        actual_types == [EXPECTED_LAYER_TYPES[L] for L in LAYERS],
        f"layer_types[0:4] {actual_types} != expected {[EXPECTED_LAYER_TYPES[L] for L in LAYERS]}",
    )
    require(
        actual_thetas == [EXPECTED_ROPE_THETA[L] for L in LAYERS],
        f"layer_rope_theta[0:4] {actual_thetas} != expected {[EXPECTED_ROPE_THETA[L] for L in LAYERS]}",
    )
    require(text_json["sliding_window"] == 2048, "sliding_window != 2048")
    facts = {
        "layer_types_0_3": actual_types,
        "layer_rope_theta_0_3": actual_thetas,
        "use_rope_0_3": [bool(t) for t in actual_thetas],
        "sliding_window": text_json["sliding_window"],
        "verified": True,
        "meaning": "layers 0-2 sliding_attention with RoPE (theta 500000.0); layer 3 full_attention NoPE (theta 0 -> use_rope=False)",
    }
    log(f"config facts verified: layers 0-2 sliding+RoPE, layer 3 full-attention NoPE; window={facts['sliding_window']}")
    return facts


def locate_all_keys() -> tuple[dict[int, dict[str, Path]], dict[int, dict[str, tuple[int, ...]]], Path]:
    prefixes = {L: f"model.language_model.layers.{L}." for L in LAYERS}
    locations: dict[int, dict[str, Path]] = {L: {} for L in LAYERS}
    shapes: dict[int, dict[str, tuple[int, ...]]] = {L: {} for L in LAYERS}
    embed_shard: Path | None = None
    shards = sorted(MODEL_DIR.glob("model-*.safetensors"))
    require(len(shards) == 12, f"expected 12 shards, found {len(shards)}")
    for shard in shards:
        with safe_open(shard, framework="pt") as handle:
            for key in handle.keys():
                if key == EMBED_KEY:
                    require(embed_shard is None, "duplicate embed_tokens key")
                    embed_shard = shard
                    continue
                for L, prefix in prefixes.items():
                    if key.startswith(prefix):
                        require(key not in locations[L], f"duplicate tensor {key}")
                        locations[L][key] = shard
                        shapes[L][key] = tuple(handle.get_slice(key).get_shape())
    require(embed_shard is not None, "embed_tokens key not found")
    for L in LAYERS:
        prefix = prefixes[L]
        expected = {prefix + name for name in EXPECTED_SHAPES}
        require(set(locations[L]) == expected, f"layer {L} tensor set differs from audited census")
        for key, shape in shapes[L].items():
            rel = key[len(prefix):]
            require(shape == EXPECTED_SHAPES[rel], f"shape mismatch for {key}: {shape}")
        shard_names = sorted({p.name for p in locations[L].values()})
        log(f"layer {L}: 12 tensors located in {shard_names}")
    log(f"embed_tokens located in {embed_shard.name}")
    return locations, shapes, embed_shard


# ---------------------------------------------------------------------------
# Embed tokens: full key via safe_open + uint16-view handoff, then row gather
# ---------------------------------------------------------------------------

def load_embed(embed_shard: Path, all_ids: list[list[int]]) -> tuple[mx.array, list[int], dict]:
    with safe_open(embed_shard, framework="pt") as handle:
        tensor = handle.get_tensor(EMBED_KEY)
        require(tuple(tensor.shape) == (202048, 6656), f"embed shape {tensor.shape}")
        embed_sha = sha256_torch_bf16_chunked(tensor)
        embed = torch_bf16_to_mlx(tensor)
        del tensor
    mx.eval(embed)
    check_peak("embed_full_key_load")
    log(f"embed_tokens full key loaded via safe_open handoff: {embed.shape} sha256={embed_sha[:16]}...")

    unique_ids = sorted({i for ids in all_ids for i in ids})
    index = mx.array(unique_ids)
    embed_rows = embed[index]
    mx.eval(embed_rows)
    require(embed_rows.shape == (len(unique_ids), 6656), "gathered embed row shape wrong")

    # Independent spot-check of the handoff: re-read sampled rows from disk
    # through a fresh safe_open and require exact equality with gathered rows.
    sample_positions = [
        (k * len(unique_ids)) // EMBED_SPOTCHECK_ROWS for k in range(EMBED_SPOTCHECK_ROWS)
    ]
    with safe_open(embed_shard, framework="pt") as handle:
        for pos in sample_positions:
            row = handle.get_slice(EMBED_KEY)[unique_ids[pos]]
            require(tuple(row.shape) == (6656,), "spot-check row shape wrong")
            reference = torch_bf16_to_mlx(row)
            mx.eval(reference)
            exact = bool(mx.all(reference == embed_rows[pos]).item())
            require(exact, f"embed handoff spot-check mismatch at row {unique_ids[pos]}")
    log(f"embed handoff spot-check exact on {len(sample_positions)} re-read rows; gathering {len(unique_ids)} rows")

    del embed
    release_mlx_memory()
    check_peak("embed_gather")
    info = {
        "source_key": EMBED_KEY,
        "source_shard": embed_shard.name,
        "full_key_shape": [202048, 6656],
        "full_key_dtype": "bfloat16",
        "full_key_sha256": embed_sha,
        "load_method": "safe_open per key + BF16 uint16-view handoff (torch->uint16 numpy->mx.array->view(bfloat16))",
        "unique_token_rows_retained": len(unique_ids),
        "retained_rows_shape": [len(unique_ids), 6656],
        "handoff_spotcheck": {
            "rows": len(sample_positions),
            "method": "independent fresh safe_open get_slice row re-read, exact equality",
            "exact": True,
        },
        "full_matrix_freed_after_gather": True,
        "freed_rationale": "keep peak RSS bounded under the 8 GiB cap while per-layer FP32 H matrices (~1.5 GiB each for tap D) are written; gathered rows are exact copies",
    }
    return embed_rows, unique_ids, info


# ---------------------------------------------------------------------------
# One real DecoderLayer at a time, strict-loaded with its 12 real BF16 tensors
# ---------------------------------------------------------------------------

def build_layer(layer_idx: int, text_config: TextConfig, locations: dict[str, Path]) -> tuple[DecoderLayer, list[dict], dict]:
    prefix = f"model.language_model.layers.{layer_idx}."
    expected_type = EXPECTED_LAYER_TYPES[layer_idx]
    expected_use_rope = EXPECTED_USE_ROPE[layer_idx]

    layer = DecoderLayer(text_config, layer_idx)
    require(layer.is_sliding == (expected_type == "sliding_attention"),
            f"layer {layer_idx} is_sliding={layer.is_sliding} != expected for {expected_type}")
    require(layer.self_attn.use_rope == expected_use_rope,
            f"layer {layer_idx} use_rope={layer.self_attn.use_rope} != expected {expected_use_rope}")

    records: list[dict] = []
    weights: dict[str, mx.array] = {}
    for shard in sorted(set(locations.values())):
        with safe_open(shard, framework="pt") as handle:
            for key in sorted(k for k in locations if locations[k] == shard):
                rel = key[len(prefix):]
                tensor = handle.get_tensor(key)
                require(tuple(tensor.shape) == EXPECTED_SHAPES[rel], f"load shape changed: {key}")
                tensor_sha = sha256_torch_bf16_chunked(tensor)
                weights[rel] = torch_bf16_to_mlx(tensor)
                del tensor
                records.append({
                    "source_key": key,
                    "relative_key": rel,
                    "source_shard": shard.name,
                    "shape": list(EXPECTED_SHAPES[rel]),
                    "dtype": "bfloat16",
                    "sha256": tensor_sha,
                })
    require(len(weights) == 12, f"layer {layer_idx}: expected 12 tensors, loaded {len(weights)}")
    mx.eval(*weights.values())
    layer.load_weights(weights, strict=True)
    del weights

    # Verify loaded parameter dtypes/shapes, then independently re-read every
    # tensor from disk through a fresh safe_open and require exact equality.
    flat = {}

    def flatten(tree: dict, p: str = "") -> None:
        for k, v in tree.items():
            if isinstance(v, dict):
                flatten(v, p + k + ".")
            else:
                flat[p + k] = v

    flatten(layer.parameters())
    require(set(flat) == set(EXPECTED_SHAPES), f"layer {layer_idx} parameter tree mismatch: {sorted(flat)}")
    for rel, arr in flat.items():
        require(arr.dtype == mx.bfloat16, f"layer {layer_idx} loaded dtype not BF16: {rel} {arr.dtype}")
        require(tuple(arr.shape) == EXPECTED_SHAPES[rel], f"layer {layer_idx} loaded shape wrong: {rel}")

    for record in records:
        rel = record["relative_key"]
        with safe_open(locations[record["source_key"]], framework="pt") as handle:
            tensor = handle.get_tensor(record["source_key"])
            reference = torch_bf16_to_mlx(tensor)
            del tensor
        mx.eval(reference)
        exact = bool(mx.all(reference == flat[rel]).item())
        require(exact, f"layer {layer_idx} independent re-read mismatch for {rel}")
        record["strict_loaded"] = True
        record["independent_reread_exact"] = True
        del reference

    facts = {
        "layer": layer_idx,
        "config_layer_type": text_config.layer_types[layer_idx],
        "config_layer_rope_theta": float(text_config.layer_rope_theta[layer_idx]),
        "is_sliding": bool(layer.is_sliding),
        "use_rope": bool(layer.self_attn.use_rope),
        "rope_class": type(layer.self_attn.rope).__name__,
        "rope_applied_in_forward": bool(layer.self_attn.use_rope),
        "attention_scale": float(layer.self_attn.scale),
        "qk_scale_factor": float(layer.self_attn.qk_scale_factor),
        "mask_path": (
            "create_attention_mask(h, None, window_size=sliding_window) [sliding]"
            if layer.is_sliding
            else "create_attention_mask(h, None) [full]"
        ),
    }
    log(f"layer {layer_idx}: strict-loaded 12 BF16 tensors; is_sliding={facts['is_sliding']} "
        f"use_rope={facts['use_rope']} rope={facts['rope_class']} mask_path={facts['mask_path']}")
    log(f"layer {layer_idx}: all 12 tensors verified BF16 + exact vs independent fresh safe_open re-read")
    return layer, records, facts


# ---------------------------------------------------------------------------
# Tapped forward: replicates installed Attention/DecoderLayer order exactly
# ---------------------------------------------------------------------------

def tapped_attention(attn, x: mx.array, mask) -> tuple[mx.array, mx.array]:
    """Mirror of installed Attention.__call__ (cache=None, verify_block=False)."""
    batch, length, _ = x.shape
    queries = attn.q_proj(x).reshape(batch, length, attn.n_heads, attn.head_dim)
    keys = attn.k_proj(x).reshape(batch, length, attn.n_kv_heads, attn.head_dim)
    values = attn.v_proj(x).reshape(batch, length, attn.n_kv_heads, attn.head_dim)

    queries = attn.qk_norm(queries)
    queries = (queries.astype(mx.float32) * attn.qk_scale_factor).astype(queries.dtype)
    queries = queries.transpose(0, 2, 1, 3)
    keys = attn.qk_norm(keys).transpose(0, 2, 1, 3)
    values = values.transpose(0, 2, 1, 3)

    if attn.use_rope:
        offset = 0  # cache is None
        queries = attn.rope(queries, offset=offset)
        keys = attn.rope(keys, offset=offset)

    # cache is None: no update_and_fetch; verify_block=False: plain SDPA path.
    output = scaled_dot_product_attention(
        queries, keys, values, cache=None, scale=attn.scale, mask=mask
    )
    output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
    gated = output * mx.sigmoid(attn.gate_proj(x))  # TAP B
    return attn.o_proj(gated), gated


def tapped_forward(layer: DecoderLayer, x: mx.array, mask) -> tuple[mx.array, dict[str, mx.array]]:
    """Mirror of installed DecoderLayer.__call__ with the four linear-input taps."""
    residual = x
    attn_in = layer.input_layernorm(x)  # TAP A
    attn_out, tap_b = tapped_attention(layer.self_attn, attn_in, mask)
    residual, mlp_input = _prepare_mlp_input(
        residual,
        attn_out,
        layer.post_attention_layernorm.weight,
        layer.pre_feedforward_layernorm.weight,
        layer.post_attention_layernorm.eps,
        layer.pre_feedforward_layernorm.eps,
    )  # TAP C = mlp_input
    sw = swiglu(layer.mlp.gate_proj(mlp_input), layer.mlp.up_proj(mlp_input))  # TAP D
    mlp_out = layer.mlp.down_proj(sw)
    out = _finish_mlp(
        residual,
        mlp_out,
        layer.post_feedforward_layernorm.weight,
        layer.post_feedforward_layernorm.eps,
    )
    return out, {"A": attn_in, "B": tap_b, "C": mlp_input, "D": sw}


# ---------------------------------------------------------------------------
# Per-layer passage runs: parity vs untouched installed layer, then hand off
# ---------------------------------------------------------------------------

def run_layer_passages(
    layer: DecoderLayer,
    layer_idx: int,
    text_config: TextConfig,
    hidden: list[mx.array],
    rows: list[dict],
    all_ids: list[list[int]],
) -> tuple[dict[str, list[np.ndarray]], list[mx.array], list[dict]]:
    taps_np: dict[str, list[np.ndarray]] = {k: [] for k in TAP_SPECS}
    next_hidden: list[mx.array] = []
    records: list[dict] = []
    for i, (row, ids) in enumerate(zip(rows, all_ids)):
        h = hidden[i]
        require(tuple(h.shape) == (1, len(ids), 6656), f"layer {layer_idx} input shape {h.shape}")
        require(h.dtype == mx.bfloat16, f"layer {layer_idx} input dtype {h.dtype}")
        # Installed TextModel mask path for this layer type (cache=None).
        if layer.is_sliding:
            mask = create_attention_mask(h, None, window_size=text_config.sliding_window)
            mask_path = "sliding_window"
        else:
            mask = create_attention_mask(h, None)
            mask_path = "full"
        mask_desc = mask if isinstance(mask, str) else f"array{tuple(mask.shape)}"

        out_ref = layer(h, mask=mask, cache=None)  # untouched installed layer
        out_tap, taps = tapped_forward(layer, h, mask)
        mx.eval(out_ref, out_tap, *taps.values())

        max_abs_diff = float(
            mx.max((out_tap.astype(mx.float32) - out_ref.astype(mx.float32)).abs()).item()
        )
        exact = bool(mx.all(out_tap == out_ref).item())
        require(
            exact and max_abs_diff == 0.0,
            f"PARITY MISMATCH layer {layer_idx} source_row {row['source_row']}: max_abs_diff={max_abs_diff}",
        )
        # Parity verified exact: only now is out_ref used as the next hidden state.
        next_hidden.append(out_ref)
        for name, tap in taps.items():
            arr = np.array(tap[0].astype(mx.float32))
            require(arr.shape == (len(ids), TAP_SPECS[name]["width"]), f"layer {layer_idx} tap {name} shape {arr.shape}")
            require(bool(np.isfinite(arr).all()), f"layer {layer_idx} tap {name} non-finite")
            taps_np[name].append(arr)
        records.append({
            "source_row": row["source_row"],
            "tokens_frozen": row["tokens"],
            "tokens_measured": len(ids),
            "mask": mask_desc,
            "mask_path": mask_path,
            "cache": None,
            "parity_max_abs_diff": max_abs_diff,
            "parity_exact_equal": exact,
        })
        del out_tap, taps
        check_peak(f"layer{layer_idx}_passage_source_row_{row['source_row']}")
    log(f"layer {layer_idx}: all 16 passages parity-exact (max_abs_diff=0.0); taps captured; outputs handed to next layer")
    return taps_np, next_hidden, records


# ---------------------------------------------------------------------------
# FP32 H = X^T X / N with output-row tiles and bounded buffers (open_memmap)
# ---------------------------------------------------------------------------

def compute_h(X: np.ndarray, out_path: Path, n_total: int) -> dict:
    n, width = X.shape
    require(n == n_total, "X row count != N")
    H = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=(width, width))
    tiles = 0
    for r0 in range(0, width, H_TILE_ROWS):
        r1 = min(r0 + H_TILE_ROWS, width)
        G = np.zeros((r1 - r0, width), dtype=np.float32)
        for n0 in range(0, n, H_N_CHUNK):
            n1 = min(n0 + H_N_CHUNK, n)
            Xc = X[n0:n1]
            G += Xc[:, r0:r1].T @ Xc
        H[r0:r1, :] = G / np.float32(n)
        H.flush()
        tiles += 1
        del G
    del H
    return {
        "method": "output-row tiles over H rows; bounded N row-chunks; FP32 accumulate; H = X^T X / N",
        "output_row_tile_rows": H_TILE_ROWS,
        "n_row_chunk": H_N_CHUNK,
        "tiles": tiles,
        "storage": "numpy open_memmap on-disk FP32 .npy",
    }


# ---------------------------------------------------------------------------
# H verification: SHA-256, finite, symmetry error, float64 reference blocks
# ---------------------------------------------------------------------------

class NpyTileReader:
    """Bounded pread-based reader for a C-order FP32 .npy matrix (no mmap)."""

    def __init__(self, path: Path):
        self.path = path
        with path.open("rb") as handle:
            version = np.lib.format.read_magic(handle)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(handle)
            else:
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(handle)
            self.data_offset = handle.tell()
        require(not fortran, "fortran-order npy unsupported")
        require(dtype == np.float32, f"unexpected npy dtype {dtype}")
        require(len(shape) == 2 and shape[0] == shape[1], f"unexpected npy shape {shape}")
        self.shape = shape
        self.fd = os.open(path, os.O_RDONLY)
        self.row_bytes = shape[1] * dtype.itemsize

    def read_rows(self, r0: int, r1: int) -> np.ndarray:
        count = r1 - r0
        buf = os.pread(self.fd, count * self.row_bytes, self.data_offset + r0 * self.row_bytes)
        require(len(buf) == count * self.row_bytes, "short pread")
        return np.frombuffer(buf, dtype=np.float32).reshape(count, self.shape[1])

    def read_block(self, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
        return self.read_rows(r0, r1)[:, c0:c1]

    def close(self) -> None:
        os.close(self.fd)


def ref_block_positions(width: int) -> list[tuple[int, int]]:
    b = REF_BLOCK
    half = width // 2 - b // 2
    return [(0, 0), (half, half), (width - b, width - b), (0, width - b), (width - b, 0)]


def float64_reference_blocks(X: np.ndarray, got_block, r0: int, c0: int, n_total: int) -> dict:
    """Independent float64 recomputation of one H block from X: (X^T X)/N."""
    ref = (X[:, r0 : r0 + REF_BLOCK].astype(np.float64).T
           @ X[:, c0 : c0 + REF_BLOCK].astype(np.float64)) / np.float64(n_total)
    got = got_block.astype(np.float64)
    diff = np.abs(got - ref)
    max_abs = float(diff.max())
    block_scale = float(np.abs(ref).max())
    return {
        "row0": r0,
        "col0": c0,
        "max_abs_diff": max_abs,
        "max_rel_diff_elementwise": float((diff / np.maximum(np.abs(ref), 1e-30)).max()),
        "max_rel_diff_block_scale": max_abs / max(block_scale, 1e-30),
        "ref_block_max_abs": block_scale,
    }


def verify_h(X: np.ndarray, h_path: Path, n_total: int, full_in_ram: bool) -> dict:
    width = X.shape[1]
    result: dict = {"path": h_path.name, "bytes": h_path.stat().st_size}
    result["sha256"] = sha256_file(h_path)

    reader = NpyTileReader(h_path)
    require(reader.shape == (width, width), f"H shape {reader.shape} != {(width, width)}")

    if full_in_ram:
        H = reader.read_rows(0, width)
        result["finite"] = bool(np.isfinite(H).all())
        result["symmetry_max_abs"] = float(np.abs(H - H.T).max())
        result["symmetry_method"] = "full matrix in RAM: max |H - H^T|"
        ref_blocks = [
            float64_reference_blocks(X, H[r0 : r0 + REF_BLOCK, c0 : c0 + REF_BLOCK], r0, c0, n_total)
            for (r0, c0) in ref_block_positions(width)
        ]
        del H
    else:
        finite = True
        sym_max = 0.0
        n_tiles = (width + SYM_TILE_ROWS - 1) // SYM_TILE_ROWS
        bounds = [(i * SYM_TILE_ROWS, min((i + 1) * SYM_TILE_ROWS, width)) for i in range(n_tiles)]
        for i, (r0, r1) in enumerate(bounds):
            Ti = reader.read_rows(r0, r1)
            finite = finite and bool(np.isfinite(Ti).all())
            for j in range(i, n_tiles):
                c0, c1 = bounds[j]
                Tj = reader.read_rows(c0, c1)
                block_ij = Ti[:, c0:c1]
                block_ji = Tj[:, r0:r1]
                err = float(np.abs(block_ij - block_ji.T).max())
                if err > sym_max:
                    sym_max = err
                del Tj, block_ij, block_ji
            del Ti
        result["finite"] = finite
        result["symmetry_max_abs"] = sym_max
        result["symmetry_method"] = f"full block-pair sweep, row tiles of {SYM_TILE_ROWS}, streamed via pread"
        ref_blocks = [
            float64_reference_blocks(X, reader.read_block(r0, r0 + REF_BLOCK, c0, c0 + REF_BLOCK), r0, c0, n_total)
            for (r0, c0) in ref_block_positions(width)
        ]
    reader.close()

    require(result["finite"] is True, f"non-finite values in {h_path.name}")
    result["float64_reference"] = {
        "description": "independent recomputation of H blocks from X in float64: (X_block^T @ X_block)/N",
        "block_size": REF_BLOCK,
        "blocks": ref_blocks,
        "max_abs_diff": max(b["max_abs_diff"] for b in ref_blocks),
        "max_rel_diff_elementwise": max(b["max_rel_diff_elementwise"] for b in ref_blocks),
        "max_rel_diff_block_scale": max(b["max_rel_diff_block_scale"] for b in ref_blocks),
    }
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT_PATH)
    args = parser.parse_args()

    require(not args.output_dir.exists(), f"refusing to overwrite existing output dir {args.output_dir}")
    require(not args.receipt.exists(), f"refusing to overwrite existing receipt {args.receipt}")

    receipt: dict = {
        "schema": "muse-glimmer-15-calibrate-layers0-3-text-v1",
        "status": "FAIL_CALIBRATION_LAYERS0_3_TEXT_PILOT",
        "scope": "REAL_LAYERS0_3_FROZEN_TEXT_CALIBRATION_HESSIAN_PILOT_ONLY",
    }
    try:
        run(args, receipt)
    except Exception as exc:  # preserve artifacts; record failure
        receipt["status"] = "FAIL_CALIBRATION_LAYERS0_3_TEXT_PILOT"
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        receipt["peak_rss_bytes"] = peak_rss_bytes()
        receipt["peak_rss_limit_bytes"] = PEAK_RSS_LIMIT_BYTES
        receipt["finished_utc"] = utc_now()
        try:
            write_json_exclusive(args.receipt, receipt)
            log(f"failure receipt written to {args.receipt}")
        except Exception as write_exc:
            log(f"could not write failure receipt: {write_exc}")
        log(f"FAILED: {type(exc).__name__}: {exc}")
        raise SystemExit(1) from exc


def run(args: argparse.Namespace, receipt: dict) -> None:
    started = utc_now()
    log("=== layers 0-3 frozen-text calibration/Hessian pilot starting ===")
    log(f"python={sys.version.split()[0]} mlx={mx.__version__} numpy={np.__version__} "
        f"torch={torch.__version__} platform={platform.platform()}")
    log(f"mx.default_device={mx.default_device()} metal_available={mx.metal.is_available()}")

    # 1. Prereg hash verification BEFORE reading any data.
    ver = load_and_verify_prereg()
    prereg = ver["prereg"]

    # 2. Frozen calibration passages (only now is data read).
    tokenizer, rows, all_ids = load_frozen_passages()
    n_total = sum(len(ids) for ids in all_ids)

    # 3. Config facts + per-key location of layers 0-3 tensors and embed key.
    config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    require(config.get("model_type") == "muse_glimmer", "unexpected model_type")
    text_json = config["text_config"]
    config_facts = verify_config_facts(text_json)
    kwargs = {k: v for k, v in text_json.items() if k in inspect.signature(TextConfig).parameters}
    text_config = TextConfig(**kwargs)
    require(text_config.hidden_size == 6656, "hidden_size mismatch")
    require(text_config.intermediate_size == 19968, "intermediate_size mismatch")
    require(text_config.num_attention_heads == 32, "num_attention_heads mismatch")
    require(text_config.num_key_value_heads == 2, "num_key_value_heads mismatch")
    require(text_config.head_dim == 128, "head_dim mismatch")
    locations, shapes, embed_shard = locate_all_keys()

    # 4. Embed tokens: full key via safe_open + uint16-view handoff.
    embed_rows, unique_ids, embed_info = load_embed(embed_shard, all_ids)
    embed_norm = RMSNormNoScale(text_config.rms_norm_eps)  # parameter-free input norm

    # 5. Genuine layer-0 input hidden states: embed_norm(embed_tokens(ids)).
    pos_of = {tok_id: i for i, tok_id in enumerate(unique_ids)}
    hidden: list[mx.array] = []
    for ids in all_ids:
        x_ids = mx.array([pos_of[i] for i in ids])[None, :]
        hidden.append(embed_norm(embed_rows[x_ids]))
    mx.eval(*hidden)
    for h, ids in zip(hidden, all_ids):
        require(tuple(h.shape) == (1, len(ids), 6656), f"initial hidden shape {h.shape}")
        require(h.dtype == mx.bfloat16, f"initial hidden dtype {h.dtype}")
    del embed_rows, embed_norm
    release_mlx_memory()
    active = check_active_memory_guard("post_embed_release")
    log(f"initial hidden states ready (16 passages, BF16); MLX active after embed release: {active / 2**20:.1f} MiB")

    # 6. Sequential layer loop: one strict-loaded DecoderLayer resident at a time.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    log(f"created output dir {args.output_dir}")
    layers_receipt: list[dict] = []
    for layer_idx in LAYERS:
        input_source = (
            "embed_norm(embed_tokens(ids)) [genuine layer-0 input]"
            if layer_idx == 0
            else f"parity-verified untouched output of layer {layer_idx - 1}"
        )
        layer, tensor_records, layer_facts = build_layer(layer_idx, text_config, locations[layer_idx])
        check_peak(f"layer{layer_idx}_loaded")

        taps_np, next_hidden, passage_records = run_layer_passages(
            layer, layer_idx, text_config, hidden, rows, all_ids
        )
        parity_max = max(p["parity_max_abs_diff"] for p in passage_records)
        parity_all_exact = all(p["parity_exact_equal"] for p in passage_records)
        require(parity_all_exact and parity_max == 0.0, f"layer {layer_idx} parity not exact")

        # Release this layer BEFORE H computation and before the next layer loads.
        del layer
        release_mlx_memory()
        active = check_active_memory_guard(f"layer{layer_idx}_released")
        log(f"layer {layer_idx} released (one-resident-at-a-time); MLX active: {active / 2**20:.1f} MiB")

        # Assemble FP32 tap matrices and compute/verify H per tap in the
        # per-layer subdirectory.
        layer_dir = args.output_dir / f"layer{layer_idx}"
        layer_dir.mkdir(parents=True, exist_ok=False)
        X = {name: np.concatenate(parts, axis=0) for name, parts in taps_np.items()}
        del taps_np
        for name, arr in X.items():
            require(arr.shape == (n_total, TAP_SPECS[name]["width"]), f"layer {layer_idx} X_{name} shape {arr.shape}")
            require(arr.dtype == np.float32, f"layer {layer_idx} X_{name} dtype {arr.dtype}")
        taps_receipt: dict[str, dict] = {}
        for name, spec in TAP_SPECS.items():
            h_path = layer_dir / spec["file"]
            t0 = time.time()
            construction = compute_h(X[name], h_path, n_total)
            log(f"layer {layer_idx} tap {name}: H {spec['width']}x{spec['width']} FP32 written in {time.time()-t0:.1f}s "
                f"({h_path.stat().st_size} bytes)")
            check_peak(f"layer{layer_idx}_h_construction_tap_{name}")
            full_in_ram = spec["width"] <= 6656
            t0 = time.time()
            verification = verify_h(X[name], h_path, n_total, full_in_ram=full_in_ram)
            log(f"layer {layer_idx} tap {name}: verified in {time.time()-t0:.1f}s sha256={verification['sha256'][:16]}... "
                f"finite={verification['finite']} sym_max_abs={verification['symmetry_max_abs']:.3e} "
                f"f64_ref_max_abs={verification['float64_reference']['max_abs_diff']:.3e} "
                f"f64_ref_max_rel_block={verification['float64_reference']['max_rel_diff_block_scale']:.3e}")
            check_peak(f"layer{layer_idx}_h_verification_tap_{name}")
            taps_receipt[name] = {
                "tap": name,
                "description": spec["description"],
                "consumed_by": spec["consumed_by"],
                "width": spec["width"],
                "N": n_total,
                "X_dtype": "float32 (exact cast of BF16 tap activations)",
                "X_shape": list(X[name].shape),
                "H_file": f"layer{layer_idx}/{spec['file']}",
                "H_shape": [spec["width"], spec["width"]],
                "H_dtype": "float32",
                "H_definition": "H = X^T X / N (full FP32, no BF16 downcast)",
                "construction": construction,
                "verification": verification,
            }
            del X[name]
            gc.collect()
        del X

        layer_metadata = {
            "schema": "muse-glimmer-15-calibration-layer-text-metadata-v1",
            "created_utc": utc_now(),
            "status": "PASS_CALIBRATION_LAYERS0_3_TEXT_PILOT",
            "layer_index": layer_idx,
            "input_source": input_source,
            "N": n_total,
            "passages": len(rows),
            "layer_facts": layer_facts,
            "hessian_definition": "H = X^T X / N per tap, full FP32, X = FP32 cast of BF16 tap activations",
            "taps": taps_receipt,
        }
        write_json_exclusive(layer_dir / "metadata.json", layer_metadata)

        layers_receipt.append({
            "layer": layer_idx,
            "input_source": input_source,
            "layer_facts": layer_facts,
            "tensors": tensor_records,
            "strict_load": {
                "method": "DecoderLayer.load_weights(weights, strict=True) with exactly the 12 real BF16 tensors",
                "tensor_count": len(tensor_records),
                "all_bfloat16_after_load": True,
                "independent_reread_exact_all": True,
                "released_before_next_layer": True,
            },
            "passages": {
                "count": len(rows),
                "run_mode": "each passage independent, batch=1, cache=None, RoPE offset=0 (RoPE layers only)",
                "token_counts_verified_against_frozen_rows": True,
                "records": passage_records,
            },
            "parity": {
                "description": "tapped forward vs untouched installed DecoderLayer on the same input, per passage; exact equality required before output is used as next hidden state",
                "all_passages_exact_equal": parity_all_exact,
                "max_abs_diff": parity_max,
            },
            "taps": taps_receipt,
            "metadata_path": f"layer{layer_idx}/metadata.json",
            "h_bytes_on_disk": sum(t["verification"]["bytes"] for t in taps_receipt.values()),
        })

        # Hand the parity-verified outputs to the next layer.
        hidden = next_hidden
        check_peak(f"layer{layer_idx}_complete")
        log(f"=== layer {layer_idx} complete ===")

    del hidden
    release_mlx_memory()

    # 7. Final peak-RSS enforcement (strictly below the cap).
    peak = check_peak("final")
    require(peak < PEAK_RSS_LIMIT_BYTES, f"peak RSS {peak} not below {PEAK_RSS_LIMIT_BYTES}")

    all_parity_exact = all(l["parity"]["all_passages_exact_equal"] for l in layers_receipt)
    global_parity_max = max(l["parity"]["max_abs_diff"] for l in layers_receipt)
    require(all_parity_exact and global_parity_max == 0.0, "global parity not exact")

    # 8. Global receipt (exclusive create) with measured evidence only.
    receipt.update({
        "status": "PASS_CALIBRATION_LAYERS0_3_TEXT_PILOT",
        "started_utc": started,
        "finished_utc": utc_now(),
        "scope": "REAL_LAYERS0_3_FROZEN_TEXT_CALIBRATION_HESSIAN_PILOT_ONLY",
        "not_claimed": [
            "FULL_CALIBRATION", "FINAL_TIER1", "TIER1_ALLOCATION", "GAUGE_PARITY",
            "PARETO", "DRQ", "QUALITY_GATES", "PUBLISH_GATES", "G0_G6",
        ],
        "disclaimers": (
            "Layers 0-3 calibration/Hessian pilot only. Does not claim full calibration, "
            "final Tier 1, gauge parity, Pareto, DRQ, or any quality/publish gate. Local only; "
            "no cloud; no uploads; no commits; no builds (no Metal/Tier 1 build started); "
            "held-out data never read; exactly one DecoderLayer resident at a time."
        ),
        "local_only": True,
        "cloud_used": False,
        "builds_started": False,
        "held_out_data_read": False,
        "environment": {
            "python": sys.version.split()[0],
            "mlx": mx.__version__,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "platform": platform.platform(),
            "mx_default_device": str(mx.default_device()),
            "metal_available": bool(mx.metal.is_available()),
        },
        "prereg": {
            "path": PREREG_PATH.name,
            "sha256": ver["prereg_sha256"],
            "schema": prereg["schema"],
            "status": prereg["status"],
            "random_seed": prereg["random_seed"],
        },
        "integrity": {
            "tokenizer_path": "models/bf16/tokenizer.json",
            "tokenizer_sha256": ver["tokenizer_sha256"],
            "tokenizer_sha256_matches_prereg": True,
            "calibration_path": "eval/data/calibration/wikitext.jsonl",
            "calibration_sha256": ver["calibration_sha256"],
            "calibration_sha256_matches_prereg": True,
            "verified_before_data_read": True,
        },
        "model": {
            "repository": prereg["model_repositories"]["bf16"]["repo"],
            "revision": prereg["model_repositories"]["bf16"]["revision"],
            "config_model_type": "muse_glimmer",
            "text_config": {
                "hidden_size": text_config.hidden_size,
                "intermediate_size": text_config.intermediate_size,
                "num_attention_heads": text_config.num_attention_heads,
                "num_key_value_heads": text_config.num_key_value_heads,
                "head_dim": text_config.head_dim,
                "rms_norm_eps": text_config.rms_norm_eps,
                "post_norm_eps": text_config.post_norm_eps,
                "sliding_window": text_config.sliding_window,
                "qk_scale_factor": text_config.qk_scale_factor,
            },
        },
        "config_facts": config_facts,
        "instantiated_modules": [
            "mlx_vlm.models.muse_glimmer.language.DecoderLayer(text_config, layer_idx) — exactly one real DecoderLayer resident at a time, strict-loaded and released before the next (layers 0,1,2,3 sequentially)",
            "mlx_vlm.models.muse_glimmer.language.RMSNormNoScale(rms_norm_eps) — parameter-free embed_norm input norm",
        ],
        "full_model_instantiated": False,
        "whole_shard_mx_load_used": False,
        "max_resident_decoder_layers": 1,
        "hidden_state_flow": (
            "layer 0 input = embed_norm(embed_tokens(ids)); each layer's parity-verified "
            "untouched output (exact equality with the tapped forward required first) is the "
            "next layer's input; layers 0->1->2->3 sequential"
        ),
        "embed": embed_info,
        "layers": layers_receipt,
        "parity": {
            "requirement": "exact tapped-vs-untouched equality for every passage at every layer before the output is used as the next hidden state; halt on mismatch",
            "all_layers_all_passages_exact_equal": all_parity_exact,
            "max_abs_diff_over_all_layers_passages": global_parity_max,
            "halted_on_mismatch": False,
            "per_layer_max_abs_diff": {str(l["layer"]): l["parity"]["max_abs_diff"] for l in layers_receipt},
        },
        "hessian": {
            "definition": "H = X^T X / N per tap per layer",
            "N": n_total,
            "dtype": "float32 (full FP32; no BF16 H)",
            "x_source": "FP32 exact cast of BF16 tap activations captured during the parity-checked tapped forward at each layer",
            "construction": "output-row tiles + bounded N row-chunks, numpy open_memmap on-disk FP32 .npy, per-layer subdirectories",
            "layers": LAYERS,
            "total_h_bytes_on_disk": sum(l["h_bytes_on_disk"] for l in layers_receipt),
            "per_layer_h_bytes": {str(l["layer"]): l["h_bytes_on_disk"] for l in layers_receipt},
        },
        "peak_rss_bytes": peak,
        "peak_rss_limit_bytes": PEAK_RSS_LIMIT_BYTES,
        "peak_rss_scope": "DARWIN_RUSAGE_SELF_HIGH_WATER_MARK (ru_maxrss bytes on Darwin)",
        "peak_rss_below_limit": True,
        "mlx_peak_memory_bytes": int(mx.get_peak_memory()),
        "output_dir": rel_or_abs(args.output_dir),
        "receipt_path": rel_or_abs(args.receipt),
    })
    write_json_exclusive(args.receipt, receipt)

    summary = {
        "status": receipt["status"],
        "receipt": str(args.receipt),
        "output_dir": str(args.output_dir),
        "N": n_total,
        "peak_rss_bytes": peak,
        "peak_rss_limit_bytes": PEAK_RSS_LIMIT_BYTES,
        "parity_all_layers_all_passages_exact": all_parity_exact,
        "parity_max_abs_diff": global_parity_max,
        "total_h_bytes_on_disk": receipt["hessian"]["total_h_bytes_on_disk"],
        "layers": {
            str(l["layer"]): {
                "input_source": l["input_source"],
                "is_sliding": l["layer_facts"]["is_sliding"],
                "use_rope": l["layer_facts"]["use_rope"],
                "parity_max_abs_diff": l["parity"]["max_abs_diff"],
                "h_bytes": l["h_bytes_on_disk"],
                "taps": {
                    name: {
                        "H_shape": t["H_shape"],
                        "N": t["N"],
                        "H_sha256": t["verification"]["sha256"],
                        "H_bytes": t["verification"]["bytes"],
                        "finite": t["verification"]["finite"],
                        "symmetry_max_abs": t["verification"]["symmetry_max_abs"],
                        "float64_ref_max_abs_diff": t["verification"]["float64_reference"]["max_abs_diff"],
                        "float64_ref_max_rel_diff_block_scale": t["verification"]["float64_reference"]["max_rel_diff_block_scale"],
                    }
                    for name, t in l["taps"].items()
                },
            }
            for l in layers_receipt
        },
    }
    print("=== PILOT SUMMARY ===")
    print(json.dumps(summary, indent=2, sort_keys=True))
    log("=== PASS_CALIBRATION_LAYERS0_3_TEXT_PILOT ===")


if __name__ == "__main__":
    main()
