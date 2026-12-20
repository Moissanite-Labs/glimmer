#!/usr/bin/env python3
"""Real layer-0 frozen-text calibration/Hessian pilot for Muse Glimmer 1.5 30B (BF16).

Scope (pilot only):
  * Uses ONLY the 16 frozen WikiText validation passages in
    eval/data/calibration/wikitext.jsonl and the local models/bf16 tokenizer.
    Tokenizer and calibration SHA-256 are verified against
    prereg_muse_glimmer_15_m1max.json BEFORE any data is read. Held-out data
    is never read.
  * Loads embed_tokens by safe_open, per key, with the BF16 uint16-view
    handoff (torch BF16 -> uint16 numpy view -> mx.array -> view(mx.bfloat16)).
    Never mx.load a whole shard; never instantiate the full Model.
  * Instantiates exactly one real installed DecoderLayer for layer 0 and
    strict-loads its 12 real BF16 tensors, one key at a time via safe_open.
  * Runs each passage independently with cache=None and the correct causal
    mask (layer 0 is sliding_attention, window 2048; all frozen passages are
    shorter than the window, so the installed mask path yields "causal").
  * Captures four linear-input taps while replicating the installed
    Attention/DecoderLayer forward order exactly:
      A  post-input_layernorm          (consumed by q/k/v/attn.gate_proj)  width 6656
      B  post-sigmoid-gate attn output (consumed by self_attn.o_proj)       width 4096
      C  post-pre_feedforward_layernorm(consumed by mlp.gate/up_proj)      width 6656
      D  post-swiglu                   (consumed by mlp.down_proj)          width 19968
  * Compares the tapped layer output against the untouched installed layer on
    the same real input for every passage; requires exact equality and halts
    on any mismatch.
  * Computes full FP32 H = X^T X / N per tap (X = FP32 cast of the BF16 tap
    activations, N = total token rows) with output-row tiles and bounded
    buffers, stored as on-disk FP32 .npy via numpy open_memmap. No BF16 H.
  * Verifies each H: SHA-256, finite check, symmetry error, and an
    independent small-block float64 reference check recomputed from X.
  * Enforces peak RSS < 8589934592 bytes (Darwin RUSAGE_SELF high-water mark)
    and fails if exceeded.

Exclusions: no cloud, no uploads, no commits, no builds (no Metal / Tier 1
build), no held-out data, no full-model instantiation. Receipt status is
PASS_CALIBRATION_PILOT_ONLY on success; this pilot never claims final Tier 1,
gauge parity, Pareto, DRQ, or any quality/publish gate.

Refuses to overwrite existing output/receipt; failed artifacts are preserved
for diagnosis.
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
DEFAULT_OUTPUT_DIR = ROOT / "quant" / "calibration-layer0-text"
DEFAULT_RECEIPT_PATH = ROOT / "receipts" / "calibrate-layer0-text.json"

PEAK_RSS_LIMIT_BYTES = 8589934592  # 8 GiB, from prereg memory_safety
LAYER_IDX = 0
LAYER_PREFIX = f"model.language_model.layers.{LAYER_IDX}."
EMBED_KEY = "model.language_model.embed_tokens.weight"

H_TILE_ROWS = 256       # output-row tiles for H construction
H_N_CHUNK = 512         # bounded row-chunks over N during accumulation
SYM_TILE_ROWS = 1024    # row tiles for the streamed symmetry check
SHA_CHUNK_BYTES = 4 * 1024 * 1024
REF_BLOCK = 64          # small-block float64 reference size
REF_BLOCKS_PER_TAP = 5
EMBED_SPOTCHECK_ROWS = 32
HASH_ROW_CHUNK = 2048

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

def load_frozen_passages(ver: dict) -> tuple[Tokenizer, list[dict], list[list[int]]]:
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
# Safe_open per-key location of layer-0 tensors + embed_tokens
# ---------------------------------------------------------------------------

def locate_keys() -> tuple[dict[str, Path], dict[str, tuple[int, ...]], Path]:
    locations: dict[str, Path] = {}
    shapes: dict[str, tuple[int, ...]] = {}
    embed_shard: Path | None = None
    shards = sorted(MODEL_DIR.glob("model-*.safetensors"))
    require(len(shards) == 12, f"expected 12 shards, found {len(shards)}")
    for shard in shards:
        with safe_open(shard, framework="pt") as handle:
            for key in handle.keys():
                if key.startswith(LAYER_PREFIX):
                    require(key not in locations, f"duplicate tensor {key}")
                    locations[key] = shard
                    shapes[key] = tuple(handle.get_slice(key).get_shape())
                elif key == EMBED_KEY:
                    require(embed_shard is None, "duplicate embed_tokens key")
                    embed_shard = shard
    require(embed_shard is not None, "embed_tokens key not found")
    expected = {LAYER_PREFIX + name for name in EXPECTED_SHAPES}
    require(set(locations) == expected, "layer-0 tensor set differs from audited census")
    for key, shape in shapes.items():
        rel = key[len(LAYER_PREFIX):]
        require(shape == EXPECTED_SHAPES[rel], f"shape mismatch for {key}: {shape}")
    log(f"located 12 layer-0 tensors + embed_tokens in {[p.name for p in sorted(set(locations.values()) | {embed_shard})]}")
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
        "freed_rationale": "keep peak RSS bounded under the 8 GiB cap while the 19968-wide FP32 H (~1.5 GiB) is written; gathered rows are exact copies",
    }
    return embed_rows, unique_ids, info


# ---------------------------------------------------------------------------
# One real DecoderLayer, strict-loaded with its 12 real BF16 tensors
# ---------------------------------------------------------------------------

def build_layer(locations: dict[str, Path]) -> tuple[DecoderLayer, TextConfig, list[dict]]:
    config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    require(config.get("model_type") == "muse_glimmer", "unexpected model_type")
    text_json = config["text_config"]
    kwargs = {
        k: v for k, v in text_json.items() if k in inspect.signature(TextConfig).parameters
    }
    text_config = TextConfig(**kwargs)
    require(text_config.hidden_size == 6656, "hidden_size mismatch")
    require(text_config.intermediate_size == 19968, "intermediate_size mismatch")
    require(text_config.num_attention_heads == 32, "num_attention_heads mismatch")
    require(text_config.num_key_value_heads == 2, "num_key_value_heads mismatch")
    require(text_config.head_dim == 128, "head_dim mismatch")
    require(text_config.layer_types[LAYER_IDX] == "sliding_attention", "layer 0 not sliding")
    require(bool(text_config.layer_rope_theta[LAYER_IDX]), "layer 0 rope disabled")

    layer = DecoderLayer(text_config, LAYER_IDX)
    require(layer.is_sliding is True, "layer.is_sliding mismatch")
    require(layer.self_attn.use_rope is True, "attention use_rope mismatch")

    records: list[dict] = []
    weights: dict[str, mx.array] = {}
    for shard in sorted(set(locations.values())):
        with safe_open(shard, framework="pt") as handle:
            for key in sorted(k for k in locations if locations[k] == shard):
                rel = key[len(LAYER_PREFIX):]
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
    require(len(weights) == 12, f"expected 12 tensors, loaded {len(weights)}")
    mx.eval(*weights.values())
    layer.load_weights(weights, strict=True)
    del weights
    log("strict-loaded 12 real BF16 tensors into the single real DecoderLayer (layer 0)")

    # Verify loaded parameter dtypes/shapes, then independently re-read every
    # tensor from disk through a fresh safe_open and require exact equality.
    flat = {}
    def flatten(tree: dict, prefix: str = "") -> None:
        for k, v in tree.items():
            if isinstance(v, dict):
                flatten(v, prefix + k + ".")
            else:
                flat[prefix + k] = v
    flatten(layer.parameters())
    require(set(flat) == set(EXPECTED_SHAPES), f"parameter tree mismatch: {sorted(flat)}")
    for rel, arr in flat.items():
        require(arr.dtype == mx.bfloat16, f"loaded dtype not BF16: {rel} {arr.dtype}")
        require(tuple(arr.shape) == EXPECTED_SHAPES[rel], f"loaded shape wrong: {rel}")

    for record in records:
        rel = record["relative_key"]
        with safe_open(locations[record["source_key"]], framework="pt") as handle:
            tensor = handle.get_tensor(record["source_key"])
            reference = torch_bf16_to_mlx(tensor)
            del tensor
        mx.eval(reference)
        exact = bool(mx.all(reference == flat[rel]).item())
        require(exact, f"independent re-read mismatch for {rel}")
        record["strict_loaded"] = True
        record["independent_reread_exact"] = True
        del reference
    check_peak("layer_strict_load_and_reread")
    log("all 12 tensors verified BF16 + exact vs independent fresh safe_open re-read")
    return layer, text_config, records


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
# Passage runs: independent, cache=None, parity vs untouched installed layer
# ---------------------------------------------------------------------------

def run_passages(
    layer: DecoderLayer,
    embed_norm: RMSNormNoScale,
    text_config: TextConfig,
    embed_rows: mx.array,
    unique_ids: list[int],
    rows: list[dict],
    all_ids: list[list[int]],
) -> tuple[dict[str, np.ndarray], list[dict], int]:
    pos_of = {tok_id: i for i, tok_id in enumerate(unique_ids)}
    taps_np: dict[str, list[np.ndarray]] = {k: [] for k in TAP_SPECS}
    passage_records: list[dict] = []
    n_total = 0
    for row, ids in zip(rows, all_ids):
        pos_ids = [pos_of[i] for i in ids]
        x_ids = mx.array(pos_ids)[None, :]
        h = embed_norm(embed_rows[x_ids])
        require(h.dtype == mx.bfloat16, f"input dtype {h.dtype}")
        # Installed TextModel mask path for a sliding layer with cache=None.
        mask = create_attention_mask(h, None, window_size=text_config.sliding_window)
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
            f"PARITY MISMATCH source_row {row['source_row']}: max_abs_diff={max_abs_diff}",
        )
        n_total += len(ids)
        for name, tap in taps.items():
            arr = np.array(tap[0].astype(mx.float32))
            require(arr.shape == (len(ids), TAP_SPECS[name]["width"]), f"tap {name} shape {arr.shape}")
            require(bool(np.isfinite(arr).all()), f"tap {name} non-finite")
            taps_np[name].append(arr)
        passage_records.append({
            "source_row": row["source_row"],
            "tokens_frozen": row["tokens"],
            "tokens_measured": len(ids),
            "mask": mask_desc,
            "cache": None,
            "parity_max_abs_diff": max_abs_diff,
            "parity_exact_equal": exact,
        })
        del out_ref, out_tap, taps, h, x_ids
        check_peak(f"passage_source_row_{row['source_row']}")
        log(f"passage source_row={row['source_row']} tokens={len(ids)} mask={mask_desc} parity exact (max_abs_diff=0.0)")

    X = {name: np.concatenate(parts, axis=0) for name, parts in taps_np.items()}
    for name, arr in X.items():
        require(arr.shape == (n_total, TAP_SPECS[name]["width"]), f"X_{name} shape {arr.shape}")
        require(arr.dtype == np.float32, f"X_{name} dtype {arr.dtype}")
    log(f"all 16 passages parity-exact; assembled FP32 tap matrices, N={n_total}")
    return X, passage_records, n_total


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


def verify_h(
    X: np.ndarray,
    h_path: Path,
    n_total: int,
    full_in_ram: bool,
) -> dict:
    width = X.shape[1]
    result: dict = {"path": h_path.name, "bytes": h_path.stat().st_size}
    result["sha256"] = sha256_file(h_path)

    reader = NpyTileReader(h_path)
    require(reader.shape == (width, width), f"H shape {reader.shape} != {(width, width)}")

    # Finite check + symmetry error.
    if full_in_ram:
        H = reader.read_rows(0, width)
        result["finite"] = bool(np.isfinite(H).all())
        result["symmetry_max_abs"] = float(np.abs(H - H.T).max())
        result["symmetry_method"] = "full matrix in RAM: max |H - H^T|"
        ref_blocks = [
            float64_reference_blocks(
                X, H[r0 : r0 + REF_BLOCK, c0 : c0 + REF_BLOCK], r0, c0, n_total
            )
            for (r0, c0) in ref_block_positions(width)
        ]
        del H
    else:
        finite = True
        sym_max = 0.0
        n_tiles = (width + SYM_TILE_ROWS - 1) // SYM_TILE_ROWS
        bounds = [
            (i * SYM_TILE_ROWS, min((i + 1) * SYM_TILE_ROWS, width)) for i in range(n_tiles)
        ]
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
            float64_reference_blocks(
                X, reader.read_block(r0, r0 + REF_BLOCK, c0, c0 + REF_BLOCK), r0, c0, n_total
            )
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
        "schema": "muse-glimmer-15-calibrate-layer0-text-v1",
        "status": "FAIL_CALIBRATION_PILOT",
        "scope": "REAL_LAYER0_FROZEN_TEXT_CALIBRATION_HESSIAN_PILOT_ONLY",
    }
    try:
        run(args, receipt)
    except Exception as exc:  # preserve artifacts; record failure
        receipt["status"] = "FAIL_CALIBRATION_PILOT"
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
    log("=== layer-0 frozen-text calibration/Hessian pilot starting ===")
    log(f"python={sys.version.split()[0]} mlx={mx.__version__} numpy={np.__version__} "
        f"torch={torch.__version__} platform={platform.platform()}")
    log(f"mx.default_device={mx.default_device()} metal_available={mx.metal.is_available()}")

    # 1. Prereg hash verification BEFORE reading any data.
    ver = load_and_verify_prereg()
    prereg = ver["prereg"]

    # 2. Frozen calibration passages (only now is data read).
    tokenizer, rows, all_ids = load_frozen_passages(ver)
    n_total = sum(len(ids) for ids in all_ids)

    # 3. Locate layer-0 tensors + embed key via safe_open headers.
    locations, shapes, embed_shard = locate_keys()

    # 4. Embed tokens: full key via safe_open + uint16-view handoff.
    embed_rows, unique_ids, embed_info = load_embed(embed_shard, all_ids)

    # 5. One real DecoderLayer, strict-loaded with 12 real BF16 tensors.
    layer, text_config, tensor_records = build_layer(locations)
    embed_norm = RMSNormNoScale(text_config.rms_norm_eps)  # parameter-free input norm

    # 6. Independent passage runs with parity vs the untouched installed layer.
    X, passage_records, n_total = run_passages(
        layer, embed_norm, text_config, embed_rows, unique_ids, rows, all_ids
    )
    require(n_total == sum(r["tokens"] for r in rows), "N mismatch vs frozen rows")
    parity_max = max(p["parity_max_abs_diff"] for p in passage_records)
    parity_all_exact = all(p["parity_exact_equal"] for p in passage_records)
    require(parity_all_exact and parity_max == 0.0, "parity not exact")

    # The layer and embedding rows are no longer needed; release their MLX
    # buffers so H construction/verification does not stack on top of them.
    del layer, embed_norm, embed_rows
    release_mlx_memory()
    check_peak("post_passages_release")

    # 7. FP32 H per tap, output-row tiles, on-disk open_memmap.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    log(f"created output dir {args.output_dir}")
    taps_receipt: dict[str, dict] = {}
    for name, spec in TAP_SPECS.items():
        h_path = args.output_dir / spec["file"]
        t0 = time.time()
        construction = compute_h(X[name], h_path, n_total)
        log(f"tap {name}: H {spec['width']}x{spec['width']} FP32 written in {time.time()-t0:.1f}s "
            f"({h_path.stat().st_size} bytes)")
        check_peak(f"h_construction_tap_{name}")
        full_in_ram = spec["width"] <= 6656
        t0 = time.time()
        verification = verify_h(X[name], h_path, n_total, full_in_ram=full_in_ram)
        log(f"tap {name}: verified in {time.time()-t0:.1f}s sha256={verification['sha256'][:16]}... "
            f"finite={verification['finite']} sym_max_abs={verification['symmetry_max_abs']:.3e} "
            f"f64_ref_max_abs={verification['float64_reference']['max_abs_diff']:.3e} "
            f"f64_ref_max_rel_block={verification['float64_reference']['max_rel_diff_block_scale']:.3e}")
        check_peak(f"h_verification_tap_{name}")
        taps_receipt[name] = {
            "tap": name,
            "description": spec["description"],
            "consumed_by": spec["consumed_by"],
            "width": spec["width"],
            "N": n_total,
            "X_dtype": "float32 (exact cast of BF16 tap activations)",
            "X_shape": list(X[name].shape),
            "H_file": spec["file"],
            "H_shape": [spec["width"], spec["width"]],
            "H_dtype": "float32",
            "H_definition": "H = X^T X / N (full FP32, no BF16 downcast)",
            "construction": construction,
            "verification": verification,
        }
        del X[name]
        gc.collect()

    # 8. Metadata sidecar in the output dir (exclusive create).
    metadata = {
        "schema": "muse-glimmer-15-calibration-layer0-text-metadata-v1",
        "created_utc": utc_now(),
        "status": "PASS_CALIBRATION_PILOT_ONLY",
        "layer_index": LAYER_IDX,
        "N": n_total,
        "passages": len(rows),
        "hessian_definition": "H = X^T X / N per tap, full FP32, X = FP32 cast of BF16 tap activations",
        "taps": taps_receipt,
    }
    write_json_exclusive(args.output_dir / "metadata.json", metadata)

    # 9. Final peak-RSS enforcement (strictly below the cap).
    peak = check_peak("final")
    require(peak < PEAK_RSS_LIMIT_BYTES, f"peak RSS {peak} not below {PEAK_RSS_LIMIT_BYTES}")

    # 10. Receipt (exclusive create) with measured evidence only.
    receipt.update({
        "status": "PASS_CALIBRATION_PILOT_ONLY",
        "started_utc": started,
        "finished_utc": utc_now(),
        "scope": "REAL_LAYER0_FROZEN_TEXT_CALIBRATION_HESSIAN_PILOT_ONLY",
        "not_claimed": [
            "FINAL_TIER1", "TIER1_ALLOCATION", "GAUGE_PARITY", "PARETO", "DRQ",
            "QUALITY_GATES", "PUBLISH_GATES", "G0_G6",
        ],
        "disclaimers": (
            "Calibration/Hessian pilot only. Does not claim final Tier 1, gauge parity, "
            "Pareto, DRQ, or any quality/publish gate. Local only; no cloud; no uploads; "
            "no commits; no builds (no Metal/Tier 1 build started); held-out data never read."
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
                "layer_types_layer0": text_config.layer_types[LAYER_IDX],
                "layer_rope_theta_layer0": text_config.layer_rope_theta[LAYER_IDX],
            },
        },
        "instantiated_modules": [
            "mlx_vlm.models.muse_glimmer.language.DecoderLayer(text_config, layer_idx=0) — exactly one real DecoderLayer",
            "mlx_vlm.models.muse_glimmer.language.RMSNormNoScale(rms_norm_eps) — parameter-free embed_norm input norm",
        ],
        "full_model_instantiated": False,
        "whole_shard_mx_load_used": False,
        "embed": embed_info,
        "layer0_tensors": tensor_records,
        "strict_load": {
            "method": "DecoderLayer.load_weights(weights, strict=True) with exactly the 12 real BF16 tensors",
            "tensor_count": len(tensor_records),
            "all_bfloat16_after_load": True,
            "independent_reread_exact_all": True,
        },
        "passages": {
            "count": len(rows),
            "source": "eval/data/calibration/wikitext.jsonl (16 frozen WikiText validation passages)",
            "token_counts_verified_against_frozen_rows": True,
            "run_mode": "each passage independent, batch=1, cache=None, RoPE offset=0",
            "mask_rule": "installed create_attention_mask(h, None, window_size=sliding_window) for the sliding layer 0",
            "N_total_tokens": n_total,
            "records": passage_records,
        },
        "parity": {
            "description": "tapped forward (replicating installed Attention/DecoderLayer order) vs untouched installed DecoderLayer on the same real input, per passage",
            "requirement": "exact equality; halt on mismatch",
            "all_passages_exact_equal": parity_all_exact,
            "max_abs_diff_over_passages": parity_max,
            "halted_on_mismatch": False,
        },
        "taps": taps_receipt,
        "hessian": {
            "definition": "H = X^T X / N per tap",
            "N": n_total,
            "dtype": "float32 (full FP32; no BF16 H)",
            "x_source": "FP32 exact cast of BF16 tap activations captured during the parity-checked tapped forward",
            "construction": "output-row tiles + bounded N row-chunks, numpy open_memmap on-disk FP32 .npy",
            "total_h_bytes_on_disk": sum(
                t["verification"]["bytes"] for t in taps_receipt.values()
            ),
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
        "parity_max_abs_diff": parity_max,
        "parity_all_exact": parity_all_exact,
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
            for name, t in taps_receipt.items()
        },
    }
    print("=== PILOT SUMMARY ===")
    print(json.dumps(summary, indent=2, sort_keys=True))
    log("=== PASS_CALIBRATION_PILOT_ONLY ===")


if __name__ == "__main__":
    main()
