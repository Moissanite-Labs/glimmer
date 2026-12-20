#!/usr/bin/env python3
"""Real live Gate A parity harness for Muse Glimmer 1.5 layers 0 and 3 (BF16).

Memory-optimized: weights are streamed from disk per arm (never hold full
FP64 copies); gauge moments computed in FP64 via chunked FP32->FP64 reads;
exactly ONE DecoderLayer resident; Darwin peak RSS hard cap 8 GiB.

G1 corrected stock identity: W_new @ y_new = W @ y with d_ex only inside
W_new (column scaling).  Centered norm: x * rsqrt(mean(x^2)+eps) * (1+w).
BF16 storage: tg=BF16(gamma/d); w_new=BF16(FP64(tg)-1);
gamma_new=1+FP64(w_new); d_ex=gamma/gamma_new.  Guards: |gamma|>=1e-4 and
|gamma_new|>=1e-6 else d_ex=1 and original norm.  Only input_layernorm->
{q,k,v,attn.gate} columns and pre_feedforward_layernorm->{mlp.gate,mlp.up}
columns are scaled.  post_attention/post_feedforward/final/embed/qk norms
NEVER folded.  Activations NEVER scaled by d_ex.

D_v/D_mlp pre-registered formula: per channel, d=clamp(sqrt(dest_rms/
source_rms),0.1,10) from FP64 RMS of source row and destination column(s).
D_v: 256 KV channels -> 16 GQA query-head column blocks in o_proj; v row*c=d,
o columns*=1/d.  D_mlp: up row*=d, down column*=1/d; gate rows untouched.

U128: U=kron(H8,SLOANE_HAD_16_3_INT)/sqrt(128) FP64, orth err <=1e-12.
Fold U^T into q/k rows per head on layer 3 (NoPE) ONLY.

Positive arms on all 16 inputs at both layers: G1-input, G1-pre, D_v, D_mlp,
U128 (layer 3), all combined.  FP32 hard halt >1e-4; BF16 hard halt >2e-2.
No-op BF16 arm (d=1,U=I) records noise floor.

FP32 must-fail controls (MUST exceed 1e-4): U128 on layer 0; G1-input
omitting attn.gate; D_mlp scaling gate rows; naive post_attention fold;
diagonal D_q on layer 3; non-diagonal V/O rotation across sigmoid gate.

Status PASS_LIVE_GAUGE_GATE_A_ONLY only if all requirements pass.  Does NOT
claim full-model gauge parity, Pareto, DRQ, Tier 1, or quality gates.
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
from siliquant.codecs.sloane_had16 import SLOANE_HAD_16_3_INT

ROOT = Path(__file__).resolve().parents[1]
PREREG_PATH = ROOT / "prereg_muse_glimmer_15_m1max.json"
MODEL_DIR = ROOT / "models" / "bf16"
CAL_PATH = ROOT / "eval" / "data" / "calibration" / "wikitext.jsonl"
CALIBRATE_RECEIPT_PATH = ROOT / "receipts" / "calibrate-layers0-3-text.json"
H_DIR = ROOT / "quant" / "calibration-layers0-3-text"
DEFAULT_OUTPUT_DIR = ROOT / "quant" / "gauge-parity-layer0-3"
DEFAULT_RECEIPT_PATH = ROOT / "receipts" / "gauge-parity-layer0-3.json"

PEAK_RSS_LIMIT_BYTES = 8589934592
LAYERS = [0, 1, 2, 3]
GAUGE_LAYERS = [0, 3]
EMBED_KEY = "model.language_model.embed_tokens.weight"

FP32_HARD_THRESHOLD = 1e-4
BF16_HARD_THRESHOLD = 2e-2
NEGATIVE_CONTROL_MIN_DIFF = 1e-4

EXPECTED_LAYER_TYPES = {0: "sliding_attention", 1: "sliding_attention", 2: "sliding_attention", 3: "full_attention"}
EXPECTED_ROPE_THETA = {0: 500000.0, 1: 500000.0, 2: 500000.0, 3: 0.0}
EXPECTED_USE_ROPE = {L: bool(EXPECTED_ROPE_THETA[L]) for L in LAYERS}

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

G1_INPUT_PROJS = ["self_attn.q_proj.weight", "self_attn.k_proj.weight",
                  "self_attn.v_proj.weight", "self_attn.gate_proj.weight"]
G1_PRE_PROJS = ["mlp.gate_proj.weight", "mlp.up_proj.weight"]

HIDDEN_SIZE = 6656
INTERMEDIATE_SIZE = 19968
N_Q_HEADS = 32
N_KV_HEADS = 2
HEAD_DIM = 128
GQA_GROUP = N_Q_HEADS // N_KV_HEADS
KV_DIM = N_KV_HEADS * HEAD_DIM
Q_DIM = N_Q_HEADS * HEAD_DIM

H_TAP_FILES = {
    "A": "hessian_tapA_post_input_layernorm.npy",
    "B": "hessian_tapB_post_sigmoid_gate_attn_output.npy",
    "C": "hessian_tapC_post_pre_feedforward_layernorm.npy",
    "D": "hessian_tapD_post_swiglu.npy",
}
H_TAP_WIDTHS = {"A": 6656, "B": 4096, "C": 6656, "D": 19968}

SHA_CHUNK_BYTES = 4 * 1024 * 1024
HASH_ROW_CHUNK = 2048
H_DIAG_CHUNK = 512
MOMENT_CHUNK_ROWS = 256  # row chunk for FP64 moment accumulation

# The exact-scaling arm runner installs these pins only after the frozen plan,
# calibration receipt, model index, and runtime source pins have been verified.
# Every subsequent streamed tensor read is hashed before it can be used.
ACTIVE_TENSOR_SHA256_PINS: dict[int, dict[str, dict]] | None = None
ACTIVE_MODEL_WEIGHT_MAP: dict[str, str] | None = None
ACTIVE_MODEL_REVISION: str | None = None

T0 = time.time()


def log(message: str) -> None:
    elapsed = time.time() - T0
    print(f"[{elapsed:8.1f}s][peak {peak_rss_bytes() / 2**30:6.3f} GiB] {message}", flush=True)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def check_peak(phase: str) -> int:
    peak = peak_rss_bytes()
    require(peak < PEAK_RSS_LIMIT_BYTES,
            f"peak RSS {peak} at phase {phase} reaches/exceeds limit {PEAK_RSS_LIMIT_BYTES}")
    return peak


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(SHA_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_torch_bf16_chunked(tensor: torch.Tensor) -> str:
    """SHA-256 of raw BF16 bytes, identical to the calibration receipt method."""
    require(tensor.dtype == torch.bfloat16, f"expected BF16, got {tensor.dtype}")
    view = tensor.view(torch.uint16).numpy()
    digest = hashlib.sha256()
    if view.ndim == 1:
        digest.update(view.tobytes())
        return digest.hexdigest()
    for row in range(0, view.shape[0], HASH_ROW_CHUNK):
        digest.update(view[row:row + HASH_ROW_CHUNK].tobytes())
    return digest.hexdigest()


def configure_model_integrity(tensor_pins: dict[int, dict[str, dict]],
                              weight_map: dict[str, str], revision: str) -> None:
    """Install frozen per-tensor pins before any model key or weight is read."""
    global ACTIVE_TENSOR_SHA256_PINS, ACTIVE_MODEL_WEIGHT_MAP, ACTIVE_MODEL_REVISION
    require(ACTIVE_TENSOR_SHA256_PINS is None, "model integrity pins already configured")
    require(set(tensor_pins) == {0, 1, 2, 3}, "tensor pins must cover layers 0-3")
    require(isinstance(weight_map, dict) and EMBED_KEY in weight_map,
            "model index weight map is incomplete")
    require(isinstance(revision, str) and len(revision) == 40
            and all(c in "0123456789abcdef" for c in revision),
            "invalid model revision")
    for layer, records in tensor_pins.items():
        require(set(records) == set(EXPECTED_SHAPES), f"layer {layer} tensor pin set differs")
        prefix = f"model.language_model.layers.{layer}."
        for relative, record in records.items():
            require(isinstance(record, dict), f"invalid tensor pin: {layer}/{relative}")
            require(record.get("source_key") == prefix + relative,
                    f"tensor source key differs: {layer}/{relative}")
            require(record.get("shape") == list(EXPECTED_SHAPES[relative])
                    and record.get("dtype") == "bfloat16",
                    f"tensor geometry differs: {layer}/{relative}")
            digest = record.get("sha256")
            require(isinstance(digest, str) and len(digest) == 64
                    and all(c in "0123456789abcdef" for c in digest),
                    f"tensor SHA-256 differs: {layer}/{relative}")
            shard = record.get("source_shard")
            require(isinstance(shard, str) and shard == Path(shard).name
                    and shard.endswith(".safetensors"),
                    f"tensor shard differs: {layer}/{relative}")
            require(weight_map.get(prefix + relative) == shard,
                    f"model index and calibration shard differ: {layer}/{relative}")
    ACTIVE_TENSOR_SHA256_PINS = tensor_pins
    ACTIVE_MODEL_WEIGHT_MAP = dict(weight_map)
    ACTIVE_MODEL_REVISION = revision


def verify_live_tensor_sha256(tensor: torch.Tensor, layer: int, relative: str,
                              shard: Path) -> str:
    """Authenticate one live BF16 tensor against its frozen raw-byte pin."""
    require(ACTIVE_TENSOR_SHA256_PINS is not None
            and ACTIVE_MODEL_WEIGHT_MAP is not None
            and ACTIVE_MODEL_REVISION is not None,
            "live model read attempted before model integrity configuration")
    record = ACTIVE_TENSOR_SHA256_PINS[layer][relative]
    source_key = f"model.language_model.layers.{layer}.{relative}"
    require(record["source_shard"] == shard.name
            and ACTIVE_MODEL_WEIGHT_MAP.get(source_key) == shard.name,
            f"live tensor shard changed: {source_key}")
    digest = sha256_torch_bf16_chunked(tensor)
    require(digest == record["sha256"], f"live tensor SHA-256 changed: {source_key}")
    return digest


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def rel_or_abs(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def write_json_exclusive(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def release_mlx_memory() -> None:
    gc.collect()
    mx.clear_cache()


# ---------------------------------------------------------------------------
# BF16 helpers
# ---------------------------------------------------------------------------

def bf16_round_f64_np(x: np.ndarray) -> np.ndarray:
    """Round FP64 numpy array to BF16 (RNE) and back to FP64."""
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64))
    return t.to(torch.bfloat16).to(torch.float64).numpy()


def np_f32_to_mlx_bf16(arr: np.ndarray) -> mx.array:
    """FP32 numpy -> MLX BF16 via torch RNE + uint16 view handoff."""
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    bf16 = t.to(torch.bfloat16)
    bits = mx.array(bf16.view(torch.uint16).numpy())
    return bits.view(mx.bfloat16)


def mlx_to_np_f32(arr: mx.array) -> np.ndarray:
    return np.array(arr.astype(mx.float32))


# ---------------------------------------------------------------------------
# Hash verification (BEFORE any data is read)
# ---------------------------------------------------------------------------

def verify_all_hashes() -> dict:
    prereg_bytes = PREREG_PATH.read_bytes()
    prereg = json.loads(prereg_bytes.decode("utf-8"))
    require(prereg.get("schema") == "muse-glimmer-15-prereg-v1", "unexpected prereg schema")
    require(prereg.get("status") == "FROZEN_BEFORE_QUANTIZATION", "prereg not frozen")
    require(prereg.get("local_only") is True, "prereg not local-only")
    require(prereg.get("paid_cloud_runs_allowed") is False, "prereg allows cloud")

    tokenizer_sha = sha256_file(MODEL_DIR / "tokenizer.json")
    require(tokenizer_sha == prereg["tokenizer_sha256"],
            f"tokenizer SHA {tokenizer_sha} != prereg {prereg['tokenizer_sha256']}")

    cal_entry = next((f for f in prereg["files"]
                      if f["path"] == "eval/data/calibration/wikitext.jsonl"), None)
    require(cal_entry is not None, "prereg missing wikitext.jsonl entry")
    cal_sha = sha256_file(CAL_PATH)
    require(cal_sha == cal_entry["sha256"],
            f"calibration SHA {cal_sha} != prereg {cal_entry['sha256']}")
    log("prereg verified: tokenizer + wikitext SHA-256 match (data not yet read)")

    cal_receipt = json.loads(CALIBRATE_RECEIPT_PATH.read_bytes().decode("utf-8"))
    require(cal_receipt.get("status") == "PASS_CALIBRATION_LAYERS0_3_TEXT_PILOT",
            "calibrate receipt status is not PASS")
    require(cal_receipt["integrity"]["tokenizer_sha256"] == tokenizer_sha,
            "calibrate receipt tokenizer SHA != live file")
    require(cal_receipt["integrity"]["calibration_sha256"] == cal_sha,
            "calibrate receipt calibration SHA != live file")

    h_hashes: dict[int, dict[str, str]] = {}
    for layer_entry in cal_receipt["layers"]:
        L = layer_entry["layer"]
        if L not in GAUGE_LAYERS:
            continue
        h_hashes[L] = {}
        for tap_name, tap in layer_entry["taps"].items():
            expected_sha = tap["verification"]["sha256"]
            rel_path = tap["verification"]["path"]
            h_path = H_DIR / f"layer{L}" / rel_path
            require(h_path.exists(), f"H file missing: {h_path}")
            actual_sha = sha256_file(h_path)
            require(actual_sha == expected_sha,
                    f"layer {L} tap {tap_name} H SHA mismatch")
            h_hashes[L][tap_name] = actual_sha
        log(f"layer {L}: all 4 H tap SHA-256 verified against calibrate receipt")

    return {
        "prereg_sha256": hashlib.sha256(prereg_bytes).hexdigest(),
        "tokenizer_sha256": tokenizer_sha,
        "calibration_sha256": cal_sha,
        "calibrate_receipt_sha256": hashlib.sha256(
            CALIBRATE_RECEIPT_PATH.read_bytes()).hexdigest(),
        "h_hashes": {str(L): h_hashes[L] for L in GAUGE_LAYERS},
        "embed_full_key_sha256_from_receipt": cal_receipt["embed"]["full_key_sha256"],
        "verified_before_data_read": True,
    }


# ---------------------------------------------------------------------------
# Frozen calibration data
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
        require(len(ids) == row["tokens"],
                f"token count mismatch source_row {row['source_row']}")
        all_ids.append(ids)
    log(f"16 frozen passages tokenized; N={sum(len(i) for i in all_ids)}")
    return tokenizer, rows, all_ids


# ---------------------------------------------------------------------------
# Config + key location
# ---------------------------------------------------------------------------

def verify_config_facts(text_json: dict) -> dict:
    layer_types = text_json["layer_types"]
    rope_thetas = text_json["layer_rope_theta"]
    actual_types = [layer_types[L] for L in LAYERS]
    actual_thetas = [float(rope_thetas[L]) for L in LAYERS]
    require(actual_types == [EXPECTED_LAYER_TYPES[L] for L in LAYERS], "layer_types mismatch")
    require(actual_thetas == [EXPECTED_ROPE_THETA[L] for L in LAYERS], "rope_theta mismatch")
    require(text_json["sliding_window"] == 2048, "sliding_window != 2048")
    require(text_json["hidden_size"] == HIDDEN_SIZE, "hidden_size mismatch")
    require(text_json["intermediate_size"] == INTERMEDIATE_SIZE, "intermediate_size mismatch")
    require(text_json["num_attention_heads"] == N_Q_HEADS, "n_heads mismatch")
    require(text_json["num_key_value_heads"] == N_KV_HEADS, "n_kv_heads mismatch")
    require(text_json["head_dim"] == HEAD_DIM, "head_dim mismatch")
    log("config facts verified: layers 0-2 sliding+RoPE, layer 3 full NoPE")
    return {
        "layer_types_0_3": actual_types,
        "layer_rope_theta_0_3": actual_thetas,
        "use_rope_0_3": [bool(t) for t in actual_thetas],
        "sliding_window": text_json["sliding_window"],
        "verified": True,
    }


def locate_all_keys() -> tuple[dict[int, dict[str, Path]], Path]:
    prefixes = {L: f"model.language_model.layers.{L}." for L in LAYERS}
    locations: dict[int, dict[str, Path]] = {L: {} for L in LAYERS}
    embed_shard: Path | None = None
    shards = sorted(MODEL_DIR.glob("model-*.safetensors"))
    require(len(shards) == 12, f"expected 12 shards, found {len(shards)}")
    if ACTIVE_MODEL_WEIGHT_MAP is not None:
        require({path.name for path in shards} == set(ACTIVE_MODEL_WEIGHT_MAP.values()),
                "live model shard set differs from the pinned model index")
    for shard in shards:
        with safe_open(shard, framework="pt") as handle:
            for key in handle.keys():
                if key == EMBED_KEY:
                    require(embed_shard is None, "duplicate embed key")
                    embed_shard = shard
                    continue
                for L, prefix in prefixes.items():
                    if key.startswith(prefix):
                        require(key not in locations[L], f"duplicate {key}")
                        locations[L][key] = shard
    require(embed_shard is not None, "embed key not found")
    for L in LAYERS:
        prefix = prefixes[L]
        expected = {prefix + name for name in EXPECTED_SHAPES}
        require(set(locations[L]) == expected, f"layer {L} tensor set mismatch")
        if ACTIVE_MODEL_WEIGHT_MAP is not None:
            require(all(ACTIVE_MODEL_WEIGHT_MAP.get(key) == path.name
                        for key, path in locations[L].items()),
                    f"layer {L} live key placement differs from model index")
    if ACTIVE_MODEL_WEIGHT_MAP is not None:
        require(ACTIVE_MODEL_WEIGHT_MAP.get(EMBED_KEY) == embed_shard.name,
                "live embed placement differs from model index")
    log("all layer 0-3 tensor keys + embed key located across 12 shards")
    return locations, embed_shard


# ---------------------------------------------------------------------------
# Embed rows
# ---------------------------------------------------------------------------

def load_embed_rows(embed_shard: Path, all_ids: list[list[int]],
                    expected_full_sha: str) -> tuple[np.ndarray, list[int]]:
    if ACTIVE_MODEL_WEIGHT_MAP is not None:
        require(ACTIVE_MODEL_WEIGHT_MAP.get(EMBED_KEY) == embed_shard.name,
                "embed shard differs from model index")
    with safe_open(embed_shard, framework="pt") as handle:
        tensor = handle.get_tensor(EMBED_KEY)
        require(tuple(tensor.shape) == (202048, 6656), f"embed shape {tensor.shape}")
        full_sha = sha256_torch_bf16_chunked(tensor)
        require(full_sha == expected_full_sha, "embed full-key SHA mismatch")
        log(f"embed full-key SHA-256 verified: {full_sha[:16]}...")
        unique_ids = sorted({i for ids in all_ids for i in ids})
        rows_np = np.empty((len(unique_ids), 6656), dtype=np.float32)
        for idx, tok_id in enumerate(unique_ids):
            row = handle.get_slice(EMBED_KEY)[tok_id]
            rows_np[idx] = row.to(torch.float32).numpy()
        del tensor
    log(f"gathered {len(unique_ids)} unique embed rows")
    return rows_np, unique_ids


# ---------------------------------------------------------------------------
# H diagonal extraction
# ---------------------------------------------------------------------------

def read_h_diagonal(layer: int, tap: str) -> np.ndarray:
    path = H_DIR / f"layer{layer}" / H_TAP_FILES[tap]
    width = H_TAP_WIDTHS[tap]
    H = np.load(path, mmap_mode="r")
    require(H.shape == (width, width), f"H shape {H.shape}")
    diag = np.empty(width, dtype=np.float64)
    for i in range(0, width, H_DIAG_CHUNK):
        j = min(i + H_DIAG_CHUNK, width)
        block = np.array(H[i:j, i:j])
        diag[i:j] = np.diag(block).astype(np.float64)
    del H
    require(bool(np.isfinite(diag).all()), f"non-finite diag(H) L{layer} tap {tap}")
    require(bool((diag >= 0).all()), f"negative diag(H) L{layer} tap {tap}")
    return diag


# ---------------------------------------------------------------------------
# Streaming weight access (memory-bounded: one tensor at a time from disk)
# ---------------------------------------------------------------------------

def stream_layer_bf16_tensors(layer_idx: int, locations: dict[str, Path]):
    """Yield authenticated BF16 tensors one at a time from their pinned shards."""
    prefix = f"model.language_model.layers.{layer_idx}."
    for shard in sorted(set(locations.values())):
        with safe_open(shard, framework="pt") as handle:
            for key in sorted(k for k in locations if locations[k] == shard):
                rel = key[len(prefix):]
                tensor = handle.get_tensor(key)
                require(tuple(tensor.shape) == EXPECTED_SHAPES[rel], f"shape changed: {key}")
                require(tensor.dtype == torch.bfloat16, f"not BF16: {key}")
                if ACTIVE_TENSOR_SHA256_PINS is not None:
                    verify_live_tensor_sha256(tensor, layer_idx, rel, shard)
                yield rel, tensor


def stream_layer_tensors(layer_idx: int, locations: dict[str, Path]):
    """Yield (rel_key, fp32_numpy) one authenticated tensor at a time from disk."""
    for rel, tensor in stream_layer_bf16_tensors(layer_idx, locations):
        arr = tensor.to(torch.float32).numpy()
        del tensor
        yield rel, arr


def verify_model_tensors_once(locations: dict[int, dict[str, Path]], embed_shard: Path,
                              expected_embed_sha: str) -> int:
    """Re-read and authenticate all 48 layer tensors plus the full embed key."""
    require(ACTIVE_TENSOR_SHA256_PINS is not None and ACTIVE_MODEL_WEIGHT_MAP is not None,
            "final model verification attempted before integrity configuration")
    count = 0
    for layer in (0, 1, 2, 3):
        layer_count = 0
        for _rel, tensor in stream_layer_bf16_tensors(layer, locations[layer]):
            layer_count += 1
            del tensor
        require(layer_count == 12, f"final layer {layer} tensor count differs")
        count += layer_count
    require(ACTIVE_MODEL_WEIGHT_MAP.get(EMBED_KEY) == embed_shard.name,
            "final embed shard differs from model index")
    with safe_open(embed_shard, framework="pt") as handle:
        tensor = handle.get_tensor(EMBED_KEY)
        require(tuple(tensor.shape) == (202048, 6656), "final embed shape differs")
        require(sha256_torch_bf16_chunked(tensor) == expected_embed_sha,
                "final embed full-key SHA-256 differs")
        del tensor
    count += 1
    require(count == 49, "final model tensor verification count differs")
    return count


def load_layer_weights_f32(layer_idx: int, locations: dict[str, Path]) -> dict[str, np.ndarray]:
    """Load all 12 tensors as FP32 numpy (exact cast from BF16). ~1.85 GB total."""
    weights: dict[str, np.ndarray] = {}
    for rel, arr in stream_layer_tensors(layer_idx, locations):
        weights[rel] = arr
    require(len(weights) == 12, f"layer {layer_idx}: expected 12, got {len(weights)}")
    return weights


def load_weights_into_module(layer_idx: int, locations: dict[str, Path],
                             module: DecoderLayer, dtype: mx.Dtype,
                             transform=None) -> None:
    """Stream weights from disk, optionally transform per-tensor, load into module.
    Memory-bounded: one FP32 numpy tensor + growing MLX dict at a time."""
    mlx_weights: dict[str, mx.array] = {}
    for rel, arr_f32 in stream_layer_tensors(layer_idx, locations):
        if transform is not None:
            arr_f32 = transform(rel, arr_f32)
        if dtype == mx.bfloat16:
            mlx_weights[rel] = np_f32_to_mlx_bf16(arr_f32)
        else:
            mlx_weights[rel] = mx.array(arr_f32)
        del arr_f32
    mx.eval(*mlx_weights.values())
    module.load_weights(mlx_weights, strict=True)
    del mlx_weights
    mx.clear_cache()


# ---------------------------------------------------------------------------
# Gauge parameter computation (FP64 moments via chunked FP32->FP64 reads)
# ---------------------------------------------------------------------------

def compute_column_mean_squares_f64(weights_f32: dict[str, np.ndarray],
                                    proj_keys: list[str],
                                    omit_idx: int | None = None) -> np.ndarray:
    """Equal-weight mean of per-column weight mean-squares across projections.
    Computed in FP64 with chunked row reads to bound memory."""
    keys = [k for i, k in enumerate(proj_keys) if i != omit_idx] if omit_idx is not None else proj_keys
    w_col_sq = np.zeros(HIDDEN_SIZE, dtype=np.float64)
    for key in keys:
        P = weights_f32[key]  # FP32 (rows, 6656)
        acc = np.zeros(HIDDEN_SIZE, dtype=np.float64)
        for r0 in range(0, P.shape[0], MOMENT_CHUNK_ROWS):
            block = P[r0:r0 + MOMENT_CHUNK_ROWS].astype(np.float64)
            acc += (block * block).sum(axis=0)
            del block
        w_col_sq += acc / float(P.shape[0])
    w_col_sq /= float(len(keys))
    return w_col_sq


def compute_g1_gauge_from_params(norm_weight_f32: np.ndarray,
                                 w_col_sq_f64: np.ndarray,
                                 act_x2_f64: np.ndarray) -> dict:
    """Compute G1 folding parameters in FP64 from precomputed moments.

    gamma = 1 + w; d = clamp(((act_x2+1e-8)/(w_col_sq+1e-8))^0.25, 0.1, 10)
    BF16 storage: tg=BF16(gamma/d); w_new=BF16(FP64(tg)-1);
                  gamma_new=1+FP64(w_new); d_ex=gamma/gamma_new
    Guards: |gamma|>=1e-4 and |gamma_new|>=1e-6 else d_ex=1, w_new=w.
    """
    w = norm_weight_f32.astype(np.float64)
    gamma = 1.0 + w

    act = np.maximum(act_x2_f64, 0.0)
    wcs = np.maximum(w_col_sq_f64, 0.0)
    d_raw = np.power((act + 1e-8) / (wcs + 1e-8), 0.25)
    d = np.clip(d_raw, 0.1, 10.0)
    clamp_lo = int((d_raw < 0.1).sum())
    clamp_hi = int((d_raw > 10.0).sum())

    tg = bf16_round_f64_np(gamma / d)
    w_new = bf16_round_f64_np(tg - 1.0)
    gamma_new_eff = 1.0 + w_new

    guard_gamma = np.abs(gamma) >= 1e-4
    guard_gamma_new = np.abs(gamma_new_eff) >= 1e-6
    valid = guard_gamma & guard_gamma_new
    fallback_count = int((~valid).sum())

    d_ex = np.where(valid, gamma / np.where(valid, gamma_new_eff, 1.0), 1.0)
    w_final = np.where(valid, w_new, w)

    nonidentity = bool((np.abs(d_ex - 1.0) > 0).any() or (np.abs(w_final - w) > 0).any())

    return {
        "d_ex_f64": d_ex,
        "d_ex_f32": d_ex.astype(np.float32),
        "w_new_f64": w_final,
        "w_new_f32": w_final.astype(np.float32),
        "w_orig_f32": norm_weight_f32,
        "d_f64": d,
        "clamp_lo_count": clamp_lo,
        "clamp_hi_count": clamp_hi,
        "fallback_count": fallback_count,
        "guard_gamma_fail_count": int((~guard_gamma).sum()),
        "guard_gamma_new_fail_count": int((~guard_gamma_new).sum()),
        "nonidentity": nonidentity,
        "d_ex_min": float(d_ex.min()),
        "d_ex_max": float(d_ex.max()),
        "d_min": float(d.min()),
        "d_max": float(d.max()),
    }


# ---------------------------------------------------------------------------
# D_v / D_mlp gauge parameters (FP64 RMS, chunked)
# ---------------------------------------------------------------------------

def dv_o_column_indices(c: int) -> list[int]:
    kv_head = c // HEAD_DIM
    hd = c % HEAD_DIM
    return [(kv_head * GQA_GROUP + g) * HEAD_DIM + hd for g in range(GQA_GROUP)]


def compute_dv_gauge_from_weights(weights_f32: dict[str, np.ndarray]) -> dict:
    """D_v: per KV channel c, d=clamp(sqrt(dest_rms/source_rms),0.1,10).
    source_rms = RMS of v_proj row c; dest_rms = RMS of o_proj GQA columns."""
    v = weights_f32["self_attn.v_proj.weight"].astype(np.float64)  # (256, 6656)
    o = weights_f32["self_attn.o_proj.weight"]  # FP32 (6656, 4096)

    d = np.empty(KV_DIM, dtype=np.float64)
    clamp_lo = 0
    clamp_hi = 0
    # Precompute all needed o_proj column indices
    all_cols = []
    for c in range(KV_DIM):
        all_cols.extend(dv_o_column_indices(c))
    all_cols = sorted(set(all_cols))

    # Stream o_proj in row chunks, accumulate sum-of-squares per needed column
    col_set = {c: dv_o_column_indices(c) for c in range(KV_DIM)}
    # Map each o_proj column to the list of KV channels that use it
    col_to_kv = {}
    for c in range(KV_DIM):
        for col in col_set[c]:
            col_to_kv.setdefault(col, []).append(c)

    sum_sq = {c: 0.0 for c in range(KV_DIM)}
    count = {c: 0 for c in range(KV_DIM)}
    for r0 in range(0, o.shape[0], MOMENT_CHUNK_ROWS):
        block = o[r0:r0 + MOMENT_CHUNK_ROWS].astype(np.float64)  # (chunk, 4096)
        for col, kv_list in col_to_kv.items():
            col_vals = block[:, col]
            s = float((col_vals * col_vals).sum())
            for c in kv_list:
                sum_sq[c] += s
                count[c] += block.shape[0]
        del block

    for c in range(KV_DIM):
        src_row = v[c, :]
        source_rms = math.sqrt(float((src_row * src_row).mean()))
        dest_rms = math.sqrt(sum_sq[c] / count[c]) if count[c] > 0 else 0.0
        require(math.isfinite(source_rms) and source_rms > 0, f"D_v src invalid c={c}")
        require(math.isfinite(dest_rms) and dest_rms > 0, f"D_v dst invalid c={c}")
        d_raw = math.sqrt(dest_rms / source_rms)
        d_c = min(10.0, max(0.1, d_raw))
        if d_raw < 0.1:
            clamp_lo += 1
        elif d_raw > 10.0:
            clamp_hi += 1
        d[c] = d_c

    del v
    nonidentity = bool((np.abs(d - 1.0) > 1e-12).any())
    return {
        "d_f64": d,
        "d_f32": d.astype(np.float32),
        "clamp_lo_count": clamp_lo,
        "clamp_hi_count": clamp_hi,
        "nonidentity": nonidentity,
        "d_min": float(d.min()),
        "d_max": float(d.max()),
        "formula": ("per KV channel c: source_rms=RMS(v_proj row c); "
                    "dest_rms=RMS(o_proj columns {q*128+hd : q in GQA group}); "
                    "d=clamp(sqrt(dest_rms/source_rms),0.1,10); v row*=d; o cols*=1/d"),
    }


def compute_dmlp_gauge_from_weights(weights_f32: dict[str, np.ndarray]) -> dict:
    """D_mlp: per intermediate channel j, d=clamp(sqrt(dest_rms/source_rms),0.1,10).
    source_rms = RMS of up_proj row j; dest_rms = RMS of down_proj column j."""
    up = weights_f32["mlp.up_proj.weight"]      # FP32 (19968, 6656)
    down = weights_f32["mlp.down_proj.weight"]  # FP32 (6656, 19968)

    # source_rms: row-wise RMS of up_proj (chunked)
    source_rms = np.empty(INTERMEDIATE_SIZE, dtype=np.float64)
    for r0 in range(0, INTERMEDIATE_SIZE, MOMENT_CHUNK_ROWS):
        block = up[r0:r0 + MOMENT_CHUNK_ROWS].astype(np.float64)
        source_rms[r0:r0 + block.shape[0]] = np.sqrt((block * block).mean(axis=1))
        del block

    # dest_rms: column-wise RMS of down_proj (chunked over columns)
    dest_rms = np.empty(INTERMEDIATE_SIZE, dtype=np.float64)
    for c0 in range(0, INTERMEDIATE_SIZE, MOMENT_CHUNK_ROWS):
        block = down[:, c0:c0 + MOMENT_CHUNK_ROWS].astype(np.float64)
        dest_rms[c0:c0 + block.shape[1]] = np.sqrt((block * block).mean(axis=0))
        del block

    require(bool(np.isfinite(source_rms).all() and (source_rms > 0).all()), "D_mlp src invalid")
    require(bool(np.isfinite(dest_rms).all() and (dest_rms > 0).all()), "D_mlp dst invalid")

    d_raw = np.sqrt(dest_rms / source_rms)
    d = np.clip(d_raw, 0.1, 10.0)
    clamp_lo = int((d_raw < 0.1).sum())
    clamp_hi = int((d_raw > 10.0).sum())
    nonidentity = bool((np.abs(d - 1.0) > 1e-12).any())
    return {
        "d_f64": d,
        "d_f32": d.astype(np.float32),
        "clamp_lo_count": clamp_lo,
        "clamp_hi_count": clamp_hi,
        "nonidentity": nonidentity,
        "d_min": float(d.min()),
        "d_max": float(d.max()),
        "formula": ("per intermediate j: source_rms=RMS(up_proj row j); "
                    "dest_rms=RMS(down_proj column j); "
                    "d=clamp(sqrt(dest_rms/source_rms),0.1,10); "
                    "up row*=d; down col*=1/d; gate untouched"),
    }


# ---------------------------------------------------------------------------
# U128 construction
# ---------------------------------------------------------------------------

def build_u128() -> tuple[np.ndarray, dict]:
    h8 = np.array([[1.0]], dtype=np.float64)
    while h8.shape[0] < 8:
        h8 = np.block([[h8, h8], [h8, -h8]])
    h16 = np.array(SLOANE_HAD_16_3_INT, dtype=np.float64)
    U = np.kron(h8, h16) / math.sqrt(128.0)
    require(U.shape == (128, 128), f"U shape {U.shape}")
    err = float(np.abs(U.T @ U - np.eye(128, dtype=np.float64)).max())
    require(err <= 1e-12, f"U128 orthogonality error {err} > 1e-12")
    info = {
        "construction": "U = kron(H8_sylvester, SLOANE_HAD_16_3_INT) / sqrt(128), FP64",
        "shape": [128, 128],
        "orthogonality_max_abs_err": err,
        "orthogonality_threshold": 1e-12,
        "orthogonality_pass": bool(err <= 1e-12),
    }
    log(f"U128 built: orthogonality max abs err = {err:.3e}")
    return U, info


# ---------------------------------------------------------------------------
# Per-tensor transform builders (for streaming arm weight loading)
# ---------------------------------------------------------------------------

def make_transform(arm: str, params: dict, U128: np.ndarray | None):
    """Build a per-tensor transform function for the given arm.
    transform(rel_key, arr_f32) -> modified arr_f32 (FP32)."""
    g1_in = params.get("g1_input")
    g1_pre = params.get("g1_pre")
    d_v = params.get("d_v")
    d_mlp = params.get("d_mlp")
    Ut_f32 = U128.T.astype(np.float32) if U128 is not None else None

    # Precompute D_v o_proj column scaling: for each o_proj column, the 1/d factor
    dv_o_col_scale = None
    if d_v is not None and arm in ("d_v_only", "all_combined"):
        dv_o_col_scale = np.ones(Q_DIM, dtype=np.float32)
        d_v_f32 = d_v["d_f32"]
        for c in range(KV_DIM):
            cols = dv_o_column_indices(c)
            for col in cols:
                dv_o_col_scale[col] /= d_v_f32[c]

    def transform(rel: str, arr: np.ndarray) -> np.ndarray:
        # G1-input: scale columns of q/k/v/attn.gate, replace input_layernorm.weight
        if arm in ("g1_input_only", "all_combined") and g1_in is not None:
            if rel in G1_INPUT_PROJS:
                arr = arr * g1_in["d_ex_f32"][None, :]
            elif rel == "input_layernorm.weight":
                arr = g1_in["w_new_f32"].copy()
        # G1-pre: scale columns of mlp.gate/up, replace pre_feedforward_layernorm.weight
        if arm in ("g1_pre_only", "all_combined") and g1_pre is not None:
            if rel in G1_PRE_PROJS:
                arr = arr * g1_pre["d_ex_f32"][None, :]
            elif rel == "pre_feedforward_layernorm.weight":
                arr = g1_pre["w_new_f32"].copy()
        # D_v: scale v rows by d, o columns by 1/d
        if arm in ("d_v_only", "all_combined") and d_v is not None:
            if rel == "self_attn.v_proj.weight":
                arr = arr * d_v["d_f32"][:, None]
            elif rel == "self_attn.o_proj.weight" and dv_o_col_scale is not None:
                arr = arr * dv_o_col_scale[None, :]
        # D_mlp: scale up rows by d, down columns by 1/d
        if arm in ("d_mlp_only", "all_combined") and d_mlp is not None:
            if rel == "mlp.up_proj.weight":
                arr = arr * d_mlp["d_f32"][:, None]
            elif rel == "mlp.down_proj.weight":
                arr = arr / d_mlp["d_f32"][None, :]
        # U128: rotate q/k rows per head by U^T
        if arm in ("u128_only", "all_combined") and Ut_f32 is not None:
            if rel == "self_attn.q_proj.weight":
                heads = arr.reshape(N_Q_HEADS, HEAD_DIM, HIDDEN_SIZE)
                arr = np.einsum("ij,hjk->hik", Ut_f32, heads).reshape(Q_DIM, HIDDEN_SIZE)
            elif rel == "self_attn.k_proj.weight":
                heads = arr.reshape(N_KV_HEADS, HEAD_DIM, HIDDEN_SIZE)
                arr = np.einsum("ij,hjk->hik", Ut_f32, heads).reshape(KV_DIM, HIDDEN_SIZE)
        return arr

    return transform


def make_negative_transform(name: str, params: dict, U128: np.ndarray | None,
                            weights_f32: dict[str, np.ndarray], diag_HB: np.ndarray | None):
    """Build per-tensor transform for a negative control."""
    Ut_f32 = U128.T.astype(np.float32) if U128 is not None else None

    if name == "u128_on_layer0_rope":
        def transform(rel, arr):
            if rel == "self_attn.q_proj.weight":
                heads = arr.reshape(N_Q_HEADS, HEAD_DIM, HIDDEN_SIZE)
                return np.einsum("ij,hjk->hik", Ut_f32, heads).reshape(Q_DIM, HIDDEN_SIZE)
            if rel == "self_attn.k_proj.weight":
                heads = arr.reshape(N_KV_HEADS, HEAD_DIM, HIDDEN_SIZE)
                return np.einsum("ij,hjk->hik", Ut_f32, heads).reshape(KV_DIM, HIDDEN_SIZE)
            return arr
        return transform

    if name == "g1_input_omit_attn_gate":
        g1_bad = params["g1_input_omit_gate"]
        def transform(rel, arr):
            if rel in G1_INPUT_PROJS:
                return arr * g1_bad["d_ex_f32"][None, :]
            if rel == "input_layernorm.weight":
                return g1_bad["w_new_f32"].copy()
            return arr
        return transform

    if name == "d_mlp_scales_gate_rows":
        d_mlp = params["d_mlp"]
        def transform(rel, arr):
            if rel == "mlp.up_proj.weight":
                return arr * d_mlp["d_f32"][:, None]
            if rel == "mlp.down_proj.weight":
                return arr / d_mlp["d_f32"][None, :]
            if rel == "mlp.gate_proj.weight":
                return arr * d_mlp["d_f32"][:, None]  # INCORRECT
            return arr
        return transform

    if name == "naive_post_attention_norm_fold":
        nc4 = params["nc4_naive_post_attn"]
        def transform(rel, arr):
            if rel == "self_attn.o_proj.weight":
                return arr * nc4["d_ex_f32"][:, None]  # row scaling (wrong axis)
            if rel == "post_attention_layernorm.weight":
                return nc4["w_new_f32"].copy()
            return arr
        return transform

    if name == "diagonal_dq_layer3":
        d_q_f32 = params["d_q_f32"]
        def transform(rel, arr):
            if rel == "self_attn.q_proj.weight":
                return arr * d_q_f32[:, None]
            return arr
        return transform

    if name == "nondiagonal_vo_rotation":
        R_f32 = params["R_f32"]
        Rt_f32 = R_f32.T.copy()
        def transform(rel, arr):
            if rel == "self_attn.v_proj.weight":
                heads = arr.reshape(N_KV_HEADS, HEAD_DIM, HIDDEN_SIZE)
                return np.einsum("ij,hjk->hik", R_f32, heads).reshape(KV_DIM, HIDDEN_SIZE)
            if rel == "self_attn.o_proj.weight":
                heads = arr.reshape(HIDDEN_SIZE, N_Q_HEADS, HEAD_DIM)
                return np.einsum("mhc,cd->mhd", heads, Rt_f32).reshape(HIDDEN_SIZE, Q_DIM)
            return arr
        return transform

    raise ValueError(f"unknown negative control: {name}")


# ---------------------------------------------------------------------------
# Forward pass helpers
# ---------------------------------------------------------------------------

def make_mask(h: mx.array, is_sliding: bool, sliding_window: int):
    if is_sliding:
        return create_attention_mask(h, None, window_size=sliding_window)
    return create_attention_mask(h, None)


def run_layer_forward(layer: DecoderLayer, inputs_bf16: list[mx.array],
                      is_sliding: bool, sliding_window: int,
                      dtype: mx.Dtype) -> list[np.ndarray]:
    outputs: list[np.ndarray] = []
    for h in inputs_bf16:
        h_in = h.astype(mx.float32) if dtype == mx.float32 else h
        mask = make_mask(h_in, is_sliding, sliding_window)
        out = layer(h_in, mask=mask, cache=None)
        mx.eval(out)
        outputs.append(mlx_to_np_f32(out))
    return outputs


def max_abs_diff_npy(a: list[np.ndarray], b: list[np.ndarray]) -> tuple[float, list[float]]:
    per = [float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()) for x, y in zip(a, b)]
    return max(per), per


def rel_diff_npy(a: list[np.ndarray], b: list[np.ndarray]) -> tuple[float, list[float]]:
    per = []
    for x, y in zip(a, b):
        xf = x.astype(np.float64); yf = y.astype(np.float64)
        num = float(np.abs(xf - yf).max())
        den = max(float(np.abs(xf).max()), 1e-30)
        per.append(num / den)
    return max(per), per


# ---------------------------------------------------------------------------
# Core gate runner for one gauge layer (memory-optimized streaming)
# ---------------------------------------------------------------------------

def process_gauge_layer(
    layer_idx: int,
    text_config: TextConfig,
    locations: dict[str, Path],
    inputs_bf16: list[mx.array],
    hash_record: dict,
    U128: np.ndarray | None,
    U128_info: dict | None,
) -> tuple[dict, list[mx.array]]:
    is_sliding = EXPECTED_LAYER_TYPES[layer_idx] == "sliding_attention"
    use_rope = EXPECTED_USE_ROPE[layer_idx]
    sliding_window = text_config.sliding_window
    loc = locations[layer_idx]

    log(f"=== layer {layer_idx} gauge processing (sliding={is_sliding}, rope={use_rope}) ===")

    # --- Pass 1: load FP32 weights, compute gauge params, then FREE ---
    weights_f32 = load_layer_weights_f32(layer_idx, loc)
    log(f"layer {layer_idx}: 12 BF16 tensors loaded as FP32 numpy")
    check_peak(f"layer{layer_idx}_weights_loaded")

    diag_HA = read_h_diagonal(layer_idx, "A")
    diag_HC = read_h_diagonal(layer_idx, "C")

    # G1-input moments
    w_col_sq_input = compute_column_mean_squares_f64(weights_f32, G1_INPUT_PROJS)
    g1_input = compute_g1_gauge_from_params(
        weights_f32["input_layernorm.weight"], w_col_sq_input, diag_HA)
    require(g1_input["nonidentity"], f"L{layer_idx} G1-input identity")
    log(f"L{layer_idx} G1-input: d_ex[{g1_input['d_ex_min']:.4f},{g1_input['d_ex_max']:.4f}] "
        f"clamp={g1_input['clamp_lo_count']}/{g1_input['clamp_hi_count']} fb={g1_input['fallback_count']}")
    del w_col_sq_input

    # G1-pre moments
    w_col_sq_pre = compute_column_mean_squares_f64(weights_f32, G1_PRE_PROJS)
    g1_pre = compute_g1_gauge_from_params(
        weights_f32["pre_feedforward_layernorm.weight"], w_col_sq_pre, diag_HC)
    require(g1_pre["nonidentity"], f"L{layer_idx} G1-pre identity")
    log(f"L{layer_idx} G1-pre: d_ex[{g1_pre['d_ex_min']:.4f},{g1_pre['d_ex_max']:.4f}] "
        f"clamp={g1_pre['clamp_lo_count']}/{g1_pre['clamp_hi_count']} fb={g1_pre['fallback_count']}")
    del w_col_sq_pre

    # D_v
    d_v = compute_dv_gauge_from_weights(weights_f32)
    require(d_v["nonidentity"], f"L{layer_idx} D_v identity")
    log(f"L{layer_idx} D_v: d[{d_v['d_min']:.4f},{d_v['d_max']:.4f}] "
        f"clamp={d_v['clamp_lo_count']}/{d_v['clamp_hi_count']}")

    # D_mlp
    d_mlp = compute_dmlp_gauge_from_weights(weights_f32)
    require(d_mlp["nonidentity"], f"L{layer_idx} D_mlp identity")
    log(f"L{layer_idx} D_mlp: d[{d_mlp['d_min']:.4f},{d_mlp['d_max']:.4f}] "
        f"clamp={d_mlp['clamp_lo_count']}/{d_mlp['clamp_hi_count']}")

    # Negative control params (computed now while weights are in memory)
    nc_params: dict = {}
    # NC2: G1-input omitting attn.gate
    w_col_sq_omit = compute_column_mean_squares_f64(weights_f32, G1_INPUT_PROJS, omit_idx=3)
    nc_params["g1_input_omit_gate"] = compute_g1_gauge_from_params(
        weights_f32["input_layernorm.weight"], w_col_sq_omit, diag_HA)
    del w_col_sq_omit
    # NC4: naive post_attention fold (non-centered gamma=w, forbidden norm fold)
    # Uses diag(H_A) as 6656-dim activation moment proxy; control fails due to
    # non-centered gamma and folding a norm that must never be folded.
    w_pa = weights_f32["post_attention_layernorm.weight"].astype(np.float64)
    gamma_naive = w_pa.copy()  # WRONG: non-centered
    o_proj_f32 = weights_f32["self_attn.o_proj.weight"]
    w_col_sq_naive = np.zeros(HIDDEN_SIZE, dtype=np.float64)
    for r0 in range(0, o_proj_f32.shape[0], MOMENT_CHUNK_ROWS):
        block = o_proj_f32[r0:r0 + MOMENT_CHUNK_ROWS].astype(np.float64)  # (chunk, 4096)
        w_col_sq_naive[r0:r0 + block.shape[0]] = (block * block).mean(axis=1)  # per-row mean-sq
        del block
    act_b = np.maximum(diag_HA, 0.0)
    d_raw_nc4 = np.power((act_b + 1e-8) / (np.maximum(w_col_sq_naive, 0.0) + 1e-8), 0.25)
    d_nc4 = np.clip(d_raw_nc4, 0.1, 10.0)
    tg_nc4 = bf16_round_f64_np(gamma_naive / d_nc4)
    w_new_nc4 = bf16_round_f64_np(tg_nc4 - 1.0)
    gamma_new_nc4 = 1.0 + w_new_nc4
    valid_nc4 = (np.abs(gamma_naive) >= 1e-4) & (np.abs(gamma_new_nc4) >= 1e-6)
    d_ex_nc4 = np.where(valid_nc4, gamma_naive / np.where(valid_nc4, gamma_new_nc4, 1.0), 1.0)
    w_final_nc4 = np.where(valid_nc4, w_new_nc4, w_pa)
    nc_params["nc4_naive_post_attn"] = {
        "d_ex_f32": d_ex_nc4.astype(np.float32),
        "w_new_f32": w_final_nc4.astype(np.float32),
    }
    del w_col_sq_naive
    # NC5: diagonal D_q (layer 3 only)
    if layer_idx == 3:
        idx = np.arange(Q_DIM, dtype=np.float64)
        d_q = np.clip(1.0 + 0.5 * np.sin(idx * 0.1), 0.5, 1.5)
        nc_params["d_q_f32"] = d_q.astype(np.float32)
    # NC6: non-diagonal V/O rotation matrix
    if U128 is not None:
        nc_params["R_f32"] = U128.astype(np.float32)
    else:
        h = np.array([[1.0]], dtype=np.float64)
        while h.shape[0] < HEAD_DIM:
            h = np.block([[h, h], [h, -h]])
        nc_params["R_f32"] = (h / math.sqrt(float(HEAD_DIM))).astype(np.float32)

    params = {
        "g1_input": g1_input,
        "g1_pre": g1_pre,
        "d_v": d_v,
        "d_mlp": d_mlp,
        **nc_params,
    }

    # --- FREE the FP32 numpy weights; arms will stream from disk ---
    del weights_f32
    gc.collect()
    log(f"layer {layer_idx}: FP32 numpy weights freed; arms will stream from disk")
    check_peak(f"layer{layer_idx}_params_computed")

    # --- Instantiate ONE module ---
    layer = DecoderLayer(text_config, layer_idx)
    require(layer.is_sliding == is_sliding, "is_sliding mismatch")
    require(layer.self_attn.use_rope == use_rope, "use_rope mismatch")

    # === Original BF16 forward (streamed from disk) ===
    load_weights_into_module(layer_idx, loc, layer, mx.bfloat16, transform=None)
    orig_bf16 = run_layer_forward(layer, inputs_bf16, is_sliding, sliding_window, mx.bfloat16)
    log(f"L{layer_idx}: original BF16 forward done")
    check_peak(f"layer{layer_idx}_orig_bf16")

    next_inputs = [mx.array(o).astype(mx.bfloat16) for o in orig_bf16]
    mx.eval(*next_inputs)

    # === Original FP32 forward (streamed from disk) ===
    load_weights_into_module(layer_idx, loc, layer, mx.float32, transform=None)
    orig_fp32 = run_layer_forward(layer, inputs_bf16, is_sliding, sliding_window, mx.float32)
    log(f"L{layer_idx}: original FP32 forward done")
    check_peak(f"layer{layer_idx}_orig_fp32")
    release_mlx_memory()

    # === Positive arms ===
    arm_names = ["g1_input_only", "g1_pre_only", "d_v_only", "d_mlp_only"]
    if layer_idx == 3 and U128 is not None:
        arm_names.append("u128_only")
    arm_names.append("all_combined")

    fp32_results: dict[str, dict] = {}
    bf16_results: dict[str, dict] = {}

    for arm_name in arm_names:
        transform = make_transform(arm_name, params, U128 if layer_idx == 3 else None)
        # FP32 arm
        load_weights_into_module(layer_idx, loc, layer, mx.float32, transform=transform)
        out = run_layer_forward(layer, inputs_bf16, is_sliding, sliding_window, mx.float32)
        ma, per = max_abs_diff_npy(orig_fp32, out)
        mr, per_rel = rel_diff_npy(orig_fp32, out)
        passed = ma <= FP32_HARD_THRESHOLD
        fp32_results[arm_name] = {
            "max_abs_diff": ma, "per_passage_max_abs_diff": per,
            "max_rel_diff": mr, "per_passage_max_rel_diff": per_rel,
            "threshold": FP32_HARD_THRESHOLD, "passed": bool(passed),
        }
        log(f"L{layer_idx} FP32 {arm_name}: max_abs={ma:.3e} rel={mr:.3e} "
            f"[{'PASS' if passed else 'FAIL'}] (threshold {FP32_HARD_THRESHOLD})")
        del out
        release_mlx_memory()
        check_peak(f"layer{layer_idx}_fp32_{arm_name}")
        # BF16 arm
        load_weights_into_module(layer_idx, loc, layer, mx.bfloat16, transform=transform)
        out = run_layer_forward(layer, inputs_bf16, is_sliding, sliding_window, mx.bfloat16)
        ma, per = max_abs_diff_npy(orig_bf16, out)
        mr, per_rel = rel_diff_npy(orig_bf16, out)
        passed = ma <= BF16_HARD_THRESHOLD
        bf16_results[arm_name] = {
            "max_abs_diff": ma, "per_passage_max_abs_diff": per,
            "max_rel_diff": mr, "per_passage_max_rel_diff": per_rel,
            "threshold": BF16_HARD_THRESHOLD, "passed": bool(passed),
        }
        log(f"L{layer_idx} BF16 {arm_name}: max_abs={ma:.3e} rel={mr:.3e} "
            f"[{'PASS' if passed else 'FAIL'}] (threshold {BF16_HARD_THRESHOLD})")
        del out
        release_mlx_memory()
        check_peak(f"layer{layer_idx}_bf16_{arm_name}")

    # === No-op BF16 arm ===
    load_weights_into_module(layer_idx, loc, layer, mx.bfloat16, transform=None)
    noop_out = run_layer_forward(layer, inputs_bf16, is_sliding, sliding_window, mx.bfloat16)
    nma, nper = max_abs_diff_npy(orig_bf16, noop_out)
    nmr, nper_rel = rel_diff_npy(orig_bf16, noop_out)
    noop_result = {
        "max_abs_diff": nma, "per_passage_max_abs_diff": nper,
        "max_rel_diff": nmr, "per_passage_max_rel_diff": nper_rel,
        "description": "no-op BF16: d=1, U=I, same casts/code path; noise floor",
    }
    log(f"L{layer_idx} no-op BF16: max_abs={nma:.3e} rel={nmr:.3e} (noise floor)")
    del noop_out
    release_mlx_memory()

    # === Negative controls (FP32, must EXCEED 1e-4) ===
    negative_results: dict[str, dict] = {}

    def run_nc(name: str) -> None:
        transform = make_negative_transform(name, params, U128, None, None)
        load_weights_into_module(layer_idx, loc, layer, mx.float32, transform=transform)
        out = run_layer_forward(layer, inputs_bf16, is_sliding, sliding_window, mx.float32)
        ma, per = max_abs_diff_npy(orig_fp32, out)
        mr, _ = rel_diff_npy(orig_fp32, out)
        ok = ma > NEGATIVE_CONTROL_MIN_DIFF
        negative_results[name] = {
            "max_abs_diff": ma, "per_passage_max_abs_diff": per,
            "max_rel_diff": mr, "must_exceed": NEGATIVE_CONTROL_MIN_DIFF,
            "correctly_fails": bool(ok),
        }
        log(f"L{layer_idx} NEGCTRL {name}: max_abs={ma:.3e} "
            f"[{'OK(must-fail)' if ok else 'ERROR(passed!)'}] (must exceed {NEGATIVE_CONTROL_MIN_DIFF})")
        del out
        release_mlx_memory()

    if layer_idx == 0 and U128 is not None:
        run_nc("u128_on_layer0_rope")
    run_nc("g1_input_omit_attn_gate")
    run_nc("d_mlp_scales_gate_rows")
    run_nc("naive_post_attention_norm_fold")
    if layer_idx == 3:
        run_nc("diagonal_dq_layer3")
    run_nc("nondiagonal_vo_rotation")

    check_peak(f"layer{layer_idx}_negative_controls")

    del layer
    release_mlx_memory()
    log(f"layer {layer_idx}: module released")

    # --- Layer receipt ---
    layer_receipt = {
        "layer": layer_idx,
        "is_sliding": is_sliding,
        "use_rope": use_rope,
        "h_hashes": hash_record["h_hashes"][str(layer_idx)],
        "g1_input": {
            "formula": ("gamma=1+w; w_col_sq=equal-weight mean of per-column mean-squares "
                        "across [q,k,v,attn.gate]; d=clamp(((act_x2+1e-8)/(w_col_sq+1e-8))^0.25,0.1,10) "
                        "with act_x2=diag(H_A); BF16: tg=BF16(gamma/d), w_new=BF16(FP64(tg)-1), "
                        "gamma_new=1+FP64(w_new), d_ex=gamma/gamma_new; "
                        "guards |gamma|>=1e-4, |gamma_new|>=1e-6 else d_ex=1, orig norm"),
            "projection_list": G1_INPUT_PROJS,
            "moments_source": "diag(H_A)",
            "d_ex_min": g1_input["d_ex_min"], "d_ex_max": g1_input["d_ex_max"],
            "d_min": g1_input["d_min"], "d_max": g1_input["d_max"],
            "clamp_lo_count": g1_input["clamp_lo_count"],
            "clamp_hi_count": g1_input["clamp_hi_count"],
            "fallback_count": g1_input["fallback_count"],
            "guard_gamma_fail_count": g1_input["guard_gamma_fail_count"],
            "guard_gamma_new_fail_count": g1_input["guard_gamma_new_fail_count"],
            "nonidentity": g1_input["nonidentity"],
        },
        "g1_pre": {
            "formula": ("gamma=1+w; w_col_sq=equal-weight mean across [mlp.gate,mlp.up]; "
                        "act_x2=diag(H_C); same BF16 storage + guards"),
            "projection_list": G1_PRE_PROJS,
            "moments_source": "diag(H_C)",
            "d_ex_min": g1_pre["d_ex_min"], "d_ex_max": g1_pre["d_ex_max"],
            "d_min": g1_pre["d_min"], "d_max": g1_pre["d_max"],
            "clamp_lo_count": g1_pre["clamp_lo_count"],
            "clamp_hi_count": g1_pre["clamp_hi_count"],
            "fallback_count": g1_pre["fallback_count"],
            "guard_gamma_fail_count": g1_pre["guard_gamma_fail_count"],
            "guard_gamma_new_fail_count": g1_pre["guard_gamma_new_fail_count"],
            "nonidentity": g1_pre["nonidentity"],
        },
        "d_v": {
            "formula": d_v["formula"],
            "n_kv_channels": KV_DIM, "gqa_group": GQA_GROUP,
            "d_min": d_v["d_min"], "d_max": d_v["d_max"],
            "clamp_lo_count": d_v["clamp_lo_count"],
            "clamp_hi_count": d_v["clamp_hi_count"],
            "nonidentity": d_v["nonidentity"],
        },
        "d_mlp": {
            "formula": d_mlp["formula"],
            "n_intermediate_channels": INTERMEDIATE_SIZE,
            "d_min": d_mlp["d_min"], "d_max": d_mlp["d_max"],
            "clamp_lo_count": d_mlp["clamp_lo_count"],
            "clamp_hi_count": d_mlp["clamp_hi_count"],
            "nonidentity": d_mlp["nonidentity"],
        },
        "u128": U128_info if layer_idx == 3 else {
            "applied": False,
            "reason": "layer 0 is local RoPE — U128 forbidden except must-fail control",
        },
        "fp32_arms": fp32_results,
        "bf16_arms": bf16_results,
        "noop_bf16": noop_result,
        "negative_controls": negative_results,
        "max_resident_decoder_layers": 1,
    }
    return layer_receipt, next_inputs


# ---------------------------------------------------------------------------
# Plain layer runner (layers 1, 2 — handoff only)
# ---------------------------------------------------------------------------

def process_plain_layer(layer_idx: int, text_config: TextConfig,
                        locations: dict[str, Path],
                        inputs_bf16: list[mx.array]) -> list[mx.array]:
    is_sliding = EXPECTED_LAYER_TYPES[layer_idx] == "sliding_attention"
    sliding_window = text_config.sliding_window
    log(f"=== layer {layer_idx} plain forward (handoff only) ===")
    layer = DecoderLayer(text_config, layer_idx)
    load_weights_into_module(layer_idx, locations[layer_idx], layer, mx.bfloat16, transform=None)
    outputs = run_layer_forward(layer, inputs_bf16, is_sliding, sliding_window, mx.bfloat16)
    next_inputs = [mx.array(o).astype(mx.bfloat16) for o in outputs]
    mx.eval(*next_inputs)
    del outputs, layer
    release_mlx_memory()
    log(f"layer {layer_idx}: plain forward done, module released")
    check_peak(f"layer{layer_idx}_plain")
    return next_inputs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT_PATH)
    args = parser.parse_args()

    require(not args.output_dir.exists(), f"refusing to overwrite {args.output_dir}")
    require(not args.receipt.exists(), f"refusing to overwrite {args.receipt}")

    receipt: dict = {
        "schema": "muse-glimmer-15-live-gauge-gate-a-v1",
        "status": "FAIL_LIVE_GAUGE_GATE_A",
        "scope": "LIVE_GAUGE_GATE_A_LAYERS0_3_ONLY",
    }
    try:
        run(args, receipt)
    except Exception as exc:
        receipt["status"] = "FAIL_LIVE_GAUGE_GATE_A"
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        receipt["peak_rss_bytes"] = peak_rss_bytes()
        receipt["peak_rss_limit_bytes"] = PEAK_RSS_LIMIT_BYTES
        receipt["finished_utc"] = utc_now()
        try:
            write_json_exclusive(args.receipt, receipt)
        except Exception:
            pass
        log(f"FAILED: {type(exc).__name__}: {exc}")
        raise SystemExit(1) from exc


def run(args, receipt: dict) -> None:
    started = utc_now()
    log("=== LIVE GATE A GAUGE PARITY HARNESS (layers 0 and 3) ===")
    log(f"python={sys.version.split()[0]} mlx={mx.__version__} numpy={np.__version__} "
        f"torch={torch.__version__} platform={platform.platform()}")
    log(f"mx.default_device={mx.default_device()} metal={mx.metal.is_available()}")

    hash_record = verify_all_hashes()
    tokenizer, rows, all_ids = load_frozen_passages()

    config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    require(config.get("model_type") == "muse_glimmer", "unexpected model_type")
    text_json = config["text_config"]
    config_facts = verify_config_facts(text_json)
    kwargs = {k: v for k, v in text_json.items() if k in inspect.signature(TextConfig).parameters}
    text_config = TextConfig(**kwargs)
    locations, embed_shard = locate_all_keys()

    embed_rows_np, unique_ids = load_embed_rows(
        embed_shard, all_ids, hash_record["embed_full_key_sha256_from_receipt"])

    embed_norm = RMSNormNoScale(text_config.rms_norm_eps)
    pos_of = {t: i for i, t in enumerate(unique_ids)}
    embed_rows_mlx = mx.array(embed_rows_np).astype(mx.bfloat16)
    mx.eval(embed_rows_mlx)
    del embed_rows_np

    hidden: list[mx.array] = []
    for ids in all_ids:
        x_ids = mx.array([pos_of[i] for i in ids])[None, :]
        hidden.append(embed_norm(embed_rows_mlx[x_ids]))
    mx.eval(*hidden)
    for h, ids in zip(hidden, all_ids):
        require(tuple(h.shape) == (1, len(ids), HIDDEN_SIZE), f"hidden shape {h.shape}")
        require(h.dtype == mx.bfloat16, f"hidden dtype {h.dtype}")
    del embed_rows_mlx, embed_norm
    release_mlx_memory()
    log(f"layer-0 inputs ready (16 passages BF16); MLX active: {int(mx.get_active_memory()) / 2**20:.1f} MiB")
    check_peak("embed_release")

    U128, U128_info = build_u128()

    args.output_dir.mkdir(parents=True, exist_ok=False)
    log(f"created output dir {args.output_dir}")

    layers_receipt: list[dict] = []

    r0, hidden = process_gauge_layer(0, text_config, locations, hidden, hash_record, U128, U128_info)
    layers_receipt.append(r0)
    check_peak("layer0_complete")

    for L in (1, 2):
        hidden = process_plain_layer(L, text_config, locations, hidden)
        check_peak(f"layer{L}_complete")

    r3, hidden = process_gauge_layer(3, text_config, locations, hidden, hash_record, U128, U128_info)
    layers_receipt.append(r3)
    del hidden
    release_mlx_memory()
    check_peak("layer3_complete")

    peak = check_peak("final")

    all_fp32 = all(a["passed"] for lr in layers_receipt for a in lr["fp32_arms"].values())
    all_bf16 = all(a["passed"] for lr in layers_receipt for a in lr["bf16_arms"].values())
    all_nc = all(n["correctly_fails"] for lr in layers_receipt for n in lr["negative_controls"].values())
    all_ni = all(lr[g]["nonidentity"] for lr in layers_receipt for g in ("g1_input", "g1_pre", "d_v", "d_mlp"))
    u128_ok = U128_info["orthogonality_pass"]

    all_pass = all_fp32 and all_bf16 and all_nc and all_ni and u128_ok
    failure_reasons = []
    if not all_fp32:
        failure_reasons.append("some FP32 arms exceeded 1e-4 threshold")
    if not all_bf16:
        failure_reasons.append("some BF16 arms exceeded 2e-2 threshold")
    if not all_nc:
        failure_reasons.append("some negative controls did not exceed 1e-4 (must-fail)")
    if not all_ni:
        failure_reasons.append("some gauge is identity (must be nonidentity)")
    if not u128_ok:
        failure_reasons.append("U128 orthogonality check failed")

    if not all_pass:
        receipt["status"] = "FAIL_LIVE_GAUGE_GATE_A"
        receipt["failure_reasons"] = failure_reasons
        log(f"GATE FAILED: {'; '.join(failure_reasons)}")
    else:
        receipt["status"] = "PASS_LIVE_GAUGE_GATE_A_ONLY"
        log("GATE PASSED: all requirements met")

    receipt.update({
        "started_utc": started,
        "finished_utc": utc_now(),
        "scope": "LIVE_GAUGE_GATE_A_LAYERS0_3_ONLY",
        "not_claimed": ["FULL_MODEL_GAUGE_PARITY", "PARETO", "DRQ", "TIER1",
                        "QUALITY_GATES", "PUBLISH_GATES", "G0_G6", "FULL_CALIBRATION"],
        "disclaimers": ("Live Gate A gauge parity for layers 0 and 3 only. Does NOT claim "
                        "full-model gauge parity, Pareto, DRQ, Tier 1, or any quality/publish "
                        "gate. Local only; no cloud; no uploads; no commits; no builds; no "
                        "custom Metal; no full Tier 1. Held-out data never read; exactly one "
                        "DecoderLayer resident at a time."),
        "local_only": True,
        "cloud_used": False,
        "builds_started": False,
        "held_out_data_read": False,
        "full_model_instantiated": False,
        "max_resident_decoder_layers": 1,
        "environment": {
            "python": sys.version.split()[0], "mlx": mx.__version__,
            "numpy": np.__version__, "torch": torch.__version__,
            "platform": platform.platform(),
            "mx_default_device": str(mx.default_device()),
            "metal_available": bool(mx.metal.is_available()),
        },
        "integrity": {
            "prereg_sha256": hash_record["prereg_sha256"],
            "tokenizer_sha256": hash_record["tokenizer_sha256"],
            "tokenizer_sha256_matches_prereg": True,
            "calibration_sha256": hash_record["calibration_sha256"],
            "calibration_sha256_matches_prereg": True,
            "calibrate_receipt_sha256": hash_record["calibrate_receipt_sha256"],
            "h_hashes": hash_record["h_hashes"],
            "embed_full_key_sha256": hash_record["embed_full_key_sha256_from_receipt"],
            "verified_before_data_read": True,
        },
        "config_facts": config_facts,
        "thresholds": {
            "fp32_hard_threshold": FP32_HARD_THRESHOLD,
            "bf16_hard_threshold": BF16_HARD_THRESHOLD,
            "negative_control_min_diff": NEGATIVE_CONTROL_MIN_DIFF,
            "u128_orthogonality_threshold": 1e-12,
            "peak_rss_limit_bytes": PEAK_RSS_LIMIT_BYTES,
        },
        "gauge_formulas": {
            "g1_corrected_stock_identity": (
                "W_new @ y_new = W @ y with d_ex only inside W_new (column scaling). "
                "Centered norm: x*rsqrt(mean(x^2)+eps)*(1+w). Fold: w->w_new (BF16 storage), "
                "projection columns *= d_ex = (1+w)/(1+w_new) from STORED BF16 value. "
                "Never scale activations by d_ex. Never fold post_attention/post_feedforward/"
                "final/embed/qk norms."),
            "g1_bf16_storage_sequence": (
                "tg=BF16(gamma/d); w_new=BF16(FP64(tg)-1); "
                "gamma_new_eff=1+FP64(w_new); d_ex=gamma/gamma_new_eff"),
            "g1_guards": "|gamma|>=1e-4 and |gamma_new_eff|>=1e-6 else d_ex=1 and original norm",
            "d_v": ("per KV channel c in [0,256): source_rms=RMS(v_proj row c); "
                    "dest_rms=RMS(o_proj columns {q*128+hd: q in GQA group of c//128}); "
                    "d=clamp(sqrt(dest_rms/source_rms),0.1,10); v row*=d; o cols*=1/d"),
            "d_mlp": ("per intermediate j in [0,19968): source_rms=RMS(up_proj row j); "
                      "dest_rms=RMS(down_proj column j); d=clamp(sqrt(dest_rms/source_rms),0.1,10); "
                      "up row*=d; down col*=1/d; gate rows untouched"),
            "u128": ("U=kron(H8_sylvester,SLOANE_HAD_16_3_INT)/sqrt(128) FP64; "
                     "fold U^T into q/k rows per head (einsum 'ij,hjk->hik' with Ut); "
                     "layer 3 (NoPE) only; never v/o or local RoPE layers"),
        },
        "u128": U128_info,
        "layers": layers_receipt,
        "summary": {
            "all_fp32_arms_passed": all_fp32,
            "all_bf16_arms_passed": all_bf16,
            "all_negative_controls_correctly_failed": all_nc,
            "all_gauges_nonidentity": all_ni,
            "u128_orthogonality_pass": u128_ok,
        },
        "peak_rss_bytes": peak,
        "peak_rss_limit_bytes": PEAK_RSS_LIMIT_BYTES,
        "peak_rss_scope": "DARWIN_RUSAGE_SELF_HIGH_WATER_MARK",
        "peak_rss_below_limit": True,
        "mlx_peak_memory_bytes": int(mx.get_peak_memory()),
        "output_dir": rel_or_abs(args.output_dir),
        "receipt_path": rel_or_abs(args.receipt),
    })
    write_json_exclusive(args.receipt, receipt)

    summary = {
        "status": receipt["status"],
        "peak_rss_bytes": peak,
        "peak_rss_limit_bytes": PEAK_RSS_LIMIT_BYTES,
        "layers": {
            str(lr["layer"]): {
                "fp32_arms": {k: {"max_abs": v["max_abs_diff"], "passed": v["passed"]}
                              for k, v in lr["fp32_arms"].items()},
                "bf16_arms": {k: {"max_abs": v["max_abs_diff"], "passed": v["passed"]}
                              for k, v in lr["bf16_arms"].items()},
                "noop_bf16_max_abs": lr["noop_bf16"]["max_abs_diff"],
                "negative_controls": {k: {"max_abs": v["max_abs_diff"],
                                          "correctly_fails": v["correctly_fails"]}
                                      for k, v in lr["negative_controls"].items()},
                "g1_input_d_ex_range": [lr["g1_input"]["d_ex_min"], lr["g1_input"]["d_ex_max"]],
                "g1_pre_d_ex_range": [lr["g1_pre"]["d_ex_min"], lr["g1_pre"]["d_ex_max"]],
                "d_v_range": [lr["d_v"]["d_min"], lr["d_v"]["d_max"]],
                "d_mlp_range": [lr["d_mlp"]["d_min"], lr["d_mlp"]["d_max"]],
            }
            for lr in layers_receipt
        },
    }
    print("=== LIVE GATE A SUMMARY ===")
    print(json.dumps(summary, indent=2, sort_keys=True))
    log(f"=== {receipt['status']} ===")


if __name__ == "__main__":
    main()
