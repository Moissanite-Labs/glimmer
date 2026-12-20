# SPDX-License-Identifier: Apache-2.0
"""End-to-End Native C11 AVX2 + CUDA sm_86 Transformer Runtime for `.slqw v4` Archives.

Wires `libsili_vertical.so` zero-copy mmap, Center-2 `SomaticCenter2Controller`
(`Tonic+Phasic-D3` adaptive `MADV_WILLNEED` async cold-expert prefetch + NVML
thermal/power proprioception), GPU-resident hot-expert batched dispatch, CPU AVX2
cold-expert overlap, `packed_q5` (`5,845 B/tok`) NVFP4 KV + Block-4 sparse QSA
attention, `K=1` LoRA recovery sidecars, and `8192`-row tiled CUDA `lm_head`
directly onto real `SiliQwen-4` `.slqw v4` archives.
"""
from __future__ import annotations

from array import array
import ctypes
from dataclasses import dataclass
import gc
import hashlib
import math
import os
from pathlib import Path
import struct
import time
from typing import Any, Mapping, Sequence

from .center2_runtime import (
    NvmlTelemetryMonitor,
    SomaticCenter2Controller,
    read_linux_process_proprioception,
)
from .codecs_ref import (
    ATTN_MASK_GLOBAL,
    ATTN_MASK_K_EQ_V,
    ATTN_MASK_MLA,
    CODEC_D4_4D4STAR_H64,
    CODEC_D4_SHIFT256_H64,
    CODEC_D4_SHIFT256_H128,
    CODEC_E8_H64,
    CODEC_E8_PLE_OFFLINE,
    CODEC_FP32_RAW,
    CODEC_INT64_RAW,
    CODEC_MXFP8_G32,
    FAMILY_IDS,
    FP8_E4M3FN_LUT,
    GIB,
    MIB,
    SSM_KIND_IDS,
    SiliVerticalError,
    load_json_strict_bytes,
    nvfp4_pack_py,
    nvfp4_unpack_py,
    pack_d4_shift256_h64_py,
    parse_slqw4_header_py,
    parse_slqw_header_py,
    require,
    require_exact_bool,
    require_exact_int,
    unpack_d4_4d4star_h64_py,
    unpack_d4_shift256_h64_py,
    unpack_d4_shift256_h128_py,
    unpack_e8_h64_py,
    unpack_mxfp8_g32_py,
    write_slqw4_archive_py,
)
from .native_bridge import NativeEngine, SlqwMmapHandle


def _read_regular_nofollow_bytes(path: Path, max_bytes: int = 2 * GIB) -> bytes:
    """Single-open fail-closed reader: O_DIRECTORY|O_NOFOLLOW walk + fstat S_ISREG + fd read (0 TOCTOU)."""
    import stat as _stat

    p_str = str(path)
    require(len(p_str) > 0, "BAD_PATH", "empty path rejected")
    flags_dir = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    flags_leaf = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    is_abs = p_str.startswith("/")
    parts = [seg for seg in p_str.split("/") if seg and seg != "."]
    require(len(parts) > 0, "BAD_PATH", f"invalid file path: {path.name}")
    dirfd = os.open("/" if is_abs else ".", os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0))
    try:
        for seg in parts[:-1]:
            nxt = os.open(seg, flags_dir, dir_fd=dirfd)
            os.close(dirfd)
            dirfd = nxt
        leaf_fd = os.open(parts[-1], flags_leaf, dir_fd=dirfd)
        try:
            st = os.fstat(leaf_fd)
            require(_stat.S_ISREG(st.st_mode), "NOT_REGULAR", f"{path.name} is not a regular file")
            require(0 <= st.st_size <= max_bytes, "FILE_TOO_LARGE", f"{path.name} size {st.st_size} exceeds limit")
            chunks: list[bytes] = []
            total = 0
            while True:
                buf = os.read(leaf_fd, 4 * 1024 * 1024)
                if not buf:
                    break
                total += len(buf)
                require(total <= max_bytes, "FILE_TOO_LARGE", f"{path.name} read exceeded limit")
                chunks.append(buf)
            return b"".join(chunks)
        finally:
            os.close(leaf_fd)
    except OSError as exc:
        raise SiliVerticalError("SAFE_OPEN_ERR", f"fail-closed open rejected {path.name}: {exc}") from exc
    finally:
        if dirfd >= 0:
            os.close(dirfd)


def _expected_tensor_nbytes(codec_id: int, shape: tuple[int, ...], name: str) -> int:
    """Compute exact expected byte length for a manifest tensor from codec_id and shape."""
    require(len(shape) >= 1, "MANIFEST_BAD_SHAPE", f"{name}: empty shape rejected")
    n_el = 1
    for d in shape:
        require(d > 0, "MANIFEST_BAD_SHAPE", f"{name}: non-positive dim {d} in {shape}")
        n_el *= d
    if codec_id == CODEC_FP32_RAW:
        return n_el * 4
    if codec_id == CODEC_INT64_RAW:
        return n_el * 8
    if codec_id == CODEC_MXFP8_G32:
        require(
            (shape[-1] % 32) == 0 and (n_el % 32) == 0,
            "MANIFEST_BAD_DIM",
            f"{name}: MXFP8_G32 shape {shape} last dim not divisible by 32",
        )
        return (n_el // 32) * 33
    if codec_id == CODEC_D4_SHIFT256_H64:
        require(
            (shape[-1] % 64) == 0 and (n_el % 64) == 0,
            "MANIFEST_BAD_DIM",
            f"{name}: D4_SHIFT256_H64 shape {shape} last dim not divisible by 64",
        )
        return (n_el // 64) * 17
    if codec_id == CODEC_D4_4D4STAR_H64:
        require(
            (shape[-1] % 128) == 0 and (n_el % 128) == 0,
            "MANIFEST_BAD_DIM",
            f"{name}: D4_4D4STAR_H64 shape {shape} last dim not divisible by 128",
        )
        return (n_el // 128) * 25
    if codec_id == CODEC_D4_SHIFT256_H128:
        require(
            (shape[-1] % 128) == 0 and (n_el % 128) == 0,
            "MANIFEST_BAD_DIM",
            f"{name}: D4_SHIFT256_H128 shape {shape} last dim not divisible by 128",
        )
        return (n_el // 128) * 33
    if codec_id in (CODEC_E8_H64, CODEC_E8_PLE_OFFLINE):
        require(
            (shape[-1] % 64) == 0 and (n_el % 64) == 0,
            "MANIFEST_BAD_DIM",
            f"{name}: E8 shape {shape} last dim not divisible by 64",
        )
        return (n_el // 64) * 33
    raise SiliVerticalError("UNSUPPORTED_CODEC", f"{name}: unsupported codec_id={codec_id}")


def _validate_manifest_tensor_entry(
    entry: Any, payload_bytes: int
) -> tuple[str, int, int, int, tuple[int, ...]]:
    """Fail-closed validation of a manifest tensor entry (exact ints, bounds, exact nbytes)."""
    require(isinstance(entry, Mapping), "MANIFEST_BAD_ENTRY", "tensor entry must be an object")
    for req_k in ("name", "offset", "nbytes", "codec_id", "shape"):
        require(req_k in entry, "MANIFEST_MISSING_FIELD", f"tensor entry missing {req_k!r}")
    nm = entry["name"]
    require(type(nm) is str and len(nm) > 0, "MANIFEST_BAD_NAME", f"invalid tensor name {nm!r}")
    off = require_exact_int(entry["offset"], "MANIFEST_BAD_INT", f"{nm}.offset")
    nb = require_exact_int(entry["nbytes"], "MANIFEST_BAD_INT", f"{nm}.nbytes")
    cid = require_exact_int(entry["codec_id"], "MANIFEST_BAD_INT", f"{nm}.codec_id")
    raw_shape = entry["shape"]
    require(isinstance(raw_shape, list) and len(raw_shape) >= 1, "MANIFEST_BAD_SHAPE", f"{nm}: shape must be non-empty list")
    shape = tuple(require_exact_int(d, "MANIFEST_BAD_INT", f"{nm}.shape[{i}]") for i, d in enumerate(raw_shape))
    exp_nb = _expected_tensor_nbytes(cid, shape, nm)
    require(nb == exp_nb, "MANIFEST_NBYTES_MISMATCH", f"{nm}: nbytes={nb} != expected {exp_nb} for codec={cid} shape={shape}")
    require(off >= 0 and nb > 0 and off <= payload_bytes and nb <= payload_bytes - off,
            "MANIFEST_BOUNDS", f"{nm}: range [{off}, {off}+{nb}) outside payload_bytes={payload_bytes}")
    return nm, off, nb, cid, shape


def _checked_greedy_argmax(logits_1d: Any, *, ctx: str = "logits") -> int:
    """Fail-closed argmax rejecting empty tensors and NaN/Inf values."""
    import torch

    require(
        logits_1d.ndim == 1 and int(logits_1d.numel()) > 0,
        "EMPTY_LOGITS",
        f"{ctx} must be a non-empty 1-D tensor, got shape={tuple(int(d) for d in logits_1d.shape)}",
    )
    require(
        bool(torch.isfinite(logits_1d).all().item()),
        "NONFINITE_LOGITS",
        f"non-finite (NaN/Inf) {ctx} rejected before argmax",
    )
    return int(logits_1d.argmax(dim=-1).item())


def _checked_moe_router_topk(router_logits: Any, top_k: int) -> tuple[Any, Any]:
    """Fail-closed MoE router softmax + top-k rejecting empty tensors and NaN/Inf values."""
    import torch
    import torch.nn.functional as F

    require(
        router_logits.ndim >= 1
        and int(router_logits.numel()) > 0
        and type(top_k) is int
        and 0 < top_k <= int(router_logits.shape[-1]),
        "EMPTY_ROUTER_LOGITS",
        f"invalid MoE router logits shape={tuple(int(d) for d in router_logits.shape)} for top_k={top_k}",
    )
    require(
        bool(torch.isfinite(router_logits).all().item()),
        "NONFINITE_ROUTER_LOGITS",
        "non-finite (NaN/Inf) MoE router logits rejected before softmax/topk",
    )
    probs = F.softmax(router_logits, dim=-1)
    require(
        bool(torch.isfinite(probs).all().item()),
        "NONFINITE_ROUTER_PROBS",
        "non-finite MoE router softmax probabilities rejected before topk",
    )
    top_w, top_idx = torch.topk(probs, top_k, dim=-1)
    top_w_sum = top_w.sum(dim=-1, keepdim=True)
    require(
        bool(torch.isfinite(top_w).all().item())
        and bool(torch.isfinite(top_w_sum).all().item())
        and bool((top_w_sum > 0.0).all().item()),
        "NONFINITE_ROUTER_PROBS",
        "non-finite or zero-sum MoE router top-k weights rejected",
    )
    top_w = top_w / top_w_sum.clamp_min(1e-12)
    return top_w, top_idx


def _checked_block_topk(scores: Any, k: int) -> Any:
    """Fail-closed QSA block top-k rejecting empty tensors and NaN/Inf scores."""
    import torch

    require(
        scores.ndim == 1 and type(k) is int and 0 < k <= int(scores.numel()),
        "EMPTY_QSA_SCORES",
        f"invalid QSA block score tensor shape={tuple(int(d) for d in scores.shape)} for k={k}",
    )
    require(
        bool(torch.isfinite(scores).all().item()),
        "NONFINITE_QSA_SCORES",
        "non-finite (NaN/Inf) QSA block scores rejected before topk",
    )
    return scores.topk(k, dim=0).indices


@dataclass(frozen=True)
class Slqw4ArchConfig:
    num_layers: int
    hidden_size: int
    vocab_size: int
    num_experts: int
    top_k: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    hc_count: int
    hc_lowrank: int
    ple_layer_idx: int
    ple_num_heads: int
    ple_head_dim: int
    ple_shards: int
    ple_conv_kernel_size: int
    full_attention_interval: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    indexer_head_dim: int
    indexer_n_heads: int
    indexer_kv_heads: int
    linear_conv_kernel_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    bos_token_id: int
    eos_token_id: int
    rms_norm_eps: float = 1e-6

    @classmethod
    def from_manifest(cls, arch: Mapping[str, Any]) -> "Slqw4ArchConfig":
        def _gi(key: str, default: int | None = None) -> int:
            if key not in arch:
                require(default is not None, "ARCH_MISSING_KEY", f"missing architecture.{key}")
                return int(default)  # type: ignore[arg-type]
            return require_exact_int(arch[key], "ARCH_BAD_INT", key)

        eps_raw = arch.get("rms_norm_eps", 1e-6)
        require(type(eps_raw) in (int, float) and math.isfinite(float(eps_raw)) and float(eps_raw) > 0.0,
                "ARCH_BAD_EPS", f"invalid rms_norm_eps={eps_raw!r}")
        return cls(
            num_layers=_gi("num_layers"),
            hidden_size=_gi("hidden_size"),
            vocab_size=_gi("vocab_size"),
            num_experts=_gi("num_experts"),
            top_k=_gi("top_k"),
            moe_intermediate_size=_gi("moe_intermediate_size"),
            shared_expert_intermediate_size=_gi("shared_expert_intermediate_size", _gi("moe_intermediate_size")),
            hc_count=_gi("hc_count"),
            hc_lowrank=_gi("hc_lowrank"),
            ple_layer_idx=_gi("ple_layer_idx", -1),
            ple_num_heads=_gi("ple_num_heads", 16),
            ple_head_dim=_gi("ple_head_dim", 128),
            ple_shards=_gi("ple_shards", 1),
            ple_conv_kernel_size=_gi("ple_conv_kernel_size", 4),
            full_attention_interval=_gi("full_attention_interval", 4),
            num_attention_heads=_gi("num_attention_heads"),
            num_key_value_heads=_gi("num_key_value_heads"),
            head_dim=_gi("head_dim"),
            indexer_head_dim=_gi("indexer_head_dim", 128),
            indexer_n_heads=_gi("indexer_n_heads", 4),
            indexer_kv_heads=_gi("indexer_kv_heads", 1),
            linear_conv_kernel_dim=_gi("linear_conv_kernel_dim", 4),
            linear_num_key_heads=_gi("linear_num_key_heads"),
            linear_num_value_heads=_gi("linear_num_value_heads"),
            linear_key_head_dim=_gi("linear_key_head_dim"),
            linear_value_head_dim=_gi("linear_value_head_dim"),
            bos_token_id=_gi("bos_token_id"),
            eos_token_id=_gi("eos_token_id"),
            rms_norm_eps=float(eps_raw),
        )


def _shift_right_ignore_eos(token_ids: Any, shift: int, eos_id: int) -> Any:
    import torch

    if shift == 0:
        return token_ids
    bsz, slen = token_ids.shape
    pos = torch.arange(slen, device=token_ids.device, dtype=torch.long)
    eos_pos = torch.where(token_ids == eos_id, pos, -1)
    prev_eos_inc = torch.cummax(eos_pos, dim=1).values
    prev_eos = torch.cat([eos_pos.new_full((bsz, 1), -1), prev_eos_inc[:, :-1]], dim=1)
    seg_start = prev_eos + 1
    pos_in_seg = pos.unsqueeze(0) - seg_start
    src_pos = pos - shift
    gather_pos = src_pos.clamp_min(0).unsqueeze(0).expand(bsz, -1)
    shifted = token_ids.gather(dim=1, index=gather_pos)
    valid = (pos_in_seg >= shift) & (src_pos.unsqueeze(0) >= 0)
    return torch.where(valid, shifted, token_ids.new_full((), eos_id))


def _l2norm_f32(x: Any, dim: int = -1, eps: float = 1e-6) -> Any:
    import torch

    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def _chunk_gdn_f32(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    initial_state: Any = None,
    chunk_size: int = 64,
) -> tuple[Any, Any]:
    """Exact FP32 chunked Gated DeltaNet (used for multi-token prefill)."""
    import torch
    import torch.nn.functional as F

    b, slen, nk, dk = key.shape
    nv, dv = value.shape[-2:]
    if nk != nv:
        rep = nv // nk
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)
    q, k, v, bt, dec = [t.transpose(1, 2).float().contiguous() for t in (query, key, value, beta, g)]
    q = _l2norm_f32(q, dim=-1, eps=1e-6) * (dk ** -0.5)
    k = _l2norm_f32(k, dim=-1, eps=1e-6)

    pad_sz = (chunk_size - slen % chunk_size) % chunk_size
    if pad_sz > 0:
        q = F.pad(q, (0, 0, 0, pad_sz))
        k = F.pad(k, (0, 0, 0, pad_sz))
        v = F.pad(v, (0, 0, 0, pad_sz))
        bt = F.pad(bt, (0, pad_sz))
        dec = F.pad(dec, (0, pad_sz))
    n_chunks = (slen + pad_sz) // chunk_size
    v_beta = v * bt.unsqueeze(-1)
    k_beta = k * bt.unsqueeze(-1)
    q = q.reshape(b, nv, n_chunks, chunk_size, dk)
    k = k.reshape(b, nv, n_chunks, chunk_size, dk)
    k_beta = k_beta.reshape(b, nv, n_chunks, chunk_size, dk)
    v_beta = v_beta.reshape(b, nv, n_chunks, chunk_size, dv)
    dec = dec.reshape(b, nv, n_chunks, chunk_size)

    upper = torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=q.device).triu(1)
    cum_dec = dec.cumsum(dim=3)
    pw_dec = (cum_dec.unsqueeze(4) - cum_dec.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()
    ut_sys = (k_beta @ k.transpose(-1, -2)) * pw_dec
    intra = (q @ k.transpose(-1, -2)) * pw_dec
    dec_kb = k_beta * cum_dec.exp().unsqueeze(-1)
    new_v = torch.linalg.solve_triangular(ut_sys, v_beta, upper=False, unitriangular=True)
    k_cum = torch.linalg.solve_triangular(ut_sys, dec_kb, upper=False, unitriangular=True)

    if initial_state is None:
        state = torch.zeros((b, nv, dk, dv), dtype=torch.float32, device=q.device)
    else:
        state = initial_state.to(dtype=torch.float32, device=q.device)
    out = torch.zeros_like(new_v)
    q = q * cum_dec.exp().unsqueeze(-1)
    k = k * (cum_dec[..., -1:] - cum_dec).exp().unsqueeze(-1)
    ch_dec = cum_dec[..., -1].exp()[..., None, None]

    for i in range(n_chunks):
        v_new = new_v[:, :, i] - k_cum[:, :, i] @ state
        out[:, :, i] = q[:, :, i] @ state + intra[:, :, i] @ v_new
        state = state * ch_dec[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new

    out = out.reshape(b, nv, n_chunks * chunk_size, dv)[:, :, :slen]
    return out.transpose(1, 2).contiguous(), state


def _recurrent_gdn_f32_cpu(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    initial_state: Any = None,
) -> tuple[Any, Any]:
    import torch

    b, slen, nk, dk = key.shape
    nv, dv = value.shape[-2:]
    if nk != nv:
        rep = nv // nk
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)
    q, k, v, bt, dec = [t.transpose(1, 2).float().contiguous() for t in (query, key, value, beta, g)]
    q = _l2norm_f32(q, dim=-1, eps=1e-6) * (dk ** -0.5)
    k = _l2norm_f32(k, dim=-1, eps=1e-6)

    if initial_state is None:
        state = torch.zeros((b, nv, dk, dv), dtype=torch.float32, device=q.device)
    else:
        state = initial_state.to(dtype=torch.float32, device=q.device).clone()
    out = torch.zeros_like(v)
    for i in range(slen):
        qt, kt, vt = q[:, :, i], k[:, :, i], v[:, :, i]
        dt = dec[:, :, i].exp()[..., None, None]
        state = state * dt
        kv_mem = (state * kt.unsqueeze(-1)).sum(dim=-2)
        delta = (vt - kv_mem) * bt[:, :, i].unsqueeze(-1)
        state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, i] = (state * qt.unsqueeze(-1)).sum(dim=-2)
    return out.transpose(1, 2).contiguous(), state


def _sha256_f32_tensor(t: Any) -> str:
    arr = array("f", t.detach().to("cpu", dtype=t.dtype).float().reshape(-1).tolist())
    return hashlib.sha256(arr.tobytes()).hexdigest()


class Slqw4NativeRuntime:
    """Complete End-to-End C11 AVX2 + CUDA sm_86 Runtime directly on `.slqw v4`."""

    def __init__(
        self,
        archive_path: Path | str,
        *,
        lora_path: Path | str | None = None,
        device: str = "cuda:0",
        kv_cache_mode: str = "packed_q5",
        qsa_token_budget: int = 2048,
        lm_head_tile_rows: int = 8192,
        vram_experts_override: int | None = None,
        max_vram_gib: float = 7.80,
        verify_payload_crc: bool = False,
        drop_load_page_cache: bool = True,
        engine: NativeEngine | None = None,
    ) -> None:
        require(kv_cache_mode in ("packed_q5", "fp32"), "BAD_KV_MODE", f"unsupported kv_cache_mode={kv_cache_mode!r}")
        require(
            type(qsa_token_budget) is int and qsa_token_budget >= 4 and (qsa_token_budget % 4 == 0),
            "BAD_QSA_BUDGET",
            f"qsa_token_budget must be multiple of 4 >= 4, got {qsa_token_budget!r}",
        )
        require(
            type(lm_head_tile_rows) is int and lm_head_tile_rows >= 64,
            "BAD_LM_TILE",
            f"lm_head_tile_rows must be >= 64, got {lm_head_tile_rows!r}",
        )

        import torch

        self.archive_path = Path(archive_path)
        self.engine = engine if engine is not None else NativeEngine()
        self.device = torch.device(device)
        self.use_cuda = self.device.type == "cuda"
        if self.use_cuda:
            require(torch.cuda.is_available() and self.engine.cuda_available(), "CUDA_UNAVAILABLE", "CUDA requested but unavailable")
            torch.cuda.set_device(self.device)
            _warm = torch.empty((1,), device=self.device)
            del _warm

        self.kv_cache_mode = kv_cache_mode
        self.qsa_token_budget = qsa_token_budget
        self.lm_head_tile_rows = lm_head_tile_rows
        self.max_vram_gib = float(max_vram_gib)
        self._drop_load_page_cache = bool(drop_load_page_cache)

        # Initialize cleanup-safe containers before opening mmap so any __init__ failure frees VRAM & fd
        self.caches: list[dict[str, Any]] = []
        self.packed_weights: dict[str, tuple[Any, int, tuple[int, ...]]] = {}
        self.dense_weights: dict[str, Any] = {}
        self.gpu_hot_gu: list[Any] = []
        self.gpu_hot_dn: list[Any] = []
        self.lora_adapters: dict[str, tuple[Any, Any, float]] = {}
        self.ple_token_ctx: Any = None
        self.ple_conv_state: Any = None

        # Open fail-closed C11 mmap handle (validates O_NOFOLLOW, regular file, magic, header, manifest CRC32)
        self.mm: SlqwMmapHandle | None = self.engine.open_slqw(self.archive_path)
        try:
            self._init_loaded_runtime(
                lora_path=lora_path,
                vram_experts_override=vram_experts_override,
                verify_payload_crc=verify_payload_crc,
            )
        except Exception:
            self.close()
            raise

    def _init_loaded_runtime(
        self,
        *,
        lora_path: str | Path | None,
        vram_experts_override: int | None,
        verify_payload_crc: bool,
    ) -> None:
        import torch

        require(self.mm is not None, "SLQW_CLOSED", "mmap handle not open")
        if verify_payload_crc:
            self.mm.verify_payload_crc32()

        manifest_raw = self.mm.read_manifest_bytes()
        self.manifest: dict[str, Any] = load_json_strict_bytes(manifest_raw)
        self.slqw_version: int = int(self.mm.header.version)
        self.v5_ext: dict[str, int] | None = (
            {
                "family_id": int(self.mm.header.family_id),
                "attn_mask": int(self.mm.header.attn_mask),
                "ssm_kind": int(self.mm.header.ssm_kind),
                "ffn_act": int(self.mm.header.ffn_act),
                "n_global_attn_layers": int(self.mm.header.n_global_attn_layers),
                "n_ssm_layers": int(self.mm.header.n_ssm_layers),
                "swa_window": int(self.mm.header.swa_window),
                "global_head_dim": int(self.mm.header.global_head_dim),
            }
            if self.slqw_version == 5
            else None
        )
        require("architecture" in self.manifest and "tensors" in self.manifest,
                "MANIFEST_SCHEMA", "manifest missing architecture or tensors")
        self.cfg = Slqw4ArchConfig.from_manifest(self.manifest["architecture"])
        require(
            self.cfg.num_layers > 0 and self.cfg.hidden_size > 0 and self.cfg.vocab_size > 0
            and self.cfg.num_experts > 0 and 1 <= self.cfg.top_k <= min(16, self.cfg.num_experts)
            and self.cfg.moe_intermediate_size > 0,
            "MANIFEST_ARCH_BOUNDS",
            "architecture dimensions out of valid range",
        )
        self.p_off = int(self.mm.payload_offset)
        p_bytes = int(self.mm.payload_bytes)

        require(isinstance(self.manifest["tensors"], list), "MANIFEST_SCHEMA", "manifest.tensors must be a list")
        self.entries: dict[str, dict[str, Any]] = {}
        self._validated_entries: dict[str, tuple[int, int, int, tuple[int, ...]]] = {}
        for entry in self.manifest["tensors"]:
            nm, off, nb, cid, shape = _validate_manifest_tensor_entry(entry, p_bytes)
            require(nm not in self.entries, "MANIFEST_DUP_TENSOR", f"duplicate tensor {nm!r}")
            self.entries[nm] = entry
            self._validated_entries[nm] = (off, nb, cid, shape)

        require("lm_head.weight" in self._validated_entries, "MANIFEST_MISSING_LM_HEAD", "missing lm_head.weight")
        _, _, _, lm_shape = self._validated_entries["lm_head.weight"]
        require(
            lm_shape == (self.cfg.vocab_size, self.cfg.hidden_size),
            "LM_HEAD_SHAPE_MISMATCH",
            f"lm_head.weight shape {lm_shape} != ({self.cfg.vocab_size}, {self.cfg.hidden_size})",
        )
        require(
            "model.language_model.embed_tokens.weight" in self._validated_entries,
            "MANIFEST_MISSING_EMBED",
            "missing model.language_model.embed_tokens.weight",
        )
        _, _, _, emb_shape = self._validated_entries["model.language_model.embed_tokens.weight"]
        require(
            emb_shape == (self.cfg.vocab_size, self.cfg.hidden_size),
            "EMBED_SHAPE_MISMATCH",
            f"embed_tokens.weight shape {emb_shape} != ({self.cfg.vocab_size}, {self.cfg.hidden_size})",
        )

        # Determine hot/cold expert split per layer
        num_exp = self.cfg.num_experts
        hdr_vram_exp = int(self.mm.header.routed_vram_experts)
        if not self.use_cuda:
            self.vram_experts = 0
        elif vram_experts_override is not None:
            v_ovr = require_exact_int(vram_experts_override, "BAD_VRAM_EXPERTS", "vram_experts_override")
            self.vram_experts = max(0, min(num_exp, v_ovr))
        else:
            self.vram_experts = max(0, min(num_exp, hdr_vram_exp))
        self.cpu_experts = num_exp - self.vram_experts

        raw_orders = self.manifest.get("zipf_hot_orders")
        self.hot_orders: list[list[int]] = []
        if raw_orders is None:
            for _ in range(self.cfg.num_layers):
                self.hot_orders.append(list(range(num_exp)))
        else:
            require(
                isinstance(raw_orders, list) and len(raw_orders) == self.cfg.num_layers,
                "MANIFEST_HOT_ORDERS_LEN",
                f"zipf_hot_orders must be list of len {self.cfg.num_layers}",
            )
            for l_idx in range(self.cfg.num_layers):
                row_raw = raw_orders[l_idx]
                require(
                    isinstance(row_raw, list) and len(row_raw) == num_exp,
                    "MANIFEST_HOT_ORDERS_ROW_LEN",
                    f"zipf_hot_orders[{l_idx}] must have len {num_exp}",
                )
                row_ints: list[int] = []
                seen: set[int] = set()
                for pos_i, x in enumerate(row_raw):
                    eid = require_exact_int(x, "MANIFEST_HOT_ORDER_INT", f"zipf_hot_orders[{l_idx}][{pos_i}]")
                    require(
                        0 <= eid < num_exp,
                        "MANIFEST_HOT_ORDER_RANGE",
                        f"zipf_hot_orders[{l_idx}][{pos_i}]={eid} outside [0, {num_exp})",
                    )
                    require(
                        eid not in seen,
                        "MANIFEST_HOT_ORDER_DUP",
                        f"duplicate expert id {eid} in zipf_hot_orders[{l_idx}]",
                    )
                    seen.add(eid)
                    row_ints.append(eid)
                self.hot_orders.append(row_ints)

        self.expert_gpu_slot: list[list[int]] = []
        self.cold_expert_lists: list[list[int]] = []
        for l_idx in range(self.cfg.num_layers):
            slots = [-1] * num_exp
            for slot_i, eid in enumerate(self.hot_orders[l_idx][: self.vram_experts]):
                slots[eid] = slot_i
            self.expert_gpu_slot.append(slots)
            self.cold_expert_lists.append([int(e) for e in self.hot_orders[l_idx][self.vram_experts :]])

        # Weight tables: GPU packed uint8 tensors or direct mmap pointers on CPU
        self.packed_weights: dict[str, tuple[Any, int, tuple[int, ...]]] = {}
        self.dense_weights: dict[str, Any] = {}
        self.gpu_hot_gu: list[Any] = []
        self.gpu_hot_dn: list[Any] = []
        self.moe_gu_meta: list[tuple[int, int, int]] = []  # (abs_off, bpe, codec_id)
        self.moe_dn_meta: list[tuple[int, int, int]] = []

        t_load0 = time.perf_counter()
        self._load_weights()
        self._init_embed_and_ple_metadata()

        # RoPE inv_freq
        self.rot_dim = max(2, (self.cfg.head_dim // 4) & ~1)
        self.rope_inv_freq = 1.0 / (
            10000000.0 ** (torch.arange(0, self.rot_dim, 2, dtype=torch.float32, device=self.device) / float(self.rot_dim))
        )

        # Optional K=1 LoRA sidecar (fail-closed when an explicit lora_path is given)
        self.lora_adapters: dict[str, tuple[Any, Any, float]] = {}
        if lora_path is not None:
            self._load_lora_sidecar(Path(lora_path))

        # Pre-allocated device workspaces (eliminates per-op allocation churn!)
        max_k = max(self.cfg.hidden_size * self.cfg.hc_count, 8192)
        self._ws_xrot = torch.empty((max_k,), dtype=torch.float32, device=self.device)
        self._ws_moe_gu = torch.empty((self.cfg.top_k, 2 * self.cfg.moe_intermediate_size), dtype=torch.float32, device=self.device)
        self._ws_moe_h = torch.empty((self.cfg.top_k, self.cfg.moe_intermediate_size), dtype=torch.float32, device=self.device)
        self._ws_moe_hrot = torch.empty((self.cfg.top_k, self.cfg.moe_intermediate_size), dtype=torch.float32, device=self.device)
        self._ws_moe_hot_out = torch.empty((self.cfg.hidden_size,), dtype=torch.float32, device=self.device)
        self._ws_lm_logits = torch.empty((self.cfg.vocab_size,), dtype=torch.float32, device=self.device)
        # Reusable C arrays for hot/cold MoE dispatch (zero per-layer ctypes array alloc)
        self._c_hot_slots = (ctypes.c_int32 * 16)()
        self._c_hot_weights = (ctypes.c_float * 16)()
        self._c_cold_eids = (ctypes.c_int32 * 16)()
        self._c_cold_weights = (ctypes.c_float * 16)()
        self._cpu_x_buf = torch.empty((self.cfg.hidden_size,), dtype=torch.float32, device="cpu")
        self._cpu_cold_out = torch.empty((self.cfg.hidden_size,), dtype=torch.float32, device="cpu")

        # Center-2 proprioceptive controller driving MADV_WILLNEED cold-expert prefetch + live NVML thermal pacing
        self.center2 = SomaticCenter2Controller()
        self._active_nvml_monitor: Any = None
        self._last_majflt = read_linux_process_proprioception().ru_majflt
        self.prefetch_calls = 0
        self.prefetch_bytes_requested = 0
        self.hot_expert_hits = 0
        self.cold_expert_fetches = 0
        self.center2_live_telemetry_steps = 0
        self.center2_thermal_throttle_events = 0
        self.center2_hard_thermal_prefetch_aborts = 0
        self.center2_last_optional_loop_scale = 1.0
        self.center2_last_throttle_mask = 0

        # Per-layer KV / GDN / PLE runtime caches
        self.caches: list[dict[str, Any]] = [{} for _ in range(self.cfg.num_layers)]
        self.ple_token_ctx: Any = None
        self.ple_conv_state: Any = None
        self.past_len = 0
        self.load_seconds = round(time.perf_counter() - t_load0, 4)

        if self.use_cuda:
            alloc_b = int(torch.cuda.memory_allocated(self.device))
            require(
                alloc_b <= int(self.max_vram_gib * GIB),
                "VRAM_CAP_EXCEEDED",
                f"post-load VRAM allocated {alloc_b / GIB:.3f} GiB > {self.max_vram_gib:.3f} GiB",
            )

    def _stream_ptr(self) -> int:
        if not self.use_cuda:
            return 0
        import torch

        return int(torch.cuda.current_stream(self.device).cuda_stream)

    def _load_weights(self) -> None:
        import torch

        if self.mm is None:
            raise SiliVerticalError("SLQW_CLOSED", "mmap handle not open")
        mm = self.mm

        for name, entry in self.entries.items():
            grp = str(entry.get("group", ""))
            if grp in ("ple_ngram_table", "embed_tokens", "moe_routed_experts"):
                continue
            off_rel, nbytes, cid, shape = self._validated_entries[name]
            abs_off = self.p_off + off_rel

            # Validate MXFP8 UE8M0 (0xFF) & FP8 E4M3FN (0x7F/0xFF) scales fail-closed before upload
            if cid in (
                CODEC_MXFP8_G32,
                CODEC_D4_SHIFT256_H64,
                CODEC_D4_4D4STAR_H64,
                CODEC_D4_SHIFT256_H128,
                CODEC_E8_H64,
                CODEC_E8_PLE_OFFLINE,
            ):
                ptr = mm.slice_ptr(abs_off, nbytes)
                n_el = 1
                for d in shape:
                    n_el *= d
                if cid == CODEC_MXFP8_G32:
                    self.engine.validate_mxfp8_scales_ptr(ptr, n_el // 32)
                elif cid == CODEC_D4_SHIFT256_H64:
                    self.engine.validate_fp8_scales_ptr(ptr, n_el // 64, 17)
                elif cid == CODEC_D4_4D4STAR_H64:
                    self.engine.validate_fp8_scales_ptr(ptr, n_el // 128, 25)
                elif cid == CODEC_D4_SHIFT256_H128:
                    self.engine.validate_fp8_scales_ptr(ptr, n_el // 128, 33)
                else:
                    self.engine.validate_fp8_scales_ptr(ptr, n_el // 64, 33)

            if cid == CODEC_FP32_RAW:
                raw_b = mm.read_bytes(abs_off, nbytes)
                t_cpu = torch.frombuffer(bytearray(raw_b), dtype=torch.float32).reshape(shape).contiguous()
                self.dense_weights[name] = t_cpu.to(self.device) if self.use_cuda else t_cpu
                if self._drop_load_page_cache and self.use_cuda:
                    mm.drop_page_cache(abs_off, nbytes)
            elif cid == CODEC_INT64_RAW:
                raw_b = mm.read_bytes(abs_off, nbytes)
                self.dense_weights[name] = torch.frombuffer(bytearray(raw_b), dtype=torch.int64).reshape(shape).contiguous()
            else:
                if self.use_cuda:
                    buf = torch.empty((nbytes,), dtype=torch.uint8, device=self.device)
                    mm.copy_to_cuda_devptr(
                        abs_off, nbytes, int(buf.data_ptr()), drop_page_cache=self._drop_load_page_cache
                    )
                    self.packed_weights[name] = (buf, cid, shape)
                else:
                    # On CPU: zero-copy direct pointer into sv_slqw_mmap_t!
                    ptr = mm.slice_ptr(abs_off, nbytes)
                    self.packed_weights[name] = (int(ptr.value or 0), cid, shape)

        # Load hot routed MoE experts directly into GPU VRAM (chunked H2D + drop page cache -> tiny VmRSS!)
        exp_gu_shape = (self.cfg.num_experts, 2 * self.cfg.moe_intermediate_size, self.cfg.hidden_size)
        exp_dn_shape = (self.cfg.num_experts, self.cfg.hidden_size, self.cfg.moe_intermediate_size)
        exp_gu_bpe = (2 * self.cfg.moe_intermediate_size) * (self.cfg.hidden_size // 64) * 17
        exp_dn_bpe = self.cfg.hidden_size * (self.cfg.moe_intermediate_size // 64) * 17
        for l_idx in range(self.cfg.num_layers):
            gu_name = f"model.language_model.layers.{l_idx}.mlp.experts.gate_up_proj"
            dn_name = f"model.language_model.layers.{l_idx}.mlp.experts.down_proj"
            for lst, meta_lst, ename, req_shape, req_bpe in (
                (self.gpu_hot_gu, self.moe_gu_meta, gu_name, exp_gu_shape, exp_gu_bpe),
                (self.gpu_hot_dn, self.moe_dn_meta, dn_name, exp_dn_shape, exp_dn_bpe),
            ):
                require(ename in self._validated_entries, "MISSING_MOE_TENSOR", f"missing {ename}")
                off_rel, nbytes, cid, eshape = self._validated_entries[ename]
                require(cid == CODEC_D4_SHIFT256_H64, "MOE_BAD_CODEC", f"{ename}: expected D4_SHIFT256_H64, got {cid}")
                require(eshape == req_shape, "MOE_BAD_SHAPE", f"{ename}: shape {eshape} != {req_shape}")
                abs_off = self.p_off + off_rel
                n_exp = eshape[0]
                bpe = nbytes // n_exp
                require(bpe * n_exp == nbytes and bpe == req_bpe, "MOE_BPE_MISMATCH", f"{ename}: bpe={bpe} != {req_bpe}")
                meta_lst.append((abs_off, bpe, cid))
                if self.use_cuda and self.vram_experts > 0:
                    hot_buf = torch.empty((self.vram_experts, bpe), dtype=torch.uint8, device=self.device)
                    base_dp = int(hot_buf.data_ptr())
                    n_exp_groups = bpe // 17
                    for slot_i, eid in enumerate(self.hot_orders[l_idx][: self.vram_experts]):
                        exp_off = abs_off + eid * bpe
                        exp_ptr = mm.slice_ptr(exp_off, bpe)
                        self.engine.validate_fp8_scales_ptr(exp_ptr, n_exp_groups, 17)
                        mm.copy_to_cuda_devptr(
                            exp_off,
                            bpe,
                            base_dp + slot_i * bpe,
                            drop_page_cache=self._drop_load_page_cache,
                        )
                    lst.append(hot_buf)
                else:
                    lst.append(None)

    def _init_embed_and_ple_metadata(self) -> None:
        emb_off, _, emb_cid, emb_shape = self._validated_entries["model.language_model.embed_tokens.weight"]
        self.embed_abs_off = self.p_off + emb_off
        self.embed_cid = emb_cid
        self.embed_vocab = emb_shape[0]
        self.embed_dim = emb_shape[1]

        self.has_ple = self.cfg.ple_layer_idx >= 0 and (
            f"model.language_model.layers.{self.cfg.ple_layer_idx}.ple.key_proj.weight" in self.entries
        )
        self.ple_shards_meta: list[tuple[int, int, int, int, int]] = []
        self._ple_shard_offs_c: Any = None
        if self.has_ple:
            pfx = f"model.language_model.layers.{self.cfg.ple_layer_idx}.ple.ple_embedding"
            self.ple_layer_mult = self.dense_weights[f"{pfx}.layer_multipliers"].to("cpu")
            self.ple_head_offsets = self.dense_weights[f"{pfx}.ngram_heads_offsets"].to("cpu")
            self.ple_head_vsizes = self.dense_weights[f"{pfx}.ngram_heads_vocab_sizes"].to("cpu")
            cur_row = 0
            offs: list[int] = []
            for s_idx in range(self.cfg.ple_shards):
                sname = f"{pfx}.ngram_embedding.shard_{s_idx}.weight"
                require(sname in self._validated_entries, "MISSING_PLE_SHARD", f"missing {sname}")
                s_off, _, cid, s_shape = self._validated_entries[sname]
                require(len(s_shape) == 2 and s_shape[1] == self.cfg.ple_head_dim, "PLE_SHARD_SHAPE", f"{sname}: {s_shape}")
                rows, cols = s_shape[0], s_shape[1]
                abs_off = self.p_off + s_off
                self.ple_shards_meta.append((cur_row, cur_row + rows, abs_off, cols, cid))
                offs.append(abs_off)
                cur_row += rows
            self.ple_total_rows = cur_row
            self.ple_rows_per_shard = self.ple_shards_meta[0][1] - self.ple_shards_meta[0][0]
            self._ple_shard_offs_c = (ctypes.c_uint64 * len(offs))(*offs)

    def _load_lora_sidecar(self, lora_path: Path) -> None:
        import torch
        from safetensors.torch import load as load_safetensors_bytes

        raw_bytes = _read_regular_nofollow_bytes(lora_path)
        sd = load_safetensors_bytes(raw_bytes)
        meta_keys = sorted(k[: -len(".lora_A")] for k in sd if k.endswith(".lora_A"))
        for target in meta_keys:
            b_key = f"{target}.lora_B"
            require(b_key in sd, "LORA_MISSING_B", f"missing {b_key}")
            require(target in self._validated_entries, "LORA_UNKNOWN_TARGET", f"unknown target {target!r}")
            low_t = target.lower()
            require(
                not (
                    low_t == "lm_head.weight"
                    or low_t.endswith(".lm_head.weight")
                    or low_t.endswith("embed_tokens.weight")
                    or low_t.endswith(".embed.weight")
                    or "ple_embedding" in low_t
                    or "ngram_embedding" in low_t
                ),
                "LORA_UNSUPPORTED_TARGET",
                f"LoRA target {target!r} is not routed through _linear_packed and would be ignored at runtime",
            )
            t_shape = self._validated_entries[target][3]
            require(len(t_shape) == 2, "LORA_NON_2D", f"target {target!r} shape {t_shape} is not 2D")
            out_f, in_f = t_shape[0], t_shape[1]
            a_raw = sd[f"{target}.lora_A"]
            b_raw = sd[b_key]
            require(a_raw.ndim == 2 and b_raw.ndim == 2, "LORA_BAD_NDIM", target)
            rank_a, a_in = int(a_raw.shape[0]), int(a_raw.shape[1])
            b_out, rank_b = int(b_raw.shape[0]), int(b_raw.shape[1])
            require(rank_a > 0 and rank_a == rank_b and a_in == in_f and b_out == out_f, "LORA_BAD_SHAPE", target)
            require(bool(torch.isfinite(a_raw).all().item()) and bool(torch.isfinite(b_raw).all().item()), "LORA_NONFINITE", target)
            sc_k = f"{target}.lora_scale"
            sc = float(sd[sc_k].item()) if sc_k in sd else 1.0
            require(math.isfinite(sc), "LORA_NONFINITE", f"non-finite lora_scale={sc!r}")
            self.lora_adapters[target] = (
                a_raw.to(device=self.device, dtype=torch.float32).contiguous(),
                b_raw.to(device=self.device, dtype=torch.float32).contiguous(),
                sc,
            )
        del sd

    def _ensure_xrot(self, n_elems: int) -> Any:
        import torch

        if int(self._ws_xrot.numel()) < n_elems:
            self._ws_xrot = torch.empty((n_elems,), dtype=torch.float32, device=self.device)
        return self._ws_xrot

    def _rms_norm(self, x: Any, weight: Any, *, group_size: int | None = None, add_one: bool = True) -> Any:
        import torch

        xf = x.contiguous() if x.dtype == torch.float32 else x.float().contiguous()
        orig_shape = xf.shape
        dim = int(orig_shape[-1])
        n_rows = int(xf.numel()) // dim
        gsz = dim if group_size is None else int(group_size)
        out = torch.empty_like(xf)
        if self.use_cuda:
            self.engine.cuda_rms_norm_devptr(
                int(xf.data_ptr()),
                int(weight.data_ptr()),
                int(out.data_ptr()),
                n_rows,
                dim,
                gsz,
                self.cfg.rms_norm_eps,
                add_one=add_one,
                stream_ptr=self._stream_ptr(),
            )
        else:
            self.engine.rms_norm_cpu_ptrs(
                int(xf.data_ptr()),
                int(weight.data_ptr()),
                int(out.data_ptr()),
                n_rows,
                dim,
                gsz,
                self.cfg.rms_norm_eps,
                add_one=add_one,
            )
        return out

    def _apply_rope_inplace(self, t_bhsd: Any, cos_bsr: Any, sin_bsr: Any) -> Any:
        import torch

        x = t_bhsd.contiguous() if (t_bhsd.is_contiguous() and t_bhsd.dtype == torch.float32) else t_bhsd.float().contiguous()
        B, H, S, hd = (int(d) for d in x.shape)
        if self.use_cuda:
            self.engine.cuda_rope_apply_bh_devptr(
                int(x.data_ptr()),
                int(cos_bsr.data_ptr()),
                int(sin_bsr.data_ptr()),
                B, H, S, hd, self.rot_dim,
                stream_ptr=self._stream_ptr(),
            )
        else:
            self.engine.rope_apply_bh_cpu_ptrs(
                int(x.data_ptr()),
                int(cos_bsr.data_ptr()),
                int(sin_bsr.data_ptr()),
                B, H, S, hd, self.rot_dim,
            )
        return x

    def _linear_packed(self, x: Any, weight_name: str, *, x_rot_precomp: Any = None) -> Any:
        import torch
        import torch.nn.functional as F

        xf = x.contiguous() if (x.is_contiguous() and x.dtype == torch.float32) else x.float().contiguous()
        lead = xf.shape[:-1]
        K = int(xf.shape[-1])
        B = int(xf.numel()) // K

        if weight_name in self.packed_weights:
            w_ref, cid, shape = self.packed_weights[weight_name]
            M = int(shape[0])
            require(int(shape[1]) == K, "LINEAR_K_MISMATCH", f"{weight_name}: {shape} vs K={K}")
            out = torch.empty((*lead, M), dtype=torch.float32, device=self.device)
            if self.use_cuda:
                st = self._stream_ptr()
                w_dp = int(w_ref.data_ptr())
                if cid == CODEC_E8_H64:
                    if x_rot_precomp is not None:
                        self.engine.cuda_gemm_e8_on_xrot_devptr(
                            w_dp, int(x_rot_precomp.data_ptr()), int(out.data_ptr()), B, M, K, st
                        )
                    else:
                        xr = self._ensure_xrot(B * K)
                        self.engine.cuda_linear_e8_h64_devptr(
                            w_dp, int(xf.data_ptr()), int(xr.data_ptr()), int(out.data_ptr()),
                            B, M, K, apply_h64=True, stream_ptr=st,
                        )
                elif cid == CODEC_E8_PLE_OFFLINE:
                    self.engine.cuda_linear_e8_h64_devptr(
                        w_dp, int(xf.data_ptr()), 0, int(out.data_ptr()),
                        B, M, K, apply_h64=False, stream_ptr=st,
                    )
                elif cid == CODEC_D4_SHIFT256_H64:
                    xr = self._ensure_xrot(B * K)
                    self.engine.cuda_linear_d4_shift256_h64_devptr(
                        w_dp, int(xf.data_ptr()), int(xr.data_ptr()), int(out.data_ptr()), B, M, K, st
                    )
                elif cid == CODEC_MXFP8_G32:
                    self.engine.cuda_linear_mxfp8_g32_devptr(
                        w_dp, int(xf.data_ptr()), int(out.data_ptr()), B, M, K, st
                    )
                else:
                    raise SiliVerticalError("UNSUPPORTED_CODEC", f"unsupported codec_id={cid} for {weight_name}")
            else:
                w_ptr = int(w_ref)
                if cid == CODEC_E8_H64:
                    self.engine.gemm_e8_h64_cpu_ptrs(w_ptr, int(xf.data_ptr()), int(out.data_ptr()), B, M, K, apply_h64=True)
                elif cid == CODEC_E8_PLE_OFFLINE:
                    self.engine.gemm_e8_h64_cpu_ptrs(w_ptr, int(xf.data_ptr()), int(out.data_ptr()), B, M, K, apply_h64=False)
                elif cid == CODEC_D4_SHIFT256_H64:
                    self.engine.gemm_d4_shift256_h64_cpu_ptrs(w_ptr, int(xf.data_ptr()), int(out.data_ptr()), B, M, K)
                elif cid == CODEC_MXFP8_G32:
                    self.engine.gemm_mxfp8_g32_cpu_ptrs(w_ptr, int(xf.data_ptr()), int(out.data_ptr()), B, M, K)
                else:
                    raise SiliVerticalError("UNSUPPORTED_CODEC", f"unsupported codec_id={cid} for {weight_name}")
        else:
            w = self.dense_weights[weight_name]
            out = F.linear(xf, w)

        if weight_name in self.lora_adapters:
            a_t, b_t, sc = self.lora_adapters[weight_name]
            out = out + (F.linear(F.linear(xf, a_t), b_t) * sc)
        return out

    def _lm_head_tiled(self, final_h: Any) -> Any:
        import torch

        xf = final_h.contiguous() if (final_h.is_contiguous() and final_h.dtype == torch.float32) else final_h.float().contiguous()
        bsz, slen, K = (int(d) for d in xf.shape)
        w_ref, cid, shape = self.packed_weights["lm_head.weight"]
        V = int(shape[0])
        require(V == self.cfg.vocab_size, "LM_HEAD_V_MISMATCH", f"lm_head V={V} != vocab_size={self.cfg.vocab_size}")
        require(int(shape[1]) == K, "LM_HEAD_K_MISMATCH", f"lm_head K={shape[1]} != {K}")
        if bsz == 1 and slen == 1 and self.use_cuda:
            xr = self._ensure_xrot(K)
            self.engine.cuda_tiled_lm_head_devptr(
                int(w_ref.data_ptr()),
                cid,
                int(xf.data_ptr()),
                int(xr.data_ptr()),
                int(self._ws_lm_logits.data_ptr()),
                V,
                K,
                self.lm_head_tile_rows,
                self._stream_ptr(),
            )
            return self._ws_lm_logits.view(1, 1, V).clone()
        # Multi-token prefill: compute logits ONLY for the last token if needed or full sequence in 8192-row tiles
        out = torch.empty((bsz, slen, V), dtype=torch.float32, device=self.device)
        xr = self._ensure_xrot(K) if self.use_cuda else None
        for bi in range(bsz):
            for si in range(slen):
                row_x = xf[bi, si]
                row_y = out[bi, si]
                if self.use_cuda:
                    self.engine.cuda_tiled_lm_head_devptr(
                        int(w_ref.data_ptr()),
                        cid,
                        int(row_x.data_ptr()),
                        int(xr.data_ptr()),
                        int(row_y.data_ptr()),
                        V,
                        K,
                        self.lm_head_tile_rows,
                        self._stream_ptr(),
                    )
                else:
                    argm = ctypes.c_int32(0)
                    maxl = ctypes.c_float(0.0)
                    rc = self.engine._lib.sv_tiled_lm_head_cpu(
                        ctypes.c_void_p(int(w_ref)),
                        ctypes.c_uint32(cid),
                        ctypes.cast(int(row_x.data_ptr()), ctypes.POINTER(ctypes.c_float)),
                        ctypes.cast(int(row_y.data_ptr()), ctypes.POINTER(ctypes.c_float)),
                        V,
                        K,
                        self.lm_head_tile_rows,
                        ctypes.byref(argm),
                        ctypes.byref(maxl),
                    )
                    require(rc == 0, f"LMHEAD_CPU_ERR_{rc}", f"sv_tiled_lm_head_cpu failed rc={rc}")
        return out

    def _lookup_embed_mmap(self, input_ids: Any) -> Any:
        import torch

        require(self.mm is not None, "SLQW_CLOSED", "mmap handle closed")
        ids_cpu = input_ids.detach().to("cpu", dtype=torch.int64).contiguous()
        n_tok = int(ids_cpu.numel())
        out_cpu = torch.empty((n_tok, self.embed_dim), dtype=torch.float32, device="cpu")
        if self.embed_cid == CODEC_MXFP8_G32:
            self.engine.gather_embed_mxfp8_cpu(
                self.mm,  # type: ignore[arg-type]
                self.embed_abs_off,
                self.embed_vocab,
                self.embed_dim,
                int(ids_cpu.data_ptr()),
                n_tok,
                int(out_cpu.data_ptr()),
            )
        elif self.embed_cid == CODEC_D4_SHIFT256_H64:
            # Support synthetic archives with D4 embeddings too
            bpr = (self.embed_dim // 64) * 17
            for i, tid in enumerate(ids_cpu.reshape(-1).tolist()):
                require(0 <= tid < self.embed_vocab, "EMBED_OOB", f"tid={tid}")
                ptr = self.mm.slice_ptr(self.embed_abs_off + tid * bpr, bpr)  # type: ignore[union-attr]
                rc = self.engine._lib.sv_dequant_d4_shift256_h64_rows_cpu(
                    ptr,
                    ctypes.cast(int(out_cpu[i].data_ptr()), ctypes.POINTER(ctypes.c_float)),
                    1,
                    self.embed_dim,
                )
                require(rc == 0, f"EMBED_D4_ERR_{rc}", f"d4 embed dequant failed rc={rc}")
        elif self.embed_cid == CODEC_FP32_RAW:
            bpr = self.embed_dim * 4
            for i, tid in enumerate(ids_cpu.reshape(-1).tolist()):
                require(0 <= tid < self.embed_vocab, "EMBED_OOB", f"tid={tid}")
                raw = self.mm.read_bytes(self.embed_abs_off + tid * bpr, bpr)  # type: ignore[union-attr]
                out_cpu[i] = torch.frombuffer(bytearray(raw), dtype=torch.float32)
        else:
            raise SiliVerticalError("EMBED_CODEC", f"unsupported embed codec_id={self.embed_cid}")

        out = out_cpu.reshape(*input_ids.shape, self.embed_dim)
        return out.to(self.device, non_blocking=False) if self.use_cuda else out

    def _lookup_ple_mmap(self, input_ids: Any, *, use_cache: bool = True) -> Any:
        import torch

        require(self.mm is not None, "SLQW_CLOSED", "mmap handle closed")
        ids_cpu = input_ids.detach().to("cpu", dtype=torch.int64)
        bsz, slen = ids_cpu.shape
        eos_id = int(self.cfg.eos_token_id)
        ctx_len = 2

        if use_cache and self.ple_token_ctx is not None:
            prev_ctx = self.ple_token_ctx.clone()
        else:
            prev_ctx = ids_cpu.new_full((bsz, ctx_len), eos_id)
        token_history = torch.cat([prev_ctx, ids_cpu], dim=-1)
        if use_cache:
            self.ple_token_ctx = token_history[:, -ctx_len:].clone()

        shifted = [_shift_right_ignore_eos(token_history, sh, eos_id) for sh in range(3)]
        h_per_ng = self.cfg.ple_num_heads // 2
        blocks = []
        for ng in (2, 3):
            s0 = (ng - 2) * h_per_ng
            s1 = s0 + h_per_ng
            mixed = shifted[0] * self.ple_layer_mult[0]
            for pos in range(1, ng):
                mixed = torch.bitwise_xor(mixed, shifted[pos] * self.ple_layer_mult[pos])
            vsz = self.ple_head_vsizes[s0:s1]
            offs = self.ple_head_offsets[s0:s1]
            ng_ids = torch.remainder(mixed.unsqueeze(-1), vsz.view(1, 1, -1)) + offs.view(1, 1, -1)
            blocks.append(ng_ids)

        all_row_ids = torch.cat(blocks, dim=-1)[:, -slen:, :].contiguous()
        n_rows = int(all_row_ids.numel())
        hd = self.cfg.ple_head_dim
        out_cpu = torch.empty((n_rows, hd), dtype=torch.float32, device="cpu")
        self.engine.gather_ple_d4_cpu(
            self.mm,  # type: ignore[arg-type]
            self._ple_shard_offs_c,
            len(self.ple_shards_meta),
            self.ple_rows_per_shard,
            self.ple_total_rows,
            hd,
            int(all_row_ids.data_ptr()),
            n_rows,
            int(out_cpu.data_ptr()),
        )
        out = out_cpu.reshape(bsz, slen, self.cfg.ple_num_heads * hd)
        return out.to(self.device, non_blocking=False) if self.use_cuda else out

    def _run_ple_layer(self, hidden_states: Any, input_ids: Any, *, use_cache: bool = True) -> Any:
        import torch
        import torch.nn.functional as F

        pfx = f"model.language_model.layers.{self.cfg.ple_layer_idx}.ple"
        bsz, slen, _ = hidden_states.shape
        hdim = self.cfg.hidden_size
        hc = self.cfg.hc_count

        emb = self._lookup_ple_mmap(input_ids, use_cache=use_cache)
        k_proj = self._linear_packed(emb, f"{pfx}.key_proj.weight")
        k_norm = self._rms_norm(k_proj, self.dense_weights[f"{pfx}.norm_key.weight"], group_size=hdim, add_one=True)
        k_norm = k_norm.unflatten(-1, (hc, hdim))
        val = self._linear_packed(emb, f"{pfx}.value_proj.weight")
        q_norm = self._rms_norm(hidden_states, self.dense_weights[f"{pfx}.norm_query.weight"], group_size=hdim, add_one=True)
        q_norm = q_norm.unflatten(-1, (hc, hdim))

        gate = (k_norm * q_norm).sum(dim=-1, keepdim=True) / math.sqrt(float(hdim))
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_val = (torch.sigmoid(gate) * val.unsqueeze(-2)).flatten(-2)
        gv_norm = self._rms_norm(gated_val, self.dense_weights[f"{pfx}.norm_conv.weight"], group_size=hdim, add_one=True)

        state_len = (self.cfg.ple_conv_kernel_size - 1) * 3
        gv_t = gv_norm.transpose(1, 2)
        if use_cache and self.ple_conv_state is not None:
            cat_c = torch.cat([self.ple_conv_state, gv_t], dim=-1)
        else:
            cat_c = F.pad(gv_t, (state_len, 0))
        if use_cache:
            if cat_c.shape[-1] < state_len:
                self.ple_conv_state = F.pad(cat_c, (state_len - cat_c.shape[-1], 0)).detach().clone()
            else:
                self.ple_conv_state = cat_c[..., -state_len:].detach().clone()
        conv_in = cat_c[..., -(state_len + slen) :]
        cw = self.dense_weights[f"{pfx}.conv1d.weight"]
        c_out = F.silu(F.conv1d(conv_in, cw, dilation=3, groups=hc * hdim)).transpose(1, 2)
        return hidden_states + gated_val + c_out

    def _run_gated_residual(self, hyper_input: Any, pfx: str, *, use_combine: bool = True) -> Any:
        import torch
        import torch.nn.functional as F

        hdim = self.cfg.hidden_size
        hc = self.cfg.hc_count
        normed = self._rms_norm(hyper_input, self.dense_weights[f"{pfx}.hc_norm.weight"], group_size=hdim, add_one=True)

        # Share ONE FWHT64 rotation across input_mix_weight_down & block_inject_weight on CUDA!
        xrot_shared = None
        if self.use_cuda:
            K = int(normed.shape[-1])
            B = int(normed.numel()) // K
            xr = self._ensure_xrot(B * K)
            self.engine.cuda_fwht64_devptr(int(normed.data_ptr()), int(xr.data_ptr()), B * (K // 64), self._stream_ptr())
            xrot_shared = xr

        w = F.silu(self._linear_packed(normed, f"{pfx}.input_mix_weight_down.weight", x_rot_precomp=xrot_shared) / float(hc))
        inj = None
        if use_combine:
            inj = 2.0 * torch.sigmoid(
                self._linear_packed(normed, f"{pfx}.block_inject_weight.weight", x_rot_precomp=xrot_shared) / float(hc)
            )
        w = torch.sigmoid(self._linear_packed(w, f"{pfx}.input_mix_weight_up.weight"))
        w = w.unflatten(-1, (hc, hdim))
        mixed = (w * normed.unflatten(-1, (hc, hdim))).mean(dim=-2)
        if not use_combine:
            return mixed
        return mixed, hyper_input, inj

    def _run_gdn_layer(self, x: Any, l_idx: int, *, use_cache: bool = True) -> Any:
        import torch
        import torch.nn.functional as F

        pfx = f"model.language_model.layers.{l_idx}.linear_attn"
        bsz, slen, K = (int(d) for d in x.shape)
        xf = x.contiguous()

        # Share ONE FWHT64 rotation across all 4 input projections (qkv, z, b, a)!
        xrot_shared = None
        if self.use_cuda:
            B = bsz * slen
            xr = self._ensure_xrot(B * K)
            self.engine.cuda_fwht64_devptr(int(xf.data_ptr()), int(xr.data_ptr()), B * (K // 64), self._stream_ptr())
            xrot_shared = xr

        qkv = self._linear_packed(xf, f"{pfx}.in_proj_qkv.weight", x_rot_precomp=xrot_shared).transpose(1, 2)
        z = self._linear_packed(xf, f"{pfx}.in_proj_z.weight", x_rot_precomp=xrot_shared).reshape(
            bsz, slen, self.cfg.linear_num_value_heads, self.cfg.linear_value_head_dim
        )
        b_val = self._linear_packed(xf, f"{pfx}.in_proj_b.weight", x_rot_precomp=xrot_shared)
        a_val = self._linear_packed(xf, f"{pfx}.in_proj_a.weight", x_rot_precomp=xrot_shared)

        k_sz = self.cfg.linear_conv_kernel_dim
        cw = self.dense_weights[f"{pfx}.conv1d.weight"]
        cache = self.caches[l_idx] if use_cache else None
        prev_conv = cache.get("conv") if cache is not None else None
        if prev_conv is not None:
            cat_c = torch.cat([prev_conv, qkv], dim=-1)
        else:
            cat_c = F.pad(qkv, (k_sz - 1, 0))
        if cache is not None:
            cache["conv"] = cat_c[..., -(k_sz - 1) :].detach().clone()
        conv_in = cat_c[..., -(k_sz - 1 + slen) :]
        if slen == 1:
            mixed_qkv = F.silu((conv_in * cw.squeeze(1).unsqueeze(0)).sum(dim=-1, keepdim=True)).transpose(1, 2)
        else:
            mixed_qkv = F.silu(F.conv1d(conv_in, cw, groups=cw.shape[0])).transpose(1, 2)

        k_dim = self.cfg.linear_num_key_heads * self.cfg.linear_key_head_dim
        v_dim = self.cfg.linear_num_value_heads * self.cfg.linear_value_head_dim
        q_raw, k_raw, v_raw = torch.split(mixed_qkv, [k_dim, k_dim, v_dim], dim=-1)
        q = q_raw.reshape(bsz, slen, self.cfg.linear_num_key_heads, self.cfg.linear_key_head_dim)
        k = k_raw.reshape(bsz, slen, self.cfg.linear_num_key_heads, self.cfg.linear_key_head_dim)
        v = v_raw.reshape(bsz, slen, self.cfg.linear_num_value_heads, self.cfg.linear_value_head_dim)

        beta = torch.sigmoid(b_val)
        a_log = self.dense_weights[f"{pfx}.A_log"]
        dt_bias = self.dense_weights[f"{pfx}.dt_bias"]
        g = -a_log.exp() * F.softplus(a_val + dt_bias)

        rec_state = cache.get("S") if cache is not None else None
        if slen == 1 and self.use_cuda:
            if rec_state is None:
                rec_state = torch.zeros(
                    (bsz, self.cfg.linear_num_value_heads, self.cfg.linear_key_head_dim, self.cfg.linear_value_head_dim),
                    dtype=torch.float32,
                    device=self.device,
                )
            elif not use_cache:
                rec_state = rec_state.clone()
            q_c = q[:, 0].contiguous()
            k_c = k[:, 0].contiguous()
            v_c = v[:, 0].contiguous()
            g_c = g[:, 0].contiguous()
            bt_c = beta[:, 0].contiguous()
            core_step = torch.empty((bsz, self.cfg.linear_num_value_heads, self.cfg.linear_value_head_dim), dtype=torch.float32, device=self.device)
            self.engine.cuda_gdn_recurrent_step_devptr(
                int(q_c.data_ptr()),
                int(k_c.data_ptr()),
                int(v_c.data_ptr()),
                int(g_c.data_ptr()),
                int(bt_c.data_ptr()),
                int(rec_state.data_ptr()),
                int(core_step.data_ptr()),
                bsz,
                self.cfg.linear_num_key_heads,
                self.cfg.linear_num_value_heads,
                self.cfg.linear_key_head_dim,
                self.cfg.linear_value_head_dim,
                stream_ptr=self._stream_ptr(),
            )
            core_out = core_step.unsqueeze(1)
            new_s = rec_state
        elif slen == 1 and rec_state is not None:
            core_out, new_s = _recurrent_gdn_f32_cpu(q, k, v, g, beta, initial_state=rec_state)
        else:
            core_out, new_s = _chunk_gdn_f32(q, k, v, g, beta, initial_state=rec_state)

        if cache is not None:
            cache["S"] = new_s.detach()

        nw = self.dense_weights[f"{pfx}.norm.weight"]
        core_normed = self._rms_norm(core_out, nw, group_size=self.cfg.linear_value_head_dim, add_one=False)
        core_gated = (core_normed * torch.sigmoid(z)).reshape(bsz, slen, v_dim)
        return self._linear_packed(core_gated, f"{pfx}.out_proj.weight")

    def _compute_rope_cos_sin(self, pos_1d: Any, bsz: int) -> tuple[Any, Any]:
        import torch

        freqs = torch.outer(pos_1d.to(dtype=torch.float32, device=self.device), self.rope_inv_freq)
        cos = torch.cat((freqs.cos(), freqs.cos()), dim=-1).unsqueeze(0).expand(bsz, -1, -1).contiguous()
        sin = torch.cat((freqs.sin(), freqs.sin()), dim=-1).unsqueeze(0).expand(bsz, -1, -1).contiguous()
        return cos, sin

    def _pack_nvfp4_tensor(self, kv_t_nhd: Any) -> tuple[Any, Any]:
        """Pack [T_new, n_kv_heads, hd] FP32 -> (q_u8 [T_new, n_kv, hd//2], sc_u8 [T_new, n_kv, hd//16])."""
        import torch

        t_c = kv_t_nhd.contiguous()
        T_new, nkv, hd = (int(d) for d in t_c.shape)
        q_u8 = torch.empty((T_new, nkv, hd // 2), dtype=torch.uint8, device=self.device)
        sc_u8 = torch.empty((T_new, nkv, hd // 16), dtype=torch.uint8, device=self.device)
        if self.use_cuda:
            self.engine.cuda_nvfp4_pack_devptr(
                int(t_c.data_ptr()),
                int(q_u8.data_ptr()),
                int(sc_u8.data_ptr()),
                T_new * nkv,
                hd,
                stream_ptr=self._stream_ptr(),
            )
        else:
            rc = self.engine._lib.sv_nvfp4_pack_cpu(
                ctypes.cast(int(t_c.data_ptr()), ctypes.POINTER(ctypes.c_float)),
                ctypes.c_void_p(int(q_u8.data_ptr())),
                ctypes.c_void_p(int(sc_u8.data_ptr())),
                T_new * nkv,
                hd,
            )
            require(rc == 0, f"NVFP4_PACK_CPU_ERR_{rc}", f"sv_nvfp4_pack_cpu failed rc={rc}")
        return q_u8, sc_u8

    def _unpack_nvfp4_cpu_or_gpu(self, q_u8: Any, sc_u8: Any) -> Any:
        """Unpack [T, nkv, hd//2] + [T, nkv, hd//16] -> [T, nkv, hd] FP32 (used for prefill/CPU)."""
        import torch

        T, nkv, hd2 = (int(d) for d in q_u8.shape)
        hd = hd2 * 2
        q_cpu = q_u8.detach().to("cpu").contiguous()
        sc_cpu = sc_u8.detach().to("cpu").contiguous()
        out_cpu = torch.empty((T, nkv, hd), dtype=torch.float32, device="cpu")
        rc = self.engine._lib.sv_nvfp4_unpack_cpu(
            ctypes.c_void_p(int(q_cpu.data_ptr())),
            ctypes.c_void_p(int(sc_cpu.data_ptr())),
            ctypes.cast(int(out_cpu.data_ptr()), ctypes.POINTER(ctypes.c_float)),
            T * nkv,
            hd,
        )
        require(rc == 0, f"NVFP4_UNPACK_ERR_{rc}", f"sv_nvfp4_unpack_cpu failed rc={rc}")
        return out_cpu.to(self.device) if self.use_cuda else out_cpu

    def _pack_idx_block4_d4(self, blk_means_cpu: Any) -> Any:
        """Pack [n_new_blk, idx_hd] (idx_hd % 64 == 0) via C11 sv_d4_shift256_pack_cpu."""
        import torch

        bm = blk_means_cpu.detach().to("cpu", dtype=torch.float32).contiguous()
        n_blk, idx_hd = (int(d) for d in bm.shape)
        n_grp = n_blk * (idx_hd // 64)
        out = torch.empty((n_blk, (idx_hd // 64) * 17), dtype=torch.uint8, device="cpu")
        rc = self.engine._lib.sv_d4_shift256_pack_cpu(
            ctypes.cast(int(bm.data_ptr()), ctypes.POINTER(ctypes.c_float)),
            ctypes.c_void_p(int(out.data_ptr())),
            n_grp,
        )
        require(rc == 0, f"IDX_D4_PACK_ERR_{rc}", f"sv_d4_shift256_pack_cpu failed rc={rc}")
        return out

    def _unpack_idx_block4_d4(self, blk_u8: Any, idx_hd: int) -> Any:
        import torch

        n_blk = int(blk_u8.shape[0])
        b_cpu = blk_u8.detach().to("cpu").contiguous()
        out_cpu = torch.empty((n_blk, idx_hd), dtype=torch.float32, device="cpu")
        rc = self.engine._lib.sv_dequant_d4_shift256_h64_rows_cpu(
            ctypes.c_void_p(int(b_cpu.data_ptr())),
            ctypes.cast(int(out_cpu.data_ptr()), ctypes.POINTER(ctypes.c_float)),
            n_blk,
            idx_hd,
        )
        require(rc == 0, f"IDX_D4_UNPACK_ERR_{rc}", f"sv_dequant_d4_shift256_h64_rows_cpu failed rc={rc}")
        return out_cpu.to(self.device) if self.use_cuda else out_cpu

    def _run_qsa_layer(self, x: Any, l_idx: int, cur_cos: Any, cur_sin: Any, *, use_cache: bool = True) -> Any:
        import torch
        import torch.nn.functional as F

        pfx = f"model.language_model.layers.{l_idx}.self_attn"
        bsz, slen, K = (int(d) for d in x.shape)
        require(bsz == 1, "QSA_BSZ", f"native runtime expects batch_size=1, got {bsz}")
        nq = self.cfg.num_attention_heads
        nkv = self.cfg.num_key_value_heads
        hd = self.cfg.head_dim
        idx_hd = self.cfg.indexer_head_dim
        comp_ratio = 4
        token_budget = self.qsa_token_budget
        cache = self.caches[l_idx] if use_cache else None

        # 1. QSA Indexer projection (mxfp8_g32)
        idx_qk = self._linear_packed(x, f"{pfx}.indexer.index_qk_proj.weight")
        iq_dim = self.cfg.indexer_n_heads * idx_hd
        iq_raw, ik_raw = torch.split(idx_qk, [iq_dim, self.cfg.indexer_kv_heads * idx_hd], dim=-1)
        iq_n = self._rms_norm(
            iq_raw.reshape(bsz, slen, self.cfg.indexer_n_heads, idx_hd),
            self.dense_weights[f"{pfx}.indexer.q_layernorm.weight"],
            group_size=idx_hd,
            add_one=True,
        )
        # Apply RoPE to iq [B, indexer_n_heads, S, idx_hd]
        iq = self._apply_rope_inplace(iq_n.transpose(1, 2).contiguous(), cur_cos, cur_sin).transpose(1, 2).contiguous()
        ik_cur = ik_raw.reshape(bsz, slen, idx_hd)

        # 2. Main Q/K/V sharing ONE FWHT64 rotation on CUDA!
        xrot_shared = None
        if self.use_cuda:
            xr = self._ensure_xrot(bsz * slen * K)
            self.engine.cuda_fwht64_devptr(int(x.contiguous().data_ptr()), int(xr.data_ptr()), bsz * slen * (K // 64), self._stream_ptr())
            xrot_shared = xr

        qg = self._linear_packed(x, f"{pfx}.q_proj.weight", x_rot_precomp=xrot_shared).view(bsz, slen, nq, 2 * hd)
        q_raw, gate = torch.chunk(qg, 2, dim=-1)
        gate = gate.reshape(bsz, slen, nq * hd)
        q = self._rms_norm(q_raw, self.dense_weights[f"{pfx}.q_norm.weight"], group_size=hd, add_one=True).transpose(1, 2).contiguous()
        k = self._rms_norm(
            self._linear_packed(x, f"{pfx}.k_proj.weight", x_rot_precomp=xrot_shared).view(bsz, slen, nkv, hd),
            self.dense_weights[f"{pfx}.k_norm.weight"],
            group_size=hd,
            add_one=True,
        ).transpose(1, 2).contiguous()
        v = self._linear_packed(x, f"{pfx}.v_proj.weight", x_rot_precomp=xrot_shared).view(bsz, slen, nkv, hd).transpose(1, 2).contiguous()
        q = self._apply_rope_inplace(q, cur_cos, cur_sin)
        k = self._apply_rope_inplace(k, cur_cos, cur_sin)
        rep = nq // nkv

        if self.kv_cache_mode == "packed_q5":
            prev_t_len = int(cache.get("t_len", 0)) if cache is not None else 0
            t_len = prev_t_len + slen
            past_len = prev_t_len

            # Maintain Block-4 Q5 D4_SHIFT256+H64 indexer keys (85 B/tok across 10 layers)
            prev_tail = cache.pop("idx_k_tail", None) if cache is not None else None
            if prev_tail is not None and int(prev_tail.shape[1]) > 0:
                ik_comb = torch.cat([prev_tail, ik_cur], dim=1)
            else:
                ik_comb = ik_cur
            n_new_blk = int(ik_comb.shape[1]) // comp_ratio
            rem_tail = int(ik_comb.shape[1]) % comp_ratio
            if n_new_blk > 0:
                blk_means = ik_comb[0, : n_new_blk * comp_ratio].view(n_new_blk, comp_ratio, idx_hd).mean(dim=1)
                if idx_hd % 64 == 0:
                    new_blk_u8 = self._pack_idx_block4_d4(blk_means)
                    new_blk_sc = None
                else:
                    new_blk_u8, new_blk_sc = self._pack_nvfp4_tensor(blk_means.unsqueeze(1))
                    new_blk_u8 = new_blk_u8.squeeze(1).to("cpu")
                    new_blk_sc = new_blk_sc.squeeze(1).to("cpu")
                prev_blk_u8 = cache.pop("idx_k_blk_u8", None) if cache is not None else None
                all_blk_u8 = torch.cat([prev_blk_u8, new_blk_u8], dim=0) if prev_blk_u8 is not None else new_blk_u8
                prev_blk_sc = cache.pop("idx_k_blk_sc", None) if cache is not None else None
                if new_blk_sc is not None:
                    all_blk_sc = torch.cat([prev_blk_sc, new_blk_sc], dim=0) if prev_blk_sc is not None else new_blk_sc
                else:
                    all_blk_sc = None
            else:
                all_blk_u8 = cache.get("idx_k_blk_u8") if cache is not None else None
                all_blk_sc = cache.get("idx_k_blk_sc") if cache is not None else None
            new_tail = ik_comb[:, n_new_blk * comp_ratio :].detach() if rem_tail > 0 else ik_cur[:, :0, :].detach()
            if cache is not None:
                cache["t_len"] = t_len
                cache["idx_k_blk_u8"] = all_blk_u8
                cache["idx_k_blk_sc"] = all_blk_sc
                cache["idx_k_tail"] = new_tail

            # Pack new K/V tokens [slen, nkv, hd] into pre-allocated token-major NVFP4 KV arena (0 per-step cat!)
            k_tnh = k[0].transpose(0, 1).contiguous()  # [slen, nkv, hd]
            v_tnh = v[0].transpose(0, 1).contiguous()
            kq_new, ksc_new = self._pack_nvfp4_tensor(k_tnh)
            vq_new, vsc_new = self._pack_nvfp4_tensor(v_tnh)

            if cache is not None:
                cap = int(cache.get("kv_cap", 0))
                if t_len > cap:
                    new_cap = max(256, cap * 2, t_len + 64)
                    for ck, cur_new, tail_dim in (
                        ("k_q", kq_new, hd // 2),
                        ("k_sc", ksc_new, hd // 16),
                        ("v_q", vq_new, hd // 2),
                        ("v_sc", vsc_new, hd // 16),
                    ):
                        old = cache.pop(ck, None)
                        buf = torch.empty((new_cap, nkv, tail_dim), dtype=torch.uint8, device=self.device)
                        if old is not None and prev_t_len > 0:
                            buf[:prev_t_len].copy_(old[:prev_t_len])
                            del old
                        buf[prev_t_len:t_len].copy_(cur_new)
                        cache[ck] = buf
                    cache["kv_cap"] = new_cap
                else:
                    cache["k_q"][prev_t_len:t_len].copy_(kq_new)
                    cache["k_sc"][prev_t_len:t_len].copy_(ksc_new)
                    cache["v_q"][prev_t_len:t_len].copy_(vq_new)
                    cache["v_sc"][prev_t_len:t_len].copy_(vsc_new)
                kq_all = cache["k_q"][:t_len]
                ksc_all = cache["k_sc"][:t_len]
                vq_all = cache["v_q"][:t_len]
                vsc_all = cache["v_sc"][:t_len]
            else:
                kq_all, ksc_all, vq_all, vsc_all = kq_new, ksc_new, vq_new, vsc_new

            if slen == 1 and self.use_cuda:
                # Fused CUDA NVFP4 GQA decode directly on packed_q5 KV (ZERO KV unpacking!)
                q_dec = q[0, :, 0, :].contiguous()  # [nq, hd]
                attn_dec = torch.empty((nq, hd), dtype=torch.float32, device=self.device)
                n_blk = t_len // comp_ratio
                tail_start = n_blk * comp_ratio
                tail_len = t_len - tail_start
                block_topk = token_budget // comp_ratio
                if t_len > token_budget and n_blk > block_topk and all_blk_u8 is not None:
                    blk_k = (
                        self._unpack_idx_block4_d4(all_blk_u8[:n_blk], idx_hd)
                        if all_blk_sc is None
                        else self._unpack_nvfp4_cpu_or_gpu(all_blk_u8[:n_blk].unsqueeze(1), all_blk_sc[:n_blk].unsqueeze(1)).squeeze(1)
                    )
                    blk_k = self._rms_norm(blk_k, self.dense_weights[f"{pfx}.indexer.k_layernorm.weight"], group_size=idx_hd, add_one=True)
                    g_starts = torch.arange(0, n_blk * comp_ratio, comp_ratio, dtype=torch.float32, device=self.device)
                    b_cos, b_sin = self._compute_rope_cos_sin(g_starts, 1)
                    blk_k = self._apply_rope_inplace(blk_k.unsqueeze(0).unsqueeze(0).contiguous(), b_cos, b_sin).squeeze(0).squeeze(0)
                    sc = torch.matmul(iq[0, 0], blk_k.t()).t()
                    sc = torch.relu(sc).sum(dim=-1) / math.sqrt(float(idx_hd))
                    top_b, _ = torch.sort(_checked_block_topk(sc, block_topk))
                    sel_i32 = top_b.to(dtype=torch.int32).contiguous()
                    self.engine.cuda_nvfp4_gqa_decode_devptr(
                        int(q_dec.data_ptr()),
                        int(kq_all.data_ptr()), int(ksc_all.data_ptr()),
                        int(vq_all.data_ptr()), int(vsc_all.data_ptr()),
                        int(sel_i32.data_ptr()), int(attn_dec.data_ptr()),
                        nq, nkv, hd, block_topk, tail_start, tail_len,
                        stream_ptr=self._stream_ptr(),
                    )
                else:
                    self.engine.cuda_nvfp4_gqa_decode_devptr(
                        int(q_dec.data_ptr()),
                        int(kq_all.data_ptr()), int(ksc_all.data_ptr()),
                        int(vq_all.data_ptr()), int(vsc_all.data_ptr()),
                        0, int(attn_dec.data_ptr()),
                        nq, nkv, hd, n_blk, tail_start, tail_len,
                        stream_ptr=self._stream_ptr(),
                    )
                attn_out = attn_dec.view(1, nq, 1, hd)
            elif t_len <= token_budget:
                q_pos = torch.arange(past_len, past_len + slen, device=self.device)[:, None]
                k_pos = torch.arange(0, t_len, device=self.device)[None, :]
                attn_mask = (k_pos <= q_pos)[None, None, :, :]
                k_all = self._unpack_nvfp4_cpu_or_gpu(kq_all, ksc_all).transpose(0, 1).unsqueeze(0)
                v_all = self._unpack_nvfp4_cpu_or_gpu(vq_all, vsc_all).transpose(0, 1).unsqueeze(0)
                k_rep = k_all.repeat_interleave(rep, dim=1)
                v_rep = v_all.repeat_interleave(rep, dim=1)
                attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask, scale=hd ** -0.5)
            else:
                block_topk = token_budget // comp_ratio
                max_n_blk = t_len // comp_ratio
                blk_k_all = (
                    (
                        self._unpack_idx_block4_d4(all_blk_u8[:max_n_blk], idx_hd)
                        if all_blk_sc is None
                        else self._unpack_nvfp4_cpu_or_gpu(all_blk_u8[:max_n_blk].unsqueeze(1), all_blk_sc[:max_n_blk].unsqueeze(1)).squeeze(1)
                    )
                    if all_blk_u8 is not None and max_n_blk > 0
                    else None
                )
                if blk_k_all is not None and max_n_blk > block_topk:
                    g_starts = torch.arange(0, max_n_blk * comp_ratio, comp_ratio, dtype=torch.float32, device=self.device)
                    blk_cos_all, blk_sin_all = self._compute_rope_cos_sin(g_starts, 1)
                else:
                    blk_cos_all, blk_sin_all = None, None
                attn_out = torch.empty((1, nq, slen, hd), dtype=torch.float32, device=self.device)
                for qi in range(slen):
                    vis_len = past_len + qi + 1
                    n_blk = vis_len // comp_ratio
                    if n_blk > block_topk and blk_k_all is not None and blk_cos_all is not None:
                        blk_k = self._rms_norm(blk_k_all[:n_blk], self.dense_weights[f"{pfx}.indexer.k_layernorm.weight"], group_size=idx_hd, add_one=True)
                        blk_k = self._apply_rope_inplace(
                            blk_k.unsqueeze(0).unsqueeze(0).contiguous(), blk_cos_all[:, :n_blk], blk_sin_all[:, :n_blk]
                        ).squeeze(0).squeeze(0)
                        sc = torch.matmul(iq[0, qi], blk_k.t()).t()
                        sc = torch.relu(sc).sum(dim=-1) / math.sqrt(float(idx_hd))
                        top_b, _ = torch.sort(_checked_block_topk(sc, block_topk))
                        blk_offs = torch.arange(comp_ratio, device=self.device)
                        sel_idx = (top_b[:, None] * comp_ratio + blk_offs[None, :]).reshape(-1)
                        if n_blk * comp_ratio < vis_len:
                            sel_idx = torch.cat([sel_idx, torch.arange(n_blk * comp_ratio, vis_len, device=self.device)], dim=0)
                    else:
                        sel_idx = torch.arange(0, vis_len, device=self.device)
                    k_sel = self._unpack_nvfp4_cpu_or_gpu(kq_all[sel_idx], ksc_all[sel_idx]).transpose(0, 1).unsqueeze(0)
                    v_sel = self._unpack_nvfp4_cpu_or_gpu(vq_all[sel_idx], vsc_all[sel_idx]).transpose(0, 1).unsqueeze(0)
                    attn_out[:, :, qi : qi + 1, :] = F.scaled_dot_product_attention(
                        q[:, :, qi : qi + 1, :],
                        k_sel.repeat_interleave(rep, dim=1),
                        v_sel.repeat_interleave(rep, dim=1),
                        attn_mask=None,
                        scale=hd ** -0.5,
                    )
        else:
            # FP32 uncompressed KV mode (for parity verification)
            if cache is not None:
                for ck, cur_t in (("k", k), ("v", v)):
                    prev_t = cache.pop(ck, None)
                    cache[ck] = torch.cat([prev_t, cur_t], dim=2).detach() if prev_t is not None else cur_t.detach()
                k_all, v_all = cache["k"], cache["v"]
                t_len = int(k_all.shape[2])
                past_len = t_len - slen
            else:
                k_all, v_all = k, v
                t_len = slen
                past_len = 0
            q_pos = torch.arange(past_len, past_len + slen, device=self.device)[:, None]
            k_pos = torch.arange(0, t_len, device=self.device)[None, :]
            attn_mask = (k_pos <= q_pos)[None, None, :, :]
            attn_out = F.scaled_dot_product_attention(
                q, k_all.repeat_interleave(rep, dim=1), v_all.repeat_interleave(rep, dim=1),
                attn_mask=attn_mask, scale=hd ** -0.5,
            )

        attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, slen, nq * hd)
        attn_out = attn_out * torch.sigmoid(gate)
        return self._linear_packed(attn_out, f"{pfx}.o_proj.weight")

    def _center2_prefetch_next_layers(
        self,
        l_idx: int,
        sm_mhz: float | None = None,
        temp_c: int | None = None,
        throttle_mask: int | None = None,
    ) -> dict[str, Any] | None:
        """Drive MADV_WILLNEED async cold-expert prefetch & live NVML thermal pacing via Center-2."""
        if self.mm is None:
            return None
        if self.cpu_experts <= 0 and self._active_nvml_monitor is None:
            return None

        live_sample = None
        if self._active_nvml_monitor is not None and hasattr(self._active_nvml_monitor, "latest_sample"):
            live_sample = self._active_nvml_monitor.latest_sample()
        if live_sample is not None:
            eff_sm = float(live_sample.sm_mhz) if sm_mhz is None else float(sm_mhz)
            eff_temp = int(live_sample.temp_c) if temp_c is None else int(temp_c)
            eff_mask = int(live_sample.throttle_mask) if throttle_mask is None else int(throttle_mask)
            self.center2_live_telemetry_steps += 1
        else:
            eff_sm = 1545.0 if sm_mhz is None else float(sm_mhz)
            eff_temp = 60 if temp_c is None else int(temp_c)
            eff_mask = 0 if throttle_mask is None else int(throttle_mask)

        snap = read_linux_process_proprioception()
        dmf = max(0, snap.ru_majflt - self._last_majflt)
        self._last_majflt = snap.ru_majflt
        ctrl = self.center2.step_somatic(
            majflt_delta=dmf,
            gpu_sm_mhz=eff_sm,
            gpu_temp_c=eff_temp,
            throttle_mask=eff_mask,
            native_engine=self.engine,
        )
        self.center2_last_optional_loop_scale = float(ctrl["optional_loop_scale"])
        self.center2_last_throttle_mask = eff_mask
        if ctrl["thermal_or_power_active"]:
            self.center2_thermal_throttle_events += 1
        if ctrl["hard_thermal_prefetch_abort"]:
            self.center2_hard_thermal_prefetch_aborts += 1
            return ctrl
        if int(ctrl["gate"]["g_somatic"]) == 0 or self.cpu_experts <= 0:
            return ctrl

        horizon_bytes = int(ctrl["prefetch_horizon_bytes"])
        eff_scale = float(ctrl["optional_loop_scale"])
        nxt_l = l_idx + 1
        if nxt_l < self.cfg.num_layers and horizon_bytes > 0 and eff_scale > 0.0:
            gu_off, gu_bpe, _ = self.moe_gu_meta[nxt_l]
            dn_off, dn_bpe, _ = self.moe_dn_meta[nxt_l]
            exp_total = max(1, gu_bpe + dn_bpe)
            scaled_horizon = int(horizon_bytes * eff_scale)
            max_pf = int(round(4.0 * eff_scale))
            if ctrl["thermal_or_power_active"] and eff_scale <= 0.35:
                n_pf = 0
            else:
                n_pf = min(max_pf, scaled_horizon // exp_total)
                if n_pf == 0 and not ctrl["thermal_or_power_active"] and len(self.cold_expert_lists[nxt_l]) > 0:
                    n_pf = 1
            for eid in self.cold_expert_lists[nxt_l][:n_pf]:
                self.mm.prefetch_range(gu_off + eid * gu_bpe, gu_bpe)
                self.mm.prefetch_range(dn_off + eid * dn_bpe, dn_bpe)
                self.prefetch_calls += 2
                self.prefetch_bytes_requested += gu_bpe + dn_bpe
        return ctrl

    def _run_moe_layer(self, x: Any, l_idx: int) -> Any:
        import torch
        import torch.nn.functional as F

        pfx = f"model.language_model.layers.{l_idx}.mlp"
        bsz, slen, hdim = (int(d) for d in x.shape)
        interm = self.cfg.moe_intermediate_size
        x_flat = x.reshape(-1, hdim).contiguous()
        n_tok = int(x_flat.shape[0])

        router_logits = self._linear_packed(x_flat, f"{pfx}.gate.weight")
        top_w, top_idx = _checked_moe_router_topk(router_logits, self.cfg.top_k)

        gu_off, gu_bpe, _ = self.moe_gu_meta[l_idx]
        dn_off, dn_bpe, _ = self.moe_dn_meta[l_idx]
        slots_map = self.expert_gpu_slot[l_idx]

        if n_tok == 1 and self.use_cuda:
            # --- FAST HETEROGENEOUS DECODE PATH (GPU hot batch + shared overlapped with CPU AVX2 cold!) ---
            eids_list = top_idx[0].tolist()
            wts_list = top_w[0].tolist()
            n_hot = 0
            n_cold = 0
            for eid, wt in zip(eids_list, wts_list):
                sl = slots_map[int(eid)]
                if sl >= 0:
                    self._c_hot_slots[n_hot] = sl
                    self._c_hot_weights[n_hot] = float(wt)
                    n_hot += 1
                    self.hot_expert_hits += 1
                else:
                    self._c_cold_eids[n_cold] = int(eid)
                    self._c_cold_weights[n_cold] = float(wt)
                    n_cold += 1
                    self.cold_expert_fetches += 1

            # Center-2 Tonic+Phasic-D3 adaptive async prefetch & live NVML thermal pacing
            if n_cold > 0 or self._active_nvml_monitor is not None:
                self._center2_prefetch_next_layers(l_idx)

            st = self._stream_ptr()
            # Copy 8 KiB input to CPU before GPU work if cold experts are needed
            if n_cold > 0:
                self._cpu_x_buf.copy_(x_flat[0], non_blocking=False)

            # Rotate x ONCE on GPU (shared across ALL hot experts + shared_expert.gate_proj & up_proj!)
            xr = self._ensure_xrot(hdim)
            self.engine.cuda_fwht64_devptr(int(x_flat.data_ptr()), int(xr.data_ptr()), hdim // 64, st)

            # 1. Enqueue batched GPU hot experts (async on CUDA stream)
            if n_hot > 0:
                self.engine.cuda_moe_hot_dispatch_d4_devptr(
                    int(self.gpu_hot_gu[l_idx].data_ptr()),
                    int(self.gpu_hot_dn[l_idx].data_ptr()),
                    gu_bpe,
                    dn_bpe,
                    self._c_hot_slots,
                    self._c_hot_weights,
                    n_hot,
                    self.vram_experts,
                    int(xr.data_ptr()),
                    int(self._ws_moe_gu.data_ptr()),
                    int(self._ws_moe_h.data_ptr()),
                    int(self._ws_moe_hrot.data_ptr()),
                    int(self._ws_moe_hot_out.data_ptr()),
                    hdim,
                    interm,
                    st,
                )
            else:
                self._ws_moe_hot_out.zero_()

            # 2. Enqueue GPU shared expert (reusing xr for gate_proj & up_proj!)
            sh_g = self._linear_packed(x_flat, f"{pfx}.shared_expert.gate_proj.weight", x_rot_precomp=xr)
            sh_u = self._linear_packed(x_flat, f"{pfx}.shared_expert.up_proj.weight", x_rot_precomp=xr)
            sh_act = torch.empty_like(sh_g)
            self.engine.cuda_silu_mul_devptr(int(sh_g.data_ptr()), int(sh_u.data_ptr()), int(sh_act.data_ptr()), int(sh_act.numel()), st)
            sh_out = self._linear_packed(sh_act, f"{pfx}.shared_expert.down_proj.weight")
            sh_gate = torch.sigmoid(self._linear_packed(x_flat, f"{pfx}.shared_expert_gate.weight"))
            final_out = self._ws_moe_hot_out.unsqueeze(0) + sh_gate * sh_out

            # 3. Concurrently execute CPU-cold experts via C11 AVX2+OpenMP directly on mmap!
            if n_cold > 0:
                self.engine.moe_cold_experts_d4_cpu(
                    self.mm,  # type: ignore[arg-type]
                    gu_off,
                    gu_bpe,
                    dn_off,
                    dn_bpe,
                    self.cfg.num_experts,
                    self._c_cold_eids,
                    self._c_cold_weights,
                    n_cold,
                    int(self._cpu_x_buf.data_ptr()),
                    int(self._cpu_cold_out.data_ptr()),
                    hdim,
                    interm,
                )
                final_out = final_out + self._cpu_cold_out.to(self.device).unsqueeze(0)
            return final_out.reshape(bsz, slen, hdim)

        # --- GENERAL / PREFILL / CPU PATH ---
        if n_tok == 1 and (self.cpu_experts > 0 or self._active_nvml_monitor is not None):
            self._center2_prefetch_next_layers(l_idx)
        final_out = torch.zeros((n_tok, hdim), dtype=torch.float32, device=self.device)
        top_idx_cpu = top_idx.detach().to("cpu")
        top_w_cpu = top_w.detach().to("cpu")
        x_cpu = x_flat.detach().to("cpu").contiguous() if self.use_cuda else x_flat

        # Group tokens per unique expert
        exp_to_toks: dict[int, tuple[list[int], list[float]]] = {}
        for ti in range(n_tok):
            for ki in range(self.cfg.top_k):
                eid = int(top_idx_cpu[ti, ki].item())
                wt = float(top_w_cpu[ti, ki].item())
                if eid not in exp_to_toks:
                    exp_to_toks[eid] = ([], [])
                exp_to_toks[eid][0].append(ti)
                exp_to_toks[eid][1].append(wt)

        for eid in sorted(exp_to_toks.keys()):
            tok_list, wt_list = exp_to_toks[eid]
            sl = slots_map[eid]
            nt = len(tok_list)
            if self.use_cuda and sl >= 0:
                self.hot_expert_hits += nt
                tok_idx_t = torch.tensor(tok_list, dtype=torch.int64, device=self.device)
                wt_t = torch.tensor(wt_list, dtype=torch.float32, device=self.device).unsqueeze(-1)
                cur_x = x_flat[tok_idx_t].contiguous()
                xr1 = self._ensure_xrot(nt * hdim)
                gu_y = torch.empty((nt, 2 * interm), dtype=torch.float32, device=self.device)
                st = self._stream_ptr()
                self.engine.cuda_linear_d4_shift256_h64_devptr(
                    int(self.gpu_hot_gu[l_idx][sl].data_ptr()),
                    int(cur_x.data_ptr()), int(xr1.data_ptr()), int(gu_y.data_ptr()),
                    nt, 2 * interm, hdim, st,
                )
                h_act = torch.empty((nt, interm), dtype=torch.float32, device=self.device)
                self.engine.cuda_silu_mul_chunked_devptr(int(gu_y.data_ptr()), int(h_act.data_ptr()), nt, interm, st)
                xr2 = self._ensure_xrot(nt * interm)
                e_out = torch.empty((nt, hdim), dtype=torch.float32, device=self.device)
                self.engine.cuda_linear_d4_shift256_h64_devptr(
                    int(self.gpu_hot_dn[l_idx][sl].data_ptr()),
                    int(h_act.data_ptr()), int(xr2.data_ptr()), int(e_out.data_ptr()),
                    nt, hdim, interm, st,
                )
                final_out.index_add_(0, tok_idx_t, e_out * wt_t)
            else:
                self.cold_expert_fetches += nt
                cur_x_cpu = x_cpu[tok_list].contiguous()
                wt_cpu = torch.tensor(wt_list, dtype=torch.float32, device="cpu").contiguous()
                out_cpu = torch.empty((nt, hdim), dtype=torch.float32, device="cpu")
                self.engine.moe_single_expert_batch_d4_cpu(
                    self.mm,  # type: ignore[arg-type]
                    gu_off + eid * gu_bpe, gu_bpe,
                    dn_off + eid * dn_bpe, dn_bpe,
                    int(cur_x_cpu.data_ptr()), int(wt_cpu.data_ptr()), int(out_cpu.data_ptr()),
                    nt, hdim, interm,
                )
                tok_idx_t = torch.tensor(tok_list, dtype=torch.int64, device=self.device)
                final_out.index_add_(0, tok_idx_t, out_cpu.to(self.device) if self.use_cuda else out_cpu)

        # Shared expert + sigmoid gate
        sh_g = self._linear_packed(x_flat, f"{pfx}.shared_expert.gate_proj.weight")
        sh_u = self._linear_packed(x_flat, f"{pfx}.shared_expert.up_proj.weight")
        sh_act = torch.empty_like(sh_g)
        if self.use_cuda:
            self.engine.cuda_silu_mul_devptr(
                int(sh_g.data_ptr()), int(sh_u.data_ptr()), int(sh_act.data_ptr()), int(sh_act.numel()), self._stream_ptr()
            )
        else:
            self.engine.silu_mul_cpu_ptrs(int(sh_g.data_ptr()), int(sh_u.data_ptr()), int(sh_act.data_ptr()), int(sh_act.numel()))
        sh_out = self._linear_packed(sh_act, f"{pfx}.shared_expert.down_proj.weight")
        sh_gate = torch.sigmoid(self._linear_packed(x_flat, f"{pfx}.shared_expert_gate.weight"))
        final_out = final_out + sh_gate * sh_out
        return final_out.reshape(bsz, slen, hdim)

    def reset_state(self) -> None:
        self.caches = [{} for _ in range(self.cfg.num_layers)]
        self.ple_token_ctx = None
        self.ple_conv_state = None
        self.past_len = 0
        self.hot_expert_hits = 0
        self.cold_expert_fetches = 0
        self.prefetch_calls = 0
        self.prefetch_bytes_requested = 0
        self.center2 = SomaticCenter2Controller()
        self._last_majflt = read_linux_process_proprioception().ru_majflt
        self.center2_live_telemetry_steps = 0
        self.center2_thermal_throttle_events = 0
        self.center2_hard_thermal_prefetch_aborts = 0
        self.center2_last_optional_loop_scale = 1.0
        self.center2_last_throttle_mask = 0

    def kv_cache_bytes(self) -> dict[str, Any]:
        main_kv_b = 0
        idx_k_b = 0
        qsa_layers = 0
        for l_idx, c in enumerate(self.caches):
            if ((l_idx + 1) % self.cfg.full_attention_interval) != 0:
                continue
            qsa_layers += 1
            t_len = int(c.get("t_len", 0))
            for kname in ("k", "v"):
                t = c.get(kname)
                if t is not None:
                    main_kv_b += int(t.numel()) * int(t.element_size())
            for kname in ("k_q", "k_sc", "v_q", "v_sc"):
                t = c.get(kname)
                if t is not None and t_len > 0:
                    main_kv_b += t_len * int(t[0].numel()) * int(t.element_size())
            for iname in ("idx_k_blk_u8", "idx_k_blk_sc", "idx_k_tail"):
                t = c.get(iname)
                if t is not None:
                    idx_k_b += int(t.numel()) * int(t.element_size())
        return {
            "kv_cache_mode": self.kv_cache_mode,
            "qsa_layers": qsa_layers,
            "past_len": int(self.past_len),
            "main_kv_bytes": main_kv_b,
            "idx_k_bytes": idx_k_b,
            "total_kv_bytes": main_kv_b + idx_k_b,
            "bytes_per_tok": round((main_kv_b + idx_k_b) / max(1, self.past_len), 2),
        }

    def forward_logits(self, input_ids: Any, *, use_cache: bool = True, last_token_only: bool = False) -> Any:
        import torch

        with torch.no_grad():
            bsz, slen = (int(d) for d in input_ids.shape)
            inputs_embeds = self._lookup_embed_mmap(input_ids)
            hidden_states = inputs_embeds.repeat(1, 1, self.cfg.hc_count).contiguous()

            start_pos = self.past_len if use_cache else 0
            cur_pos = torch.arange(start_pos, start_pos + slen, dtype=torch.float32, device=self.device)
            cur_cos, cur_sin = self._compute_rope_cos_sin(cur_pos, bsz)

            for l_idx in range(self.cfg.num_layers):
                lpfx = f"model.language_model.layers.{l_idx}"
                if self.has_ple and l_idx == self.cfg.ple_layer_idx:
                    hidden_states = self._run_ple_layer(hidden_states, input_ids, use_cache=use_cache)
                block_in, hyper_in, inj_w = self._run_gated_residual(
                    hidden_states, f"{lpfx}.attn_hyper_connection", use_combine=True
                )
                is_qsa = ((l_idx + 1) % self.cfg.full_attention_interval) == 0
                if is_qsa:
                    attn_out = self._run_qsa_layer(block_in, l_idx, cur_cos, cur_sin, use_cache=use_cache)
                else:
                    attn_out = self._run_gdn_layer(block_in, l_idx, use_cache=use_cache)
                hidden_states = hyper_in + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

                mlp_in, hyper_in, inj_w = self._run_gated_residual(
                    hidden_states, f"{lpfx}.mlp_hyper_connection", use_combine=True
                )
                mlp_out = self._run_moe_layer(mlp_in, l_idx)
                hidden_states = hyper_in + (mlp_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

            if use_cache:
                self.past_len += slen
            if last_token_only and slen > 1:
                hidden_states = hidden_states[:, -1:, :].contiguous()
            final_h = self._run_gated_residual(
                hidden_states, "model.language_model.hyper_connection_mixer", use_combine=False
            )
            return self._lm_head_tiled(final_h)

    def generate_greedy(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 32,
        eos_token_ids: Sequence[int] = (248044, 248046),
        drop_page_cache_before: bool = False,
        nvml_monitor: Any = None,
        stop_on_eos: bool = True,
        thermal_pace_max_sleep_s: float = 0.0,
        halt_on_hard_thermal_abort: bool = False,
    ) -> dict[str, Any]:
        import torch

        require(len(prompt_ids) >= 1, "EMPTY_PROMPT", "prompt_ids must be non-empty")
        require(type(max_new_tokens) is int and max_new_tokens >= 1, "BAD_MAX_TOK", "max_new_tokens must be >= 1")
        require(
            type(thermal_pace_max_sleep_s) in (int, float)
            and math.isfinite(float(thermal_pace_max_sleep_s))
            and float(thermal_pace_max_sleep_s) >= 0.0,
            "BAD_PACE_SLEEP",
            "thermal_pace_max_sleep_s must be finite >= 0.0",
        )
        require(
            type(halt_on_hard_thermal_abort) is bool,
            "BAD_THERMAL_HALT",
            "halt_on_hard_thermal_abort must be bool",
        )
        self.reset_state()

        if drop_page_cache_before and self.mm is not None:
            self.mm.drop_page_cache(0, 0)

        eos_set = set(int(x) for x in eos_token_ids)
        generated = [int(t) for t in prompt_ids]
        step_shas: list[str] = []

        if self.use_cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

        fault0 = read_linux_process_proprioception()
        nvml_summary: dict[str, Any] | None = None
        nvml_started = False
        if nvml_monitor is not None and nvml_monitor.sample_once() is not None:
            nvml_monitor.start_sampling(interval_s=0.02)
            nvml_started = True
            self._active_nvml_monitor = nvml_monitor

        try:
            t0 = time.perf_counter()
            inp = torch.tensor([generated], dtype=torch.int64, device=self.device)
            logits = self.forward_logits(inp, use_cache=True, last_token_only=True)
            if self.use_cuda:
                torch.cuda.synchronize(self.device)
            t_prefill = time.perf_counter() - t0
            ttft_ms = t_prefill * 1000.0

            require(
                logits.ndim == 3 and int(logits.shape[0]) > 0 and int(logits.shape[1]) > 0 and int(logits.shape[2]) > 0,
                "EMPTY_LOGITS",
                f"empty prefill logits shape={tuple(int(d) for d in logits.shape)}",
            )
            last_logits = logits[0, -1]
            nxt = _checked_greedy_argmax(last_logits, ctx="prefill logits")
            step_shas.append(_sha256_f32_tensor(last_logits))
            generated.append(nxt)

            t_dec0 = time.perf_counter()
            n_decoded = 1
            halted_thermal = bool(
                halt_on_hard_thermal_abort and self.center2_hard_thermal_prefetch_aborts > 0
            )
            for _ in range(max_new_tokens - 1):
                if halted_thermal:
                    break
                if stop_on_eos and nxt in eos_set:
                    break
                tok_t = torch.tensor([[nxt]], dtype=torch.int64, device=self.device)
                logits = self.forward_logits(tok_t, use_cache=True, last_token_only=True)
                require(
                    logits.ndim == 3 and int(logits.shape[0]) > 0 and int(logits.shape[1]) > 0 and int(logits.shape[2]) > 0,
                    "EMPTY_LOGITS",
                    f"empty decode logits shape={tuple(int(d) for d in logits.shape)}",
                )
                last_logits = logits[0, -1]
                nxt = _checked_greedy_argmax(last_logits, ctx="decode logits")
                step_shas.append(_sha256_f32_tensor(last_logits))
                generated.append(nxt)
                n_decoded += 1
                if halt_on_hard_thermal_abort and self.center2_hard_thermal_prefetch_aborts > 0:
                    halted_thermal = True
                    break
                if thermal_pace_max_sleep_s > 0.0 and self.center2_last_optional_loop_scale < 1.0:
                    pace_s = (1.0 - self.center2_last_optional_loop_scale) * float(thermal_pace_max_sleep_s)
                    if pace_s > 0.0:
                        time.sleep(pace_s)

            if self.use_cuda:
                torch.cuda.synchronize(self.device)
            t_decode = time.perf_counter() - t_dec0
        finally:
            self._active_nvml_monitor = None
            if nvml_started and nvml_monitor is not None:
                nvml_summary = nvml_monitor.stop_sampling()

        fault1 = read_linux_process_proprioception()
        peak_vram_bytes = int(torch.cuda.max_memory_allocated(self.device)) if self.use_cuda else 0
        alloc_vram_bytes = int(torch.cuda.memory_allocated(self.device)) if self.use_cuda else 0
        reserved_vram_bytes = int(torch.cuda.memory_reserved(self.device)) if self.use_cuda else 0

        total_acc = self.hot_expert_hits + self.cold_expert_fetches
        decode_steps = max(0, n_decoded - 1)
        decode_tok_s = (decode_steps / max(t_decode, 1e-6)) if decode_steps > 0 else (1.0 / max(t_prefill, 1e-6))

        res: dict[str, Any] = {
            "prompt_len": len(prompt_ids),
            "generated_ids": generated,
            "new_tokens": generated[len(prompt_ids) :],
            "n_decoded": n_decoded,
            "prefill_s": round(t_prefill, 4),
            "ttft_ms": round(ttft_ms, 2),
            "decode_s": round(t_decode, 4),
            "prefill_tok_s": round(len(prompt_ids) / max(t_prefill, 1e-6), 2),
            "decode_tok_s": round(decode_tok_s, 3),
            "majflt_delta": int(fault1.ru_majflt - fault0.ru_majflt),
            "minflt_delta": int(fault1.ru_minflt - fault0.ru_minflt),
            "vm_rss_mib": round(fault1.vm_rss_kib / 1024.0, 2),
            "vm_hwm_mib": round(fault1.vm_hwm_kib / 1024.0, 2),
            "peak_vram_bytes": peak_vram_bytes,
            "peak_vram_gib": round(peak_vram_bytes / float(GIB), 4),
            "alloc_vram_gib": round(alloc_vram_bytes / float(GIB), 4),
            "reserved_vram_gib": round(reserved_vram_bytes / float(GIB), 4),
            "hot_expert_hits": self.hot_expert_hits,
            "cold_expert_fetches": self.cold_expert_fetches,
            "hot_hit_rate": round(self.hot_expert_hits / max(1, total_acc), 4),
            "center2_prefetch_calls": self.prefetch_calls,
            "center2_prefetch_mib": round(self.prefetch_bytes_requested / float(MIB), 2),
            "center2_live_telemetry_steps": self.center2_live_telemetry_steps,
            "center2_thermal_throttle_events": self.center2_thermal_throttle_events,
            "center2_hard_thermal_prefetch_aborts": self.center2_hard_thermal_prefetch_aborts,
            "halted_for_hard_thermal_abort": halted_thermal,
            "center2_optional_loop_scale": self.center2_last_optional_loop_scale,
            "center2_scale_direction_changes": self.center2._scale_direction_changes,
            "center2_prefetch_horizon_pages": self.center2.prefetch_horizon_pages,
            "kv_cache": self.kv_cache_bytes(),
            "step_logits_sha256": step_shas,
        }
        if nvml_summary is not None:
            res.update({
                "gpu_sm_mhz": nvml_summary["gpu_sm_mhz"],
                "gpu_sm_min_mhz": nvml_summary["gpu_sm_min_mhz"],
                "gpu_mem_mhz": nvml_summary["gpu_mem_mhz"],
                "nvml_avg_power_w": nvml_summary["nvml_avg_power_w"],
                "gpu_temp_c": nvml_summary["gpu_temp_c"],
                "gpu_temp_max_c": nvml_summary["gpu_temp_max_c"],
                "throttle_mask": nvml_summary["throttle_mask"],
                "throttle_mask_int": nvml_summary["throttle_mask_int"],
                "peak_vram_nvml_mib": nvml_summary["peak_vram_mib"],
                "nvml_samples": nvml_summary["samples"],
                "nvml_telemetry_complete": nvml_summary["telemetry_complete"],
                "nvml_thr_ok_cnt": nvml_summary["thr_ok_cnt"],
                "nvml_thr_fail_cnt": nvml_summary["thr_fail_cnt"],
            })
        else:
            res.update({
                "gpu_sm_mhz": 0.0,
                "gpu_sm_min_mhz": 0,
                "gpu_mem_mhz": 0.0,
                "nvml_avg_power_w": 0.0,
                "gpu_temp_c": 0,
                "gpu_temp_max_c": 0,
                "throttle_mask": "0x0",
                "throttle_mask_int": 0,
                "peak_vram_nvml_mib": 0.0,
                "nvml_samples": 0,
                "nvml_telemetry_complete": False,
                "nvml_thr_ok_cnt": 0,
                "nvml_thr_fail_cnt": 0,
            })
        return res

    def close(self) -> None:
        self.caches.clear()
        self.packed_weights.clear()
        self.dense_weights.clear()
        self.gpu_hot_gu.clear()
        self.gpu_hot_dn.clear()
        self.lora_adapters.clear()
        self.ple_token_ctx = None
        self.ple_conv_state = None
        for attr in (
            "_ws_xrot", "_ws_moe_gu", "_ws_moe_h", "_ws_moe_hrot",
            "_ws_moe_hot_out", "_ws_lm_logits", "rope_inv_freq",
        ):
            if hasattr(self, attr):
                setattr(self, attr, None)
        if self.mm is not None:
            self.mm.close()
            self.mm = None
        if self.use_cuda:
            import torch

            gc.collect()
            torch.cuda.empty_cache()

    def __enter__(self) -> "Slqw4NativeRuntime":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Phase-1 Synthetic Multi-Layer `.slqw v4` Archive Builder & Pure-Python Reference
# ---------------------------------------------------------------------------


def _pack_mxfp8_g32_py(vals: Sequence[float]) -> bytes:
    """Pack a multiple-of-32 float sequence into UE8M0 + FP8 E4M3FN bytes."""
    n = len(vals)
    require(n % 32 == 0, "MXFP8_LEN", f"len={n} must be multiple of 32")

    # Build finite positive/signed FP8 table (skip NaN bytes 127 & 255)
    valid_fp8 = [(b, FP8_E4M3FN_LUT[b]) for b in range(256) if math.isfinite(FP8_E4M3FN_LUT[b])]
    out = bytearray()
    for g in range(n // 32):
        blk = vals[g * 32 : (g + 1) * 32]
        amax = max(abs(v) for v in blk)
        if amax == 0.0:
            exp_e = 127
        else:
            # Choose power-of-two scale so max |val/sc| <= 448
            e_raw = math.ceil(math.log2(amax / 240.0)) + 127
            exp_e = max(0, min(254, int(e_raw)))
        sc = math.ldexp(1.0, exp_e - 127)
        out.append(exp_e)
        for v in blk:
            target = v / sc
            best_b = 0
            best_d = float("inf")
            for b, fv in valid_fp8:
                d = abs(target - fv)
                if d < best_d:
                    best_d = d
                    best_b = b
            out.append(best_b)
    return bytes(out)


def _pack_e8_random_bytes(n_el: int, rng: Any) -> bytes:
    require(n_el % 64 == 0, "E8_LEN", f"n_el={n_el} must be multiple of 64")
    n_grp = n_el // 64
    buf = bytearray(n_grp * 33)
    for g in range(n_grp):
        buf[g * 33] = rng.choice((0x20, 0x24, 0x28))  # small positive FP8 scale (~0.0625..0.125)
        for j in range(1, 33):
            buf[g * 33 + j] = rng.randrange(0, 256)
    return bytes(buf)


def build_synthetic_slqw4_model(
    out_path: Path,
    *,
    seed: int = 20261205,
    num_layers: int = 2,
    hidden_size: int = 64,
    vocab_size: int = 128,
    num_experts: int = 6,
    vram_experts: int = 4,
    top_k: int = 2,
    moe_intermediate_size: int = 64,
    hc_count: int = 2,
    hc_lowrank: int = 64,
    full_attention_interval: int = 2,
    include_ple: bool = True,
) -> dict[str, Any]:
    """Build a small valid multi-layer `.slqw v4` archive exercising ALL layers (PLE+GDN+QSA+MoE+HC+lm_head)."""
    import random

    rng = random.Random(seed)
    arch = {
        "bos_token_id": 1,
        "eos_token_id": 2,
        "full_attention_interval": full_attention_interval,
        "hc_count": hc_count,
        "hc_lowrank": hc_lowrank,
        "head_dim": 64,
        "hidden_size": hidden_size,
        "indexer_head_dim": 64,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 2,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 32,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 32,
        "moe_intermediate_size": moe_intermediate_size,
        "num_attention_heads": 4,
        "num_experts": num_experts,
        "num_key_value_heads": 2,
        "num_layers": num_layers,
        "ple_conv_kernel_size": 4,
        "ple_head_dim": 64,
        "ple_layer_idx": 0 if include_ple else -1,
        "ple_num_heads": 4,
        "ple_shards": 2,
        "ple_vocab_per_head": 32,
        "shared_expert_intermediate_size": moe_intermediate_size,
        "top_k": top_k,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-6,
    }
    payload = bytearray()
    tensors_meta: list[dict[str, Any]] = []

    def _add(name: str, group: str, shape: list[int], cid: int, raw: bytes, residency: str = "gpu") -> None:
        while len(payload) % 64 != 0:
            payload.append(0)
        off = len(payload)
        payload.extend(raw)
        codec_names = {
            CODEC_E8_H64: "e8_h64",
            CODEC_D4_SHIFT256_H64: "d4_shift256_h64",
            CODEC_MXFP8_G32: "mxfp8_g32",
            CODEC_FP32_RAW: "fp32_raw",
            CODEC_INT64_RAW: "int64_raw",
        }
        tensors_meta.append({
            "name": name,
            "group": group,
            "shape": shape,
            "codec_id": cid,
            "codec": codec_names[cid],
            "offset": off,
            "nbytes": len(raw),
            "residency": residency,
        })

    def _f32_bytes(n: int, scale: float = 0.1) -> bytes:
        return struct.pack(f"<{n}f", *(rng.uniform(-scale, scale) for _ in range(n)))

    def _d4_bytes(n_el: int, scale: float = 0.08) -> bytes:
        out_b = bytearray()
        for _ in range(n_el // 64):
            grp = [rng.uniform(-scale, scale) for _ in range(64)]
            out_b.extend(pack_d4_shift256_h64_py(grp))
        return bytes(out_b)

    def _mxfp8_bytes(n_el: int, scale: float = 0.1) -> bytes:
        return _pack_mxfp8_g32_py([rng.uniform(-scale, scale) for _ in range(n_el)])

    # embed_tokens (mxfp8_g32, cpu_pinned) + lm_head (e8_h64, gpu)
    _add(
        "model.language_model.embed_tokens.weight",
        "embed_tokens",
        [vocab_size, hidden_size],
        CODEC_MXFP8_G32,
        _mxfp8_bytes(vocab_size * hidden_size, 0.2),
        "cpu_pinned",
    )
    _add("lm_head.weight", "lm_head", [vocab_size, hidden_size], CODEC_E8_H64, _pack_e8_random_bytes(vocab_size * hidden_size, rng))

    hc_w = hc_count * hidden_size

    def _add_hc(pfx: str, with_inject: bool = True) -> None:
        _add(f"{pfx}.hc_norm.weight", "hyper_connection_norm", [hc_w], CODEC_FP32_RAW, _f32_bytes(hc_w, 0.05))
        _add(f"{pfx}.input_mix_weight_down.weight", "hyper_connection_mat", [hc_lowrank, hc_w], CODEC_E8_H64, _pack_e8_random_bytes(hc_lowrank * hc_w, rng))
        _add(f"{pfx}.input_mix_weight_up.weight", "hyper_connection_mat", [hc_w, hc_lowrank], CODEC_E8_H64, _pack_e8_random_bytes(hc_w * hc_lowrank, rng))
        if with_inject:
            _add(f"{pfx}.block_inject_weight.weight", "hyper_connection_mat", [hc_count, hc_w], CODEC_E8_H64, _pack_e8_random_bytes(hc_count * hc_w, rng))

    _add_hc("model.language_model.hyper_connection_mixer", with_inject=False)

    if include_ple:
        pfx = "model.language_model.layers.0.ple"
        ple_dim = arch["ple_num_heads"] * arch["ple_head_dim"]
        _add(f"{pfx}.key_proj.weight", "ple_overhead_mat", [hc_w, ple_dim], CODEC_MXFP8_G32, _mxfp8_bytes(hc_w * ple_dim, 0.1))
        _add(f"{pfx}.value_proj.weight", "ple_overhead_mat", [hidden_size, ple_dim], CODEC_MXFP8_G32, _mxfp8_bytes(hidden_size * ple_dim, 0.1))
        _add(f"{pfx}.norm_key.weight", "ple_overhead_small", [hc_w], CODEC_FP32_RAW, _f32_bytes(hc_w, 0.05))
        _add(f"{pfx}.norm_query.weight", "ple_overhead_small", [hc_w], CODEC_FP32_RAW, _f32_bytes(hc_w, 0.05))
        _add(f"{pfx}.norm_conv.weight", "ple_overhead_small", [hc_w], CODEC_FP32_RAW, _f32_bytes(hc_w, 0.05))
        _add(f"{pfx}.conv1d.weight", "ple_overhead_small", [hc_w, 1, 4], CODEC_FP32_RAW, _f32_bytes(hc_w * 4, 0.05))
        _add(f"{pfx}.ple_embedding.layer_multipliers", "ple_overhead_small", [3], CODEC_INT64_RAW, struct.pack("<3q", 131, 257, 521))
        _add(f"{pfx}.ple_embedding.ngram_heads_offsets", "ple_overhead_small", [4], CODEC_INT64_RAW, struct.pack("<4q", 0, 16, 32, 48))
        _add(f"{pfx}.ple_embedding.ngram_heads_vocab_sizes", "ple_overhead_small", [4], CODEC_INT64_RAW, struct.pack("<4q", 16, 16, 16, 16))
        for si in range(2):
            _add(
                f"{pfx}.ple_embedding.ngram_embedding.shard_{si}.weight",
                "ple_ngram_table",
                [32, 64],
                CODEC_D4_SHIFT256_H64,
                _d4_bytes(32 * 64, 0.1),
                "cpu_pinned",
            )

    for l_idx in range(num_layers):
        lpfx = f"model.language_model.layers.{l_idx}"
        _add_hc(f"{lpfx}.attn_hyper_connection", with_inject=True)
        _add_hc(f"{lpfx}.mlp_hyper_connection", with_inject=True)
        is_qsa = ((l_idx + 1) % full_attention_interval) == 0
        if is_qsa:
            ap = f"{lpfx}.self_attn"
            nq, nkv, hd = arch["num_attention_heads"], arch["num_key_value_heads"], arch["head_dim"]
            ix_dim = (arch["indexer_n_heads"] + arch["indexer_kv_heads"]) * arch["indexer_head_dim"]
            _add(f"{ap}.indexer.index_qk_proj.weight", "qsa_indexer_mat", [ix_dim, hidden_size], CODEC_MXFP8_G32, _mxfp8_bytes(ix_dim * hidden_size, 0.1))
            _add(f"{ap}.indexer.q_layernorm.weight", "qsa_indexer_norm", [arch["indexer_head_dim"]], CODEC_FP32_RAW, _f32_bytes(arch["indexer_head_dim"], 0.05))
            _add(f"{ap}.indexer.k_layernorm.weight", "qsa_indexer_norm", [arch["indexer_head_dim"]], CODEC_FP32_RAW, _f32_bytes(arch["indexer_head_dim"], 0.05))
            _add(f"{ap}.q_proj.weight", "qsa_full_attn_mat", [nq * 2 * hd, hidden_size], CODEC_E8_H64, _pack_e8_random_bytes(nq * 2 * hd * hidden_size, rng))
            _add(f"{ap}.k_proj.weight", "qsa_full_attn_mat", [nkv * hd, hidden_size], CODEC_E8_H64, _pack_e8_random_bytes(nkv * hd * hidden_size, rng))
            _add(f"{ap}.v_proj.weight", "qsa_full_attn_mat", [nkv * hd, hidden_size], CODEC_E8_H64, _pack_e8_random_bytes(nkv * hd * hidden_size, rng))
            _add(f"{ap}.o_proj.weight", "qsa_full_attn_mat", [hidden_size, nq * hd], CODEC_E8_H64, _pack_e8_random_bytes(hidden_size * nq * hd, rng))
            _add(f"{ap}.q_norm.weight", "qsa_full_attn_norm", [hd], CODEC_FP32_RAW, _f32_bytes(hd, 0.05))
            _add(f"{ap}.k_norm.weight", "qsa_full_attn_norm", [hd], CODEC_FP32_RAW, _f32_bytes(hd, 0.05))
        else:
            gp = f"{lpfx}.linear_attn"
            nk, dk = arch["linear_num_key_heads"], arch["linear_key_head_dim"]
            nv, dv = arch["linear_num_value_heads"], arch["linear_value_head_dim"]
            qkv_dim = 2 * nk * dk + nv * dv
            _add(f"{gp}.in_proj_qkv.weight", "gdn_linear_attn_mat", [qkv_dim, hidden_size], CODEC_E8_H64, _pack_e8_random_bytes(qkv_dim * hidden_size, rng))
            _add(f"{gp}.in_proj_z.weight", "gdn_linear_attn_mat", [nv * dv, hidden_size], CODEC_E8_H64, _pack_e8_random_bytes(nv * dv * hidden_size, rng))
            _add(f"{gp}.in_proj_b.weight", "gdn_linear_attn_mat", [nv, hidden_size], CODEC_E8_H64, _pack_e8_random_bytes(nv * hidden_size, rng))
            _add(f"{gp}.in_proj_a.weight", "gdn_linear_attn_mat", [nv, hidden_size], CODEC_E8_H64, _pack_e8_random_bytes(nv * hidden_size, rng))
            _add(f"{gp}.out_proj.weight", "gdn_linear_attn_mat", [hidden_size, nv * dv], CODEC_E8_H64, _pack_e8_random_bytes(hidden_size * nv * dv, rng))
            _add(f"{gp}.conv1d.weight", "gdn_linear_attn_small", [qkv_dim, 1, 4], CODEC_FP32_RAW, _f32_bytes(qkv_dim * 4, 0.05))
            _add(f"{gp}.A_log", "gdn_linear_attn_small", [nv], CODEC_FP32_RAW, _f32_bytes(nv, 0.1))
            _add(f"{gp}.dt_bias", "gdn_linear_attn_small", [nv], CODEC_FP32_RAW, _f32_bytes(nv, 0.1))
            _add(f"{gp}.norm.weight", "gdn_linear_attn_small", [dv], CODEC_FP32_RAW, _f32_bytes(dv, 0.2))

        mp = f"{lpfx}.mlp"
        _add(f"{mp}.gate.weight", "moe_router", [num_experts, hidden_size], CODEC_MXFP8_G32, _mxfp8_bytes(num_experts * hidden_size, 0.15))
        _add(f"{mp}.experts.gate_up_proj", "moe_routed_experts", [num_experts, 2 * moe_intermediate_size, hidden_size], CODEC_D4_SHIFT256_H64, _d4_bytes(num_experts * 2 * moe_intermediate_size * hidden_size, 0.08))
        _add(f"{mp}.experts.down_proj", "moe_routed_experts", [num_experts, hidden_size, moe_intermediate_size], CODEC_D4_SHIFT256_H64, _d4_bytes(num_experts * hidden_size * moe_intermediate_size, 0.08))
        _add(f"{mp}.shared_expert.gate_proj.weight", "moe_shared_expert_mat", [moe_intermediate_size, hidden_size], CODEC_E8_H64, _pack_e8_random_bytes(moe_intermediate_size * hidden_size, rng))
        _add(f"{mp}.shared_expert.up_proj.weight", "moe_shared_expert_mat", [moe_intermediate_size, hidden_size], CODEC_E8_H64, _pack_e8_random_bytes(moe_intermediate_size * hidden_size, rng))
        _add(f"{mp}.shared_expert.down_proj.weight", "moe_shared_expert_mat", [hidden_size, moe_intermediate_size], CODEC_E8_H64, _pack_e8_random_bytes(hidden_size * moe_intermediate_size, rng))
        _add(f"{mp}.shared_expert_gate.weight", "moe_shared_expert_gate", [1, hidden_size], CODEC_FP32_RAW, _f32_bytes(hidden_size, 0.1))

    hot_orders = [list(range(num_experts)) for _ in range(num_layers)]
    extra_manifest = {
        "architecture": arch,
        "routed_vram_experts": vram_experts,
        "routed_cpu_experts": num_experts - vram_experts,
        "zipf_hot_orders": hot_orders,
    }
    meta = write_slqw4_archive_py(
        out_path,
        bytes(payload),
        tensors_meta=tensors_meta,
        arch=arch,
        routed_vram_experts=vram_experts,
        routed_cpu_experts=num_experts - vram_experts,
        extra_manifest=extra_manifest,
    )
    meta["architecture"] = arch
    return meta


def reference_greedy_decode_slqw4_py(
    archive_path: Path,
    prompt_ids: Sequence[int],
    *,
    lora_path: Path | None = None,
    max_new_tokens: int = 6,
    kv_cache_mode: str = "packed_q5",
    qsa_token_budget: int = 2048,
) -> dict[str, Any]:
    """Independent pure-Python + PyTorch-dequant reference decoder for Phase-1 exact parity verification."""
    import torch
    import torch.nn.functional as F

    raw = _read_regular_nofollow_bytes(archive_path)
    hdr = parse_slqw_header_py(raw[:256])
    m_off, m_bytes = int(hdr["manifest_offset"]), int(hdr["manifest_bytes"])
    p_off, p_bytes = int(hdr["payload_offset"]), int(hdr["payload_bytes"])
    manifest = load_json_strict_bytes(raw[m_off : m_off + m_bytes])
    cfg = Slqw4ArchConfig.from_manifest(manifest["architecture"])
    entries: dict[str, tuple[int, int, int, tuple[int, ...]]] = {}
    for e in manifest["tensors"]:
        nm, off_rel, nb, cid, shape = _validate_manifest_tensor_entry(e, p_bytes)
        entries[nm] = (off_rel, nb, cid, shape)

    def _dequant_entry(name: str) -> Any:
        off_rel, nb, cid, shape = entries[name]
        off = p_off + off_rel
        buf = raw[off : off + nb]
        n_el = 1
        for d in shape:
            n_el *= d
        if cid == CODEC_FP32_RAW:
            return torch.tensor(struct.unpack(f"<{n_el}f", buf), dtype=torch.float32).reshape(shape)
        if cid == CODEC_INT64_RAW:
            return torch.tensor(struct.unpack(f"<{n_el}q", buf), dtype=torch.int64).reshape(shape)
        if cid == CODEC_MXFP8_G32:
            vals: list[float] = []
            for g in range(n_el // 32):
                gp = buf[g * 33 : (g + 1) * 33]
                require(gp[0] != 255, "REF_MXFP8_NAN", name)
                sc = math.ldexp(1.0, gp[0] - 127)
                for j in range(32):
                    vals.append(FP8_E4M3FN_LUT[gp[1 + j]] * sc)
            return torch.tensor(vals, dtype=torch.float32).reshape(shape)
        if cid == CODEC_D4_SHIFT256_H64:
            vals = []
            for g in range(n_el // 64):
                vals.extend(unpack_d4_shift256_h64_py(buf[g * 17 : (g + 1) * 17]))
            return torch.tensor(vals, dtype=torch.float32).reshape(shape)
        if cid == CODEC_D4_4D4STAR_H64:
            vals = []
            for g in range(n_el // 128):
                vals.extend(unpack_d4_4d4star_h64_py(buf[g * 25 : (g + 1) * 25]))
            return torch.tensor(vals, dtype=torch.float32).reshape(shape)
        if cid == CODEC_D4_SHIFT256_H128:
            vals = []
            for g in range(n_el // 128):
                vals.extend(unpack_d4_shift256_h128_py(buf[g * 33 : (g + 1) * 33]))
            return torch.tensor(vals, dtype=torch.float32).reshape(shape)
        if cid in (CODEC_E8_H64, CODEC_E8_PLE_OFFLINE):
            vals = []
            for g in range(n_el // 64):
                vals.extend(unpack_e8_h64_py(buf[g * 33 : (g + 1) * 33], apply_h64=(cid == CODEC_E8_H64)))
            return torch.tensor(vals, dtype=torch.float32).reshape(shape)
        raise SiliVerticalError("REF_CODEC", f"unsupported codec_id={cid}")

    weights = {nm: _dequant_entry(nm) for nm in entries}
    if lora_path is not None:
        from safetensors.torch import load as load_safetensors_bytes

        sd = load_safetensors_bytes(_read_regular_nofollow_bytes(lora_path))
        for k in sorted(sd.keys()):
            if not k.endswith(".lora_A"):
                continue
            target = k[: -len(".lora_A")]
            a_t = sd[k].float()
            b_t = sd[f"{target}.lora_B"].float()
            sc_k = f"{target}.lora_scale"
            sc = float(sd[sc_k].item()) if sc_k in sd else 1.0
            weights[target] = weights[target] + (b_t @ a_t) * sc

    def _rms(x: Any, w: Any, gsz: int | None = None, add_one: bool = True) -> Any:
        xf = x.float()
        if gsz is not None:
            xf = xf.reshape(*xf.shape[:-1], -1, gsz)
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)
        if gsz is not None:
            out = out.flatten(-2)
        return out * ((1.0 + w.float()) if add_one else w.float())

    rot_dim = max(2, (cfg.head_dim // 4) & ~1)
    inv_freq = 1.0 / (10000000.0 ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / float(rot_dim)))

    def _rope_cs(pos: Any) -> tuple[Any, Any]:
        fr = torch.outer(pos.float(), inv_freq)
        return torch.cat((fr.cos(), fr.cos()), dim=-1).unsqueeze(0), torch.cat((fr.sin(), fr.sin()), dim=-1).unsqueeze(0)

    def _apply_rope(t: Any, c: Any, s: Any, udim: int) -> Any:
        cu, su = c.unsqueeze(udim), s.unsqueeze(udim)
        tr, tn = t[..., :rot_dim], t[..., rot_dim:]
        half = rot_dim // 2
        rot_half = torch.cat((-tr[..., half:], tr[..., :half]), dim=-1)
        return torch.cat((tr * cu + rot_half * su, tn), dim=-1)

    has_ple = cfg.ple_layer_idx >= 0 and (f"model.language_model.layers.{cfg.ple_layer_idx}.ple.key_proj.weight" in weights)
    if has_ple:
        ple_pfx = f"model.language_model.layers.{cfg.ple_layer_idx}.ple.ple_embedding"
        ple_table = torch.cat([weights[f"{ple_pfx}.ngram_embedding.shard_{i}.weight"] for i in range(cfg.ple_shards)], dim=0)
    caches: list[dict[str, Any]] = [{} for _ in range(cfg.num_layers)]
    ple_ctx = None
    ple_conv_state = None
    past_len = 0

    def _forward_step(tok_ids: Any) -> Any:
        nonlocal ple_ctx, ple_conv_state, past_len
        bsz, slen = tok_ids.shape
        h = F.embedding(tok_ids, weights["model.language_model.embed_tokens.weight"]).repeat(1, 1, cfg.hc_count)
        cur_cos, cur_sin = _rope_cs(torch.arange(past_len, past_len + slen, dtype=torch.float32))

        for l_idx in range(cfg.num_layers):
            lpfx = f"model.language_model.layers.{l_idx}"
            if has_ple and l_idx == cfg.ple_layer_idx:
                pfx = f"{lpfx}.ple"
                epfx = f"{pfx}.ple_embedding"
                prev_c = ple_ctx.clone() if ple_ctx is not None else tok_ids.new_full((bsz, 2), cfg.eos_token_id)
                hist = torch.cat([prev_c, tok_ids], dim=-1)
                ple_ctx = hist[:, -2:].clone()
                sh = [_shift_right_ignore_eos(hist, s_i, cfg.eos_token_id) for s_i in range(3)]
                mult = weights[f"{epfx}.layer_multipliers"]
                offs = weights[f"{epfx}.ngram_heads_offsets"]
                vszs = weights[f"{epfx}.ngram_heads_vocab_sizes"]
                hpng = cfg.ple_num_heads // 2
                blks = []
                for ng in (2, 3):
                    s0, s1 = (ng - 2) * hpng, (ng - 1) * hpng
                    mx = sh[0] * mult[0]
                    for p in range(1, ng):
                        mx = torch.bitwise_xor(mx, sh[p] * mult[p])
                    blks.append(torch.remainder(mx.unsqueeze(-1), vszs[s0:s1].view(1, 1, -1)) + offs[s0:s1].view(1, 1, -1))
                rids = torch.cat(blks, dim=-1)[:, -slen:, :]
                emb = ple_table[rids].reshape(bsz, slen, cfg.ple_num_heads * cfg.ple_head_dim)
                kp = _rms(F.linear(emb, weights[f"{pfx}.key_proj.weight"]), weights[f"{pfx}.norm_key.weight"], cfg.hidden_size).unflatten(-1, (cfg.hc_count, cfg.hidden_size))
                vp = F.linear(emb, weights[f"{pfx}.value_proj.weight"])
                qp = _rms(h, weights[f"{pfx}.norm_query.weight"], cfg.hidden_size).unflatten(-1, (cfg.hc_count, cfg.hidden_size))
                gt = (kp * qp).sum(dim=-1, keepdim=True) / math.sqrt(float(cfg.hidden_size))
                gt = gt.abs().clamp_min(1e-6).sqrt() * gt.sign()
                gv = (torch.sigmoid(gt) * vp.unsqueeze(-2)).flatten(-2)
                gvn = _rms(gv, weights[f"{pfx}.norm_conv.weight"], cfg.hidden_size).transpose(1, 2)
                slen_c = (cfg.ple_conv_kernel_size - 1) * 3
                cat_c = torch.cat([ple_conv_state, gvn], dim=-1) if ple_conv_state is not None else F.pad(gvn, (slen_c, 0))
                ple_conv_state = cat_c[..., -slen_c:].clone()
                cout = F.silu(F.conv1d(cat_c[..., -(slen_c + slen) :], weights[f"{pfx}.conv1d.weight"], dilation=3, groups=cfg.hc_count * cfg.hidden_size)).transpose(1, 2)
                h = h + gv + cout

            # Attn HC
            apfx = f"{lpfx}.attn_hyper_connection"
            nm = _rms(h, weights[f"{apfx}.hc_norm.weight"], cfg.hidden_size)
            mw = torch.sigmoid(F.linear(F.silu(F.linear(nm, weights[f"{apfx}.input_mix_weight_down.weight"]) / float(cfg.hc_count)), weights[f"{apfx}.input_mix_weight_up.weight"])).unflatten(-1, (cfg.hc_count, cfg.hidden_size))
            bin_x = (mw * nm.unflatten(-1, (cfg.hc_count, cfg.hidden_size))).mean(dim=-2)
            inj = 2.0 * torch.sigmoid(F.linear(nm, weights[f"{apfx}.block_inject_weight.weight"]) / float(cfg.hc_count))

            if ((l_idx + 1) % cfg.full_attention_interval) == 0:
                sp = f"{lpfx}.self_attn"
                nq, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
                idx_hd = cfg.indexer_head_dim
                idx_qk = F.linear(bin_x, weights[f"{sp}.indexer.index_qk_proj.weight"])
                iq_r, ik_r = torch.split(idx_qk, [cfg.indexer_n_heads * idx_hd, cfg.indexer_kv_heads * idx_hd], dim=-1)
                iq = _apply_rope(_rms(iq_r.reshape(bsz, slen, cfg.indexer_n_heads, idx_hd), weights[f"{sp}.indexer.q_layernorm.weight"]), cur_cos, cur_sin, 2)
                qg = F.linear(bin_x, weights[f"{sp}.q_proj.weight"]).view(bsz, slen, nq, 2 * hd)
                qr, gt = torch.chunk(qg, 2, dim=-1)
                q = _apply_rope(_rms(qr, weights[f"{sp}.q_norm.weight"]).transpose(1, 2), cur_cos, cur_sin, 1)
                k = _apply_rope(_rms(F.linear(bin_x, weights[f"{sp}.k_proj.weight"]).view(bsz, slen, nkv, hd), weights[f"{sp}.k_norm.weight"]).transpose(1, 2), cur_cos, cur_sin, 1)
                v = F.linear(bin_x, weights[f"{sp}.v_proj.weight"]).view(bsz, slen, nkv, hd).transpose(1, 2)
                if kv_cache_mode == "packed_q5":
                    # Exact NVFP4 round-trip on K & V matching packed_q5!
                    def _rt_nvfp4(t_in: Any) -> Any:
                        sh = t_in.shape
                        flat = t_in.reshape(-1, hd).tolist()
                        rec = []
                        for row in flat:
                            qb, sb = nvfp4_pack_py(row, hd)
                            rec.append(nvfp4_unpack_py(qb, sb, 1, hd))
                        return torch.tensor(rec, dtype=torch.float32).reshape(sh)
                    k_store, v_store = _rt_nvfp4(k), _rt_nvfp4(v)
                else:
                    k_store, v_store = k, v
                c = caches[l_idx]
                k_all = torch.cat([c["k"], k_store], dim=2) if "k" in c else k_store
                v_all = torch.cat([c["v"], v_store], dim=2) if "v" in c else v_store
                c["k"], c["v"] = k_all, v_all
                t_len = int(k_all.shape[2])
                ik_all = torch.cat([c["ik"], ik_r.reshape(bsz, slen, idx_hd)], dim=1) if "ik" in c else ik_r.reshape(bsz, slen, idx_hd)
                c["ik"] = ik_all
                q_pos = torch.arange(past_len, past_len + slen)[:, None]
                k_pos = torch.arange(0, t_len)[None, :]
                mask = (k_pos <= q_pos)[None, None, :, :]
                if t_len > qsa_token_budget:
                    btopk = qsa_token_budget // 4
                    sel_mask = torch.zeros((1, 1, slen, t_len), dtype=torch.bool)
                    for qi in range(slen):
                        vis = past_len + qi + 1
                        n_blk = vis // 4
                        if n_blk > btopk:
                            bm = ik_all[0, : n_blk * 4].view(n_blk, 4, idx_hd).mean(dim=1)
                            if kv_cache_mode == "packed_q5" and idx_hd % 64 == 0:
                                # D4_SHIFT256+H64 round-trip on Block-4 indexer keys
                                bm_rt = []
                                for bi_r in range(n_blk):
                                    row_rt: list[float] = []
                                    for g in range(idx_hd // 64):
                                        gp = pack_d4_shift256_h64_py(bm[bi_r, g * 64 : (g + 1) * 64].tolist())
                                        row_rt.extend(unpack_d4_shift256_h64_py(gp))
                                    bm_rt.append(row_rt)
                                bm = torch.tensor(bm_rt, dtype=torch.float32)
                            bc, bs = _rope_cs(torch.arange(0, n_blk * 4, 4, dtype=torch.float32))
                            bk = _apply_rope(_rms(bm, weights[f"{sp}.indexer.k_layernorm.weight"]).unsqueeze(0).unsqueeze(0), bc, bs, 1).squeeze(0).squeeze(0)
                            sc_v = torch.relu(torch.matmul(iq[0, qi], bk.t()).t()).sum(dim=-1) / math.sqrt(float(idx_hd))
                            for tb in _checked_block_topk(sc_v, btopk).tolist():
                                sel_mask[0, 0, qi, tb * 4 : (tb + 1) * 4] = True
                            if n_blk * 4 < vis:
                                sel_mask[0, 0, qi, n_blk * 4 : vis] = True
                        else:
                            sel_mask[0, 0, qi, :vis] = True
                    mask = mask & sel_mask
                a_out = F.scaled_dot_product_attention(q, k_all.repeat_interleave(nq // nkv, dim=1), v_all.repeat_interleave(nq // nkv, dim=1), attn_mask=mask, scale=hd ** -0.5)
                a_out = a_out.transpose(1, 2).reshape(bsz, slen, nq * hd) * torch.sigmoid(gt.reshape(bsz, slen, nq * hd))
                attn_out = F.linear(a_out, weights[f"{sp}.o_proj.weight"])
            else:
                gp = f"{lpfx}.linear_attn"
                qkv = F.linear(bin_x, weights[f"{gp}.in_proj_qkv.weight"]).transpose(1, 2)
                zv = F.linear(bin_x, weights[f"{gp}.in_proj_z.weight"]).reshape(bsz, slen, cfg.linear_num_value_heads, cfg.linear_value_head_dim)
                bv = F.linear(bin_x, weights[f"{gp}.in_proj_b.weight"])
                av = F.linear(bin_x, weights[f"{gp}.in_proj_a.weight"])
                cw = weights[f"{gp}.conv1d.weight"]
                c = caches[l_idx]
                cat_c = torch.cat([c["conv"], qkv], dim=-1) if "conv" in c else F.pad(qkv, (cfg.linear_conv_kernel_dim - 1, 0))
                c["conv"] = cat_c[..., -(cfg.linear_conv_kernel_dim - 1) :].clone()
                mq = F.silu(F.conv1d(cat_c[..., -(cfg.linear_conv_kernel_dim - 1 + slen) :], cw, groups=cw.shape[0])).transpose(1, 2)
                kd = cfg.linear_num_key_heads * cfg.linear_key_head_dim
                vd = cfg.linear_num_value_heads * cfg.linear_value_head_dim
                qr, kr, vr = torch.split(mq, [kd, kd, vd], dim=-1)
                qv = qr.reshape(bsz, slen, cfg.linear_num_key_heads, cfg.linear_key_head_dim)
                kv = kr.reshape(bsz, slen, cfg.linear_num_key_heads, cfg.linear_key_head_dim)
                vv = vr.reshape(bsz, slen, cfg.linear_num_value_heads, cfg.linear_value_head_dim)
                gv = -weights[f"{gp}.A_log"].exp() * F.softplus(av + weights[f"{gp}.dt_bias"])
                co, ns = _recurrent_gdn_f32_cpu(qv, kv, vv, gv, torch.sigmoid(bv), initial_state=c.get("S"))
                c["S"] = ns
                co = _rms(co, weights[f"{gp}.norm.weight"], add_one=False) * torch.sigmoid(zv)
                attn_out = F.linear(co.reshape(bsz, slen, vd), weights[f"{gp}.out_proj.weight"])
            h = h + (attn_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

            # MLP HC + MoE
            mpfx = f"{lpfx}.mlp_hyper_connection"
            nm = _rms(h, weights[f"{mpfx}.hc_norm.weight"], cfg.hidden_size)
            mw = torch.sigmoid(F.linear(F.silu(F.linear(nm, weights[f"{mpfx}.input_mix_weight_down.weight"]) / float(cfg.hc_count)), weights[f"{mpfx}.input_mix_weight_up.weight"])).unflatten(-1, (cfg.hc_count, cfg.hidden_size))
            min_x = (mw * nm.unflatten(-1, (cfg.hc_count, cfg.hidden_size))).mean(dim=-2)
            inj = 2.0 * torch.sigmoid(F.linear(nm, weights[f"{mpfx}.block_inject_weight.weight"]) / float(cfg.hc_count))

            mp = f"{lpfx}.mlp"
            xf = min_x.reshape(-1, cfg.hidden_size)
            tw, ti = _checked_moe_router_topk(F.linear(xf, weights[f"{mp}.gate.weight"]), cfg.top_k)
            mout = torch.zeros_like(xf)
            wgu = weights[f"{mp}.experts.gate_up_proj"]
            wdn = weights[f"{mp}.experts.down_proj"]
            for t_i in range(xf.shape[0]):
                for k_i in range(cfg.top_k):
                    eid = int(ti[t_i, k_i].item())
                    gp_e, up_e = F.linear(xf[t_i : t_i + 1], wgu[eid]).chunk(2, dim=-1)
                    mout[t_i : t_i + 1] += F.linear(F.silu(gp_e) * up_e, wdn[eid]) * tw[t_i, k_i]
            sh_g = F.linear(xf, weights[f"{mp}.shared_expert.gate_proj.weight"])
            sh_u = F.linear(xf, weights[f"{mp}.shared_expert.up_proj.weight"])
            sh_o = F.linear(F.silu(sh_g) * sh_u, weights[f"{mp}.shared_expert.down_proj.weight"])
            sh_gt = torch.sigmoid(F.linear(xf, weights[f"{mp}.shared_expert_gate.weight"]))
            mout = (mout + sh_gt * sh_o).reshape(bsz, slen, cfg.hidden_size)
            h = h + (mout.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

        past_len += slen
        fpfx = "model.language_model.hyper_connection_mixer"
        nm = _rms(h, weights[f"{fpfx}.hc_norm.weight"], cfg.hidden_size)
        mw = torch.sigmoid(F.linear(F.silu(F.linear(nm, weights[f"{fpfx}.input_mix_weight_down.weight"]) / float(cfg.hc_count)), weights[f"{fpfx}.input_mix_weight_up.weight"])).unflatten(-1, (cfg.hc_count, cfg.hidden_size))
        fh = (mw * nm.unflatten(-1, (cfg.hc_count, cfg.hidden_size))).mean(dim=-2)
        return F.linear(fh, weights["lm_head.weight"])

    generated = [int(t) for t in prompt_ids]
    require(len(generated) > 0, "EMPTY_PROMPT", "prompt_ids must be non-empty")
    require(type(max_new_tokens) is int and max_new_tokens > 0, "BAD_MAX_NEW", "max_new_tokens must be positive int")
    logits_steps: list[list[float]] = []
    out_l = _forward_step(torch.tensor([generated], dtype=torch.int64))
    require(
        out_l.ndim == 3 and int(out_l.shape[0]) > 0 and int(out_l.shape[1]) > 0 and int(out_l.shape[2]) > 0,
        "EMPTY_LOGITS",
        f"empty reference prefill logits shape={tuple(int(d) for d in out_l.shape)}",
    )
    lv = out_l[0, -1]
    nxt = _checked_greedy_argmax(lv, ctx="reference prefill logits")
    logits_steps.append(lv.tolist())
    generated.append(nxt)
    for _ in range(max_new_tokens - 1):
        out_l = _forward_step(torch.tensor([[nxt]], dtype=torch.int64))
        require(
            out_l.ndim == 3 and int(out_l.shape[0]) > 0 and int(out_l.shape[1]) > 0 and int(out_l.shape[2]) > 0,
            "EMPTY_LOGITS",
            f"empty reference decode logits shape={tuple(int(d) for d in out_l.shape)}",
        )
        lv = out_l[0, -1]
        nxt = _checked_greedy_argmax(lv, ctx="reference decode logits")
        logits_steps.append(lv.tolist())
        generated.append(nxt)
    return {"generated_ids": generated, "new_tokens": generated[len(prompt_ids) :], "logits_steps": logits_steps}


class Slqw5ArchiveLoader:
    """Universal fail-closed C11 mmap loader and codec/adapter dispatcher for .slqw v4 and v5 archives.

    Validates the 256-byte header, IEEE CRC-32, manifest architecture/v5_ext schema, mandatory MLA
    compressed-KV routing contract for MLA archives, and every tensor slice across all 10 family IDs
    (11 Phase-1 specs), exposing zero-copy slice reads and CPU dequantization across every v4/v5 codec
    (including A4 D4/4D4* and D4_SHIFT256_H128).
    """

    def __init__(
        self,
        archive_path: str | Path,
        *,
        verify_payload_crc: bool = True,
        engine: NativeEngine | None = None,
    ) -> None:
        self.archive_path = Path(archive_path)
        self.engine = engine if engine is not None else NativeEngine()
        self.mm: SlqwMmapHandle | None = self.engine.open_slqw(self.archive_path)
        try:
            if verify_payload_crc:
                self.mm.verify_payload_crc32()
            self.version: int = int(self.mm.header.version)
            self.v5_ext: dict[str, int] | None = (
                {
                    "family_id": int(self.mm.header.family_id),
                    "attn_mask": int(self.mm.header.attn_mask),
                    "ssm_kind": int(self.mm.header.ssm_kind),
                    "ffn_act": int(self.mm.header.ffn_act),
                    "n_global_attn_layers": int(self.mm.header.n_global_attn_layers),
                    "n_ssm_layers": int(self.mm.header.n_ssm_layers),
                    "swa_window": int(self.mm.header.swa_window),
                    "global_head_dim": int(self.mm.header.global_head_dim),
                }
                if self.version == 5
                else None
            )
            self.manifest: dict[str, Any] = load_json_strict_bytes(self.mm.read_manifest_bytes())
            require(
                isinstance(self.manifest, dict) and "architecture" in self.manifest and "tensors" in self.manifest,
                "MANIFEST_SCHEMA",
                "v5 manifest must include architecture and tensors",
            )
            require(isinstance(self.manifest["architecture"], dict), "MANIFEST_SCHEMA", "architecture must be object")
            require(isinstance(self.manifest["tensors"], list), "MANIFEST_SCHEMA", "tensors must be list")
            if self.v5_ext is not None:
                num_layers_hdr = int(self.mm.header.num_layers)
                m_v5 = self.manifest.get("v5_ext")
                require(
                    isinstance(m_v5, dict) and set(m_v5.keys()) == set(self.v5_ext.keys()),
                    "SLQW_V5_EXT_MISMATCH",
                    "manifest v5_ext missing, non-object, or key mismatch vs header",
                )
                for k, h_val in self.v5_ext.items():
                    mv = require_exact_int(m_v5[k], "SLQW_V5_EXT_MISMATCH", f"manifest.v5_ext.{k}")
                    require(
                        mv == h_val,
                        "SLQW_V5_EXT_MISMATCH",
                        f"manifest v5_ext.{k}={mv} != header {h_val}",
                    )
                m_arch = self.manifest["architecture"]
                if "num_layers" in m_arch:
                    m_nl = require_exact_int(m_arch["num_layers"], "MANIFEST_SCHEMA", "architecture.num_layers")
                    require(
                        m_nl == num_layers_hdr,
                        "MANIFEST_SCHEMA",
                        f"manifest architecture.num_layers={m_nl} != header {num_layers_hdr}",
                    )
                require(
                    self.v5_ext["n_global_attn_layers"] + self.v5_ext["n_ssm_layers"] <= num_layers_hdr,
                    "SLQW5_BAD_HEADER",
                    (
                        f"n_global ({self.v5_ext['n_global_attn_layers']}) + n_ssm ({self.v5_ext['n_ssm_layers']}) "
                        f"exceeds num_layers ({num_layers_hdr})"
                    ),
                )

                def _check_layer_indices(raw_idx: Any, label: str) -> list[int]:
                    require(isinstance(raw_idx, list), "SLQW_BAD_MLA_CONTRACT", f"{label} must be a list")
                    out_idx: list[int] = []
                    prev_i = -1
                    for item in raw_idx:
                        iv = require_exact_int(item, "SLQW_BAD_MLA_CONTRACT", f"{label}[]")
                        require(
                            0 <= iv < num_layers_hdr,
                            "SLQW_BAD_MLA_CONTRACT",
                            f"{label} index {iv} out of range [0, {num_layers_hdr})",
                        )
                        require(
                            iv > prev_i,
                            "SLQW_BAD_MLA_CONTRACT",
                            f"{label} must be strictly increasing unique ints",
                        )
                        prev_i = iv
                        out_idx.append(iv)
                    return out_idx

                is_eka1 = self.v5_ext["family_id"] == FAMILY_IDS["eka1_mla_latent_moe"]
                is_mla = is_eka1 or (self.v5_ext["attn_mask"] & ATTN_MASK_MLA) != 0
                mla_idx: list[int] | None = None
                moe_idx: list[int] | None = None
                m2_idx: list[int] | None = None
                if is_mla:
                    require(
                        "mla_ext" in self.manifest,
                        "SLQW_BAD_MLA_CONTRACT",
                        "MLA archive manifest missing required mla_ext object",
                    )
                    mla_ext = self.manifest["mla_ext"]
                    require(isinstance(mla_ext, dict), "SLQW_BAD_MLA_CONTRACT", "mla_ext must be an object")
                    kv_rank = require_exact_int(mla_ext.get("kv_lora_rank"), "SLQW_BAD_MLA_CONTRACT", "mla_ext.kv_lora_rank")
                    rope_d = require_exact_int(mla_ext.get("qk_rope_head_dim"), "SLQW_BAD_MLA_CONTRACT", "mla_ext.qk_rope_head_dim")
                    comp_elems = require_exact_int(
                        mla_ext.get("compressed_kv_elems_per_tok_per_layer"),
                        "SLQW_BAD_MLA_CONTRACT",
                        "mla_ext.compressed_kv_elems_per_tok_per_layer",
                    )
                    g_kvh = require_exact_int(mla_ext.get("global_kv_heads"), "SLQW_BAD_MLA_CONTRACT", "mla_ext.global_kv_heads")
                    g_hd = require_exact_int(mla_ext.get("global_head_dim"), "SLQW_BAD_MLA_CONTRACT", "mla_ext.global_head_dim")
                    g_keqv = require_exact_bool(mla_ext.get("global_k_eq_v"), "SLQW_BAD_MLA_CONTRACT", "mla_ext.global_k_eq_v")
                    require_exact_bool(mla_ext.get("rotary_interleaved"), "SLQW_BAD_MLA_CONTRACT", "mla_ext.rotary_interleaved")
                    req_mla = ATTN_MASK_GLOBAL | ATTN_MASK_K_EQ_V | ATTN_MASK_MLA
                    require(
                        (self.v5_ext["attn_mask"] & req_mla) == req_mla
                        and self.v5_ext["n_global_attn_layers"] > 0
                        and g_kvh == 1
                        and g_keqv is True
                        and kv_rank > 0
                        and rope_d > 0
                        and comp_elems == kv_rank + rope_d
                        and g_hd == kv_rank + rope_d
                        and self.v5_ext["global_head_dim"] == g_hd,
                        "SLQW_BAD_MLA_CONTRACT",
                        (
                            f"MLA header/manifest stride mismatch (header={self.v5_ext['global_head_dim']}, "
                            f"mla_ext={g_hd}, compressed={comp_elems}, n_global={self.v5_ext['n_global_attn_layers']})"
                        ),
                    )
                    if is_eka1 or "layer_indices" in mla_ext:
                        require(
                            "layer_indices" in mla_ext,
                            "SLQW_BAD_MLA_CONTRACT",
                            "mla_ext missing required layer_indices",
                        )
                        mla_idx = _check_layer_indices(mla_ext["layer_indices"], "mla_ext.layer_indices")
                        require(
                            len(mla_idx) == self.v5_ext["n_global_attn_layers"],
                            "SLQW_BAD_MLA_CONTRACT",
                            f"len(mla_ext.layer_indices)={len(mla_idx)} != header n_global_attn_layers={self.v5_ext['n_global_attn_layers']}",
                        )
                if is_eka1 or "latent_moe_ext" in self.manifest:
                    require(
                        "latent_moe_ext" in self.manifest,
                        "SLQW_BAD_MLA_CONTRACT",
                        "EKA-1 archive manifest missing required latent_moe_ext object",
                    )
                    lme = self.manifest["latent_moe_ext"]
                    require(isinstance(lme, dict), "SLQW_BAD_MLA_CONTRACT", "latent_moe_ext must be an object")
                    if is_eka1 or "layer_indices" in lme:
                        require(
                            "layer_indices" in lme,
                            "SLQW_BAD_MLA_CONTRACT",
                            "latent_moe_ext missing required layer_indices",
                        )
                        moe_idx = _check_layer_indices(lme["layer_indices"], "latent_moe_ext.layer_indices")
                        require(
                            len(moe_idx) > 0,
                            "SLQW_BAD_MLA_CONTRACT",
                            "latent_moe_ext.layer_indices must be non-empty",
                        )
                    if "n_routed_experts" in lme:
                        n_re = require_exact_int(lme["n_routed_experts"], "SLQW_BAD_MLA_CONTRACT", "latent_moe_ext.n_routed_experts")
                        require(
                            n_re > 0 and n_re == int(self.mm.header.num_experts),
                            "SLQW_BAD_MLA_CONTRACT",
                            f"latent_moe_ext.n_routed_experts={n_re} != header {int(self.mm.header.num_experts)}",
                        )
                    if "num_experts_per_tok" in lme:
                        tk = require_exact_int(lme["num_experts_per_tok"], "SLQW_BAD_MLA_CONTRACT", "latent_moe_ext.num_experts_per_tok")
                        require(
                            tk > 0 and tk == int(self.mm.header.top_k),
                            "SLQW_BAD_MLA_CONTRACT",
                            f"latent_moe_ext.num_experts_per_tok={tk} != header {int(self.mm.header.top_k)}",
                        )
                    if "moe_latent_size" in lme:
                        ml = require_exact_int(lme["moe_latent_size"], "SLQW_BAD_MLA_CONTRACT", "latent_moe_ext.moe_latent_size")
                        require(ml > 0, "SLQW_BAD_MLA_CONTRACT", "latent_moe_ext.moe_latent_size must be > 0")
                if is_eka1 or "mamba2_ext" in self.manifest:
                    require(
                        "mamba2_ext" in self.manifest,
                        "SLQW_BAD_MLA_CONTRACT",
                        "EKA-1 archive manifest missing required mamba2_ext object",
                    )
                    m2e = self.manifest["mamba2_ext"]
                    require(isinstance(m2e, dict), "SLQW_BAD_MLA_CONTRACT", "mamba2_ext must be an object")
                    if is_eka1 or "layer_indices" in m2e:
                        require(
                            "layer_indices" in m2e,
                            "SLQW_BAD_MLA_CONTRACT",
                            "mamba2_ext missing required layer_indices",
                        )
                        m2_idx = _check_layer_indices(m2e["layer_indices"], "mamba2_ext.layer_indices")
                        require(
                            len(m2_idx) == self.v5_ext["n_ssm_layers"],
                            "SLQW_BAD_MLA_CONTRACT",
                            f"len(mamba2_ext.layer_indices)={len(m2_idx)} != header n_ssm_layers={self.v5_ext['n_ssm_layers']}",
                        )
                        if len(m2_idx) > 0:
                            require(
                                self.v5_ext["ssm_kind"] == SSM_KIND_IDS["mamba2"],
                                "SLQW_BAD_MLA_CONTRACT",
                                f"mamba2_ext present with non-mamba2 ssm_kind={self.v5_ext['ssm_kind']}",
                            )
                idx_sets = [
                    (lbl, set(seq))
                    for lbl, seq in (("mla_ext", mla_idx), ("latent_moe_ext", moe_idx), ("mamba2_ext", m2_idx))
                    if seq is not None
                ]
                for i_a in range(len(idx_sets)):
                    for i_b in range(i_a + 1, len(idx_sets)):
                        la, sa = idx_sets[i_a]
                        lb, sb = idx_sets[i_b]
                        require(
                            sa.isdisjoint(sb),
                            "SLQW_BAD_MLA_CONTRACT",
                            f"overlapping layer_indices between {la} and {lb}: {sorted(sa & sb)}",
                        )
                if is_eka1 and mla_idx is not None and moe_idx is not None and m2_idx is not None:
                    require(
                        len(mla_idx) + len(moe_idx) + len(m2_idx) == num_layers_hdr,
                        "SLQW_BAD_MLA_CONTRACT",
                        f"EKA-1 layer partition {len(mla_idx)}+{len(moe_idx)}+{len(m2_idx)} != num_layers {num_layers_hdr}",
                    )
            p_bytes = int(self.mm.payload_bytes)
            self.tensors: dict[str, tuple[int, int, int, tuple[int, ...]]] = {}
            for entry in self.manifest["tensors"]:
                nm, off, nb, cid, shape = _validate_manifest_tensor_entry(entry, p_bytes)
                require(nm not in self.tensors, "MANIFEST_DUP_TENSOR", f"duplicate tensor {nm!r}")
                self.tensors[nm] = (off, nb, cid, shape)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self.mm is not None:
            self.mm.close()
            self.mm = None

    def __enter__(self) -> "Slqw5ArchiveLoader":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def routing_descriptor(self) -> dict[str, Any]:
        desc: dict[str, Any] = {
            "version": self.version,
            "v5_ext": dict(self.v5_ext) if self.v5_ext is not None else None,
            "architecture": dict(self.manifest["architecture"]),
            "tensor_count": len(self.tensors),
            "codecs_used": sorted({v[2] for v in self.tensors.values()}),
        }
        for ext_k in ("mla_ext", "latent_moe_ext", "mamba2_ext", "header_contract"):
            if ext_k in self.manifest and isinstance(self.manifest[ext_k], dict):
                desc[ext_k] = dict(self.manifest[ext_k])
        return desc

    def tensor_bytes(self, name: str) -> bytes:
        require(self.mm is not None, "SLQW_CLOSED", "loader closed")
        require(name in self.tensors, "TENSOR_NOT_FOUND", f"tensor {name!r} not in archive")
        off, nb, _cid, _shape = self.tensors[name]
        return self.mm.read_bytes(int(self.mm.payload_offset) + off, nb)

    def dequant_tensor_f32(self, name: str) -> list[float]:
        require(self.mm is not None, "SLQW_CLOSED", "loader closed")
        require(name in self.tensors, "TENSOR_NOT_FOUND", f"tensor {name!r} not in archive")
        off, nb, cid, shape = self.tensors[name]
        buf = self.mm.read_bytes(int(self.mm.payload_offset) + off, nb)
        n_el = 1
        for d in shape:
            n_el *= d
        if cid == CODEC_FP32_RAW:
            return list(struct.unpack(f"<{n_el}f", buf))
        if cid == CODEC_INT64_RAW:
            return [float(v) for v in struct.unpack(f"<{n_el}q", buf)]
        if cid == CODEC_MXFP8_G32:
            return unpack_mxfp8_g32_py(buf)
        if cid == CODEC_D4_SHIFT256_H64:
            out = []
            for g in range(n_el // 64):
                out.extend(unpack_d4_shift256_h64_py(buf[g * 17 : (g + 1) * 17]))
            return out
        if cid == CODEC_D4_4D4STAR_H64:
            out = []
            for g in range(n_el // 128):
                out.extend(unpack_d4_4d4star_h64_py(buf[g * 25 : (g + 1) * 25]))
            return out
        if cid == CODEC_D4_SHIFT256_H128:
            out = []
            for g in range(n_el // 128):
                out.extend(unpack_d4_shift256_h128_py(buf[g * 33 : (g + 1) * 33]))
            return out
        if cid in (CODEC_E8_H64, CODEC_E8_PLE_OFFLINE):
            out = []
            for g in range(n_el // 64):
                out.extend(unpack_e8_h64_py(buf[g * 33 : (g + 1) * 33], apply_h64=(cid == CODEC_E8_H64)))
            return out
        raise SiliVerticalError("UNSUPPORTED_CODEC", f"{name}: unsupported codec_id={cid}")
