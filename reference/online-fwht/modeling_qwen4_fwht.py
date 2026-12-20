"""Online-FWHT packed symmetric 4-bit inference module for Qwen4-35B-A3B.

Implements genuine packed uint8 nibble storage (symmetric signed 4-bit [-8, +7]
with per-group float16 scales, 4.25 bpw at G=64 / 4.125 bpw at G=128) paired
with exact Kronecker-factored online blockwise Fast Walsh-Hadamard Transform
(FWHT) activation rotations and fused Triton W4A16 GEMV kernels (including
zero-sync batched active-expert GEMV), plus optional sensitivity-selected
per-group symmetric INT8 experts (`SymInt8Experts`).

All MoE routers (`mlp.gate`) remain in unquantized full/BF16 precision.
The CPU-resident hashed n-gram PLE table stays pinned on CPU across `.to("cuda")`
calls and supports sharded per-row symmetric INT8 or sharded BF16 storage.
"""

from __future__ import annotations

import math
import os
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.activations import ACT2FN
try:
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration
except ImportError:
    Qwen4MoeConfig = Any  # type: ignore[misc,assignment]
    Qwen4MoeForConditionalGeneration = nn.Module  # type: ignore[misc,assignment]

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


# ---------------------------------------------------------------------------
# Exact Online Blockwise Fast Walsh-Hadamard Transform (Kronecker-Factored)
# ---------------------------------------------------------------------------

_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def decompose_fwht_blocks(dim: int) -> list[int]:
    """Decompose any positive integer dimension into disjoint power-of-2 blocks.

    Prefers uniform largest power-of-2 divisor if >= 64 (e.g. 2048 -> [2048],
    512 -> [512], 1152 -> [128]*9, 4608 -> [512]*9), otherwise exact binary
    decomposition (e.g. 4304 -> [4096, 128, 64, 16]).
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    low_pow2 = dim & -dim
    if low_pow2 >= 64:
        return [low_pow2] * (dim // low_pow2)
    blocks: list[int] = []
    rem = dim
    bit = 1 << (dim.bit_length() - 1)
    while bit > 0:
        if rem >= bit:
            blocks.append(bit)
            rem -= bit
        bit >>= 1
    return blocks


def _build_sylvester_hadamard_cpu(n: int) -> torch.Tensor:
    """Construct exact normalized Sylvester Hadamard matrix H_n / sqrt(n)."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be a power of 2, got {n}")
    h = torch.ones((1, 1), dtype=torch.float32)
    cur = 1
    while cur < n:
        top = torch.cat((h, h), dim=1)
        bot = torch.cat((h, -h), dim=1)
        h = torch.cat((top, bot), dim=0)
        cur *= 2
    return h / math.sqrt(float(n))


def get_sylvester_hadamard(n: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    key = (int(n), str(device), dtype)
    mat = _HADAMARD_CACHE.get(key)
    if mat is None:
        mat = _build_sylvester_hadamard_cpu(int(n)).to(device=device, dtype=dtype).contiguous()
        _HADAMARD_CACHE[key] = mat
    return mat


def fwht_pow2_exact(x: torch.Tensor) -> torch.Tensor:
    """Exact normalized Sylvester FWHT along last dimension d = 2^m in FP32.

    Uses the exact Kronecker identity H_{a*b} = H_a (x) H_b for d > 64:
    for X reshaped to (..., a, b), (H_a (x) H_b) vec(X) = vec(H_a X H_b^T).
    Since H_a, H_b are symmetric and tiny (<= 64x64), this executes in 2
    cuBLAS matmuls instead of log2(d) eager butterfly launches.
    """
    d = int(x.shape[-1])
    if d == 1:
        return x
    if (d & (d - 1)) != 0:
        raise ValueError(f"fwht_pow2_exact requires power-of-2 last dim, got {d}")
    orig_dtype = x.dtype
    xf = x.to(torch.float32)
    if d <= 64:
        h_d = get_sylvester_hadamard(d, xf.device, torch.float32)
        out = torch.matmul(xf, h_d)
        return out.to(orig_dtype)

    m = d.bit_length() - 1
    m_a = m // 2
    m_b = m - m_a
    a = 1 << m_a
    b = 1 << m_b
    h_a = get_sylvester_hadamard(a, xf.device, torch.float32)
    h_b = get_sylvester_hadamard(b, xf.device, torch.float32)
    x_mat = xf.reshape(*xf.shape[:-1], a, b)
    y = torch.matmul(x_mat, h_b)
    z = torch.matmul(h_a, y)
    return z.reshape(*xf.shape).to(orig_dtype)


def fwht_blockwise(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply exact randomized orthogonal blockwise FWHT: x @ Q where Q = diag(signs) @ H_blk."""
    orig_dtype = x.dtype
    dim = int(x.shape[-1])
    xf = x.to(torch.float32) * signs.to(device=x.device, dtype=torch.float32)
    blocks = decompose_fwht_blocks(dim)
    if len(blocks) == 1:
        return fwht_pow2_exact(xf).to(orig_dtype)
    if len(set(blocks)) == 1:
        b = blocks[0]
        n_blk = len(blocks)
        xb = xf.reshape(*xf.shape[:-1], n_blk, b)
        yb = fwht_pow2_exact(xb)
        return yb.reshape(*xf.shape).to(orig_dtype)

    parts: list[torch.Tensor] = []
    pos = 0
    for b in blocks:
        parts.append(fwht_pow2_exact(xf[..., pos : pos + b]))
        pos += b
    return torch.cat(parts, dim=-1).to(orig_dtype)


# ---------------------------------------------------------------------------
# Fused Triton W4A16 GEMV Kernels (Dense Linear & Batched Active-Expert MoE)
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _sym_int4_gemv_kernel(
        x_ptr,
        qw_ptr,
        sc_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_qwn,
        stride_scn,
        stride_om,
        GROUP_SIZE: tl.constexpr,
        HALF_G: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        n_mask = offs_n < N
        offs_b = tl.arange(0, HALF_G).to(tl.int64)
        num_groups = K // GROUP_SIZE

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for g in range(0, num_groups):
            sc = tl.load(
                sc_ptr + offs_n * stride_scn + g,
                mask=n_mask,
                other=0.0,
            ).to(tl.float32)
            packed = tl.load(
                qw_ptr + offs_n[:, None] * stride_qwn + (g * HALF_G + offs_b[None, :]),
                mask=n_mask[:, None],
                other=0,
            )
            w_even = (packed & 0x0F).to(tl.float32) - 8.0
            w_odd = ((packed >> 4) & 0x0F).to(tl.float32) - 8.0

            x_base = x_ptr + pid_m * stride_xm + g * GROUP_SIZE
            x_even = tl.load(x_base + offs_b * 2).to(tl.float32)
            x_odd = tl.load(x_base + offs_b * 2 + 1).to(tl.float32)

            dot_g = tl.sum(w_even * x_even[None, :] + w_odd * x_odd[None, :], axis=1)
            acc += dot_g * sc

        tl.store(out_ptr + pid_m * stride_om + offs_n, acc, mask=n_mask)

    @triton.jit
    def _moe_sym_int4_gemv_kernel(
        x_ptr,
        expert_ids_ptr,
        qw_ptr,
        sc_ptr,
        out_ptr,
        M_SLOTS,
        N,
        K,
        stride_xm,
        stride_qwe,
        stride_qwn,
        stride_sce,
        stride_scn,
        stride_om,
        GROUP_SIZE: tl.constexpr,
        HALF_G: tl.constexpr,
        BLOCK_N: tl.constexpr,
        TOP_K: tl.constexpr,
        X_SHARED_ACROSS_TOPK: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        n_mask = offs_n < N
        offs_b = tl.arange(0, HALF_G).to(tl.int64)
        num_groups = K // GROUP_SIZE

        e_idx = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
        x_row = (pid_m // TOP_K) if X_SHARED_ACROSS_TOPK else pid_m

        qw_e = qw_ptr + e_idx * stride_qwe
        sc_e = sc_ptr + e_idx * stride_sce

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for g in range(0, num_groups):
            sc = tl.load(
                sc_e + offs_n * stride_scn + g,
                mask=n_mask,
                other=0.0,
            ).to(tl.float32)
            packed = tl.load(
                qw_e + offs_n[:, None] * stride_qwn + (g * HALF_G + offs_b[None, :]),
                mask=n_mask[:, None],
                other=0,
            )
            w_even = (packed & 0x0F).to(tl.float32) - 8.0
            w_odd = ((packed >> 4) & 0x0F).to(tl.float32) - 8.0

            x_base = x_ptr + x_row * stride_xm + g * GROUP_SIZE
            x_even = tl.load(x_base + offs_b * 2).to(tl.float32)
            x_odd = tl.load(x_base + offs_b * 2 + 1).to(tl.float32)

            dot_g = tl.sum(w_even * x_even[None, :] + w_odd * x_odd[None, :], axis=1)
            acc += dot_g * sc

        tl.store(out_ptr + pid_m * stride_om + offs_n, acc, mask=n_mask)


def _triton_enabled() -> bool:
    return _HAS_TRITON and os.environ.get("QWEN4_FWHT_DISABLE_TRITON", "0") != "1"


def _pack_sym_int4_2d(q_int: torch.Tensor) -> torch.Tensor:
    """Pack signed int4 [-8, +7] tensor of shape (..., in_features) into uint8 (..., in_features // 2)."""
    in_f = int(q_int.shape[-1])
    if in_f % 2 != 0:
        raise ValueError(f"in_features must be even for 4-bit packing, got {in_f}")
    u = (q_int.to(torch.int16).clamp(-8, 7) + 8).to(torch.uint8).contiguous()
    u_pairs = u.view(*q_int.shape[:-1], in_f // 2, 2)
    return ((u_pairs[..., 0] & 0x0F) | ((u_pairs[..., 1] & 0x0F) << 4)).contiguous()


def _dequantize_sym_int4_2d(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    in_features: int,
    group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Unpack 2D [out_features, in_features // 2] uint8 + [out_features, num_groups] fp16."""
    low = (qweight & 0x0F).to(torch.int16) - 8
    high = ((qweight >> 4) & 0x0F).to(torch.int16) - 8
    q_int = torch.stack((low, high), dim=-1).view(qweight.shape[0], in_features)
    sc_exp = scales.to(dtype).repeat_interleave(group_size, dim=-1)[:, :in_features]
    return q_int.to(dtype) * sc_exp


def _apply_preserve_buffer(buf: torch.Tensor, fn: Any, target_dtype: torch.dtype, keep_on_cpu: bool = False) -> torch.Tensor:
    """Apply module transform `fn` while strictly preserving non-BF16 buffer dtypes and optional CPU pinning."""
    if buf.is_meta:
        new_t = fn(buf)
        dev = torch.device("cpu") if (keep_on_cpu and new_t.device.type != "meta") else new_t.device
        if new_t.dtype == target_dtype and new_t.device == dev:
            return new_t
        return torch.empty(buf.shape, dtype=target_dtype, device=dev)

    probe = fn(torch.empty(0, dtype=torch.float32, device=buf.device))
    if probe.is_meta:
        return torch.empty(buf.shape, dtype=target_dtype, device="meta")
    target_dev = torch.device("cpu") if keep_on_cpu else probe.device
    if buf.device != target_dev or buf.dtype != target_dtype:
        return buf.to(device=target_dev, dtype=target_dtype)
    return buf


# ---------------------------------------------------------------------------
# Packed Online-FWHT Symmetric 4-Bit Linear Module
# ---------------------------------------------------------------------------


class FwhtSymInt4Linear(nn.Module):
    """Packed symmetric group-wise 4-bit linear layer with online blockwise FWHT rotation.

    Stores rotated quantized weights `W_rot = W @ Q` as packed uint8 nibbles
    (`qweight`, signed integers q in [-8, +7] via offset-binary u = q + 8 in [0, 15]),
    per-group float16 scales (`scales`), and int8 sign vector (`fwht_signs` in {-1, +1}).
    At inference, rotates activations online via exact O(d log d) `fwht_blockwise(x, fwht_signs)`.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 128,
        bias: bool = False,
        use_fwht: bool = True,
    ) -> None:
        super().__init__()
        if in_features % 2 != 0:
            raise ValueError(f"in_features ({in_features}) must be even for 4-bit packing")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.num_groups = (self.in_features + self.group_size - 1) // self.group_size
        self.use_fwht = bool(use_fwht)

        self.register_buffer(
            "qweight",
            torch.zeros((self.out_features, self.in_features // 2), dtype=torch.uint8),
        )
        self.register_buffer(
            "scales",
            torch.ones((self.out_features, self.num_groups), dtype=torch.float16),
        )
        self.register_buffer(
            "fwht_signs",
            torch.ones((self.in_features,), dtype=torch.int8),
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features, dtype=torch.bfloat16))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_quantized(
        cls,
        q_int: torch.Tensor,
        scales: torch.Tensor,
        fwht_signs: torch.Tensor,
        group_size: int = 128,
        bias: Optional[torch.Tensor] = None,
        use_fwht: bool = True,
    ) -> "FwhtSymInt4Linear":
        out_f, in_f = int(q_int.shape[0]), int(q_int.shape[1])
        layer = cls(
            in_features=in_f,
            out_features=out_f,
            group_size=group_size,
            bias=bias is not None,
            use_fwht=use_fwht,
        )
        dev = q_int.device
        layer.qweight = _pack_sym_int4_2d(q_int).to(device=dev)
        layer.scales = scales.to(device=dev, dtype=torch.float16).contiguous()
        layer.fwht_signs = fwht_signs.to(device=dev, dtype=torch.int8).contiguous()
        if bias is not None and layer.bias is not None:
            layer.bias = nn.Parameter(bias.detach().to(device=dev, dtype=bias.dtype).clone(), requires_grad=False)
        return layer

    def _apply(self, fn: Any, recurse: bool = True):
        if recurse:
            for module in self.children():
                module._apply(fn)
        self.qweight = _apply_preserve_buffer(self.qweight, fn, torch.uint8)
        self.scales = _apply_preserve_buffer(self.scales, fn, torch.float16)
        self.fwht_signs = _apply_preserve_buffer(self.fwht_signs, fn, torch.int8)
        if self.bias is not None:
            self.bias = nn.Parameter(fn(self.bias.data), requires_grad=self.bias.requires_grad)
        return self

    def dequantize(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return _dequantize_sym_int4_2d(
            self.qweight, self.scales, self.in_features, self.group_size, dtype
        )

    def _can_use_triton_gemv(self, x_2d: torch.Tensor) -> bool:
        return (
            _triton_enabled()
            and x_2d.is_cuda
            and self.qweight.is_cuda
            and x_2d.shape[0] <= 4
            and (self.in_features % self.group_size == 0)
            and self.group_size in (64, 128, 256)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_in = fwht_blockwise(x, self.fwht_signs) if self.use_fwht else x
        x_2d = x_in.reshape(-1, self.in_features)

        if self._can_use_triton_gemv(x_2d):
            x_c = x_2d.contiguous()
            m_dim = int(x_c.shape[0])
            out = torch.empty((m_dim, self.out_features), dtype=x.dtype, device=x.device)
            block_n = 64 if self.out_features >= 64 else 32
            grid = (triton.cdiv(self.out_features, block_n), m_dim)
            _sym_int4_gemv_kernel[grid](
                x_c,
                self.qweight,
                self.scales,
                out,
                m_dim,
                self.out_features,
                self.in_features,
                x_c.stride(0),
                self.qweight.stride(0),
                self.scales.stride(0),
                out.stride(0),
                GROUP_SIZE=self.group_size,
                HALF_G=self.group_size // 2,
                BLOCK_N=block_n,
                num_warps=4,
            )
            if self.bias is not None:
                out = out + self.bias.to(out.dtype)
            return out.reshape(*orig_shape[:-1], self.out_features)

        w = self.dequantize(dtype=x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x_in, w, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"group_size={self.group_size}, bias={self.bias is not None}, "
            f"use_fwht={self.use_fwht}, format=fwht-sym-int4-v1"
        )


# ---------------------------------------------------------------------------
# Packed Online-FWHT Symmetric 4-Bit MoE Experts Module
# ---------------------------------------------------------------------------


class FwhtSymInt4Experts(nn.Module):
    """Drop-in packed symmetric 4-bit replacement for Qwen4MoeTextExperts with online FWHT.

    Rotates incoming hidden states once per token before routing to the active
    top-k experts, and dispatches decode (T <= 8) via a zero-sync batched Triton
    W4A16 GEMV kernel across all active expert slots simultaneously.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        hidden_act: str = "silu",
        group_size: int = 128,
        use_fwht: bool = True,
    ) -> None:
        super().__init__()
        if hidden_dim % group_size != 0 or intermediate_dim % group_size != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) and intermediate_dim ({intermediate_dim}) "
                f"must be divisible by group_size ({group_size})"
            )
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.group_size = int(group_size)
        self.use_fwht = bool(use_fwht)
        self.act_fn = ACT2FN[hidden_act]

        self.register_buffer(
            "gate_up_qweight",
            torch.zeros((self.num_experts, 2 * self.intermediate_dim, self.hidden_dim // 2), dtype=torch.uint8),
        )
        self.register_buffer(
            "gate_up_scales",
            torch.ones((self.num_experts, 2 * self.intermediate_dim, self.hidden_dim // self.group_size), dtype=torch.float16),
        )
        self.register_buffer(
            "gate_up_fwht_signs",
            torch.ones((self.hidden_dim,), dtype=torch.int8),
        )

        self.register_buffer(
            "down_qweight",
            torch.zeros((self.num_experts, self.hidden_dim, self.intermediate_dim // 2), dtype=torch.uint8),
        )
        self.register_buffer(
            "down_scales",
            torch.ones((self.num_experts, self.hidden_dim, self.intermediate_dim // self.group_size), dtype=torch.float16),
        )
        self.register_buffer(
            "down_fwht_signs",
            torch.ones((self.intermediate_dim,), dtype=torch.int8),
        )

    @classmethod
    def from_packed(
        cls,
        gate_up_qweight: torch.Tensor,
        gate_up_scales: torch.Tensor,
        gate_up_fwht_signs: torch.Tensor,
        down_qweight: torch.Tensor,
        down_scales: torch.Tensor,
        down_fwht_signs: torch.Tensor,
        hidden_act: str = "silu",
        group_size: int = 128,
        use_fwht: bool = True,
    ) -> "FwhtSymInt4Experts":
        num_e, two_i, half_h = (int(x) for x in gate_up_qweight.shape)
        h_dim = half_h * 2
        i_dim = two_i // 2
        if h_dim % group_size != 0 or i_dim % group_size != 0:
            raise ValueError(f"hidden_dim ({h_dim}) and intermediate_dim ({i_dim}) must be divisible by group_size ({group_size})")
        mod = cls.__new__(cls)
        nn.Module.__init__(mod)
        mod.num_experts = num_e
        mod.hidden_dim = h_dim
        mod.intermediate_dim = i_dim
        mod.group_size = int(group_size)
        mod.use_fwht = bool(use_fwht)
        mod.act_fn = ACT2FN[hidden_act]
        dev = gate_up_qweight.device
        mod.register_buffer("gate_up_qweight", gate_up_qweight.to(device=dev, dtype=torch.uint8).contiguous())
        mod.register_buffer("gate_up_scales", gate_up_scales.to(device=dev, dtype=torch.float16).contiguous())
        mod.register_buffer("gate_up_fwht_signs", gate_up_fwht_signs.to(device=dev, dtype=torch.int8).contiguous())
        mod.register_buffer("down_qweight", down_qweight.to(device=dev, dtype=torch.uint8).contiguous())
        mod.register_buffer("down_scales", down_scales.to(device=dev, dtype=torch.float16).contiguous())
        mod.register_buffer("down_fwht_signs", down_fwht_signs.to(device=dev, dtype=torch.int8).contiguous())
        return mod

    @classmethod
    def from_quantized(
        cls,
        gate_up_q_int: torch.Tensor,
        gate_up_scales: torch.Tensor,
        gate_up_fwht_signs: torch.Tensor,
        down_q_int: torch.Tensor,
        down_scales: torch.Tensor,
        down_fwht_signs: torch.Tensor,
        hidden_act: str = "silu",
        group_size: int = 128,
        use_fwht: bool = True,
    ) -> "FwhtSymInt4Experts":
        return cls.from_packed(
            gate_up_qweight=_pack_sym_int4_2d(gate_up_q_int),
            gate_up_scales=gate_up_scales,
            gate_up_fwht_signs=gate_up_fwht_signs,
            down_qweight=_pack_sym_int4_2d(down_q_int),
            down_scales=down_scales,
            down_fwht_signs=down_fwht_signs,
            hidden_act=hidden_act,
            group_size=group_size,
            use_fwht=use_fwht,
        )

    def _apply(self, fn: Any, recurse: bool = True):
        if recurse:
            for module in self.children():
                module._apply(fn)
        self.gate_up_qweight = _apply_preserve_buffer(self.gate_up_qweight, fn, torch.uint8)
        self.gate_up_scales = _apply_preserve_buffer(self.gate_up_scales, fn, torch.float16)
        self.gate_up_fwht_signs = _apply_preserve_buffer(self.gate_up_fwht_signs, fn, torch.int8)
        self.down_qweight = _apply_preserve_buffer(self.down_qweight, fn, torch.uint8)
        self.down_scales = _apply_preserve_buffer(self.down_scales, fn, torch.float16)
        self.down_fwht_signs = _apply_preserve_buffer(self.down_fwht_signs, fn, torch.int8)
        return self

    def _can_use_triton_moe(self, hidden_states: torch.Tensor) -> bool:
        return (
            _triton_enabled()
            and hidden_states.is_cuda
            and self.gate_up_qweight.is_cuda
            and hidden_states.shape[0] <= 8
            and self.group_size in (64, 128, 256)
        )

    def _triton_moe_gemv(
        self,
        x_2d: torch.Tensor,
        flat_eids: torch.Tensor,
        qw_3d: torch.Tensor,
        sc_3d: torch.Tensor,
        top_k: int,
        x_shared_across_topk: bool,
    ) -> torch.Tensor:
        x_c = x_2d.contiguous()
        m_slots = int(flat_eids.shape[0])
        n_dim = int(qw_3d.shape[1])
        k_dim = int(qw_3d.shape[2]) * 2
        out = torch.empty((m_slots, n_dim), dtype=x_c.dtype, device=x_c.device)
        block_n = 64
        grid = (triton.cdiv(n_dim, block_n), m_slots)
        _moe_sym_int4_gemv_kernel[grid](
            x_c,
            flat_eids,
            qw_3d,
            sc_3d,
            out,
            m_slots,
            n_dim,
            k_dim,
            x_c.stride(0),
            qw_3d.stride(0),
            qw_3d.stride(1),
            sc_3d.stride(0),
            sc_3d.stride(1),
            out.stride(0),
            GROUP_SIZE=self.group_size,
            HALF_G=self.group_size // 2,
            BLOCK_N=block_n,
            TOP_K=top_k,
            X_SHARED_ACROSS_TOPK=x_shared_across_topk,
            num_warps=4,
        )
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = int(hidden_states.shape[0])
        top_k = int(top_k_index.shape[1])
        x_rot = fwht_blockwise(hidden_states, self.gate_up_fwht_signs) if self.use_fwht else hidden_states

        if self._can_use_triton_moe(x_rot):
            flat_eids = top_k_index.reshape(-1).contiguous()
            gu = self._triton_moe_gemv(
                x_rot,
                flat_eids,
                self.gate_up_qweight,
                self.gate_up_scales,
                top_k=top_k,
                x_shared_across_topk=True,
            )
            gate, up = gu.chunk(2, dim=-1)
            act = self.act_fn(gate) * up
            act_rot = fwht_blockwise(act, self.down_fwht_signs) if self.use_fwht else act
            dn = self._triton_moe_gemv(
                act_rot,
                flat_eids,
                self.down_qweight,
                self.down_scales,
                top_k=top_k,
                x_shared_across_topk=False,
            )
            dn = dn.view(num_tokens, top_k, self.hidden_dim)
            weighted = (dn.to(torch.float32) * top_k_weights.to(torch.float32).unsqueeze(-1)).sum(dim=1)
            return weighted.to(hidden_states.dtype)

        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        compute_dtype = hidden_states.dtype
        for expert_idx_t in expert_hit:
            e_idx = int(expert_idx_t[0].item())
            if e_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e_idx])
            cur_x = x_rot[token_idx]
            w_gu = _dequantize_sym_int4_2d(
                self.gate_up_qweight[e_idx],
                self.gate_up_scales[e_idx],
                self.hidden_dim,
                self.group_size,
                compute_dtype,
            )
            gate, up = F.linear(cur_x, w_gu).chunk(2, dim=-1)
            act = self.act_fn(gate) * up
            act_rot = fwht_blockwise(act, self.down_fwht_signs) if self.use_fwht else act
            w_dn = _dequantize_sym_int4_2d(
                self.down_qweight[e_idx],
                self.down_scales[e_idx],
                self.intermediate_dim,
                self.group_size,
                compute_dtype,
            )
            cur_out = F.linear(act_rot, w_dn)
            cur_out = cur_out * top_k_weights[token_idx, top_k_pos, None].to(cur_out.dtype)
            final_hidden_states.index_add_(0, token_idx, cur_out.to(final_hidden_states.dtype))

        return final_hidden_states

    def extra_repr(self) -> str:
        return (
            f"num_experts={self.num_experts}, hidden_dim={self.hidden_dim}, "
            f"intermediate_dim={self.intermediate_dim}, group_size={self.group_size}, "
            f"use_fwht={self.use_fwht}, format=fwht-sym-int4-experts-v1"
        )


class SymInt8Experts(nn.Module):
    """Per-group symmetric 8-bit MoE experts (used for high-sensitivity mixed-precision layers)."""

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        hidden_act: str = "silu",
        group_size: int = 64,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.group_size = int(group_size)
        self.act_fn = ACT2FN[hidden_act]
        gu_groups = (self.hidden_dim + self.group_size - 1) // self.group_size
        dn_groups = (self.intermediate_dim + self.group_size - 1) // self.group_size

        self.register_buffer(
            "gate_up_qweight",
            torch.zeros((self.num_experts, 2 * self.intermediate_dim, self.hidden_dim), dtype=torch.int8),
        )
        self.register_buffer(
            "gate_up_scales",
            torch.ones((self.num_experts, 2 * self.intermediate_dim, gu_groups), dtype=torch.float16),
        )
        self.register_buffer(
            "down_qweight",
            torch.zeros((self.num_experts, self.hidden_dim, self.intermediate_dim), dtype=torch.int8),
        )
        self.register_buffer(
            "down_scales",
            torch.ones((self.num_experts, self.hidden_dim, dn_groups), dtype=torch.float16),
        )

    @classmethod
    def from_quantized(
        cls,
        gate_up_qweight: torch.Tensor,
        gate_up_scales: torch.Tensor,
        down_qweight: torch.Tensor,
        down_scales: torch.Tensor,
        hidden_act: str = "silu",
        group_size: int = 64,
    ) -> "SymInt8Experts":
        mod = cls.__new__(cls)
        nn.Module.__init__(mod)
        mod.num_experts = int(gate_up_qweight.shape[0])
        mod.intermediate_dim = int(gate_up_qweight.shape[1]) // 2
        mod.hidden_dim = int(gate_up_qweight.shape[2])
        mod.group_size = int(group_size)
        mod.act_fn = ACT2FN[hidden_act]
        dev = gate_up_qweight.device
        mod.register_buffer("gate_up_qweight", gate_up_qweight.to(device=dev, dtype=torch.int8).contiguous())
        mod.register_buffer("gate_up_scales", gate_up_scales.to(device=dev, dtype=torch.float16).contiguous())
        mod.register_buffer("down_qweight", down_qweight.to(device=dev, dtype=torch.int8).contiguous())
        mod.register_buffer("down_scales", down_scales.to(device=dev, dtype=torch.float16).contiguous())
        return mod

    def _apply(self, fn: Any, recurse: bool = True):
        if recurse:
            for module in self.children():
                module._apply(fn)
        self.gate_up_qweight = _apply_preserve_buffer(self.gate_up_qweight, fn, torch.int8)
        self.gate_up_scales = _apply_preserve_buffer(self.gate_up_scales, fn, torch.float16)
        self.down_qweight = _apply_preserve_buffer(self.down_qweight, fn, torch.int8)
        self.down_scales = _apply_preserve_buffer(self.down_scales, fn, torch.float16)
        return self

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = int(hidden_states.shape[0])
        top_k = int(top_k_index.shape[1])
        compute_dtype = hidden_states.dtype

        # Fast zero-sync batched path for single-token / micro-batch autoregressive decode
        if (
            num_tokens <= 4
            and self.hidden_dim % self.group_size == 0
            and self.intermediate_dim % self.group_size == 0
        ):
            flat_eids = top_k_index.reshape(-1)
            n_gu_g = self.hidden_dim // self.group_size
            w_gu = (
                self.gate_up_qweight[flat_eids].to(compute_dtype).view(-1, 2 * self.intermediate_dim, n_gu_g, self.group_size)
                * self.gate_up_scales[flat_eids].to(compute_dtype).unsqueeze(-1)
            ).reshape(-1, 2 * self.intermediate_dim, self.hidden_dim)
            x_exp = hidden_states.repeat_interleave(top_k, dim=0).unsqueeze(1)
            gu = torch.bmm(x_exp, w_gu.transpose(1, 2)).squeeze(1)
            gate, up = gu.chunk(2, dim=-1)
            act = (self.act_fn(gate) * up).unsqueeze(1)

            n_dn_g = self.intermediate_dim // self.group_size
            w_dn = (
                self.down_qweight[flat_eids].to(compute_dtype).view(-1, self.hidden_dim, n_dn_g, self.group_size)
                * self.down_scales[flat_eids].to(compute_dtype).unsqueeze(-1)
            ).reshape(-1, self.hidden_dim, self.intermediate_dim)
            dn = torch.bmm(act, w_dn.transpose(1, 2)).squeeze(1).view(num_tokens, top_k, self.hidden_dim)
            weighted = (dn.to(torch.float32) * top_k_weights.to(torch.float32).unsqueeze(-1)).sum(dim=1)
            return weighted.to(compute_dtype)

        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx_t in expert_hit:
            e_idx = int(expert_idx_t[0].item())
            if e_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e_idx])
            cur_x = hidden_states[token_idx]
            sc_gu = self.gate_up_scales[e_idx].to(compute_dtype).repeat_interleave(self.group_size, dim=-1)[:, : self.hidden_dim]
            w_gu = self.gate_up_qweight[e_idx].to(compute_dtype) * sc_gu
            gate, up = F.linear(cur_x, w_gu).chunk(2, dim=-1)
            act = self.act_fn(gate) * up
            sc_dn = self.down_scales[e_idx].to(compute_dtype).repeat_interleave(self.group_size, dim=-1)[:, : self.intermediate_dim]
            w_dn = self.down_qweight[e_idx].to(compute_dtype) * sc_dn
            cur_out = F.linear(act, w_dn)
            cur_out = cur_out * top_k_weights[token_idx, top_k_pos, None].to(cur_out.dtype)
            final_hidden_states.index_add_(0, token_idx, cur_out.to(final_hidden_states.dtype))

        return final_hidden_states

    def extra_repr(self) -> str:
        return (
            f"num_experts={self.num_experts}, hidden_dim={self.hidden_dim}, "
            f"intermediate_dim={self.intermediate_dim}, group_size={self.group_size}, "
            f"format=sym-int8-experts-v1"
        )


# ---------------------------------------------------------------------------
# CPU-Resident PLE Embedding Modules (Sharded Per-Row INT8 or Sharded BF16)
# ---------------------------------------------------------------------------


class SymInt8Embedding(nn.Module):
    """CPU-resident sharded per-row symmetric INT8 embedding table for Qwen4 PLE n-gram lookup.

    Splits the 160M-row table across `num_shards` contiguous int8 buffers (<= 4.1 GB each
    at num_shards=5) plus per-row `scales` [V] (float32 or float16), halving host RAM and
    checkpoint size (~19.7 GiB vs ~38.2 GiB BF16) while keeping every safetensors shard
    <= 4.5 GB and staying pinned on CPU across `.to("cuda")` calls.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        output_dtype: torch.dtype = torch.bfloat16,
        num_shards: int = 5,
        scales_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.num_shards = max(1, min(int(num_shards), self.num_embeddings))
        self.chunk_rows = (self.num_embeddings + self.num_shards - 1) // self.num_shards
        self._out_dtype = output_dtype
        self._scales_dtype = scales_dtype
        for s_idx in range(self.num_shards):
            r0 = s_idx * self.chunk_rows
            r1 = min(r0 + self.chunk_rows, self.num_embeddings)
            rows_i = max(r1 - r0, 0)
            self.register_buffer(f"weight_q_{s_idx}", torch.zeros((rows_i, self.embedding_dim), dtype=torch.int8))
        self.register_buffer("scales", torch.ones((self.num_embeddings,), dtype=self._scales_dtype))

    @classmethod
    def from_quantized_shards(
        cls,
        weight_q_shards: list[torch.Tensor],
        scales: torch.Tensor,
        output_dtype: torch.dtype = torch.bfloat16,
        scales_dtype: torch.dtype = torch.float32,
    ) -> "SymInt8Embedding":
        mod = cls.__new__(cls)
        nn.Module.__init__(mod)
        mod.num_shards = len(weight_q_shards)
        mod.num_embeddings = int(sum(int(t.shape[0]) for t in weight_q_shards))
        mod.embedding_dim = int(weight_q_shards[0].shape[1])
        mod.chunk_rows = int(weight_q_shards[0].shape[0])
        mod._out_dtype = output_dtype
        mod._scales_dtype = scales_dtype
        for s_idx, sh in enumerate(weight_q_shards):
            mod.register_buffer(f"weight_q_{s_idx}", sh.to(device="cpu", dtype=torch.int8).contiguous())
        mod.register_buffer("scales", scales.to(device="cpu", dtype=scales_dtype).contiguous())
        return mod

    @property
    def weight(self) -> torch.Tensor:
        """Expose underlying CPU/meta tensor so Qwen4MoeTextNGramEmbedding.forward reads `.weight.device`."""
        return getattr(self, "weight_q_0")

    def _apply(self, fn: Any, recurse: bool = True):
        if recurse:
            for module in self.children():
                module._apply(fn)
        probe = fn(torch.empty(0, dtype=self._out_dtype, device="cpu"))
        if probe.is_floating_point():
            self._out_dtype = probe.dtype
        for s_idx in range(self.num_shards):
            bname = f"weight_q_{s_idx}"
            setattr(self, bname, _apply_preserve_buffer(getattr(self, bname), fn, torch.int8, keep_on_cpu=True))
        self.scales = _apply_preserve_buffer(self.scales, fn, self._scales_dtype, keep_on_cpu=True)
        return self

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        w0 = getattr(self, "weight_q_0")
        idx = input_ids.to(w0.device)
        if self.num_shards == 1:
            q = F.embedding(idx, w0)
        else:
            flat_idx = idx.reshape(-1)
            q_flat = torch.empty((flat_idx.shape[0], self.embedding_dim), dtype=torch.int8, device=w0.device)
            shard_ids = torch.div(flat_idx, self.chunk_rows, rounding_mode="floor")
            local_ids = flat_idx - shard_ids * self.chunk_rows
            for s_idx in range(self.num_shards):
                mask = shard_ids == s_idx
                if bool(mask.any().item()):
                    q_flat[mask] = F.embedding(local_ids[mask], getattr(self, f"weight_q_{s_idx}"))
            q = q_flat.view(*idx.shape, self.embedding_dim)
        s = F.embedding(idx, self.scales.unsqueeze(-1))
        return (q.to(torch.float32) * s.to(torch.float32)).to(self._out_dtype)


class ShardedCpuResidentEmbedding(nn.Module):
    """Sharded BF16 CPU-resident embedding table keeping every safetensors shard <= 4.5 GB."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        output_dtype: torch.dtype = torch.bfloat16,
        num_shards: int = 10,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.num_shards = max(1, min(int(num_shards), self.num_embeddings))
        self.chunk_rows = (self.num_embeddings + self.num_shards - 1) // self.num_shards
        self._out_dtype = output_dtype
        for s_idx in range(self.num_shards):
            r0 = s_idx * self.chunk_rows
            r1 = min(r0 + self.chunk_rows, self.num_embeddings)
            rows_i = max(r1 - r0, 0)
            self.register_buffer(f"weight_bf16_{s_idx}", torch.zeros((rows_i, self.embedding_dim), dtype=torch.bfloat16))

    @classmethod
    def from_embedding(cls, old_emb: nn.Embedding, num_shards: int = 10) -> "ShardedCpuResidentEmbedding":
        w = old_emb.weight.data.detach().to(device="cpu", dtype=torch.bfloat16)
        n_rows, d_emb = int(w.shape[0]), int(w.shape[1])
        mod = cls.__new__(cls)
        nn.Module.__init__(mod)
        mod.num_embeddings = n_rows
        mod.embedding_dim = d_emb
        mod.num_shards = max(1, min(int(num_shards), n_rows))
        mod.chunk_rows = (n_rows + mod.num_shards - 1) // mod.num_shards
        mod._out_dtype = torch.bfloat16
        for s_idx in range(mod.num_shards):
            r0 = s_idx * mod.chunk_rows
            r1 = min(r0 + mod.chunk_rows, n_rows)
            mod.register_buffer(f"weight_bf16_{s_idx}", w[r0:r1].contiguous().clone())
        return mod

    @property
    def weight(self) -> torch.Tensor:
        return getattr(self, "weight_bf16_0")

    def _apply(self, fn: Any, recurse: bool = True):
        if recurse:
            for module in self.children():
                module._apply(fn)
        probe = fn(torch.empty(0, dtype=self._out_dtype, device="cpu"))
        if probe.is_floating_point():
            self._out_dtype = probe.dtype
        for s_idx in range(self.num_shards):
            bname = f"weight_bf16_{s_idx}"
            setattr(self, bname, _apply_preserve_buffer(getattr(self, bname), fn, torch.bfloat16, keep_on_cpu=True))
        return self

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        w0 = getattr(self, "weight_bf16_0")
        idx = input_ids.to(w0.device)
        if self.num_shards == 1:
            out = F.embedding(idx, w0)
        else:
            flat_idx = idx.reshape(-1)
            out_flat = torch.empty((flat_idx.shape[0], self.embedding_dim), dtype=w0.dtype, device=w0.device)
            shard_ids = torch.div(flat_idx, self.chunk_rows, rounding_mode="floor")
            local_ids = flat_idx - shard_ids * self.chunk_rows
            for s_idx in range(self.num_shards):
                mask = shard_ids == s_idx
                if bool(mask.any().item()):
                    out_flat[mask] = F.embedding(local_ids[mask], getattr(self, f"weight_bf16_{s_idx}"))
            out = out_flat.view(*idx.shape, self.embedding_dim)
        return out.to(self._out_dtype)


class CpuResidentEmbedding(nn.Embedding):
    """Standard BF16/FP embedding table that stays pinned on CPU across `.to("cuda")` calls."""

    def _apply(self, fn: Any, recurse: bool = True):
        if recurse:
            for module in self.children():
                module._apply(fn)
        if self.weight.is_meta:
            new_w = fn(self.weight.data)
            if new_w.device.type != "meta":
                new_w = torch.empty(self.weight.shape, dtype=new_w.dtype, device="cpu")
            self.weight = nn.Parameter(new_w, requires_grad=self.weight.requires_grad)
            return self
        probe = fn(torch.empty(0, dtype=self.weight.dtype, device="cpu"))
        if probe.is_meta:
            self.weight = nn.Parameter(
                torch.empty(self.weight.shape, dtype=probe.dtype, device="meta"),
                requires_grad=self.weight.requires_grad,
            )
        elif probe.dtype != self.weight.dtype or self.weight.device.type != "cpu":
            self.weight = nn.Parameter(
                self.weight.data.to(device="cpu", dtype=probe.dtype),
                requires_grad=self.weight.requires_grad,
            )
        return self


# ---------------------------------------------------------------------------
# Submodule Replacement Utility & AutoModel Wrapper
# ---------------------------------------------------------------------------


def _set_submodule_by_name(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def apply_fwht_int4_structure(model: nn.Module, qcfg: dict[str, Any]) -> None:
    """Replace configured experts, linears, and PLE embeddings with packed FWHT modules."""
    group_size = int(qcfg.get("group_size", 64))
    use_fwht = bool(qcfg.get("use_fwht", True))
    text_cfg = model.config.text_config
    layers = model.model.language_model.layers

    expert_layers = qcfg.get("quantized_expert_layers")
    if expert_layers is None:
        expert_layers = list(range(len(layers)))
    for li in expert_layers:
        layer = layers[int(li)]
        old_exp = layer.mlp.experts
        if not isinstance(old_exp, FwhtSymInt4Experts):
            layer.mlp.experts = FwhtSymInt4Experts(
                num_experts=int(text_cfg.num_experts),
                hidden_dim=int(text_cfg.hidden_size),
                intermediate_dim=int(text_cfg.moe_intermediate_size),
                hidden_act=str(text_cfg.hidden_act),
                group_size=group_size,
                use_fwht=use_fwht,
            )

    int8_expert_layers = qcfg.get("quantized_int8_expert_layers", [])
    for li in int8_expert_layers:
        layer = layers[int(li)]
        old_exp = layer.mlp.experts
        if not isinstance(old_exp, SymInt8Experts):
            layer.mlp.experts = SymInt8Experts(
                num_experts=int(text_cfg.num_experts),
                hidden_dim=int(text_cfg.hidden_size),
                intermediate_dim=int(text_cfg.moe_intermediate_size),
                hidden_act=str(text_cfg.hidden_act),
                group_size=group_size,
            )

    name_to_mod = dict(model.named_modules())
    for m_name in qcfg.get("quantized_linear_names", []):
        if m_name not in name_to_mod:
            continue
        old_lin = name_to_mod[m_name]
        if isinstance(old_lin, nn.Linear):
            new_lin = FwhtSymInt4Linear(
                in_features=int(old_lin.in_features),
                out_features=int(old_lin.out_features),
                group_size=group_size,
                bias=old_lin.bias is not None,
                use_fwht=use_fwht,
            )
            _set_submodule_by_name(model, m_name, new_lin)

    ple_mode = str(qcfg.get("ple_ngram_quant", "cpu_bf16"))
    ple_num_shards = int(qcfg.get("ple_num_shards", 5))
    ple_scales_dtype_str = str(qcfg.get("ple_scales_dtype", "float32"))
    ple_scales_dtype = torch.float16 if ple_scales_dtype_str == "float16" else torch.float32
    for mod in model.modules():
        if hasattr(mod, "ngram_embedding") and isinstance(mod.ngram_embedding, nn.Embedding):
            old_emb = mod.ngram_embedding
            if ple_mode == "sym_int8":
                mod.ngram_embedding = SymInt8Embedding(
                    num_embeddings=int(old_emb.num_embeddings),
                    embedding_dim=int(old_emb.embedding_dim),
                    output_dtype=torch.bfloat16,
                    num_shards=ple_num_shards,
                    scales_dtype=ple_scales_dtype,
                )
            elif ple_mode == "sharded_cpu_bf16":
                mod.ngram_embedding = ShardedCpuResidentEmbedding(
                    num_embeddings=int(old_emb.num_embeddings),
                    embedding_dim=int(old_emb.embedding_dim),
                    output_dtype=torch.bfloat16,
                    num_shards=ple_num_shards,
                )
            elif not isinstance(old_emb, CpuResidentEmbedding):
                new_emb = CpuResidentEmbedding(int(old_emb.num_embeddings), int(old_emb.embedding_dim))
                mod.ngram_embedding = new_emb


class Qwen4MoeFwhtForConditionalGeneration(Qwen4MoeForConditionalGeneration):
    """Qwen4-35B-A3B with online-FWHT packed 4-bit weights and CPU-pinned PLE table."""

    _no_placement_params = [
        "ple.ple_embedding.ngram_embedding.weight",
        "ple.ple_embedding.ngram_embedding.scales",
        *[f"ple.ple_embedding.ngram_embedding.weight_q_{i}" for i in range(5)],
        *[f"ple.ple_embedding.ngram_embedding.weight_bf16_{i}" for i in range(10)],
    ]

    def __init__(self, config: Qwen4MoeConfig) -> None:
        if Qwen4MoeForConditionalGeneration is nn.Module:
            raise ImportError(
                "Qwen4MoeForConditionalGeneration requires transformers >= 5.27.0. "
                "Please upgrade: pip install -U 'transformers>=5.27.0'"
            )
        super().__init__(config)
        qcfg = getattr(config, "fwht_int4_config", None)
        if isinstance(qcfg, dict):
            apply_fwht_int4_structure(self, qcfg)


__all__ = [
    "decompose_fwht_blocks",
    "fwht_pow2_exact",
    "fwht_blockwise",
    "FwhtSymInt4Linear",
    "FwhtSymInt4Experts",
    "SymInt8Experts",
    "SymInt8Embedding",
    "ShardedCpuResidentEmbedding",
    "CpuResidentEmbedding",
    "apply_fwht_int4_structure",
    "Qwen4MoeFwhtForConditionalGeneration",
]
