"""Exact-arithmetic verification of Muse Glimmer 1.5 architecture, M1 Max budgets, and Moissanite-Labs gauge commutators.

Follows Aletheia R4: zero bare assert statements, pure stdlib, deterministic across
`python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error`.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
import random
import struct
import sys


def fail(code: str, msg: str) -> None:
    sys.stderr.write(f"FAIL [{code}]: {msg}\n")
    raise SystemExit(1)


def check(cond: bool, code: str, msg: str) -> None:
    if not cond:
        fail(code, msg)


# ---------------------------------------------------------------------------
# 1. Exact Parameter & Tensor Census (from verified safetensors headers)
# ---------------------------------------------------------------------------

def exact_census() -> dict[str, object]:
    n_lm_layers = 52
    h_lm = 6656
    inter_lm = 19968
    q_dim = 32 * 128   # 4096
    kv_dim = 2 * 128   # 256
    vocab = 202048

    lm_embed = vocab * h_lm
    lm_head = vocab * h_lm

    per_layer_q = q_dim * h_lm
    per_layer_k = kv_dim * h_lm
    per_layer_v = kv_dim * h_lm
    per_layer_gate_attn = q_dim * h_lm
    per_layer_o = h_lm * q_dim
    per_layer_attn = per_layer_q + per_layer_k + per_layer_v + per_layer_gate_attn + per_layer_o

    per_layer_mlp = 3 * inter_lm * h_lm
    per_layer_norms = 4 * h_lm

    lm_attn_total = n_lm_layers * per_layer_attn
    lm_kv_proj_total = n_lm_layers * (per_layer_k + per_layer_v)
    lm_qgo_proj_total = n_lm_layers * (per_layer_q + per_layer_gate_attn + per_layer_o)
    lm_mlp_total = n_lm_layers * per_layer_mlp
    lm_norms_total = n_lm_layers * per_layer_norms + h_lm

    lm_total = lm_embed + lm_head + lm_attn_total + lm_mlp_total + lm_norms_total

    # Vision encoder (50 layers ViT-G/14) + adapter + projection
    n_vis_layers = 50
    h_vis = 1536
    inter_vis = 8960

    vis_per_layer_attn_w = 4 * h_vis * h_vis
    vis_per_layer_attn_b = 4 * h_vis
    vis_per_layer_mlp_w = 2 * inter_vis * h_vis
    vis_per_layer_mlp_b = inter_vis + h_vis
    vis_per_layer_norms = 4 * h_vis  # norm1 w/b, norm2 w/b

    vis_layers_w_total = n_vis_layers * (vis_per_layer_attn_w + vis_per_layer_mlp_w)
    vis_layers_small = n_vis_layers * (vis_per_layer_attn_b + vis_per_layer_mlp_b + vis_per_layer_norms)
    vis_ln_pre_post = 4 * h_vis
    vis_patch_embed = h_vis * 1176 + 1024 * h_vis
    vis_adapter = 4096 * 6144 + 4096 * 4096
    vis_proj = h_lm * 4096

    vis_total = vis_layers_w_total + vis_layers_small + vis_ln_pre_post + vis_patch_embed + vis_adapter + vis_proj
    grand_total = lm_total + vis_total

    # Exact tensor count check (matches model.safetensors.index.json: 1436)
    tensor_count = (
        1 + 1 + 1  # lm_head, embed_tokens, final norm
        + n_lm_layers * (8 + 4)  # 8 linears + 4 norms
        + 3  # vision_adapter.fc1/fc2, vision_projection
        + n_vis_layers * (6 * 2 + 2 * 2)  # 6 linears (w+b) + 2 norms (w+b)
        + 4 + 2  # ln_pre/ln_post (w+b), patch_embedder (2)
    )
    check(tensor_count == 1436, "TENSOR_COUNT", f"expected 1436, got {tensor_count}")

    # Verify exact grand_total matches upstream/precisit/sili-vertical (29,776,626,688)
    check(grand_total == 29_776_626_688, "GRAND_TOTAL", f"expected 29776626688, got {grand_total}")

    # Verify exact GCD across all quantized linear dims (418 LM + 300 vision + 3 adapter/proj)
    linear_dims = [
        h_lm, inter_lm, q_dim, kv_dim,
        h_vis, inter_vis, 4096, 6144,
    ]
    dim_gcd = linear_dims[0]
    for d in linear_dims[1:]:
        dim_gcd = math.gcd(dim_gcd, d)
    check(dim_gcd == 256, "DIM_GCD", f"expected gcd=256 across all LM & ViT linear dims, got {dim_gcd}")

    # Verify per-layer BF16 byte footprint for O(1-layer) streaming
    one_lm_layer_bf16_bytes = (per_layer_attn + per_layer_mlp + per_layer_norms) * 2
    full_bf16_bytes = grand_total * 2

    return {
        "tensor_count": tensor_count,
        "grand_total_params": grand_total,
        "lm_total_params": lm_total,
        "lm_embed_params": lm_embed,
        "lm_head_params": lm_head,
        "lm_attn_params": lm_attn_total,
        "lm_kv_proj_params": lm_kv_proj_total,
        "lm_qgo_proj_params": lm_qgo_proj_total,
        "lm_mlp_params": lm_mlp_total,
        "lm_norms_params": lm_norms_total,
        "vis_total_params": vis_total,
        "vis_layers_linear_params": vis_layers_w_total,
        "vis_adapter_proj_params": vis_adapter + vis_proj,
        "kv_proj_share_pct": float(Fraction(lm_kv_proj_total * 100, grand_total)),
        "mlp_share_pct": float(Fraction(lm_mlp_total * 100, grand_total)),
        "linear_dim_gcd": dim_gcd,
        "one_lm_layer_bf16_mib": float(Fraction(one_lm_layer_bf16_bytes, 1024 * 1024)),
        "full_bf16_gib": float(Fraction(full_bf16_bytes, 1024 ** 3)),
    }


# ---------------------------------------------------------------------------
# 2. Exact KV Cache & Tier Memory/Bandwidth Budgets (pure Fraction)
# ---------------------------------------------------------------------------

def exact_budgets(census: dict[str, object]) -> dict[str, object]:
    gib = 1024 ** 3
    mib = 1024 ** 2

    # Fixed 39-layer SWA-2048 cache in BF16/FP16:
    # 39 layers * 2048 tokens * 2 (K,V) * 2 kv_heads * 128 head_dim * 2 bytes
    swa_bytes = 39 * 2048 * 2 * 2 * 128 * 2
    check(swa_bytes == 78 * mib, "SWA_BYTES", f"expected exact 78 MiB, got {swa_bytes}")

    # 13 Global NoPE layers per token:
    # 13 layers * 2 (K,V) * 2 kv_heads * 128 head_dim = 6656 scalars/tok (coincidentally == h_lm!)
    global_scalars_per_tok = 13 * 2 * 2 * 128
    check(global_scalars_per_tok == 6656, "GLOBAL_KV_SCALARS", "mismatch")

    kv_modes = {
        "bf16": Fraction(16, 1),                # 2.0000 B/scalar -> 13.0 KiB/tok
        "q8_g64": Fraction(8, 1) + Fraction(32, 64),   # 8.5000 bpw (FP16 scale+bias / 64)
        "q4_1_g32": Fraction(4, 1) + Fraction(32, 32), # 5.0000 bpw (FP16 scale+min / 32)
        "siliquant_3b3b_had16": Fraction(49, 16),      # exact 3.0625 bpw (SiliGemma-3.0)
    }

    kv_table = {}
    for ctx in (4096, 32768, 131072, 262144, 524288, 1048576):
        row = {}
        for mode, bpw in kv_modes.items():
            global_bytes = Fraction(ctx * global_scalars_per_tok, 8) * bpw
            total_gib = (global_bytes + swa_bytes) / gib
            row[mode] = round(float(total_gib), 4)
        kv_table[str(ctx)] = row

    # Exact bitrates of candidate tiers on M1 Max 64 GiB (400 GB/s = 372.529 GiB/s)
    # Using exact byte sizes per tier:
    lm_embed = int(census["lm_embed_params"])
    lm_head = int(census["lm_head_params"])
    lm_kv = int(census["lm_kv_proj_params"])
    lm_qgo = int(census["lm_qgo_proj_params"])
    lm_mlp = int(census["lm_mlp_params"])
    lm_norms = int(census["lm_norms_params"])
    vis_lin = int(census["vis_layers_linear_params"])
    vis_rest = int(census["vis_total_params"]) - vis_lin

    # MLX affine overhead: bits + 32/gs (FP16 scale + FP16 bias per group_size)
    def mlx_bpw(bits: int, gs: int) -> Fraction:
        return Fraction(bits, 1) + Fraction(32, gs)

    # Tier definitions (exact Fraction bitrates):
    # Tier A (Peak Quality / Near-Lossless 64 GiB M1 Max Workhorse — MLX / Custom Online-FWHT):
    #   - LM norms: 16 bpw
    #   - k_proj, v_proj (all 52 layers): 16 bpw BF16 (0.60% params -> exact KV geometry!)
    #   - embed_tokens, lm_head: 8@64 (8.5 bpw) — preserves DFlash-2 shared embedding/lm_head parity!
    #   - q_proj, gate_proj, o_proj: 8@64 (8.5 bpw) on 13 Global NoPE + L0/L1/L50/L51 (17 layers), 6@64 (6.5 bpw) on remaining 35 local layers
    #   - MLP (gate, up, down): 6@64 (6.5 bpw) on L0/L1/L50/L51 + 13 Global layers (17 layers), 5@64 (5.5 bpw) on remaining 35 local layers
    #   - Vision linears: 8@64 (8.5 bpw), rest BF16
    qgo_per_layer = lm_qgo // 52
    mlp_per_layer = lm_mlp // 52

    tiers = {
        "Tier_1_Daily_MLX_Mixed_6_5bpw": {
            "lm_bits": (
                lm_norms * Fraction(16, 1)
                + lm_kv * Fraction(16, 1)
                + (lm_embed + lm_head) * mlx_bpw(8, 64)
                + (17 * qgo_per_layer) * mlx_bpw(8, 64)
                + (35 * qgo_per_layer) * mlx_bpw(6, 64)
                + (17 * mlp_per_layer) * mlx_bpw(6, 64)
                + (35 * mlp_per_layer) * mlx_bpw(5, 64)
            ),
            "vis_bits": vis_lin * mlx_bpw(8, 64) + vis_rest * Fraction(16, 1),
            "drafter_gib": Fraction(18, 10),  # 1.8 GiB 4-bit DFlash-2
        },
        "Tier_2_Reference_NearBF16_8_4bpw": {
            "lm_bits": (
                lm_norms * Fraction(16, 1)
                + lm_kv * Fraction(16, 1)
                + (lm_embed + lm_head) * mlx_bpw(8, 64)
                + lm_qgo * mlx_bpw(8, 64)
                + lm_mlp * mlx_bpw(8, 64)
            ),
            "vis_bits": vis_lin * mlx_bpw(8, 64) + vis_rest * Fraction(16, 1),
            "drafter_gib": Fraction(30, 10),  # ~3.0 GiB 8-bit DFlash-2
        },
        "Tier_3_Fast_4_5bpw_hA16BG128_or_QAD_INT4": {
            # Meta QAD INT4 exact gs=256 replicated to MLX gs=64 (4.5 bpw) or packed A_16 hA16BG128 (4.5018 bpw)
            "lm_bits": (
                lm_norms * Fraction(16, 1)
                + lm_kv * mlx_bpw(8, 64)
                + (lm_embed + lm_head) * mlx_bpw(6, 64)
                + (lm_qgo + lm_mlp) * Fraction(576, 128)  # 4.5000 bpw exact (560+16)/128
            ),
            "vis_bits": vis_lin * Fraction(6, 1) + vis_rest * Fraction(16, 1),  # mixed INT4/INT8 (~5.8-6 bpw)
            "drafter_gib": Fraction(18, 10),
        },
    }

    bw_gb_s = Fraction(400, 1)  # Apple M1 Max 400 GB/s nominal
    tier_summary = {}
    for name, spec in tiers.items():
        lm_bytes = spec["lm_bits"] / 8
        vis_bytes = spec["vis_bits"] / 8
        total_bytes = lm_bytes + vis_bytes
        lm_gib = lm_bytes / gib
        vis_gib = vis_bytes / gib
        total_gib = total_bytes / gib
        eff_bpw = (spec["lm_bits"] + spec["vis_bits"]) / int(census["grand_total_params"])
        # Raw decode bandwidth ceiling (GB/s / LM GB):
        lm_gb_decimal = lm_bytes / Fraction(10 ** 9, 1)
        ceil_tok_s = bw_gb_s / lm_gb_decimal
        real_80pct_tok_s = ceil_tok_s * Fraction(80, 100)
        dflash_2_1x_tok_s = real_80pct_tok_s * Fraction(21, 10)
        # Fit check inside 64 GiB unified RAM (with 128K Q8 KV = 0.94 GiB + 6 GiB OS/activations):
        peak_128k_gib = total_gib + spec["drafter_gib"] + Fraction(kv_table["131072"]["q8_g64"]).limit_denominator(10000) + Fraction(6, 1)
        check(peak_128k_gib < 54, "M1MAX_FIT", f"{name} exceeds 54 GiB wired budget: {float(peak_128k_gib)}")
        tier_summary[name] = {
            "lm_gib": round(float(lm_gib), 3),
            "vis_gib": round(float(vis_gib), 3),
            "total_weights_gib": round(float(total_gib), 3),
            "eff_bpw": round(float(eff_bpw), 4),
            "drafter_gib": float(spec["drafter_gib"]),
            "peak_ram_128k_q8kv_gib": round(float(peak_128k_gib), 2),
            "bw_ceiling_tok_s": round(float(ceil_tok_s), 2),
            "est_single_tok_s_80pct_bw": round(float(real_80pct_tok_s), 2),
            "est_dflash2_2_1x_tok_s": round(float(dflash_2_1x_tok_s), 2),
        }

    return {
        "swa_fixed_mib": 78,
        "global_kv_bytes_per_tok_bf16": global_scalars_per_tok * 2,
        "kv_total_gib_by_ctx": kv_table,
        "tiers": tier_summary,
    }


# ---------------------------------------------------------------------------
# 3. Exact Sloane Had.16.3 & Gauge Commutation / Obstruction Verifications
# ---------------------------------------------------------------------------

# Canonical Sloane Had.16.3 (class 3, |Aut| = 86,016) verbatim from Moissanite-Labs/siliquant
# Verified H^T H = 16 I and H H^T = 16 I over Z/Q.
SLOANE_HAD_16_3_STRINGS: tuple[str, ...] = (
    "++++++++++++++++",
    "+-+-+-+-+-+-+-+-",
    "++--++--++--++--",
    "+--++--++--++--+",
    "++++----++++----",
    "+-+--+-++-+--+-+",
    "++----++++----++",
    "+--+-++-+--+-++-",
    "++++++++--------",
    "+++-+------+-+++",
    "++-+---+--+-+++-",
    "++---++---+++--+",
    "+-++-+---+--+-++",
    "+-+---++-+-+++--",
    "+--++-+--++--+-+",
    "+---++-+-+++--+-",
)


def hadamard_sylvester_int(n: int) -> list[list[int]]:
    h = [[1]]
    cur = 1
    while cur < n:
        nh = [[0] * (2 * cur) for _ in range(2 * cur)]
        for i in range(cur):
            for j in range(cur):
                v = h[i][j]
                nh[i][j] = v
                nh[i][j + cur] = v
                nh[i + cur][j] = v
                nh[i + cur][j + cur] = -v
        h = nh
        cur *= 2
    return h


def build_sloane_had16_class3() -> list[list[int]]:
    """Return exact Moissanite-Labs/siliquant SLOANE_HAD_16_3_INT matrix."""
    return [[1 if ch == "+" else -1 for ch in row] for row in SLOANE_HAD_16_3_STRINGS]


def verify_orthogonal_int_q(mat: list[list[int]], scale: int) -> None:
    n = len(mat)
    for i in range(n):
        for j in range(n):
            dot = sum(mat[k][i] * mat[k][j] for k in range(n))
            expected = scale if i == j else 0
            check(dot == expected, "ORTH_INT_Q", f"H^T H[{i},{j}]={dot} != {expected}")


def kronecker_int(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    ra, ca = len(a), len(a[0])
    rb, cb = len(b), len(b[0])
    out = [[0] * (ca * cb) for _ in range(ra * rb)]
    for i in range(ra):
        for j in range(ca):
            aij = a[i][j]
            for r in range(rb):
                for c in range(cb):
                    out[i * rb + r][j * cb + c] = aij * b[r][c]
    return out


def bf16_round(v: float) -> float:
    u32 = struct.unpack("<I", struct.pack("<f", float(v)))[0]
    if (u32 & 0x7FFFFFFF) == 0:
        return 0.0
    lsb = (u32 >> 16) & 1
    bf_u32 = (u32 + 0x7FFF + lsb) & 0xFFFF0000
    return float(struct.unpack("<f", struct.pack("<I", bf_u32))[0])


def verify_muse_gauges() -> dict[str, object]:
    rng = random.Random(20261219)

    # 1) Exact orthogonality of H_8 kron H_16_non_sylvester (128x128) in pure integer arithmetic
    h16_alt = build_sloane_had16_class3()
    verify_orthogonal_int_q(h16_alt, 16)
    h8 = hadamard_sylvester_int(8)
    u128_int = kronecker_int(h8, h16_alt)
    verify_orthogonal_int_q(u128_int, 128)

    # Check spike flattening on 1-hot vector e_0 in R^128: crest ||e_0||_inf / rms(e_0) = sqrt(128) -> 1.0!
    inv_sqrt128 = 1.0 / math.sqrt(128.0)
    rot_e0 = [u128_int[i][0] * inv_sqrt128 for i in range(128)]
    rms_rot = math.sqrt(sum(v * v for v in rot_e0) / 128.0)
    crest_after = max(abs(v) for v in rot_e0) / rms_rot
    check(abs(crest_after - 1.0) < 1e-12, "CREST_FLATTEN", f"expected crest 1.0, got {crest_after}")

    # 2) MuseGlimmerTextCenteredRMSNorm (1 + weight) exact BF16-compensated folding + must-fail control
    d = 64
    x = [rng.gauss(0.0, 1.0) for _ in range(d)]
    w_norm = [bf16_round(rng.uniform(-0.4, 0.8)) for _ in range(d)]  # zero-centered weight!
    d_scale = [rng.uniform(0.4, 2.5) for _ in range(d)]

    def centered_rmsnorm(vec: list[float], wt: list[float], eps: float = 1e-5) -> list[float]:
        inv_r = 1.0 / math.sqrt(sum(v * v for v in vec) / len(vec) + eps)
        return [vec[j] * inv_r * (1.0 + wt[j]) for j in range(len(vec))]

    ref_norm = centered_rmsnorm(x, w_norm)

    # Correct zero-centered BF16-compensated folding:
    w_norm_new = []
    d_ex = []
    for j in range(d):
        g_eff = 1.0 + w_norm[j]
        tg_eff = bf16_round(g_eff / d_scale[j])
        wn_new = bf16_round(tg_eff - 1.0)
        w_norm_new.append(wn_new)
        d_ex.append(g_eff / (1.0 + wn_new))
    folded_out = [centered_rmsnorm(x, w_norm_new)[j] * d_ex[j] for j in range(d)]
    err_g1_centered = max(abs(folded_out[j] - ref_norm[j]) for j in range(d))
    check(err_g1_centered < 1e-12, "G1_CENTERED_EXACT", f"err={err_g1_centered}")

    # Must-fail control: naive non-centered folding (treating weight as gamma instead of 1+weight)
    w_naive = [bf16_round(w_norm[j] / d_scale[j]) for j in range(d)]
    d_naive = [w_norm[j] / w_naive[j] if abs(w_naive[j]) > 1e-12 else 1.0 for j in range(d)]
    naive_out = [centered_rmsnorm(x, w_naive)[j] * d_naive[j] for j in range(d)]
    err_g1_naive_must_fail = max(abs(naive_out[j] - ref_norm[j]) for j in range(d))
    check(err_g1_naive_must_fail > 0.2, "G1_NAIVE_MUST_FAIL", f"expected failure, got {err_g1_naive_must_fail}")

    # 3) Global NoPE Q<->K weightless qk_norm + O(128) exact invariance + RoPE & Diagonal must-fail controls
    hd = 128
    q_raw = [rng.gauss(0.0, 1.0) for _ in range(hd)]
    k_raw = [rng.gauss(0.0, 1.0) for _ in range(hd)]
    qk_scale = 3.87
    eps = 1e-5

    def qk_norm_weightless(vec: list[float]) -> list[float]:
        inv_r = 1.0 / math.sqrt(sum(v * v for v in vec) / len(vec) + eps)
        return [v * inv_r for v in vec]

    def apply_u128(vec: list[float]) -> list[float]:
        return [sum(u128_int[i][j] * vec[j] for j in range(128)) * inv_sqrt128 for i in range(128)]

    def apply_rope(vec: list[float], pos: float) -> list[float]:
        half = len(vec) // 2
        out = [0.0] * len(vec)
        for j in range(half):
            theta = pos / (500000.0 ** (2.0 * j / len(vec)))
            c, s = math.cos(theta), math.sin(theta)
            out[j] = vec[j] * c - vec[j + half] * s
            out[j + half] = vec[j] * s + vec[j + half] * c
        return out

    # 3a) Global NoPE exact invariance under U = H_8 kron Had16
    qn_ref = [v * qk_scale for v in qk_norm_weightless(q_raw)]
    kn_ref = qk_norm_weightless(k_raw)
    score_nope_ref = sum(qn_ref[j] * kn_ref[j] for j in range(hd))

    qn_rot = [v * qk_scale for v in qk_norm_weightless(apply_u128(q_raw))]
    kn_rot = qk_norm_weightless(apply_u128(k_raw))
    score_nope_rot = sum(qn_rot[j] * kn_rot[j] for j in range(hd))
    err_nope_u128 = abs(score_nope_rot - score_nope_ref)
    check(err_nope_u128 < 1e-12, "G2_NOPE_U128_EXACT", f"err={err_nope_u128}")

    # 3b) Must-fail control: diagonal D_q / D_q^-1 breaks under weightless qk_norm!
    dq = [rng.uniform(0.3, 3.0) for _ in range(hd)]
    qn_diag = [v * qk_scale for v in qk_norm_weightless([q_raw[j] * dq[j] for j in range(hd)])]
    kn_diag = qk_norm_weightless([k_raw[j] / dq[j] for j in range(hd)])
    err_qknorm_diag_must_fail = abs(sum(qn_diag[j] * kn_diag[j] for j in range(hd)) - score_nope_ref)
    check(err_qknorm_diag_must_fail > 0.1, "G2_DIAG_MUST_FAIL", f"err={err_qknorm_diag_must_fail}")

    # 3c) Must-fail control: U_128 breaks on Local RoPE layers (pos_q != pos_k)
    q_rope_ref = apply_rope(qn_ref, 137.0)
    k_rope_ref = apply_rope(kn_ref, 19.0)
    score_rope_ref = sum(q_rope_ref[j] * k_rope_ref[j] for j in range(hd))
    q_rope_u = apply_rope(qn_rot, 137.0)
    k_rope_u = apply_rope(kn_rot, 19.0)
    err_rope_u128_must_fail = abs(sum(q_rope_u[j] * k_rope_u[j] for j in range(hd)) - score_rope_ref)
    check(err_rope_u128_must_fail > 0.1, "G2_ROPE_U128_MUST_FAIL", f"err={err_rope_u128_must_fail}")

    # 3d) Positive test: SO(2)^64 pair rotations commute with BOTH qk_norm AND RoPE!
    angles = [rng.uniform(-math.pi, math.pi) for _ in range(hd // 2)]
    def apply_so2_pairs(vec: list[float]) -> list[float]:
        half = len(vec) // 2
        out = [0.0] * len(vec)
        for j in range(half):
            c, s = math.cos(angles[j]), math.sin(angles[j])
            out[j] = vec[j] * c - vec[j + half] * s
            out[j + half] = vec[j] * s + vec[j + half] * c
        return out
    q_so2 = apply_rope([v * qk_scale for v in qk_norm_weightless(apply_so2_pairs(q_raw))], 137.0)
    k_so2 = apply_rope(qk_norm_weightless(apply_so2_pairs(k_raw)), 19.0)
    err_rope_so2 = abs(sum(q_so2[j] * k_so2[j] for j in range(hd)) - score_rope_ref)
    check(err_rope_so2 < 1e-12, "G2_ROPE_SO2_EXACT", f"err={err_rope_so2}")

    # 4) G3 Gated Attention (sigmoid(gate) * attn_out) commutator tests
    # Test dimension 16 (representative slice of 4096 = 32 * 128)
    m = 16
    attn_out = [rng.gauss(0.0, 1.0) for _ in range(m)]
    gate_sig = [1.0 / (1.0 + math.exp(-rng.gauss(0.0, 1.5))) for _ in range(m)]
    w_o = [[rng.gauss(0.0, 0.3) for _ in range(m)] for _ in range(m)]

    def mv(mat: list[list[float]], vec: list[float]) -> list[float]:
        return [sum(row[j] * vec[j] for j in range(len(vec))) for row in mat]

    ref_o = mv(w_o, [attn_out[j] * gate_sig[j] for j in range(m)])

    # 4a) Diagonal D_v commutes exactly with sigmoid(gate)
    dv = [rng.uniform(0.4, 2.5) for _ in range(m)]
    w_o_dv = [[w_o[i][j] / dv[j] for j in range(m)] for i in range(m)]
    out_dv = mv(w_o_dv, [(attn_out[j] * dv[j]) * gate_sig[j] for j in range(m)])
    err_g3_dv = max(abs(out_dv[i] - ref_o[i]) for i in range(m))
    check(err_g3_dv < 1e-12, "G3_DV_EXACT", f"err={err_g3_dv}")

    # 4b) Must-fail control: non-diagonal orthogonal U (Had16) folded across sigmoid(gate) FAILS!
    inv4 = 0.25
    def apply_h16(vec: list[float]) -> list[float]:
        return [sum(h16_alt[i][j] * vec[j] for j in range(16)) * inv4 for i in range(16)]
    # Fold W_o' = W_o @ U^T, V' = U @ V -> attn_out' = U @ attn_out
    w_o_u = [[sum(w_o[i][k] * h16_alt[j][k] for k in range(16)) * inv4 for j in range(16)] for i in range(16)]
    attn_u = apply_h16(attn_out)
    out_u_bad = mv(w_o_u, [attn_u[j] * gate_sig[j] for j in range(16)])
    err_g3_orth_must_fail = max(abs(out_u_bad[i] - ref_o[i]) for i in range(16))
    check(err_g3_orth_must_fail > 0.1, "G3_ORTH_MUST_FAIL", f"err={err_g3_orth_must_fail}")

    # 4c) Online-FWHT AFTER sigmoid(gate) is exact!
    gated_rot = apply_h16([attn_out[j] * gate_sig[j] for j in range(16)])
    out_online_fwht = mv(w_o_u, gated_rot)
    err_g3_online = max(abs(out_online_fwht[i] - ref_o[i]) for i in range(16))
    check(err_g3_online < 1e-12, "G3_ONLINE_FWHT_EXACT", f"err={err_g3_online}")

    # 5) G4 SwiGLU MLP exact D_mlp and post-SwiGLU Online-FWHT
    g_val = [rng.gauss(0.0, 1.0) for _ in range(16)]
    u_val = [rng.gauss(0.0, 1.0) for _ in range(16)]
    def silu(z: float) -> float:
        return z / (1.0 + math.exp(-z))
    act_ref = [silu(g_val[j]) * u_val[j] for j in range(16)]
    ref_mlp = mv(w_o, act_ref)
    d_mlp = [rng.uniform(0.4, 2.5) for _ in range(16)]
    w_down_d = [[w_o[i][j] / d_mlp[j] for j in range(16)] for i in range(16)]
    out_mlp_d = mv(w_down_d, [silu(g_val[j]) * (u_val[j] * d_mlp[j]) for j in range(16)])
    err_g4_dmlp = max(abs(out_mlp_d[i] - ref_mlp[i]) for i in range(16))
    check(err_g4_dmlp < 1e-12, "G4_DMLP_EXACT", f"err={err_g4_dmlp}")

    return {
        "h16_alt_orthogonal_q": True,
        "u128_orthogonal_q": True,
        "u128_spike_crest_after": round(crest_after, 12),
        "g1_centered_bf16_fold_err": err_g1_centered,
        "g1_naive_noncentered_must_fail_err": round(err_g1_naive_must_fail, 6),
        "g2_global_nope_u128_err": err_nope_u128,
        "g2_qknorm_diag_must_fail_err": round(err_qknorm_diag_must_fail, 6),
        "g2_local_rope_u128_must_fail_err": round(err_rope_u128_must_fail, 6),
        "g2_local_rope_so2_err": err_rope_so2,
        "g3_gated_attn_dv_err": err_g3_dv,
        "g3_gated_attn_orth_must_fail_err": round(err_g3_orth_must_fail, 6),
        "g3_post_gate_online_fwht_err": err_g3_online,
        "g4_swiglu_dmlp_err": err_g4_dmlp,
    }


def main() -> None:
    census = exact_census()
    budgets = exact_budgets(census)
    gauges = verify_muse_gauges()
    payload = {
        "status": "PASS",
        "census": census,
        "budgets": budgets,
        "gauges": gauges,
    }
    encoded = json.dumps(payload, indent=2, sort_keys=True)
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    print(encoded)
    print(f"PAYLOAD_SHA256={digest}")


if __name__ == "__main__":
    main()
