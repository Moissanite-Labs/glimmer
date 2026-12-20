# Strategy, Plan, and Guide: Quantizing Muse Glimmer 1.5 on This M1 Max (64 GiB) with Moissanite-Labs Methods

This document is the strategy, phased execution plan, and hands-on runbook for building the highest-quality local quantized versions of Meta's Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B`) on this Apple M1 Max laptop. It pairs the verified architecture of Muse Glimmer 1.5 with the proven quantization, gauge, lattice, and verification methods from [Moissanite-Labs](https://github.com/Moissanite-Labs). Every parameter count, byte budget, bandwidth ceiling, and algebraic commutation claim below is checked by a standalone pure-Python script (`verify_muse_glimmer_15_plan.py`) across all three isolated Python modes (`-I -B`, `-I -O -B`, and `-I -B -W error`, SHA-256 `c643726f2b5fcd7cf1e0abd8836b2466b689e77b0f43f719f28ed500513a24ed`).

## 1. The Strategic Call for This M1 Max

A 64 GiB Apple M1 Max changes the quantization objective compared to the 8 GiB NVIDIA Ampere (`sm_86`) laptops that shaped earlier Moissanite-Labs releases such as `silimuse-30b-v2` (2.125 bpw `D4`, text-only, min SQNR 9.84 dB). On 64 GiB unified memory, compressing a 30B model down to 2 bits throws away accuracy that the hardware does not force you to give up.

The bottleneck on this machine is memory bandwidth (400 GB/s nominal, 32 GPU cores, Metal 4), not VRAM starvation. Because the M1 Max lacks native INT8 and FP4 matrix cores (unlike Apple M5+ Neural Accelerators or NVIDIA Blackwell `sm_120`), every quantized linear layer dequantizes weights into FP16 or FP32 Metal registers and multiplies against FP16/BF16 activations (`W*A16`). Weight bytes read per token govern single-token speed, while Meta's companion DFlash-2 speculative drafter (~2.8B parameters, 5 layers, 1.8 GiB at 4-bit) multiplies decode throughput by roughly 2.0x to 2.3x with exact greedy output.

| Target Tier | Purpose on This M1 Max | LM + Vision Weights | Eff. bpw | Peak RAM (128K Q8 KV + Drafter + OS) | Single-Tok Est. (80% BW) | DFlash-2 Est. (2.1x) | Runtime Path |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Tier 1 (Primary Daily Driver)** | Near-BF16 coding, vision, and long-context agent work | `20.60 + 1.97 = 22.57 GiB` | `6.5100` | `31.31 GiB` | `14.5 tok/s` | `30.4 tok/s` | Stock `mlx-vlm` (Glimmer 1.5 branch), then custom Metal Online-FWHT |
| **Tier 2 (Reference & Local Teacher)** | Local `Q8` evaluation teacher and peak-accuracy runs | `27.72 + 1.97 = 29.69 GiB` | `8.5636` | `39.62 GiB` | `10.8 tok/s` | `22.6 tok/s` | Stock `mlx-vlm` (`8@64` + BF16 `k,v` + 8-bit drafter) |
| **Tier 3A (Immediate Speed Floor)** | Fast baseline preserving Meta's QAD 4-bit grid losslessly | `15.30 + 1.43 = 16.73 GiB` | `4.8266` | `25.47 GiB` | `19.5 tok/s` | `40.9 tok/s` | Local `llama.cpp` (`build 11146`) or lossless MLX import |
| **Tier 3B (Frontier Custom Track)** | Moissanite-Labs `4.5 bpw` lattice (`hA16BG128`) or Online-FWHT + `TubeGuard` | `15.30 + 1.43 = 16.73 GiB` | `4.50–4.83` | `25.47 GiB` (`46.4 GiB` w/ Tier 2 escalation) | `19.5 tok/s` | `40.9 tok/s` | Custom `mx.fast.metal_kernel` + `Hone-X 24B` escalation |

Evidence labels for the table above: weight sizes, effective bitrates, and KV sizes are **exact** (computed in `fractions.Fraction` from verified safetensors shapes). Speed columns are **projected** roofline figures at 80% of 400 GB/s nominal M1 Max bandwidth and 2.1x DFlash-2 acceptance (anchored to measured M5 Max and M6 `mlx-vlm` ratios of 2.09x to 2.30x). Live M1 Max `tok/s` must be measured in Phase 1 and Phase 2.

## 2. Verified Hardware Baseline on This Host

Live inspection of this machine confirmed the exact starting environment before any downloads or builds:

| Resource | Measured Value on This Machine | Operational Impact |
| :--- | :--- | :--- |
| SoC and GPU | Apple M1 Max, 10 CPU cores, 32 GPU cores, Metal 4 | Bandwidth-bound `W*A16` Metal execution. No native INT8 or NVFP4 matrix hardware. |
| Unified Memory | `64 GiB` (`68,719,476,736 B`), `iogpu.wired_limit_mb = 0` (macOS default ~48 GiB wired ceiling) | Full `55.46 GiB` BF16 model cannot load in RAM at once without freezing macOS (observed on this host on 2026-11-25). All quantization must stream one layer at a time. |
| Storage | `1.0 TiB` free on `/` (`3.6 TiB` volume) | Easily holds the `55.46 GiB` BF16 checkpoint, `5.5 GiB` BF16 drafter, `16 GiB` QAD-INT4 checkpoint, and all quantized outputs simultaneously. |
| OS and Compilers | macOS `27.2.1` (`26B131`), AppleClang `21.0.0`, CMake, `uv`, `hf` CLI `2.4.0` | Ready for isolated `uv` MLX environments and native ARM64 C/Metal builds. |
| Preinstalled `llama.cpp` | `/opt/homebrew/bin/llama-cli` `0.5.0` (`build 11146`, commit `7fe450e19`) | `libllama.dylib` already compiles in `src/models/muse-glimmer.cpp` and `src/models/dflash.cpp` (`--spec-type draft-dflash`). Hybrid SWA KV flags require building the open hybrid-SWA branch. |
| Local Moissanite-Labs Workspaces | `~/Work/siliquant-27b-1e`, `~/Work/siliquant-a16-port`, `~/Work/siliquant-hamming` | Existing M1 Max `hA16BG128` / `hEBG128` streaming GGUF harness is already proven on this host at 27B scale. |

## 3. Muse Glimmer 1.5 Architecture Census and Five Algebraic Traps

Every linear dimension and forward-pass operator below was verified directly from the safetensors headers of [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), [meta-models/Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4), and upstream [modeling_muse_glimmer.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py).

### Exact Parameter Census (1,436 Tensors, 29,776,626,688 Parameters)

| Subsystem | Tensor Count | Parameter Count | Share | BF16 Size | Quantization Implication |
| :--- | ---: | ---: | ---: | ---: | :--- |
| LM Dense MLPs (`52 x {gate,up,down}`) | `156` | `20,733,493,248` | `69.63%` | `38.62 GiB` | Main compression target (`5@64`/`6@64` in Tier 1, `4.5 bpw` + Online-FWHT in Tier 3). |
| LM Attention `q, gate, o` (`52 x 3`) | `156` | `4,253,024,256` | `14.28%` | `7.92 GiB` | Keep `8@64` on 13 Global NoPE + L0/L1/L50/L51 layers, `6@64` on 35 local layers. |
| LM Attention `k, v` (`52 x 2`, 2 KV heads) | `104` | `177,209,344` | `0.60%` | `0.33 GiB` | **Always pin to BF16.** Protecting all 104 KV projections costs only `338 MiB` total. |
| LM `embed_tokens` + `lm_head` (untied) | `2` | `2,689,662,976` | `9.03%` | `5.01 GiB` | Shared by DFlash-2. Pin to `8@64` (Tier 1/2) or `6@64` (Tier 3) to keep draft acceptance high. |
| LM Norms (`52 x 4 + 1`) | `209` | `1,391,104` | `0.005%` | `2.65 MiB` | Always exact BF16/FP32. |
| Vision Tower (50-layer ViT-G/14) + Adapter/Proj | `809` | `1,921,845,760` | `6.45%` | `3.58 GiB` | Keep all 300 vision layer linears at `8@64` (`1.97 GiB` total with BF16 adapter/proj/norms). |
| **Grand Total** | **`1,436`** | **`29,776,626,688`** | **`100.00%`** | **`55.46 GiB`** | One LM layer is **`923.05 MiB`** in BF16. All 721 quantized linear dims have **`gcd = 256`**. |

Because every quantized linear weight dimension across both the language model (`6656, 19968, 4096, 256`) and the vision tower (`1536, 8960, 6144, 4096`) is an exact multiple of `256`, every Moissanite-Labs block layout tiles with **zero padding**: Block-16 (`A_16`, `Sloane Had.16.3`), Block-32 (`MXFP8`, `Q4_1`, `Q8_0`), Block-64 (`MLX`, `H_64`, `E8_H64`), Block-128 (`hA16BG128`, `H_128`), and Block-256 (`Q4_K`, `fractional_q4`).

### Exact KV-Cache Geometry Across Context Lengths

Muse Glimmer 1.5 uses a repeating `[Local, Local, Local, Global]` pattern: 39 local sliding-window layers (`window = 2048`, RoPE `theta = 500,000`) and 13 global full-attention layers (`3, 7, 11, ..., 51`, NoPE `rope_theta = 0`), with only 2 KV heads (`head_dim = 128`, GQA 16:1). The 39 local layers cap at **exactly `78.00 MiB`** in BF16 regardless of context length. Only the 13 global layers grow (`13,312 bytes/token` in BF16).

| Context Length | BF16 Global + BF16 SWA | Q8 (`8@64`) Global + BF16 SWA | Q4 (`Q4_1 g32`) Global + BF16 SWA | SiliQuant `3bK/3bV` (`H_8 kron Had.16.3`, `3.0625 bpw`) + BF16 SWA |
| ---: | ---: | ---: | ---: | ---: |
| `4,096` | `0.13 GiB` | `0.10 GiB` | `0.09 GiB` | `0.09 GiB` |
| `32,768` | `0.48 GiB` | `0.29 GiB` | `0.20 GiB` | `0.15 GiB` |
| `131,072` (128K) | `1.70 GiB` | `0.94 GiB` | `0.58 GiB` | `0.39 GiB` |
| `262,144` (256K) | `3.33 GiB` | `1.80 GiB` | `1.09 GiB` | `0.70 GiB` |
| `524,288` (512K) | `6.58 GiB` | `3.53 GiB` | `2.11 GiB` | `1.32 GiB` |
| `1,048,576` (1M) | `13.08 GiB` | `6.98 GiB` | `4.14 GiB` | `2.56 GiB` |

### Five Verified Algebraic Traps and Commutation Rules

Reading `modeling_muse_glimmer.py` and checking every gauge in `verify_muse_glimmer_15_plan.py` exposed five architecture-specific rules that standard quantizers miss:

| Algebraic Operation | Muse Glimmer 1.5 Mechanism | Verified Exactness / Failure | Verdict |
| :--- | :--- | :--- | :--- |
| **1. Zero-centered `G1` RMSNorm folding** (`siliquant/codecs/gauges.py`) | Decoder norms (`input`, `post_attn`, `pre_ffn`, `post_ffn`) compute `x * (1 + weight)`. Final `model.language_model.norm` computes `x * weight`. | Zero-centered BF16 fold `d_ex = (1+w)/(1+w_new)` gives `4.44e-16` err. Naive non-centered fold fails (`2.45` err). | **USE (adapted for `1 + w` on decoder layers, raw `w` on final norm)** |
| **2. Global NoPE `G2` Orthogonal Key/Query Gauge** (`H_8 kron Had.16.3`) | `qk_norm` has `with_scale=False` (weightless RMSNorm, `O(128)` invariant). The 13 global layers have `rope_theta = 0` (NoPE). | Folding `U = H_8 kron Had.16.3` into `q_proj` and `k_proj` is exact (`7.11e-15` err) at **zero runtime cost** and flattens 1-hot key spike crest from `11.31` to `1.0`. | **USE ON ALL 13 GLOBAL LAYERS (zero-cost KV protection)** |
| **3. Diagonal `G2` `Q <-> K` Scaling & Local RoPE `U_128`** | Weightless `qk_norm` normalizes `Q` and `K` separately. Local layers apply half-split RoPE. | Diagonal `D_q` breaks `qk_norm` (`30.75` err). Full `U_128` breaks RoPE (`73.70` err). Only `SO(2)^64` pair rotations commute on local layers (`1.07e-14` err). | **FORBID `D_q` EVERYWHERE; FORBID `U_128` ON 39 LOCAL LAYERS** |
| **4. Gated Attention `G3` (`self_attn.gate_proj`, `[4096, 6656]`)** | `o_proj` takes `sigmoid(gate_proj(x)) * attn_out`, an elementwise full-channel gate. | Non-diagonal orthogonal `V <-> O` folding fails (`1.07` err). GQA-broadcast diagonal `D_v` (`1.11e-16` err) and post-gate **Online-FWHT** (`2.22e-16` err) are exact. | **USE `D_v` AND POST-GATE ONLINE-FWHT; FORBID FOLDED `V <-> O` ORTHOGONAL** |
| **5. Residual Basis Lock & QAD Re-Rounding Guard** | DFlash-2 reads un-rotated residual hidden states at layers `[1, 13, 25, 37, 49]` and shares `embed_tokens` (without `embed_norm`) plus `lm_head`. | Baking `embed_norm` or rotating the residual stream breaks DFlash-2. Re-quantizing Meta's QAD `gs=256` INT4 weights at `gs=64` or `gs=32` costs `+3.1%` to `+3.7%` PPL. | **KEEP RESIDUAL BASIS UNROTATED; BUILD `>= 5 bpw` FROM BF16 ONLY** |

## 4. Moissanite-Labs Innovation Matrix: What Ships vs. What Stays Out

Moissanite-Labs maintains a strict rule from `siliquant` and Aletheia: never stack an unverified or falsified technique into a checkpoint. The table below maps every relevant method from the organization to its exact role in this plan.

### Techniques Included in the Muse Glimmer 1.5 M1 Max Plan

1. **Zero-Centered `G1` BF16 Folding + `D_v` / `D_mlp` Equalization (`Moissanite-Labs/siliquant`, `siliquant/codecs/gauges.py`):** Smooths activation outliers into weights with exact BF16 compensation before rounding, adding zero inference overhead and remaining 100% compatible with stock `mlx-vlm` and `llama.cpp`.
2. **Zero-Cost Global NoPE `H_8 kron Had.16.3` Key/Query Rotation (`siliquant/codecs/sloane_had16.py` + `kv-cache-kbias-had16-v720-showdown`):** Applies Moissanite-Labs' non-Sylvester minimax block-16 Hadamard matrix (`|Aut| = 86,016`, exact `-3/7` subset separation, `+9.64 dB` adversarial Walsh resilience over plain `H_128`) folded into `q_proj` and `k_proj` on layers `3, 7, ..., 51`. Because `qk_norm` is weightless and those layers are NoPE, both `Q` and `K` enter the rotated basis automatically at zero runtime cost, protecting quantized 128K–1M global K-cache with stock runtimes.
3. **Pure-$\mathbb{Q}$ Pareto-Lagrangian Bit Allocation with Critical-Layer Pinning (`siliquant/codecs/pareto_bpw.py` + `SiliGoedel-V3.3` Selective Token-Mixing):** Computes the exact lower convex hull of per-tensor rate-distortion curves in `fractions.Fraction` and allocates bits across all 418 LM and 303 Vision linears while hard-pinning `k_proj`/`v_proj` (BF16), `embed_tokens`/`lm_head` (`8@64`), `L0/L1/L50/L51` cliff layers, and `vision_tower` (`8@64`).
4. **Online-FWHT (`G=64`) + Hessian-Damped `PC-WSC + DRQ` (`Moissanite-Labs/pc-wsc` + `SiliQwen-4 v3` & `SiliGemma-4-26B-A4B`):** Rotates incoming activations online with a Fast Walsh-Hadamard Transform (a fast orthogonal shuffle using only additions and subtractions, with zero stored rotation parameters), eliminating the `0.0226` KLD BF16 fold-back tax measured in `SiliQwen-4 v3`. Weights are then rounded in the rotated basis using activation-Hessian-weighted MSE clipping plus 2 rounds of Discrete Ridge Quantization (DRQ, which iteratively nudges rounded weights to cancel quantization error along high-variance activation directions). Per `wilkinson-tubeguard-unification` H1, use damping `a = 0.01` on well-conditioned layers and apply the Wilkinson tube floor `a_c = max(0, eps_H * lambda_1 - lambda_min)` only when a layer's Cholesky pivot threatens instability (such as Layer 0).
5. **`hA16BG128:b560s16` Extended Hamming Lattice Ball Quantization (`siliquant` M1 Max 27B Sweep):** Rounds 128 weights jointly onto the 16D Construction-A Extended Hamming lattice `A_16` (`560` code bits + `16`-bit scale = `4.5018 bpw`) with quarter-power column importance preconditioning. Already proven on this exact M1 Max at 27B scale (`Gemma-3-27B-it`) to cut WikiText KL by `42.40%` versus `Q4_K_M` while avoiding the half-integer $E_8$ coset MLP collapse.
6. **Hybrid SWA / `3bK/3bV` KV Compression (`Moissanite-Labs/siligemma`):** Keeps the 39 SWA layers in `78 MiB` BF16 and compresses the 13 global layers to `Q8` (stock `mlx-vlm`) or `3.0625 bpw` (`H_8 kron Had.16.3`, custom Metal) for 512K–1M context runs.
7. **Wilkinson `TubeGuard` / `Hone-X 24B` Zero-Float Logit-Margin Controller (`siliquant/studies/siligoedel_v33_joint1b46_honex`):** A 24-byte integer-only controller that monitors the gap between the top two logits at each decode step (`AUROC 0.92–0.95` on token flips, zero peeking at reference logits). On 64 GiB M1 Max, it unlocks an optional **Dual-Tier Local Escalation** mode: serve Tier 3B (`16.7 GiB`) at `~40 tok/s` and escalate only the `5%` lowest-margin coding or tool-call steps to resident Tier 2 (`29.7 GiB`), fitting both models together inside `~46.4 GiB` of unified memory.

### Techniques Explicitly Excluded (Falsified or Non-Applicable)

| Excluded Technique | Source Finding in Moissanite-Labs | Reason for Exclusion on Muse Glimmer 1.5 |
| :--- | :--- | :--- |
| `WT-NREM` pre-quant smoothing and default baked `REM(0.15)` | `gemma4-26b-a4b-usws-rem-pcwsc` (`STUDY.md`) | Falsified: inflated disjoint KLD by `+109.1%` at 3-bit and raised adversarial hidden amplification by `+31%`. |
| Weight-folded `FWHT -> BF16` (`(W Q) Q^T -> BF16`) | `ahrazzle/SiliQwen-4-35B-A3B-v3-OnlineFWHT-4bit` | Incurs a `0.0226` KLD fold-back tax. Keep `Q` online in a Metal kernel (Track 1B/3B) or omit FWHT on stock kernels (Track 1A). |
| Unrotated `E_8` half-integer coset with diagonal preconditioning | `ahrazzle/Gemma-3-27B-it-Siliquant-hA16BG128-b560s16-4.5bpw` | Coupled with diagonal importance scaling to collapse heavy-tailed MLP gates at 27B scale. Use `A_16` (`hA16BG128`) instead. |
| Global per-layer `a_l^*` damping on every layer | `wilkinson-tubeguard-unification` H1 verdict (`FALSIFIED`) | Over-damps well-conditioned layers on global mean hMSE (`a = 0.01` beats it). Use `a_c` only as a Cholesky cliff guard. |
| `0-bpw` Linear-RoPE `k_bias` separation | `kv-cache-kbias-had16-v720-showdown` | No-op here: Muse Glimmer 1.5 sets `attention_bias = false` and has zero `k_proj.bias` tensors. |
| `ZO-BOLT` zero-label QA self-distillation | `kv-cache-kbias-had16-v720-showdown` Part 4 (`FALSIFIED`) | Regressed held-out ARC-Easy (`-0.42 pp`, `p = 0.859`). |
| `sili-vertical` `sm_86` CUDA / `AVX-512` `D4` `2.125 bpw` kernels | `siliquant/notes/landscape-review-3-2026-12-07.md` | x86/CUDA-only binaries, and 2.125 bpw throws away precision needlessly on a 64 GiB M1 Max. |

## 5. Phased Execution Plan and Aletheia Preregistration Gates

Every stage below enforces Aletheia's Ring-0 discipline: preregister metrics and kill gates before reading evaluation data, enforce zero overlap between calibration and held-out splits (`cal_eval_overlap = 0`), and verify every final artifact in a fresh cold subprocess.

### Phase 0: Environment, Memory Safety, and Ring-0 Preregistration (1 to 2 Hours)

1. **Create an isolated `uv` environment** (`~/.venv-muse-glimmer`) with Apple Silicon `mlx`, `mlx-vlm` from its open Muse Glimmer 1.5 pull request (installed in Step 1 below), `safetensors`, `numpy`, and editable `Moissanite-Labs/siliquant` (`pip install --no-build-isolation --no-deps -e`).
2. **Pin the upstream commits and freeze the datasets** in a preregistered JSON manifest (`prereg_muse_glimmer_15_m1max.json`) committed before any quantization run:
   - Calibration set (disjoint): 16 WikiText-2 validation passages, 16 Python code files, 16 multi-turn tool-calling traces, and 16 synthetic OCR/chart calibration images (`cal_eval_overlap = 0`).
   - Held-out Ring-0 eval set: 32,768 WikiText-2 test tokens, 8,192 held-out Python tokens, 12 deterministic reasoning/tool-call prompts, 4 deterministic ViT-G/14 image probes (text, layout, chart, wide aspect), 64K and 128K needle-in-a-haystack prompts, and a DFlash-2 greedy prefix-match check.
3. **Configure safe M1 Max wired GPU memory ceiling** only for serving/evaluation (`sudo sysctl iogpu.wired_limit_mb=53248`, leaving `12 GiB` free for macOS so the UI never freezes). Keep quantization strictly under `8 GiB` peak RAM via `O(1-layer)` safetensors streaming.

### Phase 1: Download, Immediate Local Baseline, and `Q8` Reference Teacher (2 to 3 Hours)

1. **Download official artifacts** using `hf download` into `~/Work/models/muse-glimmer-1.5/`:
   - `meta-models/Muse-Glimmer-1.5-30B` (`55.46 GiB`, BF16 source of truth for Tiers 1, 2, and 3B).
   - `meta-models/Muse-Glimmer-1.5-30B-assistant` (`5.5 GiB`, BF16 DFlash-2 drafter).
   - `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`17.4 + 1.9 GiB`, immediate local `llama.cpp` baseline).
   - `meta-models/Muse-Glimmer-1.5-30B-INT4` + `-INT4-assistant` (`16.0 + 1.8 GiB`, exact QAD-INT4 baseline for Tier 3A).
2. **Run the immediate `llama.cpp` baseline** using the preinstalled `/opt/homebrew/bin/llama-server` (`build 11146`) with DFlash-2 and `mmproj` to record baseline M1 Max `pp512`, `tg128`, DFlash-2 acceptance rate, and vision smoke checks. Optionally build `llama.cpp` from [hybrid-SWA KV support](https://github.com/ggml-org/llama.cpp/pull/35154) to enable `-ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16`.
3. **Stream-build Tier 2 (`SiliMuse-1.5-MLX-Ref-8.5bpw`)** directly from the BF16 shards (`O(1-layer)` streaming, `< 8 GiB` RAM): `8@64` MLX affine on all LM `q, gate, o, mlp, embed, lm_head` and vision linears, BF16 on all 104 `k_proj`/`v_proj` tensors and all norms/projectors, plus `8@64` DFlash-2 drafter. Record its held-out logits and NLL as the **local M1 Max `Q8` reference anchor** (following the exact `Q8_0` local-anchor stratum protocol from the 27B M1 Max sweep).
4. **Optional exact BF16 teacher KLD anchor (requires explicit approval):** Because full BF16 (`55.46 GiB`) cannot evaluate cleanly on 64 GiB, exact BF16 teacher KL verification on held-out 32K tokens can be run as a ~30-minute cloud `h200` job (`hf jobs run --flavor h200`). Obtain owner sign-off before running any paid cloud job.

### Phase 2: Build Tier 1 (`SiliMuse-1.5-MLX-Pareto-6.5bpw`) with Moissanite-Labs Gauges, Pareto BPW, and DRQ (4 to 6 Hours)

Execute all four steps in a single `O(1-layer)` streaming pass over the 12 BF16 shards (`peak RAM < 8 GiB`):

1. **Streaming Activation and Hessian Collection (`O(1-layer)`):** Run the frozen calibration batch through `embed_tokens` and stream one decoder layer at a time off disk (each layer is `923.05 MiB` in BF16). For each linear module, accumulate the input activation diagonal second moment `diag(X^T X / N)` and full block-wise Gram matrix `H = X^T X / N` (needed for DRQ and `G1`/`D_v`/`D_mlp` equalization), then discard the layer weights before loading layer `i + 1`.
2. **Apply Exact Zero-Drift Pre-Quantization Gauges (With Live Parity Gate):**
   - **Zero-centered `G1` RMSNorm folding:** For all 52 layers, fold `input_layernorm` (`1 + weight`) into `{q, k, v, gate}` and `pre_feedforward_layernorm` (`1 + weight`) into `{mlp.gate, mlp.up}` using `d_j = clamp(((E[x_j^2] + 1e-8) / (E[W_{:,j}^2] + 1e-8))^0.25, 0.1, 10.0)` and exact BF16 compensation `w_new = bf16(bf16((1 + w)/d) - 1)`, `d_ex = (1 + w)/(1 + w_new)`. Do NOT fold `model.language_model.norm` into `lm_head` if DFlash-2 reads unscaled `lm_head` directly, or verify exact DFlash-2 parity before folding the final norm.
   - **Zero-cost Global NoPE `G2` (`H_8 kron Had.16.3`):** On the 13 global layers (`i in {3, 7, 11, ..., 51}`), left-multiply `q_proj` rows by `(I_32 kron U^T)` and `k_proj` rows by `(I_2 kron U^T)` where `U = (1/sqrt(128)) * (H_8 kron Had.16.3)`. Never touch the 39 local RoPE layers with `U`.
   - **Diagonal `D_v` (`V <-> O`) and `D_mlp` (`up <-> down`):** Equalize channel norms across `v_proj` (repeated 16x across Q heads) into `o_proj`, and across `mlp.up_proj` into `mlp.down_proj`.
   - **Mandatory Parity Gate (Gate A):** Verify single-layer FP32 output difference before and after all gauges on Layer 0 (local) and Layer 3 (global). Halt immediately if `max_abs_diff > 1e-4` in FP32 or `> 2e-2` in BF16.
3. **Pure-$\mathbb{Q}$ Pareto-Lagrangian Per-Tensor Bit Allocation (`siliquant/codecs/pareto_bpw.py`):** Measure per-tensor Hessian-weighted distortion `tr((W - Q(W)) H (W - Q(W))^T)` across candidate MLX arms (`4@64`, `5@64`, `6@64`, `8@64`, `mxfp8@32`, `bf16`) for every matrix. Feed exact rational fractions into `prune_pareto_frontier_q` and $\lambda$-bisection with fail-closed hard pins:
   - `self_attn.k_proj`, `self_attn.v_proj` (all 52 layers): pinned `BF16` (`0.33 GiB` total).
   - `embed_tokens`, `lm_head`: pinned `8@64` (protects logit head and DFlash-2).
   - `L0, L1, L50, L51` attention `q, gate, o` and all 13 global layers' `q, gate, o`: minimum `8@64` (protects first/last cliffs and 1M global attention).
   - All 300 vision tower linears: pinned `8@64`; `vision_adapter`, `vision_projection`, `patch_embedder`, and all norms/biases: pinned `BF16`.
   - Target total budget: `6.50 bpw` (`~22.5 GiB` total weights).
4. **Hessian-Weighted MSE Clipping + 2-Round DRQ Packing:** For every matrix assigned `< 8` bits, solve damped Hessian rounding (`a = 0.01` default; elevate to Wilkinson cliff floor `a_c` only if Cholesky fails or `cond(H) > 1e8`), run 2 rounds of coordinate-wise Discrete Ridge Quantization (accepting each round strictly iff held-out calibration `tr(dW H dW^T)` decreases), and pack directly into sharded MLX `.safetensors` (`<= 4.5 GiB/shard`) alongside `SHA256SUMS`, `config.json`, `LICENSE`, and `USAGE_POLICY.md`. Pair with `4@64` DFlash-2 drafter (losslessly imported from `Muse-Glimmer-1.5-30B-INT4-assistant` by replicating `gs=256` scales across `gs=64` sub-blocks).

### Phase 3: Frontier Moissanite-Labs Metal Upgrades (Optional Track 1B and Tier 3B, 2 to 4 Days)

Once Tier 1 (stock `mlx-vlm`) and Tier 2 (local `Q8` reference) pass all Phase 4 gates, three targeted Apple Silicon upgrades unlock the deeper Moissanite-Labs quantization stack on this Mac:

1. **Upgrade A: Fused Metal `WHT_64` Kernel for Zero-Fold-Back Online-FWHT (`mx.fast.metal_kernel`):** Write a ~60-line Metal SIMDgroup shader performing a 6-stage in-register butterfly (`simd_shuffle_xor` over 2 half-warps of 32 lanes in threadgroup memory, `O(6)` adds/subs per element) fused before `mx.quantized_matmul` on `mlp.gate_proj`, `mlp.up_proj`, `mlp.down_proj`, and post-gate `self_attn.o_proj`. Pre-rotate the corresponding weight columns by `H_64` before `PC-WSC + DRQ` quantization. Expected gain (anchored to `SiliQwen-4 v3` and `SiliGemma-4-26B-A4B`): `11%` to `18%` lower KL divergence at `4.5–5.0 bpw` with zero BF16 fold-back tax.
2. **Upgrade B: `hA16BG128:b560s16` (`A_16` Lattice) 4.5 bpw Track:** Extend `~/Work/siliquant-27b-1e/experiments/model-output-gemma-ball-2026-11-23/run.py` to include `attn_gate` (`self_attn.gate_proj`) alongside the 7 standard linear kinds, run the streaming `hA16BG128:b560s16` sweep on Muse Glimmer 1.5 against the local `Q8` GGUF teacher, and port `shape/hampack.c` to an ARM64 NEON / Metal `A_16` Wagner decoder so `4.5018 bpw` runs packed instead of dequantized F16.
3. **Upgrade C: `3bK/3bV` Global KV Metal Kernel + `Hone-X 24B` Dual-Tier Escalation:** Because Phase 2 already folded `H_8 kron Had.16.3` into the 13 global layers' `q_proj` and `k_proj`, adding a 3-bit (`3.0625 bpw`) global KV pack/unpack shader cuts 1M-context KV from `6.98 GiB` (`Q8`) to `2.56 GiB`. Separately, wiring `honex_24b_ctrl.py` between Tier 3B (`16.7 GiB`, `~40 tok/s`) and resident Tier 2 (`29.7 GiB`) enables `5%` zero-float causal escalation on low-margin coding/tool-call steps inside `~46.4 GiB` total RAM.

### Phase 4: Cold-Subprocess Verification and Hard Publish Gates

Every candidate checkpoint must pass a fresh cold subprocess verification (`0` lingering tensors from the build step) before daily use or any Hugging Face push:

| Gate | Metric | Pass Threshold (Tier 1 `6.5 bpw`) | Pass Threshold (Tier 3B `4.5 bpw`) | Kill Rule |
| :--- | :--- | :--- | :--- | :--- |
| **G0: Integrity** | `SHA256SUMS`, cold reload, `0` meta tensors, `0` NaN/Inf | `100%` exact | `100%` exact | Hard stop |
| **G1: Distribution Fidelity** | Held-out 32K WikiText-2 KL vs local Tier 2 `Q8` (and BF16 if cloud-run) | `<= 0.0055` | `<= 0.0150` (must beat QAD-INT4 `0.0559` and `Q4_K_M` `0.0184`) | `NO-PUBLISH` |
| **G2: Top-1 Agreement** | Held-out 32K WikiText-2 + 8K Python same top-1 token | `>= 97.0%` | `>= 94.5%` | `NO-PUBLISH` |
| **G3: Multimodal Vision** | 4 deterministic ViT-G/14 probes (OCR, layout, chart, wide aspect) | `4 / 4` exact | `4 / 4` exact | `NO-PUBLISH` |
| **G4: Long-Context Needle** | 64K and 128K retrieval under `Q8` global KV (`78 MiB` BF16 SWA) | `100%` pass | `100%` pass | `NO-PUBLISH` |
| **G5: DFlash-2 Parity** | Greedy prefix match (`temp=0`) plain vs DFlash-2 + speedup `>= 1.8x` | Exact match up to BF16 tie | Exact match up to BF16 tie | Fix shared basis |
| **G6: Telemetry Honesty** | Tag all M1 Max speed/power logs `UNCONTROLLED_LAPTOP_NOT_CLAIMED` | Present in receipt | Present in receipt | Required before upload |

## 6. Hands-On Execution Guide (Copy-Pasteable Commands)

### Step 1: Prepare Environment, Directories, and Safe Wired Memory

```bash
# 1. Create workspace and isolated Python venv for MLX + siliquant
mkdir -p ~/Work/muse-glimmer-15/{models,quant,eval,receipts}
cd ~/Work/muse-glimmer-15

uv venv ~/.venv-muse-glimmer --python 3.12
source ~/.venv-muse-glimmer/bin/activate

# 2. Install MLX, mlx-vlm (Muse Glimmer 1.5 + DFlash-2 branch), safetensors, and siliquant
uv pip install -U mlx safetensors numpy torch transformers huggingface_hub
uv pip install "git+https://github.com/Neywa-Labs/mlx-vlm.git@refs/pull/3022/head"

git clone https://github.com/Moissanite-Labs/siliquant.git ~/Work/muse-glimmer-15/siliquant
python3 -m pip install --no-build-isolation --no-deps -e ~/Work/muse-glimmer-15/siliquant
(cd ~/Work/muse-glimmer-15/siliquant && make test-3mode)

# 3. Raise macOS wired Metal GPU limit to 52 GiB (leaves 12 GiB for macOS; resets on reboot)
sudo sysctl iogpu.wired_limit_mb=53248
```

### Step 2: Download Official Weights and Run Immediate Baseline

```bash
# Download BF16 weights (55.46 GiB) + BF16 drafter (5.5 GiB) + official GGUF baseline (19.3 GiB)
hf download meta-models/Muse-Glimmer-1.5-30B --local-dir ~/Work/muse-glimmer-15/models/bf16
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --local-dir ~/Work/muse-glimmer-15/models/assistant-bf16
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF --local-dir ~/Work/muse-glimmer-15/models/gguf-official
hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant --local-dir ~/Work/muse-glimmer-15/models/assistant-int4

# Immediate smoke test using preinstalled llama-server (build 11146, native muse-glimmer + dflash)
llama-server \
  -m ~/Work/muse-glimmer-15/models/gguf-official/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --mmproj ~/Work/muse-glimmer-15/models/gguf-official/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  --image-max-tokens 4096 \
  --model-draft ~/Work/muse-glimmer-15/models/gguf-official/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --spec-type draft-dflash --spec-draft-n-max 15 \
  -ngld 999 -ngl 999 -fa on -c 32768 --port 8080
```

### Step 3: Lossless `O(1-layer)` Exact Gauge and Packing Skeleton

Below is the exact core logic for the two Muse-Glimmer-1.5-specific Moissanite-Labs transforms (zero-centered `G1` BF16-compensated folding and zero-cost Global NoPE `H_8 kron Had.16.3` folding) so you can drop them straight into your streaming packer over `safetensors.safe_open`:

```python
import math
import numpy as np
import torch
from siliquant.codecs.sloane_had16 import SLOANE_HAD_16_3_INT

GLOBAL_NOPE_LAYERS = frozenset(range(3, 52, 4))  # 13 layers: 3, 7, ..., 51


def build_u128_had16_3() -> torch.Tensor:
    """Exact 128x128 orthogonal matrix (H_8 kron Sloane Had.16.3) / sqrt(128)."""
    h8 = torch.tensor([[1.0]], dtype=torch.float64)
    for _ in range(3):
        h8 = torch.cat([torch.cat([h8, h8], 1), torch.cat([h8, -h8], 1)], 0)
    h16 = torch.tensor(SLOANE_HAD_16_3_INT, dtype=torch.float64)
    u = torch.kron(h8, h16) / math.sqrt(128.0)
    err = (u.T @ u - torch.eye(128, dtype=torch.float64)).abs().max().item()
    if err > 1e-12:
        raise RuntimeError(f"U128 orthogonality check failed: {err}")
    return u


def apply_zero_centered_g1_fold(
    norm_weight_bf16: torch.Tensor,
    proj_weights: list[torch.Tensor],
    act_x2: torch.Tensor,
    eps: float = 1e-8,
    clamp_min: float = 0.1,
    clamp_max: float = 10.0,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Exact BF16-compensated G1 folding for MuseGlimmerTextCenteredRMSNorm (1 + weight)."""
    w_norm = norm_weight_bf16.to(torch.float64)
    w_col_sq = sum(w.to(torch.float64).pow(2).mean(dim=0) for w in proj_weights) / len(proj_weights)
    d = ((act_x2.to(torch.float64).clamp_min(0.0) + eps) / (w_col_sq + eps)).pow(0.25)
    d = d.clamp(clamp_min, clamp_max)

    gamma_eff = 1.0 + w_norm
    mask = gamma_eff.abs() >= 1e-4
    tg_eff = (gamma_eff / d).to(torch.bfloat16).to(torch.float64)
    w_new = (tg_eff - 1.0).to(torch.bfloat16)
    gamma_new_eff = 1.0 + w_new.to(torch.float64)

    valid = mask & (gamma_new_eff.abs() >= 1e-6)
    w_final = torch.where(valid, w_new, norm_weight_bf16)
    d_ex = torch.where(valid, gamma_eff / gamma_new_eff, torch.ones_like(gamma_eff))

    folded = [(w.to(torch.float64) * d_ex.unsqueeze(0)).to(torch.bfloat16) for w in proj_weights]
    return w_final, folded


def apply_global_nope_u128_gauge(
    layer_idx: int,
    wq_bf16: torch.Tensor,
    wk_bf16: torch.Tensor,
    u128: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-runtime-cost O(128) key/query gauge for the 13 Global NoPE layers only."""
    if layer_idx not in GLOBAL_NOPE_LAYERS:
        return wq_bf16, wk_bf16
    ut = u128.T  # [128, 128]
    # wq: [32*128, 6656] -> [32, 128, 6656]; wk: [2*128, 6656] -> [2, 128, 6656]
    wq_rot = torch.einsum("ij,hjk->hik", ut, wq_bf16.to(torch.float64).view(32, 128, -1))
    wk_rot = torch.einsum("ij,hjk->hik", ut, wk_bf16.to(torch.float64).view(2, 128, -1))
    return wq_rot.reshape_as(wq_bf16).to(torch.bfloat16), wk_rot.reshape_as(wk_bf16).to(torch.bfloat16)
```

### Step 4: Serve Tier 1 on M1 Max with DFlash-2 and Q8 Global KV

```bash
source ~/.venv-muse-glimmer/bin/activate

# Daily coding / agentic run with DFlash-2 speculative decoding + Q8 global KV (78 MiB BF16 SWA)
python3 -m mlx_vlm.generate \
  --model ~/Work/muse-glimmer-15/quant/SiliMuse-1.5-MLX-Pareto-6.5bpw \
  --draft-model ~/Work/muse-glimmer-15/quant/SiliMuse-1.5-assistant-MLX-4bit \
  --kv-bits 8 --kv-group-size 64 \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  --max-tokens 1024 \
  --prompt "Implement a zero-copy ring buffer in C11 with explicit overflow guards."

# Cold-subprocess verification check (run in a fresh shell after freeing build RAM)
python3 -I -B verify_muse_glimmer_15_plan.py
python3 -I -O -B verify_muse_glimmer_15_plan.py
python3 -I -B -W error verify_muse_glimmer_15_plan.py
(cd ~/Work/muse-glimmer-15/quant/SiliMuse-1.5-MLX-Pareto-6.5bpw && shasum -a 256 -c SHA256SUMS)
```

### Step 5: Recommended Sequence of First Actions

1. Run Step 1 and Step 2 to benchmark Meta's official `Q4_K` GGUF + DFlash-2 on this M1 Max and lock the local speed and quality floor.
2. Build Tier 2 (`8.56 bpw` MLX Reference) via `O(1-layer)` streaming so you have an in-house local reference teacher that fits cleanly inside 64 GiB.
3. Run Phase 2 (`G1` zero-centered folding, Global NoPE `H_8 kron Had.16.3`, `D_v`/`D_mlp` equalization, pure-$\mathbb{Q}$ Pareto-Lagrangian allocation, and 2-round damped `PC-WSC + DRQ`) to produce Tier 1 (`6.51 bpw`) and verify all Phase 4 gates in a cold subprocess.
4. Once Tier 1 passes Gate G0 through Gate G6, decide whether to invest in Phase 3 Upgrade A (fused Metal `WHT_64` for `4.5–5.0 bpw` Online-FWHT) and Upgrade C (`Hone-X 24B` dual-tier escalation).
