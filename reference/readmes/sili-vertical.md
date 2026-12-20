# `sili-vertical`

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](./LICENSE) [![Showcase](https://img.shields.io/badge/showcase-GitHub%20Pages-ff3fd0.svg)](https://moissanite-labs.github.io/sili-vertical/)

---

Quantised inference on an `8 GiB` consumer GPU rarely fails on the arithmetic alone; it fails across the seams between layers — an archive reader that trusts unvalidated offsets, kernels that spill registers into local memory, a host runtime blind to page-cache faults and thermal throttling, and control logic whose stability invariants live only in prose. `sili-vertical` collapses those boundaries into a single Apache-2.0 vertical stack spanning four verified layers:

1. **Zero-copy C11 AVX2/FMA and Ampere CUDA (`sm_86`) kernels** ([`csrc/`](./csrc/)) — fail-closed `.slqw v4` and backward-compatible `.slqw v5` memory-mapped archive I/O alongside `26` `sm_86` CUDA kernels (`17` core `.slqw v4` inference/pack kernels, `1` thermal-soak utility kernel `k_soak_fma`, and `8` universal `.slqw v5` adapter kernels `A1..A4`, every kernel compiled at `<= 48` registers with `0 B` stack/spill and `LDL=0 / STL=0` verified via `cuobjdump --dump-sass`) and matching C11 CPU reference implementations verified under ASan + UBSan (`-fno-sanitize-recover=all`).
2. **End-to-end `.slqw v4` transformer runtime and `.slqw v5` universal packer** ([`src/sili_vertical/`](./src/sili_vertical/)) — full `Qwen4-35B-A3B` forward and greedy decode (`Slqw4NativeRuntime`, supporting `.slqw v4` and `.slqw v5` `qwen4_moe` archives), universal `.slqw v5` header/routing inspection (`Slqw5ArchiveLoader`), an `A3-MLA + LatentMoE + Mamba-2` adapter for `soketlabs/EKA-1` ([`eka1_adapter.py`](./src/sili_vertical/eka1_adapter.py)), and a self-contained PEP 723 streaming safetensors-to-`.slqw v5` GPU packer and Stage-2 verification runner ([`v5_hf_packer.py`](./src/sili_vertical/v5_hf_packer.py)).
3. **Pure-`Init` Lean `4.36.0` causal endocrine controller** ([`lean/`](./lean/)) — `18/18` theorems carrying literal `[]` axioms (`0` `Mathlib`, `0` external dependencies, `0` `sorry`, `0` floats; certified with `lake build` and `leanchecker --fresh`) paired with branchless C11 and Python proprioceptive homeostatic control ([`center2_runtime.py`](./src/sili_vertical/center2_runtime.py)) and a clean-room Tensor-Tile Interaction Combinator scheduler ([`tensor_tile_ic.py`](./src/sili_vertical/tensor_tile_ic.py)).
4. **Canonical 3-Pass Laptop-8GB Telemetry Harnesses** ([`bench/`](./bench/)) — root-free cold-cache (`POSIX_FADV_DONTNEED`), warm page-cache, and thermally-soaked (`< 85 C`) measurement harnesses capturing OS fault counters, RSS, VRAM peaks, and live NVML telemetry without hiding cold-start penalties.

> **Scope & Hardware Disclosure:** The 3-pass `Qwen4-35B-A3B` throughput table below was measured directly on an RTX 3080 Laptop (`8 GiB`) GPU running a real `14.67 GiB` `.slqw v4` archive; in that recorded run, Center-2 async prefetch scaled on live `majflt` counters, and live NVML thermal/power feedback was wired directly into `Slqw4NativeRuntime.generate_greedy` afterwards. Full end-to-end transformer decoding currently targets `.slqw v4` and `.slqw v5` `qwen4_moe` archives; the universal `.slqw v5` container, `A1..A4` C11/CUDA adapters, and streaming packer provide verified container loading, kernel parity, and Stage-2 dequantisation SQNR verification across dense, MoE, and SSM-hybrid families, while full-model live GPU decoding across non-`Qwen4` `.slqw v5` architectures and `K=1` LoRA recovery on newly packed `.slqw v5` archives remain separate downstream evaluation runs.

---

## Live RTX 3080 Laptop (`8 GiB`) 3-Pass Telemetry (`Qwen4-35B-A3B`)

Measured on a real `14.67 GiB` (`15,750,568,344 B`) `.slqw v4` archive (`siliqwen4_b2.slqw`, SHA-256 `94ee72a88fee96c6acc78d8b9915fb4783a2f9e20012de7c7f1735f2e0b97f27`) with a `K=1` LoRA recovery sidecar (`80` targets), `packed_q5` KV cache (`5,845 B/tok` steady-state across `10` QSA layers; `5,922.46 B/tok` at `past_len=65` including the partial 4-token Block-4 indexer tail), `184/256` VRAM-resident hot MoE experts plus `72/256` file-backed CPU-cold experts overlapped via AVX2+OpenMP (row-level OpenMP inside each expert GEMV), Center-2 `Tonic+Phasic-D3` async `MADV_WILLNEED` prefetching, and an `8192`-row tiled CUDA `lm_head` (`max_new_tokens=32`, greedy `temp=0`, `34`-token prompt):

> **NVML Laptop Energy Disclaimer:** Energy readings on laptop GPUs are not guaranteed to be consistent across runs because thermal state, ambient temperature, fan curves, and dynamic OEM power limits vary outside software control.

| Pass | `majflt` | `minflt` | `VmRSS (MiB)` | `Peak VRAM (GiB)` | `SM MHz` | `Mem MHz` | `Power (W)` | `Temp (C)` | `Throttle` | `TTFT (ms)` | `Decode tok/s` | vs `0.15 tok/s` Py Baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Pass 1 — Cold (`POSIX_FADV_DONTNEED`) | 161,236 | 98,258 | 2,287.9 | 6.9890 | 1,506.7 | 6,001.0 | 42.87 | 68 (max 68) | `0x404` | 2,933.43 | **10.806** | **72.04x** |
| Pass 2 — Warm Page-Cache, Cool GPU | 0 | 3,377 | 2,288.2 | 6.9890 | 1,656.9 | 6,001.0 | 63.37 | 70 (max 70) | `0x404` | 1,352.33 | **11.278** | **75.19x** |
| Pass 3 — Thermally Soaked (`10.0s`, `< 85 C`) | 0 | 2,274 | 2,288.3 | 6.9890 | 1,687.3 | 6,001.0 | 70.44 | 76 (max 78) | `0x404` | 1,339.36 | **11.952** | **79.68x** |

- **3-Pass Determinism:** `100%` exact tokens and bit-exact FP32 logit SHA-256 across all `32` decode steps (`Cold == Warm == Soaked`).
- **Bottleneck Regime:** `FILE_BACKED_WARMUP` — a `2.17x` cold TTFT penalty (`161,236` major faults on Pass 1 dropping to `0` on Passes 2 and 3), while dynamic laptop power boost ramped `42.9 W -> 63.4 W -> 70.4 W` without triggering thermal shutdown (`< 85 C`).
- **Memory & Teardown:** Peak PyTorch VRAM `6.9890 GiB` (reserved `7.002 GiB`), `VmRSS` `2.23 GiB` (down from `9.50 GiB` in the pure-Python baseline), and `torch.cuda.memory_allocated() == 0 B` post-teardown (`207 MiB` in-process CUDA driver context prior to exit; `2 MiB` post-exit via `nvidia-smi`).
- **Hot/Cold MoE Split:** `68.80%` GPU hot hit rate (`14,311` hot hits / `6,489` cold mmap fetches), with Center-2 issuing `8,656` `MADV_WILLNEED` prefetch hints (`3,448.88 MiB`).
- **Sample Output (`32` greedy tokens):**
  `<think>The user asks about the D4 lattice as an effective 4-dimensional vector quantizer for neural network weights. Let me think carefully.\n\nD4 lattice`

---

## Repository Structure

```text
sili-vertical/
├── LICENSE                                  # Apache-2.0
├── Makefile                                 # C11/CUDA sm_86 build, ASan+UBSan test-cpu, sass-audit
├── README.md                                # Architecture, telemetry & verification guide
├── csrc/
│   ├── sili_vertical.h                      # C11/CUDA ABI, .slqw v4/v5 header & codec constants
│   ├── slqw_mmap.c                          # Fail-closed O_NOFOLLOW mmap reader & CRC-32 verifier
│   ├── quant_kernels.c                      # AVX2/FMA+OpenMP CPU kernels (v4 core + v5 A1..A4)
│   ├── quant_kernels.cu                     # 26 zero-spill Ampere sm_86 CUDA kernels (<=48 regs)
│   └── test_sili_vertical.c                 # C11 ASan+UBSan kernel, container & negative-control harness
├── lean/
│   ├── lean-toolchain                       # leanprover/lean4:v4.36.0
│   ├── lakefile.toml                        # Zero external dependencies
│   ├── lake-manifest.json                   # "packages": []
│   ├── CausalEndocrineGate.lean             # 18/18 literal []-axiom theorems
│   └── VerifyAxioms.lean                    # Unified #print axioms check
├── src/sili_vertical/
│   ├── codecs_ref.py                        # Pure-Python reference codecs & exact bit-packing
│   ├── eka1_adapter.py                      # EKA-1 A3-MLA + LatentMoE + Mamba-2 adapter & oracle
│   ├── native_bridge.py                     # Fail-closed ctypes ABI bridge to libsili_vertical.so
│   ├── slqw4_native_runtime.py              # End-to-end .slqw v4/v5 Qwen4 runtime & v5 loader
│   ├── center2_runtime.py                   # Live OS/NVML telemetry & Center-2 homeostatic controller
│   ├── tensor_tile_ic.py                    # Deterministic Tensor-Tile Interaction Combinator compiler
│   └── v5_hf_packer.py                      # PEP 723 streaming safetensors -> .slqw v5 packer & verifier
├── bench/
│   ├── bench_cold_warm_laptop.py            # Micro-kernel & synthetic 3-pass cold/warm/soaked harness
│   └── bench_e2e_slqw4_3pass.py             # Live .slqw v4 archive 3-pass harness w/ streaming SHA-256
└── tests/
    ├── test_sili_vertical.py                # Deterministic -I parity, v4/v5 & negative-control suite
    └── test_eka1_adapter.py                 # EKA-1 9,910-tensor schema, MLA/LatentMoE & fail-closed suite
```

---

## Architecture

### 1. Native C11 AVX2/FMA & Ampere CUDA (`sm_86`) Kernels (`csrc/`)

- **`slqw_mmap.c`:** Fail-closed `.slqw v4` and backward-compatible `.slqw v5` memory-mapped container reader (`O_DIRECTORY|O_NOFOLLOW` ancestor walk, `O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC`, pre/post `fstat S_ISREG`, overflow-checked bounds, IEEE CRC-32, `madvise(MADV_WILLNEED)` async prefetch, and root-free `posix_fadvise(POSIX_FADV_DONTNEED)` cache eviction). Version `5` assigns header bytes `164..195` to eight little-endian `uint32` family-routing fields (`family_id` in `1..10`, `attn_mask` over `0x3F` including `SV_ATTN_MASK_MLA = 1 << 5`, `ssm_kind`, `ffn_act`, `n_global_attn_layers`, `n_ssm_layers`, `swa_window`, `global_head_dim`), enforcing compressed-KV invariants (`(attn_mask & 0x25) == 0x25` and `global_head_dim > 0`) on MLA archives while rejecting any non-zero reserved byte across `196..255` (and preserving strict zero validation across `164..255` for `.slqw v4`).
- **Core `.slqw v4` Kernels (`17` inference/pack + `1` thermal-soak utility `k_soak_fma` CUDA `sm_86` kernels + C11 AVX2/FMA references):**
  - Zero-copy device-pointer quantised GEMV/GEMM (`E8+H64`, `E8_PLE_OFFLINE+GL(128)`, `D4_SHIFT256+H64`, `MXFP8_G32`) with deterministic fail-closed NaN/Inf rejection across scale decoding (`SV_ERR_NAN_SCALE = -17`: UE8M0 `0xFF`, FP8 E4M3FN `0x7F`/`0xFF`, uE5M3 `0xFF`), weight loading, MoE router `softmax`/`topk`, QSA block `topk`, and greedy `argmax` (`NONFINITE_LOGITS` / `NONFINITE_ROUTER_LOGITS` / `EMPTY_LOGITS`), plus an `8192`-row tiled `lm_head`.
  - Fused transformer primitives: `rms_norm` (group & gated), `silu_mul` / `silu_mul_chunked`, partial `rope` (including `rot_dim == 0` NoPE pass-through), single-step FP32 `gdn_recurrent_step`, by-value batched `moe_hot_dispatch_d4` (zero `atomicAdd`, deterministic order, bounds-checked `n_hot_slots`) overlapped with zero-copy mmap AVX2 `moe_cold_experts_d4_cpu`, and half-warp `nvfp4_pack_dev` (exact division tie parity, arbitrary/odd `total_blks`, and fail-closed `SV_ERR_NAN_INPUT = -18` on `NaN`/`±Inf`) paired with fused `packed_q5` (`5,845 B/tok`) sparse+tail GQA decode.
- **Universal `.slqw v5` Multi-Family Adapters (`8` CUDA `sm_86` kernels + C11 references):**
  - **A1 (Activations & Softcap):** `geglu_mul` (`gelu_pytorch_tanh`), `relu2`, `clamped_swiglu` (`alpha=1.702, limit=7.0`, optional gate/up bias), and `logit_softcap` (`cap * tanh(x / cap)`), rejecting non-finite inputs (`-18`).
  - **A2 (Mamba-2 Recurrent Step):** FP32 diagonal-decay SSM step (`[B, H, D, N]` with GQA group mapping `ng`), using two-phase validation so non-finite inputs or intermediate overflows (`-18`, deterministic priority) and unstable positive decay (`A > 0` or `dt < 0`, `-19`) fail closed with zero state or output mutation.
  - **A3 (Universal NVFP4 GQA Decode):** Ring-buffered sliding-window attention (`swa_window`, rejecting `seq_len > kv_ring_cap`), shared `k_eq_v` global KV, `rot_dim == 0` NoPE, zero-bit query-side `k_bias` separation, per-head `attn_sink`, optional `rel_pos_bias`, custom `attn_scale`, and attention `logit_softcap`.
  - **A4 (D4 Sub-2-Bit & H128 Codecs):** `D4/4D4*+H64` (`1.5625 bpw`, `25 B / 128` weights, 64-point `D4 U D4*` codebook) and `D4_SHIFT256+H128` (`2.0625 bpw`, `33 B / 128` weights), both enforcing fail-closed FP8 NaN scale checks (`-17`) and overflow-guarded CPU allocations.

### 2. End-to-End Runtime & `.slqw v5` Streaming Packer (`src/sili_vertical/`)

- **`slqw4_native_runtime.py`:** Runs full `Qwen4-35B-A3B` forward and greedy decode (`Slqw4NativeRuntime`: mmap `embed_tokens` + `PLE` n-gram table, 4-stream Hyper-Connections, 30 Gated DeltaNet layers, 10 `packed_q5` QSA full-attention layers, 40 top-8 MoE layers with shared expert + `K=1` LoRA sidecar, and `8192`-row tiled `lm_head`) alongside `Slqw5ArchiveLoader` for universal `.slqw v5` mmap/routing/dequant loading across dense, MoE, and SSM-hybrid model families. Synthetic multi-layer `.slqw v4` parity vs the pure-Python reference matches `100.0%` greedy tokens (`max_abs_err = 8.97e-05` CPU, `8.30e-05` CUDA `sm_86`, `0 B` post-teardown VRAM).
- **`eka1_adapter.py`:** Clean-room `A3-MLA + LatentMoE + Mamba-2` adapter and exact-`Fraction` budget oracle for `soketlabs/EKA-1` (`Apache-2.0`, `26.3B`: `23` split-projection Mamba-2 + `23` LatentMoE + `6` absorbed MLA layers; `9,504` backbone tensors + `406` stripped `mtp.` tensors, `gcd = 64` H64 alignment). Routes `word_embeddings` to CPU `MXFP8_G32`, `128/128` VRAM-hot routed experts to `D4_SHIFT256_H64`, sensitive MLA/Mamba-2/latent projections and `output_layer` to `E8_H64`, and promotes upstream `BF16` `router.weight` losslessly to `FP32_RAW` alongside `F32` `e_score_correction_bias` (preserving exact top-6 expert routing). Encodes absorbed `320`-element (`256 + 64`) MLA KV into `.slqw v5` via `family_id = 10`, `attn_mask = 0x25`, and `global_head_dim = 320` (`1,920 elems/tok`), verifying the `64K`-context RTX 3080 sharpness wall: `7,667,264,384 B` baseline (`8,137,026,432 B` with `+448 MiB` CUDA/prefill reserve, `+124.727 MiB` under the `7.7 GiB` usable cap) under `NVFP4` KV (`1,080 B/tok`), compared against `8,317,905,792 B` (`-47.773 MiB` over `7.7 GiB`) under `BF16` KV (`3,840 B/tok`).
- **`v5_hf_packer.py`:** Self-contained PEP 723 UV script (`hf jobs uv run --detach --format json ... -- <script> <args>`) and importable stdlib-clean module covering `11` reference open-weight model specs spanning `10` family IDs across `9` model lineages (`Qwen/Qwen4-35B-A3B`, `google/gemma-4-31B-it`, `google/gemma-4-26B-A4B-it`, `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, `openai/gpt-oss-20b`, `mistralai/Devstral-Small-2-24B-Instruct-2512`, `mistralai/Ministral-3-14B-Reasoning-2512`, `meta-models/Muse-Glimmer-30B`, `thinkingmachines/Inkling-2-Mini`, `PrincetonPLI/Goedel-Prover-V3`, and `soketlabs/EKA-1`). Supports shard-by-shard streaming safetensors-to-`.slqw v5` FP32 PyTorch/CUDA quantisation (`F32`, `F16`, `BF16`, scalar/2-D/MXFP8 `F8_E4M3` + `U8` UE8M0, `U8` MXFP4/NVFP4 with per-expert `amax`/`scale_2`, `I64`), cross-shard companion scale resolution via `model.safetensors.index.json` with immediate shard eviction, 30-prefix vision/audio/MM/MTP stripping, exact 40-char pinned upstream SHAs, fail-closed CUDA availability/OOM and repo-tree write guards, Stage-2 `cpu-basic` manifest/SHA-256/calibrated per-codec SQNR verification with strided `>4M` row slicing, upstream licence metadata inheritance (`NOTICE_UPSTREAM_LICENSE.txt`, explicit licence identifier, and canonical pinned upstream `LICENSE` URL), conditional Stage-1 vs Stage-2 model cards, and exact `Fraction` timeout-inclusive HF Jobs budget enforcement (`--plan-hf-jobs` renders the batch plan purely locally at `$0.00`, while `--dry-run-all` validates all `12` job specs at `$0.00` through the `hf jobs` CLI).

### 3. Formally Verified Center-2 Controller & Tensor-Tile IC (`lean/`, `src/sili_vertical/`)

- **`CausalEndocrineGate.lean` + `VerifyAxioms.lean`:** Pure-`Init` Lean `4.36.0` fixed-point formalisation proving `18/18` literal `[]`-axiom theorems (strict causal DAG ordering, future/reward feedback isolation, BIBO hormone bounds, closed-pathway zero compute, alarm gating, three-factor zero annihilation, LoRA cumulative norm bounds, exact-$\mathbb{Z}$ atomic rollback, exact integer PCIe/VRAM budget witnesses, and the `.slqw v5` EKA-1 MLA routing-bump and 64K-context NVFP4-vs-BF16 sharpness-wall witnesses).
- **`center2_runtime.py`:** Live Linux `ru_majflt`/`ru_minflt`, `/proc/self/status` `VmRSS`/`VmHWM`, thread-safe NVML telemetry (`Lock` + `not thread.is_alive()` pre-`nvmlShutdown()`), `SomaticCenter2Controller` (`Tonic+Phasic-D3` async `MADV_WILLNEED` prefetch scaling + zero-chatter thermal/power hysteresis with `>= 85 C` hard abort), branchless C11/Lean `CausalEndocrineGate` parity, `AsyncDeltaWCtxSlot`, exact-$\mathbb{Z}$ `DetReduce` cumulative anchor rollback, and `EmaSimplexMoERouter`.
- **`tensor_tile_ic.py`:** Deterministic topological schedule compiler with zero-cost `ERA` pathway pruning (`0` launches for closed pathways).

---

## Build & Verify

Prerequisites: GCC (`c11`), optional CUDA Toolkit (`nvcc` and `cuobjdump` targeting `sm_86`), Lean `4.36.0` (`lake`, `leanchecker`), and Python 3.11+ (core C11, `.slqw v4/v5`, packer, and negative-control tests run on bare `python3`; full end-to-end transformer and vectorized PyTorch parity tests require `torch` and `safetensors`).

```bash
# 1. C11 ASan + UBSan harness (stderr == "")
make test-cpu

# 2. Build libsili_vertical.so (C11 AVX2 + CUDA sm_86 if nvcc is available)
make lib

# 3. Fail-closed sm_86 SASS audit (<= 48 regs, 0 spill/stack, LDL=0 / STL=0)
make sass-audit

# 4. Pure-Init Lean 4.36.0 build, 18/18 literal [] axiom print, and fresh kernel check
(cd lean && lake build && lake env lean VerifyAxioms.lean && lake env leanchecker --fresh CausalEndocrineGate && lake env leanchecker --fresh VerifyAxioms)

# 5. Deterministic -I Python verification suites (bit-exact across -I -B, -I -O -B, and -I -B -W error)
CUDA_VISIBLE_DEVICES="" python3 -I -B tests/test_sili_vertical.py
CUDA_VISIBLE_DEVICES="" python3 -I -O -B tests/test_sili_vertical.py
CUDA_VISIBLE_DEVICES="" python3 -I -B -W error tests/test_sili_vertical.py
CUDA_VISIBLE_DEVICES="" python3 -I -B tests/test_eka1_adapter.py --verify-c11
CUDA_VISIBLE_DEVICES="" python3 -I -O -B tests/test_eka1_adapter.py --verify-c11
CUDA_VISIBLE_DEVICES="" python3 -I -B -W error tests/test_eka1_adapter.py --verify-c11

# Optional: live sm_86 CUDA parity regressions (requires CUDA GPU + torch)
python3 -I -B tests/test_sili_vertical.py --cuda-parity

# 6. Synthetic CPU 3-pass micro-benchmark & $0 HF Jobs dry-run plan
CUDA_VISIBLE_DEVICES="" python3 -I -B bench/bench_cold_warm_laptop.py --mode cpu
PYTHONPATH=src python3 -B -m sili_vertical.v5_hf_packer --dry-run-all --namespace M-Labs
```

Live 3-pass end-to-end inference against a local `.slqw v4` archive:

```bash
python3 -I -B bench/bench_e2e_slqw4_3pass.py \
  --archive /path/to/siliqwen4_b2.slqw \
  --lora /path/to/lora_k1_recovery.safetensors \
  --tokenizer /path/to/tokenizer.json \
  --device cuda:0 --max-new-tokens 32 --soak-seconds 10.0 --kv-cache-mode packed_q5
```

---

## Licence

Licensed under [Apache-2.0](./LICENSE). Artefacts packed by `v5_hf_packer.py` carry the upstream base model's explicit licence identifier, attribution notice (`NOTICE_UPSTREAM_LICENSE.txt`), and canonical pinned upstream `LICENSE` URL.

