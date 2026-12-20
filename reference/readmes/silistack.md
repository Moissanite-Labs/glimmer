<p align="center">
  <a href="https://moissanite-labs.github.io/silistack/">Stack Explorer (Pages)</a> |
  <a href="https://github.com/Moissanite-Labs/silistack">GitHub</a> |
  <a href="https://github.com/Moissanite-Labs/silistack/issues/1">Breakthrough Tracker</a> |
  <a href="https://huggingface.co/collections/ahrazzle/best-in-class-custom-stack-6b09fd348ec8b911eb469008">Best in Class collection (HF)</a> |
  <a href="LICENSE">Apache-2.0 License</a>
</p>

# SiliStack (`Moissanite-Labs/silistack`)

**SiliStack** is the top-level reproducibility manifest, dependency DAG planner, and host readiness verifier for the **Moissanite Labs** open-source LLM quantization, verified silicon kernel, recurrent dynamics, zero-backprop adaptation, and telemetry stack.

Every layer in the stack lives in a clean, non-overlapping public repository (`isPrivate == false`), connected by an acyclic dependency DAG from tokenizer invariants all the way to bare-metal Ampere `sm_86` + Intel `AVX-512` flagship runtimes and public Hugging Face releases.

> **Interactive tour:** [moissanite-labs.github.io/silistack](https://moissanite-labs.github.io/silistack/) walks the stack layer by layer, with the mathematics and geometry behind each one and a live dependency map drawn from [`stack_manifest.json`](stack_manifest.json).

---

## End-to-End Stack Architecture DAG

```mermaid
flowchart TD
    RAW["Upstream Checkpoints<br/>(Qwen2.5-1.5B · Gemma-4-E2B-it · Inkling-2-Mini)"] --> L1

    L1["Layer 1: silitok<br/>BOS=2 Guard · Token-Weighted NLL · 262K CPU-PLE DMA"] --> L2

    L2["Layer 2: siliquant<br/>A16 [16,11,4] SECDED · G1..G4 Gauges · QuadLPT · MXFP8 · Sloane Had.16.3 · .slqi/.slgb/.slqw"]

    L2 --> L3A["Layer 3A: silikernels<br/><=48-reg 0-Spill sm_86 dp4a22 / IMMA K=64 / Split-K / Woodbury + AVX-512 SWAR127"]
    L2 --> L3B["Layer 3B: holoemit<br/>Pure-Init Lean 4.36.0 Verified Zero-Spill sm_86 PTX & AVX-512 C11 Codegen"]
    L3B --> L3A

    L3A --> L4A["Layer 4A: sililoop<br/>0 B-KV Upper Loop · LoopCD-Hidden · Double-GS QR Riccati · Norm Halting · HYST_2 + ClassLRU + Monna"]
    L3A --> L4B["Layer 4B: holosphere<br/>SU(2) ~ S^3 Quaternion Transport · Hillis-Steele Scan · Monarch-2 · Lean 4 Proofs"]
    L3B --> L4B

    L1 --> L5
    L2 --> L5
    L4A --> L5
    L4B --> L5
    L5["Layer 5: silitrain<br/>0 B Backprop ES (Phi_d QMC / D4 / LOO-ROLL) · Prefix Hoisting · FT-PIWL · Calm Valves · Disjoint Eval"]

    L3A --> L6
    MLOS["Layer 6B: ml-os<br/>Ring 0 Safety · gpu_lease · stamp_run"] --> L6
    WEFT["Layer 6C: weft<br/>Checked Self-Adaptation & Frame64 Specs"] --> L6
    L6["Layer 6A: silisense<br/>Mode 1/2 Airlock · 30 kHz Razor Canary · NVML 4-Field Profiler · Single-Loader flock/PSI Guard"]

    L1 --> L7
    L2 --> L7
    L3A --> L7
    L4A --> L7
    L5 --> L7
    L6 --> L7

    L7["Layer 7: Flagship Runtimes<br/>siliqwen · siligemma · silqing (+ holosphere 15M)"] --> HF["Public Hugging Face checkpoints<br/>ahrazzle<br/>(SiliQwen-1.0 · SiliGemma-2.0 · Silqing)"]
```

---

## Repository Ownership Matrix (Zero Duplication)

| Layer | Repository | License | Role & Non-Overlapping Boundary |
| :---: | :--- | :--- | :--- |
| **1** | [`Moissanite-Labs/silitok`](https://github.com/Moissanite-Labs/silitok) | `Apache-2.0` | Fail-closed `BOS=2`/chat-template contracts, Neumaier token-weighted NLL, and `262K` CPU-PLE async double-buffered DMA. |
| **2** | [`Moissanite-Labs/siliquant`](https://github.com/Moissanite-Labs/siliquant) | `Apache-2.0` | `A_16` `[16,11,4]` SECDED lattice theory, `G1..G4` gauges, `QuadLPT-SharedNorm`, `MXFP8` cliff protection, `Sloane Had.16.3`, Pareto BPW, and `.slqi`/`.slgb`/`.slqw` wire specs. |
| **3A** | [`Moissanite-Labs/silikernels`](https://github.com/Moissanite-Labs/silikernels) | `Apache-2.0` | `<= 48`-register `0`-spill `sm_86` CUDA/PTX (`dp4a22`, `IMMA K=64`, `Split-K BF16`, `0`-ULP `tree_reduce`, `256 B` Woodbury) and Intel `AVX-512 B*=2` `SWAR127` kernels. |
| **3B** | [`Moissanite-Labs/holoemit`](https://github.com/Moissanite-Labs/holoemit) | `Apache-2.0` | Pure-`Init` `Lean 4.36.0` verified zero-spill `sm_86` PTX and `AVX-512` C11 codegen & `[16,11,4]` SECDED proofs. |
| **4A** | [`Moissanite-Labs/sililoop`](https://github.com/Moissanite-Labs/sililoop) | `Apache-2.0` | `0 B`-KV upper-layer loop, `LoopCD-Hidden` + FP32 outlier guard, Double-GS QR Riccati damper, norm-gated halting, and `HYST_2 + ClassLRU(CRF=128) + Monna 2^7` MoE cache. |
| **4B** | [`Moissanite-Labs/holosphere`](https://github.com/Moissanite-Labs/holosphere) | `Apache-2.0` | Intrinsic $SU(2) \cong S^3$ quaternion transformer, Hillis-Steele holonomy scan, Hopf/Beltrami/Bingham/Monarch-2, and Lean 4 formalizations. |
| **5** | [`Moissanite-Labs/silitrain`](https://github.com/Moissanite-Labs/silitrain) | `Apache-2.0` | `0 B` backprop ES (`Plastic_PhiD_QMC`, `D_4`, `LOO-ROLL`), exact prefix hoisting, `+0 B` `FT-PIWL`, functor-adapted valves, calibration gates, and leak-safe eval harness. |
| **6A** | [`Moissanite-Labs/silisense`](https://github.com/Moissanite-Labs/silisense) | `MIT` | Mode 1/2 privacy airlock, `30 kHz` Razor BER canary, NVML 4-field energy & thermal profiler (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`), and `flock`/`O_NOFOLLOW`/PSI single-loader guard. |
| **6B** | [`Moissanite-Labs/ml-os`](https://github.com/Moissanite-Labs/ml-os) | `Apache-2.0` | Adaptive ML workstation safety core, atomic `gpu_lease`, Ring 0/1/2 profile compiler, and Zone-A/Zone-B provenance stamper. |
| **6C** | [`Moissanite-Labs/weft`](https://github.com/Moissanite-Labs/weft) | `Apache-2.0` | Checked self-adaptation protocol specifications (`frame64` interfaces, invariant gates, and bounded rollback semantics). |
| **7** | [`Moissanite-Labs/siliqwen`](https://github.com/Moissanite-Labs/siliqwen) | `Apache-2.0` | Flagship runtime for `Qwen2.5-1.5B` -> [`ahrazzle/SiliQwen-1.0`](https://huggingface.co/ahrazzle/SiliQwen-1.0). |
| **7** | [`Moissanite-Labs/siligemma`](https://github.com/Moissanite-Labs/siligemma) | `Apache-2.0` | Flagship bare-metal `sm_86` Form B runtime for `Gemma-4-E2B-it` -> [`ahrazzle/SiliGemma-2.0`](https://huggingface.co/ahrazzle/SiliGemma-2.0). |
| **7** | [`Moissanite-Labs/silqing`](https://github.com/Moissanite-Labs/silqing) | `Apache-2.0` | Flagship hybrid GPU+CPU MoE runtime for `Inkling-2-Mini` -> [`ahrazzle/Silqing`](https://huggingface.co/ahrazzle/Silqing). |
| **8** | [`Moissanite-Labs/silistack`](https://github.com/Moissanite-Labs/silistack) | `Apache-2.0` | Machine-readable [`stack_manifest.json`](stack_manifest.json), topological DAG planner, host doctor, and pinned clone-plan generator. |

---

## Flagship Hugging Face Collection Mapping

| Model Target | Upstream Base Checkpoint | Public Hugging Face Artifact | Reproduce Plan Command |
| :--- | :--- | :--- | :--- |
| **`siliqwen`** | `Qwen/Qwen2.5-1.5B` | [`ahrazzle/SiliQwen-1.0`](https://huggingface.co/ahrazzle/SiliQwen-1.0) | `silistack plan --model siliqwen` |
| **`siligemma`** | `google/gemma-4-E2B-it` | [`ahrazzle/SiliGemma-2.0`](https://huggingface.co/ahrazzle/SiliGemma-2.0) | `silistack plan --model siligemma` |
| **`silqing`** | `thinkingmachines/inkling-2-mini` | [`ahrazzle/Silqing`](https://huggingface.co/ahrazzle/Silqing) | `silistack plan --model silqing` |
| **`holosphere`** | Intrinsic $SU(2)$ `15M` | [`ahrazzle/holosphere-v4-monarch2-sm86-15m`](https://huggingface.co/ahrazzle/holosphere-v4-monarch2-sm86-15m) | `silistack plan --model holosphere` |

The Hugging Face collection that held these checkpoints has been renamed [**`Best in Class (Custom Stack)`**](https://huggingface.co/collections/ahrazzle/best-in-class-custom-stack-6b09fd348ec8b911eb469008) and now holds newer releases. The manifest still pins the releases in the table above; the three language-model checkpoints now sit in other collections under the same account, and `ahrazzle/Silqing` redirects to `ahrazzle/SilInkling-1.0`. Moving the pins forward is tracked in [issue #1](https://github.com/Moissanite-Labs/silistack/issues/1).

---

## Quickstart (Pure Python 3.11+ Stdlib, Zero External Dependencies)

```bash
git clone https://github.com/Moissanite-Labs/silistack.git
cd silistack

# Optional editable install (dependencies = [])
python3 -m pip install --no-build-isolation --no-deps -e .

# 1. Verify manifest DAG acyclicity, pinned SHAs, and host tooling
silistack doctor --json

# 2. Inspect end-to-end build & verification DAG for any flagship model
silistack plan --model siligemma
silistack plan --model siliqwen --json
silistack plan --model silqing --json
silistack plan --model holosphere --json

# 3. Emit deterministic pinned git clone + checkout script
silistack clone-plan --model siligemma --target-dir ./silistack-workspace --shell

# 4. Run 3x isolated CPU verification suite (-I -B, -I -O -B, -I -B -W error)
make test-3mode
make clean
```

---

## Stack Explorer (GitHub Pages)

The site under [`docs/`](docs/) is a static page with no build step and no framework. It reads `stack_manifest.json` at runtime, so the dependency map, pinned commits, licences, and flagship plans it shows are always the ones in this repository.

- [`docs/assets/js/stack.js`](docs/assets/js/stack.js) is a browser port of the manifest validator and planner. [`tests/site_parity.mjs`](tests/site_parity.mjs) checks that it reproduces the CLI's manifest, plan, and clone-plan SHA-256 digests byte for byte.
- [`.github/workflows/pages.yml`](.github/workflows/pages.yml) runs that parity check, stages `docs/` plus the manifest, and deploys with GitHub Actions (repository **Settings -> Pages -> Source: GitHub Actions**).
- Interactive instruments are labelled as exact arithmetic or as illustrations, and draw every random number from a seeded generator.

```bash
make test-site    # browser planner vs CLI digests (needs node >= 18)
make site-serve   # stage into _site/ and serve on http://127.0.0.1:8000
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Individual constituent repositories carry their respective open-source licenses (`Apache-2.0` / `MIT`, tracked explicitly per entry in [`stack_manifest.json`](stack_manifest.json)).

