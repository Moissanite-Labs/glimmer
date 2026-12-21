# NVIDIA 3080 8 GiB handoff

This guide tells the 3080 team what is verified, what is still unrun, and which pilot to run first. It does not claim that the M1 Max scripts run unchanged on NVIDIA hardware.

## Current evidence

| Item | Status |
| --- | --- |
| Official model downloads | Passed two cache verification runs |
| Local M1 baseline | Targets not met. DFlash speedup was 1.450264x against 1.8x |
| Layer-0 streaming pack pilot | Format checks passed independently. This was not a full Tier 1 build |
| Layers 0-3 calibration | Passed independent bitwise reproduction |
| Original full BF16 Gate A | Failed. Arbitrary-scale BF16 arms measured 0.125 to 0.25 against 0.02 |
| Combined floor/ceil exact-scaling probe | Independent Gate 10 ruling `stands` as exploratory evidence only |
| Owner decision | Exact-scaling Tier 1 approved for a fresh preregistration |
| Fresh plan and calibration | Draft incomplete at this handoff. No fresh model outputs have run |
| Full Tier 1, Pareto, DRQ, fine-tuning | Not run |
| NVIDIA 3080 run | Not run |

The original manifest and thresholds are unchanged. Full G1 and U128 remain unresolved. The exact-scaling result is not a frozen Gate A pass or a model-quality result.

## Memory boundary on 8 GiB VRAM

The BF16 checkpoint has 29,776,626,688 parameters. These values are parameter-only calculations. They exclude runtime workspaces, activations, KV cache, vision add-ons, and the drafter.

| Bits per weight | Weight bytes | Weight GiB | Space left in 8 GiB |
| ---: | ---: | ---: | ---: |
| 2.125 | 7,909,416,464 | 7.366 | 0.634 GiB |
| 4.5 | 16,749,352,512 | 15.599 | Does not fit |
| 6.510018 | 24,230,796,965 | 22.567 | Does not fit |
| 8.5636 | 31,874,390,038 | 29.685 | Does not fit |
| 16 | 59,553,253,376 | 55.463 | Does not fit |

Tier 1 therefore cannot run directly in 8 GiB VRAM. Even a 2.125 bpw weight set leaves less than 1 GiB for everything else. Use CPU offload, layer streaming, a measured KV budget, and a separate drafter plan before attempting a full run.

## Recommended first runs

1. Verify the handoff manifests and run the pure-Python plan checks in all three isolated modes. Restore redacted local paths before running project scripts.
2. Download only the pinned artifacts needed for the pilot. Verify them with `hf cache verify --fail-on-missing-files`. Model access may require Hugging Face authentication.
3. Build the pinned llama.cpp revision for CUDA and run the official INT4 GGUF smoke test with CPU offload. Do not run the Metal build script on NVIDIA.
4. Reproduce the layer-0 and layer-3 exact-scaling algebra with PyTorch on CPU or CUDA. Use the independent evidence under `verification/independent/`, not only the producer script.
5. Measure a one-layer memory pilot before any full-model run. Record host RAM, VRAM, KV cache, drafter memory, and peak usage.
6. Review the sm_86 prior art before choosing a kernel track. `silikernels` and `sili-vertical` target hardware related to the 3080, but their full Muse Glimmer 1.5 decoding path is not turnkey.

## Prior-art limits that matter on 3080

- `silikernels` PR27 improved rotated low-bit perplexity but remained far above the FP32 reference.
- `silikernels` PR28 reported an obstruction for dyadic Monarch rotation on the combined gate.
- Online FWHT evidence in `siliquant` PR173 and PR174 came from H200 runs, not a 3080. PR173 also records full-model Triton-versus-PyTorch max abs 0.75.
- The `sili-vertical` Muse pack spec targets a different Muse-Glimmer-30B revision. Non-Qwen full decoding remains downstream.
- No reviewed repo contains an M1/MLX runtime. The M1 evidence in this handoff must be ported, not assumed to work with CUDA.

## Commands to adapt

```bash
python3 -I -B reference/runbook/verify_muse_glimmer_15_plan.py
python3 -I -O -B reference/runbook/verify_muse_glimmer_15_plan.py
python3 -I -B -W error reference/runbook/verify_muse_glimmer_15_plan.py

hf download meta-models/Muse-Glimmer-1.5-30B-INT4 \
  --revision a40eef960bfbb0afd41ced4ba1fc168f46d968bf \
  --local-dir models/int4
hf cache verify meta-models/Muse-Glimmer-1.5-30B-INT4 \
  --revision a40eef960bfbb0afd41ced4ba1fc168f46d968bf \
  --local-dir models/int4 --fail-on-missing-files
```

The pinned llama.cpp source commit is `cd2112da81ab533ee19315bb1dc94c128f368a44`. The M1 baseline used Metal. A CUDA build and its flags must be verified on the 3080 host before benchmarking.

## Required evidence from the first 3080 pilot

Record the host and GPU, driver and CUDA versions, source commits, model revisions, exact command, CPU-offload layout, peak host RAM, peak VRAM, KV cache bytes, drafter bytes, output hashes, and any failed gate. Tag timing as uncontrolled until the host is controlled. Do not relax the registered quality gates to make a memory-limited arm pass.

## Experimental cathedral and GGUF offload

The 19.2 GB GGUF set (19,234,547,392 bytes) exceeds 8 GiB before runtime.
The BF16 cathedral evaluator is H200-only and Run 4 peaked at 80.4 GB.
For GGUF, both `scripts/run_baseline.sh` and its `--sweep OUTPUT` mode
accept `--n-gpu-layers N --n-gpu-layers-draft N` (default zero). Choose
layer counts within available VRAM after allowing for the projector, KV cache
and runtime allocations. These controls do not guarantee an 8 GiB fit.
Linux telemetry uses procfs and optional NVIDIA tools. The Metal-specific
telemetry and MLX calibration path require macOS.
