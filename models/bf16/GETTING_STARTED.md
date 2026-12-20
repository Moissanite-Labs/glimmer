# Running Muse Glimmer 1.5: Getting Started

Muse Glimmer 1.5 is a 30B multimodal model (text, image, and video) built for fast local agentic and coding workflows. The best way to run the model on consumer GPUs, Apple Silicon, and low-RAM devices is with one of our two quantization-aware-trained (QAD) 4-bit schemes — INT4 or NVFP4.

We are actively working with upstream engine maintainers and ecosystem partners to land native Muse Glimmer 1.5 support. In the meantime, the sections below link to starting checkpoints along with draft PRs to illustrate how to use the model across different engines with minimal effort. Do not expect optimal speed until the upstream changes have landed.

---

## Which Hugging Face Repo Should I Use?

All eight repositories live in the [Muse Glimmer 1.5 Collection](https://huggingface.co/collections/meta-models/muse-glimmer-15):

| Model + Optional Drafter (DFlash-2) | Format | Size (Model + Drafter) | When to use it |
| --- | --- | --- | --- |
| [`Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) *(drafter bundled)* | GGUF (`Q4_K` + `mmproj`) | 17.4 GB + 1.9 GB | **Recommended for `llama.cpp`** and GGUF runtimes (Apple Silicon, CPUs, AMD/Intel, pre-Blackwell GPUs). |
| [`Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) + [`-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) | NVIDIA ModelOpt (safetensors) | 17.4 GB + 1.9 GB | **Recommended for `SGLang` / `vLLM`** on NVIDIA Blackwell GPUs. |
| [`Muse-Glimmer-1.5-30B-ExecuTorch`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch) | ExecuTorch | Varies by target | Pre-exported checkpoints for [`muse-inference`](https://github.com/meta-models/muse-inference) (`muse-inference pull glimmer_1_5`). |
| [`Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) + [`-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) | Packed INT4 (safetensors) | 16.0 GB + 1.8 GB | **For engine authors & custom converters.** Exact trained INT4 weights + spec (`qat_quantization_spec.json`); not loaded directly by standard engines. |
| [`Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) + [`-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) | BF16 (safetensors) | 59.6 GB + 5.5 GB | Full-precision reference weights for research, fine-tuning, and maximum-quality inference. |

---

## Engine Setup & Commands

### 1. `llama.cpp` (INT4 GGUF)

- **Checkpoint:** [`meta-models/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)
- **Reference changes:** [PR #35153 (vision & video)](https://github.com/ggml-org/llama.cpp/pull/35153) · [PR #35154 (hybrid SWA KV cache)](https://github.com/ggml-org/llama.cpp/pull/35154)
  - 1.5 vision & video support (`muse-glimmer-1.5` projector)
  - Hybrid INT4 global / FP16 SWA KV cache (`--cache-type-k-swa` / `--cache-type-v-swa`)

**Serve with FP16 KV cache (default):**

```bash
llama-server \
  -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --image-max-tokens 4096 \
  --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999 \
  -ngl 999 -fa on
```

**Serve with hybrid 4-bit KV cache (`Q4_1` global / `F16` SWA):** add these four flags to the command above:

```bash
-ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16
```

> **Build notes:** For CUDA builds, include `q4_1-q4_1` in `-DGGML_CUDA_FA_QUANTS` (for example `-DGGML_CUDA_FA_QUANTS="f16-f16;bf16-bf16;q4_0-q4_0;q8_0-q8_0;q4_1-q4_1"`). Video inputs require `ffmpeg` and `ffprobe` on your `PATH`.

---

### 2. `SGLang` (NVFP4 ModelOpt)

- **Checkpoints:** [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) + [`Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
- **Reference changes:** [PR #59492](https://github.com/sgl-project/sglang/pull/59492)
  - Image `ij` position encoding (`use_ij_pos_encoding`)
  - 4-bit embeddings & NVFP4 DFlash-2 drafter
  - Hybrid SWA NVFP4 KV cache (with DFlash-2 compatibility)
  - 1.5 video encoding & memory-bounded decode

**Serve with BF16 KV cache (default):**

```bash
python -m sglang.launch_server \
  --model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --kv-cache-dtype bf16 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --speculative-draft-model-quantization modelopt_fp4 \
  --speculative-draft-kv-cache-dtype bf16 \
  --speculative-num-draft-tokens 16
```

**Serve with 4-bit KV cache (NVFP4 global / BF16 SWA, Blackwell + `flashinfer-cubin`):** replace `--kv-cache-dtype bf16` with:

```bash
--kv-cache-dtype nvfp4
```

---

### 3. `vLLM` (NVFP4 ModelOpt)

- **Checkpoint:** [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
- **Reference changes:** [PR #75696](https://github.com/vllm-project/vllm/pull/75696)
  - Image `ij` position encoding (`use_ij_pos_encoding`)
  - ModelOpt quantized vision encoder & 4-bit embeddings
  - 1.5 video encoding & chunked vision forward

**Serve with BF16 KV cache (default):**

```bash
vllm serve meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --kv-cache-dtype auto
```

**Serve with 4-bit KV cache (NVFP4 global / FP8 SWA, Blackwell + `flashinfer-cubin`):** replace `--kv-cache-dtype auto` with:

```bash
--kv-cache-dtype nvfp4_swa_fp8
```

> **Optional flags:** Enable DFlash-2 with `--speculative-config '{"method": "dflash", "model": "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant", "num_speculative_tokens": 15}'`. For long high-resolution videos, set `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=0` if you hit vLLM's default decode-byte cap.

---

## Building Custom Formats from the Canonical INT4 Scheme

To maximize inference speed on INT8-accelerated hardware, our trained INT4 scheme intentionally simplifies a few details compared to standard `llama.cpp` block formats:

- **Larger weight group size:** Asymmetric INT4 weights use **group size 256** with FP16 scales and fractional zero-points, rather than `llama.cpp`'s 32-element blocks.
- **Simplified activations:** Linear layers use **dynamic per-token symmetric INT8** (`[-127, 127]`) rather than block-wise activation quantization.
- **Hybrid KV cache:** Only the 13 global attention layers (`3, 7, ..., 51`) use asymmetric INT4 (`group_size=32`); the 39 sliding-window layers stay in BF16/FP16.

Our `Muse-Glimmer-1.5-30B-GGUF` release preserves these exact 4-bit weight codes losslessly in `Q4_K` by replicating each group-size-256 scale and offset across sub-blocks. If you want to target a different runtime or build your own checkpoint format (for example MLX or custom kernels), start from [`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) (and [`-INT4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)): it contains the exact packed 4-bit codes, `packed_quant_config.json`, and the complete machine-readable specification in `qat_quantization_spec.json`. Avoid re-quantizing from dequantized weights at smaller group sizes, which re-rounds the trained grid and degrades perplexity by ~3%.

---

## Recommended Sampling Settings

- `temperature = 1.0`, `top_p = 0.95`, `top_k = 64`
- `reasoning_effort`: `low`, `medium`, `high`, or `xhigh` (default `xhigh`; use `high` or `xhigh` for coding and agentic tasks)
