# Hadamard incoherence certificates

This repository checks when a signed Hadamard rotation spreads an outlier and when a deterministic rotation concentrates one. Two independent verifiers reconstruct the same [697 records](data/certificates.txt). Python uses integers and `fractions.Fraction`. Standalone C11 uses bounded integer kernels, checked `__int128` arithmetic and an embedded SHA-256 implementation. Neither verifier uses floating point.

**WEIGHTS=0**. Every input is synthetic. The examples isolate rotation and rounding effects relevant to QuaRot, QuIP#, SpinQuant and low-bit MLP `down_proj` quantization. They provide no measurement of model accuracy or inference speed.

## Run the checks

Use Linux, Python 3.10 or newer, GNU Make, GCC with `__int128` and ASan/UBSan support, and GNU coreutils. No Python packages, downloaded data or third-party libraries are needed. Run from the repository root.

```sh
make check
make -s bench
```

`make check` builds optimized and sanitized binaries, verifies the corpus, runs boundary and mutation tests, and checks `SHA256SUMS`. To run a single verifier or regenerate the corpus separately, use the following commands.

```sh
make all
python3 -I -B python/certify.py data/certificates.txt
build/verify --scalar data/certificates.txt
build/verify data/certificates.txt
make generate
```

A successful verifier prints the SHA-256 and record count.

```text
0593f3a8129fad9d5daeb6a51fe099b5b4edcf6cdffc3b80feeab2a8ab0bb6be 697
```

The default C mode checks both scalar and vector outputs on AVX-512F hosts. Elsewhere it runs the scalar path. `--avx512f` explicitly requires CPU and operating-system support. The [format specification](docs/format.md) defines the inputs, ordering and exact fields.

## Results

| Check | Certified instances |
|---|---|
| $H^\top H=nI$ and bilinear invariance | Sylvester orders 2 through 256 by doubling, plus Paley orders 12, 20, 28 |
| Tensor Gram and action | 192, 384, 1536, 2560 and 3584, using outer order 12, 20 or 28 |
| Single outlier | Both squared coherence and kurtosis go from $n$ to 1 |
| Aligned Walsh column | At $n=256$, column 129 goes from kurtosis 1 to 256. Seed 42 gives $11407/4096$ on the same input |
| Complete sign averages | All 69,904 masks across orders 4, 8, 12 and 16, with symbolic coefficients and three input families |
| Signed integer kernel | 45,312 output integers across 15 records, with zero differing bits and exact round trips |

For any nonzero rational input and uniform independent signs, the sharp expected kurtosis interval follows from

$$
\mathbb E_D\,\kappa(HDx)=3-\frac{2\kappa(x)}{n}\in[1,3-2/n].
$$

The [proofs](docs/mathematics.md) explain why a particular sign pattern can fail, how the finite-field construction works at order 28, and how to compare quantization error without evaluating a square root.

### Quantization

The 256-coordinate gated product has initial kurtosis $10620009728/47339645>180$. Seed 3513 reduces it to $50792573/47339645<3$. Symmetric round-to-nearest uses a per-row peak and ties away from zero. Post-rotation error is reported in the original units.

| Bits | Product MSE before | Product MSE after | Product gain | Range of matrix gains |
|---|---:|---:|---:|---:|
| 2 | 985/64 | 775/1024 | 3152/155 | 488688/10601 to 32291264/654967 |
| 4 | 985/64 | 1265/2048 | 6304/253 | 95782848/1913591 to 67421440/1260811 |

All 16 constructed $4\times256$ matrices improve by more than 46× and less than 54× at both precisions. The rows are designed for their selected diagonals. Each record includes the original dots and the signed errors after quantizing the rotated weights, for 128 exact error comparisons. These gains are existence examples. The kurtosis theorem alone gives no lower bound on MSE improvement.

### Integer kernel

[fwht.h](c/fwht.h) exposes an in-place, signed `int32_t` transform for powers of two from 2 to 8192 and for $12\times128$. Inputs must satisfy $|x_i|\le\lfloor(2^{31}-1)/n\rfloor$. Validation precedes writes. Each butterfly or partial Paley sum combines distinct inputs with coefficients of magnitude one, so the bound also covers intermediates. Each call checks its own input, including a second pass. With $H^2=nI$, the inverse check is $H(HDx)=nDx$. Applying $D$ again recovers $nx$.

On one Intel Core i9-11900H, AVX-512F was 8.68× to 12.75× faster than scalar C across the five benchmark sizes. The [timing report](docs/benchmark.md) includes comparisons with Python, logical throughput and all five raw wall times after warmup. The run used `taskset -c 2` on a repeated input. It times the signed kernel and input preparation described there.

## Audit scope

`make verify` regenerates the corpus in `build/` and compares exact bytes. It checks four Python modes, with and without optimization and warnings as errors. C uses `-std=c11 -Wall -Wextra -Werror` with `-O3` or `-O1 -fsanitize=address,undefined -fno-omit-frame-pointer`. On the measured host, all ten verifier invocations agreed. Tests cover 8,194 Python cases and, per C build, 446 kernel checks, five wide-arithmetic cases and 13 SHA-256 padding cases.

`make mutate` changes 24 corpus inputs, 10 Python expressions and 13 C expressions on AVX-512F hardware. The audit rejected all 47 mutants in 108 trials. Each C mutation runs in both builds. The AVX lane-mask fault is skipped when unavailable. Crashes, compiler failures and sanitizer diagnostics fail the audit. Both test drivers enforce a Linux peak RSS below 250 MiB using the largest individual process high-water mark. The build uses `OMP_NUM_THREADS=1` and `CUDA_VISIBLE_DEVICES=""`.

**Law-4 novelty tag** — `N0` mathematics, `N1` engineering candidate for exact incoherence/kurtosis certification & verified AVX-512F integer FWHT kernel.

[Apache-2.0](LICENSE) · Copyright 2026 Moissanite-Labs Contributors.

