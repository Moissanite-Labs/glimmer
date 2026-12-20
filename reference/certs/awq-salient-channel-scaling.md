# AWQ salient-channel scaling certificates

Diagonal scaling preserves every unquantized output. Its effect on quantized output depends on where the scaled weight lands on the rounding grid.

Take an INT4 group with weights $(1,7)$. The step is 1. Scaling the first weight by $3/2$ keeps that step fixed, so the first channel's error bound falls from $1/2$ to $1/3$ per unit activation. The scaled weight rounds to 2. Dividing by $3/2$ gives an effective weight of $4/3$, so the actual error rises from zero to $1/3$.

[Proofs and counterexamples](PROOFS.md) derive the following results for round-to-nearest, ties-to-even (RTNE).

| Question | Exact result |
|---|---|
| What contracts when one channel is scaled by $s>1$? | With the group step fixed, the absolute error envelope contracts by $1/s$. Once the channel sets the maximum, its own rounding error is zero and other channels' envelopes grow with $s$. |
| Which scale minimizes the single-row quadratic proxy? | For positive target magnitude $d$, positive activation energies on both sides and $s\ge1$, the unique minimizer is $\max(1,M/d)$, where $M$ is the largest other magnitude. Two rows can require incompatible scales. |
| Does a smaller group help? | Its step never increases. A change from step 3 to 2 moves a weight of 3 onto a tie. Exact halving preserves grid alignment. |
| Does a large activation ratio select the exponent? | Each of the five exponents wins uniquely on some weight vector with the same 256-to-1 activation ratio. |
| Can scaling overflow? | The binary16 witness produces infinity times zero at $s=2^{14}$. Clamping to $2^{13}$ gives the exact finite product. |

## Reproduce

Use Python 3.10 or later, Make, `sha256sum` and a C11 compiler with per-function target attributes, AddressSanitizer and UndefinedBehaviorSanitizer. The check uses the Python standard library, synthetic inputs and one thread. It runs offline.

```sh
make check
make bench
```

`make check` sets `OMP_NUM_THREADS=1`, regenerates every record in memory, checks [SHA256SUMS](SHA256SUMS), then runs the rational verifier under `-I -B`, `-I -O -B` and `-I -B -W error`. Each mode also recomputes 256 exported native input pairs. The optimized and sanitized builds exercise every available CPU path. Any failed check exits nonzero.

For the rational checks alone, run `python3 -I -B verify.py`. Use `make regenerate` to rewrite the fixtures and manifest. `make clean` removes build products.

## Certificate inventory

| File | Records | Contents |
|---|---:|---|
| [matrices.jsonl](data/matrices.jsonl) | 112 | Rational matrices, scales, group steps, signed codes, both outputs, channel energies and squared envelopes |
| [groups.jsonl](data/groups.jsonl) | 432 | Parent and child grids, kink, trial scale and both proxy values |
| [power.jsonl](data/power.jsonl) | 8 | Five exponents per group, scales, codes, output losses, proxy values and all minimizers |
| [edges.jsonl](data/edges.jsonl) | 16 | INT3, INT4 and INT8 spans, integer zero points and binary16 limits |

Rationals use reduced strings with positive denominators. Integer codes and bit widths use JSON integers. [generate.py](generate.py) constructs the records. [verify.py](verify.py) reads them without importing the generator. [core.py](core.py) checks each rounding decision and reconstructs output residuals term by term. [power.py](power.py) evaluates all 32 signed tokens explicitly. [edges.py](edges.py) checks half-precision words and midpoint parity.

The sweeps cover 33,744 proxy comparisons, 12,528 refinement cases, 360 exponent evaluations, all 31,743 positive finite binary16 scales and 31,744 nonnegative binary16 midpoint ties including overflow. These finite checks exercise the proofs' boundary cases.

## Native engine

[The C11 verifier](native/check.c) generates 32 batches of 4,099 eight-channel groups per kernel. It always runs [scalar code](native/scalar.c) and selects [AVX2 and AVX-512F code](native/packed.c) at runtime on supported x86 processors. Each vector lane handles one group. Three groups per batch exercise the scalar tail. On AVX-512F the verifier also checks the overflow and clamp witnesses using hardware binary16 conversion. The verifier checks the integer rounding cells and the proxy gap independently, then compares every output byte against the scalar path.

The mutation tests reject 213 Python field corruptions and 21 native corruptions per available path. [faults.py](faults.py) also tests 11 faulty generators and eight recompiled scalar implementations. Compilation errors and crashes fail the test.

`make bench` checks the kernels before timing them on the last batch. It reports median process CPU nanoseconds per group over seven samples of 96 passes after one warmup sample. Speedup divides scalar time by packed time. The scalar baseline has compiler vectorization disabled. Timings exclude generation, validation and export.

Licensed under [Apache-2.0](LICENSE).

