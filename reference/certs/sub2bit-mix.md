# sub2bit-mix

**Can a calibration-only E8 allocation reach test perplexity below 55 at 2.35 bits per projection weight?** On this 30-layer decoder it reached **69.63** at **2.349900 bpw**, versus **80.48** for the independently optimized scalar model at the same 31,185,618 bytes. At 2.499871 bpw it reached 65.06. Both missed the registered threshold. Even at 2.749900 bpw the calibration model scored **58.31** on test despite reaching 53.87 on validation. The best tested validation-based allocation scored **58.21** at that rate.

[All accuracy and byte counts](ACCURACY.md) · [Measured causes](DIAGNOSIS.md) · [CPU timing](native/RESULTS.md) · [Protocol](DESIGN.md) · [Frozen registration](registration.json)

![Test perplexity and per-layer allocation](results/frontier.svg)

## What changed

The experiment compares two ways to spend a fixed byte budget over 210 projection matrices. One estimates error using calibration gradients. The other measures the change in validation loss for every individual matrix and format. Each uses a discrete optimizer, then fits only existing half-precision scales to calibration teacher distributions. A separate scalar optimization must hit the calibration lattice file size exactly.

The calibration model won **30/32** held-out windows against the distilled uniform 64-weight format, **31/32** against the small-step 32-weight format, **26/32** against its matched scalar and **32/32** against Q2_K. Its average improved against all four. The gate also required all 32 wins against each comparator. The [paired records](results/paired.json) report ties and uncertainty.

* **Sensitivity per byte matters.** Both up and down are expensive to quantize. Value matrices are eight times smaller. At 2.35 bpw the calibration solver assigned the high tier to 29 values and six downs, at depths 0, 1, 2, 11, 28 and 29. The validation solver assigned it to 12 values and 13 downs. The resulting test scores differed by just 0.34 PPL. Their paired PPL ratio was 0.995 with a 95% window-bootstrap interval of 0.963 to 1.026.
* **Correlations matter.** The diagonal proxy exaggerated down error by about 156× relative to the full input Gram. Across 210 candidate upgrades the token-coupled score correlated 0.841 with measured validation gains, versus 0.211 for the diagonal. After fitting, the 30 down matrices alone added 0.24729 validation nats and 0.24874 KL. Despite the weak diagonal correlation, that alternative allocation scored 69.55 test PPL at 2.349958 bpw, slightly better than the primary. The [mechanism study](FISHER.md) also records where clipping large inputs made error worse.
* **A lower surrogate score need not improve joint likelihood.** The original 2.25 bpw model spiked during scale fitting. The half-step repeat used identical starting bytes. Test PPL fell from 87.02 to 72.47 at 2.249987 bpw, against 83.86 for matched scalar. The repeat is exploratory because its inclusion followed validation.

## Reading the rates

The denominator is 106,168,320 projection weights. Rates include all signs, codewords, scales and mixed-format headers. Total sizes include an additional 113,386,752 bytes of unchanged tied table and normalization parameters. None of the mixed models compresses the entire decoder to the quoted projection rate. [Theory and layout](THEORY.md) describe the finite shifted E8 tiers, the direct three-bit coset and the exact integer knapsack for the additive estimates.

All likelihoods use FP32 activations and 4,064 labels on each scored split. The checkpoint and data are identified by [digests](results/inputs.json). The 96 windows share no 16-token spans between windows. The 22 models were [locked](registration.json) before the single test traversal per model. Previous aggregate scores for the same held-out windows were known. The validation oracle is a diagnostic and does not qualify for the calibration-only gate.

## Decode and verification

The [C11 decoder](native/README.md) uses cyclic mask ranks, parity recovery and AVX-512 VNNI. After an equal-length load-time permutation, the weight kernels need no lookup table. They are bound before timing. An indirect tile call and thread scheduling remain, so the measurements cannot establish zero dispatch cost. Native decode uses dynamically quantized A8 inputs. Its NumPy comparison is separate from FP32-activation perplexity.

In seven shuffled rounds the primary reached **30.24 / 73.68 / 81.04** full-decode tokens per second at 1 / 4 / 8 threads. INT2 WS led on speed at every thread count and had the highest perplexity. The mixed model won only three of seven paired full-decoder rounds against uniform 64 at eight threads. The shared host had a one-minute load of 18.51 to 19.64.

The fitted primary model and three controls produced zero bit mismatches and zero ULP difference against the A8 NumPy reference on three-token traces at one and eight threads. The native checks cover ASan and UBSan, a standalone 34,560-dot harness and 36 compiled faults. An additional 40 evidence mutations exercise the public checks. See [raw traces](results/native.json), [sanitized results](results/native_san.json) and [faults](results/native_mutants.json).

Peak recorded process RSS was 581,076 KiB, about 567.5 MiB.

Run `make audit PYTHON=python3` for three isolated weight-free replays. [Reproduction instructions](REPRODUCE.md) cover local fitting, CPU evaluation, private inputs and timing. The repository contains no model weights. No network access is needed.

Original work is licensed under [MIT](LICENSE). Adapted portions retain the [Apache 2.0 license](LICENSE-APACHE) and [notice](NOTICE).

