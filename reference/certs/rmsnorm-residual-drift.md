# RMSNorm and residual drift certificates

How much can a normalized residual stream grow? In one 16-layer example,
variance starts at 1 and ends at 10. Scaling each update by 1/4 brings the
final variance down to 25/16. Normalizing the stream after every addition
keeps it at 1.

This repository checks those calculations, normalization identities, weight
folds and numerical failure cases in 74 reproducible records. Python uses
integers, rational fractions and integer square roots. Independent C11
kernels check integer moments, rational RMS claims and linear projections.
All inputs are synthetic. The suite runs offline on one thread with `WEIGHTS=0`.

## Run the checks

Use Python 3.10 or later, Make, a C11 compiler supporting the flags in
[Makefile](Makefile), the system math library, `sha256sum` and a shell.
The full check needs address and undefined-behavior sanitizers. No Python
packages or external datasets are required.

```sh
python3 -I -B src/archive.py   # replay just the rational and rounding records
make check                    # checksums, native tests, Python parity, sanitizers
make bench                    # measure the supported instruction sets
```

`make test` runs the native and Python suites without sanitizers or checksum
verification. `make parity` runs every Python file with `-I -B`, `-I -O -B`
and `-I -B -W error`, and compares the deterministic output.

## Exact results

All variances use the population denominator. Normalization excludes learned
biases and gains unless explicitly shown. At zero epsilon the input must
have a positive denominator.

| Records | Count | Checked result |
| --- | ---: | --- |
| RMSNorm and LayerNorm | 12 | Positive scaling leaves both results unchanged at zero epsilon. LayerNorm also removes constant shifts. |
| Gain and projection folds | 4 | All three folded products have zero residual. Each centered map has rank $d-1$. |
| QK-Norm | 30 | Squared scaled logits lie in $[0,d_h]$. Both signed extremes occur. |
| Pre-Norm | 1 | Four rank-one branches take RMS from 1 to 457/180. |
| Orthogonal residuals | 8 | Exact trajectories at depths 1, 4, 9 and 16 for two update amplitudes. |
| SmoothQuant | 4 | Products agree exactly. Peak activation error falls by factors of 2, 10, 100 and 250. |
| Outlier gains | 6 | With a single 100× gain, the largest activation error falls from 27/127 to zero after folding. |
| Offset sensitivity | 5 | An increasing positive shift drives RMSNorm toward the all-ones vector. |
| Zero denominator | 2 | A zero RMS input and a constant LayerNorm input both give 0/0 at zero epsilon. |
| Cancellation | 2 | Textbook variance goes negative in binary32 and bfloat16. |

### What normalization preserves

For the base vector $(-13,11,19,43)/5$, the mean is 3, the standard
deviation is 4 and the RMS is 5. Multiplying by a positive scalar multiplies
both denominators by that scalar when $\varepsilon=0$. Subtracting the mean
also cancels an added constant. At $\varepsilon=969/16$, the denominators
become $35/4$ and $37/4$. LayerNorm shrinks by $16/35$ and RMSNorm by
$20/37$. Keeping epsilon fixed breaks scale invariance. The verifier rejects
irrational roots and compares squared quantities where appropriate.

Write $D=\operatorname{diag}(\gamma)$ and $P=I-\mathbf1\mathbf1^T/d$.
For column inputs, the RMS gain folds into $WD$. LayerNorm applies the
gain **after centering**, giving $WDPx/\sigma(x)$. The scale still depends on
the input. The records also check $WPDx$, which **centers after the gain**.
The order changes the result for the nonuniform gains in the corpus.

| Map | Nullspace for injective $W$ and invertible $D$ |
| --- | --- |
| $P$ or $WDP$ | span of $\mathbf1$ |
| $WPD$ | span of $D^{-1}\mathbf1$ |

The verifier checks symmetry and idempotence of $P$, exact ranks by
elimination, and explicit null vectors. Singular gains or weights can
introduce additional null directions.

For gain-free QK-RMSNorm, both normalized heads have squared norm $d_h$.
The Gram determinant equals the sum of squared two-coordinate minors.
Its nonnegativity gives $(q^Tk)^2/d_h\le d_h$, including nonsquare head
widths. Additional gains or a temperature can change this cap.

### Residual growth and Sandwich Post-Norm

The four-layer Pre-Norm example evaluates each rank-one branch on the
normalized stream. The update amplitudes are $4/3,5/4,10/9,14/15$.
A separate depth sweep uses mean-zero, orthogonal Walsh directions.
Every update has zero inner product with the current stream, so the
covariance term vanishes and $V_L=V_0+\sum_\ell\sigma_\ell^2$.

| Update rule at depth $L$ | Final variance for amplitude $a$ | $L=16$, $a=3/4$ |
| --- | --- | ---: |
| Add the residual | $1+La^2$ | 10 |
| Scale each update by $1/\sqrt L$ | $1+a^2$ | 25/16 |
| Normalize each branch to unit RMS, then add it | $1+L$ | 17 |
| Normalize the full stream after each addition | 1 | 1 |

A sandwich block can clamp its branch output to squared norm $d$ while
the accumulated stream keeps growing. Full-stream post-normalization
clamps the entire state. Unit RMS implies unit variance here because the
stream stays centered. Correlated updates can change the growth law.

### INT8 range and outliers

The quantizer uses one symmetric tensor-wide grid from −127 to 127 and
rounds ties to even. For row inputs $X$ and positive diagonal $S$,
$(XS^{-1})(SW)=XW$. The `smooth-100` record moves channel peaks
$(1,4,16,100)$ to $(1,1,1,1)$. Peak absolute error falls from $50/127$ to
$1/254$ even after restoring the original units. The inputs deliberately
attain both half-step bounds. The gain-fold examples use normalized
activations of ±1, exactly representable after folding. The weights retain
full precision. Quantizing the migrated weights or changing the input grid
can change these improvements.

### Failure witnesses

The cancellation row contains seven copies of 10000.01 followed by seven
copies of 9999.99. Its exact mean is 10000. Centered squares and Welford's
recurrence both give variance $1/10000$. Round inputs and each operation to
nearest with ties to even, sum left to right and subtract the squared mean
from the second moment.

| Format | Rounded mean | Second moment | Textbook variance | Square root | Shifted variance |
| --- | ---: | ---: | ---: | --- | ---: |
| binary32 | 10000 | 99999984 | −16 | NaN | 25/262144 |
| bfloat16 | 10112 | 100139008 | −2097152 | NaN | 0 |

Shifting subtracts the first stored value before accumulating moments.
Both bfloat16 inputs already round to 9984. Sequential accumulation then
moves the computed mean to 10112. The zero shifted variance reflects the
lost input contrast. The exact rounding simulator covers normal values and
zero in these traces. Packed-float replay and the system `sqrtf` check the
failure independently. Different reduction orders may give other results.

With $\varepsilon=1/64$, both zero-denominator examples return the zero
vector. For a separate offset witness, add $(n^2-1)/(2n)$ to alternating
±1 entries. LayerNorm preserves the original vector. RMSNorm's contrast
falls from 2 to $4n/(n^2+1)$ and approaches zero as $n$ increases.

## Native contract and measurements

[csrc/norm.h](csrc/norm.h) specifies the row-major buffer layouts and error
codes. Dimensions and absolute input values are bounded by 32,768.
For $z_i=x_i-x_0$, `ns_stats` returns sums and sums of squares of both
$x$ and $z$, plus $d\sum z_i^2-(\sum z_i)^2$. Divide the last integer by
$d^2$ for variance. Each term fits in signed 64 bits, even at opposite
input limits. `ns_rms` verifies a positive rational root by reducing the
squared claim and radicand. It bounds each epsilon component by 65,535.

`ns_prepare` requires exact division by positive integer channel scales and
bounds the folded weights. `ns_project` multiplies the prepared activations
by the transpose of the stored weight rows. Runtime selection uses scalar,
AVX2 or AVX-512F kernels. The portable build disables vector dispatch.

One single-thread run with batch 8, width 4096 and 32 projection outputs
gave the following median throughput over seven warmed samples.

| Kernel | Scalar | AVX2 | AVX-512F |
| --- | ---: | ---: | ---: |
| Moments, billion elements/s | 1.066 | 5.112 (4.80×) | 6.320 (5.93×) |
| Projection, billion multiply-accumulates/s | 2.286 | 10.253 (4.49×) | 12.531 (5.48×) |

The benchmark times process CPU use including validation and dispatch,
excluding one-time preparation. Compiler auto-vectorization is disabled
to keep the scalar reference scalar. Throughput depends on hardware and
build options.

## Verification coverage

- The 20 unit tests include independent closed forms and packed-float replay.
- With all paths available, [the Python oracle](tests/native.py) checks
  1,362 calls and 689,979 integer outputs per mode with zero mismatches.
  It exercises 35 widths from 1 to 32,768, batches of 1, 3, 4 and 8, and
  56 stored records after clearing denominators. It imports no generator code.
- The C self-test passes 3,752 checks on this configuration and 2,074 in
  the portable build. Sanitizers repeat the dispatched checks.
- The mutation suite kills 191 of 191 compiled Python operator changes.
  The archive verifier rejects 6,603 of 6,603 distinct corruptions,
  including one change to each scalar field.

[The corpus](data/certificates.jsonl) uses one canonical JSON object per
line. Rational values are reduced strings. The verifier recomputes the
fixed cases and compares bounded byte strings, including record order and
framing. It accepts only this corpus. Run `make regen` to regenerate it.
After staging intentional file changes, run `make manifest` to update
`SHA256SUMS`. The manifest covers every tracked file except itself.

Licensed under [Apache-2.0](LICENSE).

