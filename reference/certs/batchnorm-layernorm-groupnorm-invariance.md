# Exact certificates for normalisation

With just two scalar observations in a channel, training BatchNorm sends
both `(7, 3)` and `(10²⁴ + 7, 3)` to `(1, −1)`. The gap disappears. Yet
changing only the second observation can reverse the sign of the first
output. GroupNorm leaves that first sample unchanged because it draws its
statistics from within the sample.

The same choice of which values to centre determines which rotations a
normalisation admits. LayerNorm commutes with an orthogonal map on every
admissible input precisely when the map preserves the line of constant
vectors. RMSNorm commutes with every orthogonal map. A single
[rotation with rational entries](certificates/geometry.json) separates
the two cases in four dimensions.

All statements concern the statistical operation with zero additive
stabiliser and no learned gain or bias. A zero denominator makes the
operation undefined. BatchNorm uses population variance during training.

## Evidence

The [derivations](PROOFS.md) give the general arguments. The three files
below record exact instances of **13 theorems and 8 counterexamples**.
Each entry counts once, irrespective of the number of inputs it contains.

| Certificate | Theorems | Counterexamples | What the verifier checks |
| --- | ---: | ---: | --- |
| [Geometry](certificates/geometry.json) | 9 | 3 | Affine maps, projection, rotations and reflections, group boundaries and independence between samples |
| [Batch statistics](certificates/batch.json) | 3 | 3 | Channel maps, loss of magnitude, coupling, rotation, running statistics and Bessel’s correction |
| [Cancellation](certificates/cancellation.json) | 1 | 2 | Rounded arithmetic at every step, centred variance and Welford’s recurrence |

Adding a constant to `(1, 3, 2, 3)` leaves the variance at **11/16**.
Rounding each product and addition separately makes the naïve difference of
moments negative in both examples.

| Format | Constant | Rounded mean of squares | Rounded square of mean | Difference | Centred and Welford |
| --- | ---: | ---: | ---: | ---: | ---: |
| binary16 | 100 | 10,448 | 10,456 | −8 | 11/16 |
| binary32 | 10,000 | 100,045,000 | 100,045,008 | −8 | 11/16 |

The smaller constant keeps the half-precision sum of squares finite. The
proofs use integers and rational fractions throughout. The verifier decodes
each stored word and compares the exact operation with the midpoints to its
two neighbours, including ties to even. This fixes both the rounding rule
and the summation order.

## Reproducing the checks

The default `check` target in the [Makefile](Makefile) runs the full suite
offline. It requires Python 3.10 or later with its standard library, a C11
compiler supporting the supplied x86 intrinsics and sanitiser flags, and
an x86-64 system with AVX2 and AVX-512F enabled. Missing vector support
fails the check. The `python` target runs the certificates alone.

* The generator reproduces the certificate bytes and [SHA256SUMS](SHA256SUMS)
  in memory. The verifier reads the committed files and checks the equations
  independently. Both run in isolation with bytecode disabled, then with
  optimisation, then with warnings treated as errors. The `regenerate` target
  writes the files after an intentional change.
* The [C11 kernels](native/kernel.c) check 4,096 deterministic tensors in
  all four families. Each vector path must match the scalar sums, energies,
  variance numerators and every signed residual bit for bit. The same corpus
  runs with address and undefined behaviour sanitisers. A separate
  [rational check](tests/bridge.py) reconstructs the outputs from the C results.
* The [mutation tests](tests/mutate.py) alter 614 individual values, nine
  generator expressions and 18 native expressions. Every change must elicit
  an explicit rejection. Compilation failures and crashes fail the suite.
* The benchmark reports the median of seven process CPU times per path
  with `OMP_NUM_THREADS=1`. Each trial verifies 16,384 pairs of blocks of
  length 1,024, equally divided among the four families. It excludes packing,
  rotates the order of the paths and checks a common checksum. Speedups
  divide the scalar median by each vector median and depend on the machine.

The [native interface](native/norm.h) accepts blocks of 2 to 1,024 integers,
with inputs and proposed images in range −32,767 to 32,767. Gains are
integers from 1 to 4. Offsets have the same bounds as the inputs and must
be zero for RMSNorm. These limits keep the widened products and reductions
exact. The rational proofs have no such size restriction.

`WEIGHTS=0` · [Apache-2.0](LICENSE)

