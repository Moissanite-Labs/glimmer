# Exact rotation certificates for quantisation

Take a block of 64 channels with one non-zero value. A normalised
Walsh–Hadamard transform spreads the spike evenly, so the step size of
a shared uniform quantiser shrinks by a factor of eight. The same
transform takes a row of 64 ones to a single spike and **increases**
the step eightfold.

These certificates examine the change of basis used in QuaRot and SpinQuant.
They separate two questions. Does the rotation preserve the unquantised
function? What does it do to the largest magnitude in each block?

**[Run the checks](VERIFY.md)** · [Read the proofs](PROOFS.md) ·
[Inspect the certificates](data) · [Apache-2.0](LICENSE)

## Which rotations work?

With row activations, let $x=uW_{\rm out}$. An orthogonal $Q$ preserves the
squared length of $x$, so RMSNorm uses the same divisor for $x$ and $xQ$.
After folding any learned gain into $W_{\rm in}$, the replacements
$W_{\rm out}Q$ and $Q^\top W_{\rm in}$ give the same output. The certificate
compares both numerators and both squared divisors exactly. The functional
error is zero in exact arithmetic.

LayerNorm adds mean centring. The rotation must preserve the line of
constant vectors. An unfused diagonal gain can also break the identity.
At a residual addition, both branches need the same basis for equality on
arbitrary inputs. The [network witnesses](data/network.json) include a
pair of block rotations whose mismatched sum has squared error $32/25$.

## How far can the range move?

For a non-zero row $x$, the ratio $\|x\|_\infty^2/\|x\|_2^2$ lies between
$1/d$ and $1$. A normalised Walsh–Hadamard transform exchanges the two
extremes for a spike and its matching dense sign pattern.

| Channels | Squared peak for a rotated unit spike | Step reduction | Squared peak for a rotated matching sign pattern |
|---:|---:|---:|---:|
| 16 | $1/16$ | $4$ | $16$ |
| 32 | $1/32$ | $\sqrt{32}$ | $32$ |
| 64 | $1/64$ | $8$ | $64$ |

On each dense example a rational Cayley rotation attains a squared peak of
$49/25$. This comparison shows why the choice of rotation can matter.
It makes no prediction about training or end-to-end quantisation accuracy.
The step calculation assumes a symmetric uniform grid with a fixed number
of levels and a range set by the block maximum.

## What the checks cover

- The [six theorems and seven counterexample families](PROOFS.md) cover
  rational orthogonality, normalisation, range, residuals and rounding.
  All proof arithmetic uses integers and fractions. At width 32 the
  irrational normalising factor stays symbolic.
- The [rounding traces](data/drift.json) show growing orthogonality defects
  at five sampled depths in both binary16 and binary32. Integer transforms
  with their scales retained have zero defect. Rounding can therefore
  invalidate bitwise equality in a floating-point forward pass.
- The [native checks](native/check.c) compare scalar, AVX2 and AVX-512F
  results against direct integer calculations on 24,576 synthetic blocks.
  They require zero differing bits. The [verification guide](VERIFY.md)
  gives the bounds, mutation tests and seven-trial timing protocol.

`WEIGHTS=0`. All examples are constructed locally. The repository needs
no checkpoints, training data or network access to run.

