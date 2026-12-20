# Exact BF16, FP16 and TF32 arithmetic

Brain Float (BF16) and TensorFloat-32 (TF32) share the FP32 normal exponent range. TF32 and FP16 share
11 bits of significand precision. These two properties affect training
differently. A larger exponent range can keep a gradient representable
while an update to a stored weight still rounds away.

```sh
make check
```

The check uses Python 3.10+ with its standard library, Make, a C11 compiler
with target attributes, a monotonic POSIX clock and the address and undefined
behaviour sanitizers. It sets `OMP_NUM_THREADS=1`. On x86, runtime CPU and OS
feature checks select scalar, AVX2 and AVX-512F paths up to the highest
supported level. Other architectures use scalar code.

## Finite grids and rounding

| Format | Sign, exponent, fraction | Bias | Zeros | Subnormals | Normals | Infinities | NaNs | Total |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 1, 8, 7 | 127 | 2 | 254 | 65,024 | 2 | 254 | 65,536 |
| FP16 | 1, 5, 10 | 15 | 2 | 2,046 | 61,440 | 2 | 2,046 | 65,536 |
| TF32 | 1, 8, 10 | 127 | 2 | 2,046 | 520,192 | 2 | 2,046 | 524,288 |

For sign $s$, exponent field $e$, fraction $m$ of width $f$ and bias $B$,
the normal value is $(-1)^s(2^f+m)2^{e-B-f}$. Field zero gives
$(-1)^s m 2^{1-B-f}$. An all-ones exponent denotes infinity for $m=0$
and NaN otherwise. The decoder retains zero signs in the codes and rejects
nonfinite codes as rational inputs.

| Format | Positive subnormals | Positive normals | RTNE relative error bound |
|---|---|---|---|
| BF16 | $2^{-133}$ to $127 \cdot 2^{-133}$ | $2^{-126}$ to $(255/128)2^{127}$ | $1/256$ |
| FP16 | $2^{-24}$ to $1023 \cdot 2^{-24}$ | $2^{-14}$ to $65504$ | $1/2048$ |
| TF32 | $2^{-136}$ to $1023 \cdot 2^{-136}$ | $2^{-126}$ to $(2047/1024)2^{127}$ | $1/2048$ |

Each positive interval has a negative reflection. TF32 here means an
abstract 19-bit grid with gradual underflow. Within a normal binade
$[2^E,2^{E+1})$, one ULP is $2^{E-f}$. Round to nearest, ties to even
(RTNE) incurs at most half an ULP when the result stays finite. Dividing
by the binade minimum gives $2^{-f-1}$. The TF32 bound is eight times
tighter than the BF16 bound. Subnormal inputs need an absolute error
bound. Truncation can discard almost a full ULP.

For every finite BF16 code `b`, the FP32 word `b << 16` represents the same
value. Write an unsigned FP32 word as `u = 65536*q + r`. RTNE increments
`q` exactly when `r > 32768` or `r == 32768` with odd `q`. The carry in

```c
(u + 0x7fff + ((u >> 16) & 1)) >> 16
```

implements that rule for finite inputs, including subnormals and overflow.
TF32 uses a shift of 13 and a bias of 4095. The native TF32 output occupies
the high 19 bits of an FP32 word. Truncation clears the low 13 bits.
Both narrowing rules preserve infinities and quiet NaNs while keeping
their sign and surviving payload bits. The FP16 widening and inverse
preserve every raw code, including signalling NaNs. The native inverse
is defined on the image of FP16 widening.

## Stochastic rounding and weight updates

For adjacent finite values $a<b$, take $x$ in $[a,b]$. Let $d=b-a$ and $t=(x-a)/d$.
Stochastic rounding selects $b$ with probability $t$ and $a$ with
probability $1-t$. The following identities hold throughout the cell.

$$
E[Y]=a+td=x,\qquad
\operatorname{Var}(Y)=d^2 t(1-t)=(x-a)(b-x).
$$

The slack $d^2-4\operatorname{Var}(Y)=d^2(1-2t)^2$ is nonnegative.
The verifier checks the polynomial coefficients in units of each cell's
width and evaluates exact rational moments in all 65,278 BF16 and 63,486
FP16 cells. The two zero encodings represent one point.

Start SGD at weight 1 and subtract $2^{-10}$ at every step. At 1, BF16 spacing is
$2^{-7}$ above and $2^{-8}$ below. The first exact update lies one quarter
of the way to the predecessor. RTNE returns 1 indefinitely. Stochastic
rounding moves down with probability $1/4$ on that step. On later steps
the spacing depends on the state. Conditional unbiasedness gives
$E[W_{k+1}]=E[W_k]-2^{-10}$.

After 1,024 steps the exact mean is zero. The distribution has 1,025
states spanning $[-1,1]$. A master weight updated in FP32 reaches zero
exactly. The calculation propagates integer masses with denominator
$4^k$, checks total mass and mean at each step, and verifies the extreme
paths. The probability of staying at 1 is $(3/4)^{1024}$.

## Dynamic loss scaling

Let $m$ and $M$ be the smallest and largest nonzero gradient magnitudes.
For a prescribed floor $L$ and finite cap 65504, the exact scalar window is

$$
L/m \le S \le 65504/M.
$$

For powers of two, take all integers $k$ with $2^k$ in that interval.
Use $L=2^{-14}$ to require normal inputs or $L=2^{-24}$ to allow the full
subnormal grid. The scalar window is empty when $M/m>65504/L$.
Recompute the window as the gradient extrema change.

| Magnitudes $[m,M]$ | Full grid window | Normal window |
|---|---|---|
| $[2^{-24},2^{-15}]$ | $[1,2146435072]$ | $[1024,2146435072]$ |
| $[2^{-21},2^{10}]$ | $[1/8,2047/32]$ | Empty, requires $S\ge128$ |
| $[2^{-30},2^{10}]$ | Empty, requires $S\ge64$ | Empty |

In the first row, $10\le k\le30$ works for the whole interval. A power
of two shifts the exponent exactly. Recovery in FP32 also requires the
scaled value to fit the FP16 significand. The verifier checks all 9,217
eligible positive dyadics at all 21 scales. For example, $3 \cdot 2^{-25}$
rounds to $2^{-23}$ unscaled and is recovered exactly at scale 1024.
The FP32 value $2^{-24}+2^{-35}$ ties at every listed scale and
returns $2^{-24}$ after unscaling.

The second row has $65504\cdot 2^{14}<2^{31}<65504\cdot 2^{24}$.
Both components are exact in FP16 at scale 1 with gradual underflow.
The third row gives an obstruction for the full grid inequalities.
BF16 represents all three rows at scale 1 as normals.

For actual nonzero, finite FP16 results under RTNE, midpoint ties make
the limits strict, $2^{-25}<S m$ and $S M<65520$. The third row can
still round to nonzero values at $S=63$. With $m=2^{-31}$ and $M=2^{10}$
even these limits are incompatible, since $S>64$ and $S<65520/1024$.
Both values remain exact BF16 normals.

## Reduction order and compensation

Let $h$ be half the upward ULP at 1. In each of BF16, FP16 and FP32,
rounding after each operation gives $(1+h)+h=1$ and $1+(h+h)=1+2h$.
Adding 256 copies of $h$ to 1 loses every term in the naive loop. For
BF16, $h=1/256$ and FP32 accumulation gives exactly 2.

Kahan summation in each working format recovers $1+256h$ on the monotone
sequence and $256h$ after a final subtraction of 1. It can also fail.
On $(1,h/2,-1)$ the compensation after the second term is $-h/2$.
The corrected last input $-1+h/2$ ties back to $-1$. The result is zero
and the exact sum is $h/2$.

## Reproduction and coverage

- `generate.py` uses direct integer formulas and a piecewise spacing rule
  for the update distribution. `make regenerate` writes 583 JSONL rows and
  `SHA256SUMS`. `make check` reproduces and compares the bytes in memory.
- `verify.py` imports no generator code. It reconstructs the rows from
  exact decoders, rational neighbours, serial arithmetic and scale
  inequalities. Distribution digests cover sorted lines of
  `weight_in_1024ths integer_mass` with a final newline, every 64 steps.
  The three runs use `-I -B`, `-I -O -B` and `-I -B -W error`.
- `certs/geometry.py` checks every code against a running integer grid,
  651,008 signed midpoints including overflow, and six FP32 residues per
  BF16 and TF32 prefix. Every finite prefix contributes a midpoint tie.
- `native/` reads no fixtures. It checks all $2^{32}$ FP32 words in
  1,024-word blocks. The quotient and remainder oracle evaluates the
  first two entries of each block. All transitions lie on block boundaries
  or immediately after a tie or infinity, so the interior answer is constant.
  It also checks all 65,536 FP16 round trips. `make sanitize` covers all
  FP16 codes, 3,670,016 FP32 boundary inputs, arithmetic and bit flips.
- The integer kernels check 161,536 rows each for scaling and stochastic
  moments. Gradients use units of $2^{-30}$ and $2^{-15}$ for the lower
  and upper endpoints. Rational scale numerators and denominators fit
  in 31 positive bits. Cell widths in local integer coordinates are at
  most 32,768. Products fit signed 64-bit lanes. Division checks the scale
  predicates independently.
- Mutation tests corrupt every fixture field, substitute arithmetic faults,
  and flip each output bit in each lane of a native test batch.
  `make faults` recompiles individual source mutations and requires a
  numerical mismatch from the targeted backend.
- `make bench` reports median nanoseconds per row over nine rotating rounds
  of 4,096 calls with warm data. The bit kernels use 1,024 rows per call
  and arithmetic kernels use 256. Speedups divide scalar time by SIMD time.
  Automatic vectorisation is disabled. Timings depend on the host.
  To restrict dispatch to scalar code, run `./build/verify boundary scalar`.

Licensed under [Apache-2.0](LICENSE).

