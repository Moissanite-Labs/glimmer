# Exact DoRA and LoRA certificates

Rescaling two independent columns already separates the two parameterizations.
Take $W_0=\frac15\begin{pmatrix}3&-4\\-4&-3\end{pmatrix}$ and multiply its columns
by $2$ and $1/2$. The smallest **squared** Frobenius error for a rank-one LoRA
update is $1/4$. DoRA reaches zero error with two magnitudes and no directional
update. Full fine-tuning can write the target directly.

## Reproduce

Run `make check` on Linux with Python 3.10+, `make`, `sha256sum`, `diff` and a
C11 compiler with target attributes, AddressSanitizer and UndefinedBehaviorSanitizer.
The build uses one thread (`OMP_NUM_THREADS=1`). The data are synthetic
(`WEIGHTS=0`). Verification needs no network or third-party Python packages.

| Command | Work |
| --- | --- |
| `make check` | Run all four steps below |
| `make replay` | Check `SHA256SUMS` and compare regenerated files byte for byte |
| `make python` | Run `verify.py` with `-I -B`, `-I -O -B` and `-I -B -W error` |
| `make sanitize` | Exercise all supported native paths under ASan and UBSan |
| `make bench` | Run strict optimized native checks and time each available kernel |

`make regen` replaces the tracked JSONL files and manifest. `make clean` removes
build outputs. `generate.py` and `drift.py` write the data. `verify.py` imports
neither producer. The C verifier constructs a separate integer batch.

| File | Contents |
| --- | --- |
| [geometry.jsonl](data/geometry.jsonl) | 18 matrix pairs, ranks 1–3, 171 columns |
| [scaling.jsonl](data/scaling.jsonl) | Dimensions 2–9, all 52 rank budgets, 44 positive minima |
| [drift.jsonl](data/drift.jsonl) | 12 binary32 witnesses, 144 hexadecimal words |

Matrices are row-major. Rational entries use reduced strings such as `"-3/5"`.
Each Python run corrupts every field in every record, including each spectral
tail and each stored binary32 word. The 518 corruptions go directly to the
mathematical checks after hashing. Eight further tests cover malformed inputs
and values outside the certificate domain.

## Rational columns and the merge

Write $W_0\in\mathbb Q^{d\times n}$, $B\in\mathbb Q^{d\times r}$,
$A\in\mathbb Q^{r\times n}$ and $V=W_0+BA$. LoRA uses $V$. For each column
$v$ of $V$, let $c=\|v\|_2>0$ and $u=v/c$. DoRA uses $mu$ with norm $|m|$.
All column scales multiply on the right.

The generator starts in a rational orthonormal frame obtained by reflecting
through $I-2hh^\top/(h^\top h)$. For positive $t$ set
$p=\pm(t^2-1)/(2t)$ and $q=(t^2+1)/(2t)$. Then $1+p^2=q^2$.
A column $\lambda(pe_k+e_\ell)$ with $\lambda>0$ has norm $\lambda q$.
Changing $p$ while keeping $\ell>r$ and $k\le r$ confines every update to
the first $r$ axes. A second orthogonal change of basis mixes these axes
in the factors. The verifier multiplies the factors, counts rational pivots
and checks both endpoint norms by integer square roots and squaring back.
It rejects nonsquare rationals.

Setting $B=0$ and $m_j=\|(W_0)_j\|_2$ gives $m_ju_j=(W_0)_j$ exactly.
After training, store $W_{\rm merged}=V\,\mathrm{diag}(m_j/c_j)$ once.
Each stored column is checked, as is $W_{\rm merged}x=W_0z+B(Az)$ with
$z_j=m_jx_j/c_j$. Inference uses one dense product of the original shape,
with zero extra adapter FLOPs. Forming the merged matrix costs work once.

## Gradients and collinear updates

Differentiate the norm as $dc=u^\top dv$. The quotient rule gives
$J=(I-uu^\top)/c$. Since $u^\top u=1$, $J^\top=J$, $Jv=0$ and $J^2=J/c$.
For upstream gradient $g$, write $a=\partial L/\partial m=u^\top g$
and $b=\nabla_v L=mJg$. Then $b^\top v=0$. For $m\ne0$,

$$
g=au+(c/m)b,\qquad \|g\|^2=a^2+(c/m)^2\|b\|^2.
$$

The verifier forms the full Jacobian and checks the identities over
`Fraction`. The 171 gradients include 51 radial, 42 tangent and 78 mixed
cases. At $m=0$ the direction derivative vanishes and the inverse scaling
in the energy formula is undefined. These derivatives include the derivative
of the normalization denominator.

For $g=\alpha u$ the pullback is $(a,b)=(\alpha,0)$. In LoRA the gradient
with respect to the additive matrix is the full upstream matrix $G$, as for
a dense update. The factor gradients are $GA^\top$ and $B^\top G$.
Either can vanish, for example $\nabla_A L=0$ at $B=0$. The rank-one
witness uses $A=e_j^\top$ and $G=g e_j^\top$, giving $\nabla_B L=g$.

Set $B=(s-1)(W_0)_j$ in the same witness. Positive $s$ leaves the unit
direction unchanged, negative $s$ reverses it, and $s=0$ cancels the
column exactly. The two one-sided directions disagree at zero. The verifier
checks 36 signed cases and rejects 18 zero columns before division.

## Coupling and rank

For nonzero endpoints $w,v$ with lengths $c_0,c$, put
$\Delta M=c-c_0$ and $\Delta D=1-w^\top v/(c_0c)$. Expanding the square gives

$$
\|v-w\|^2=(\Delta M)^2+2c_0c\,\Delta D.
$$

This law holds for any endpoints, including those from full fine-tuning.
At fixed LoRA update length, a radial change consumes part of the squared
length. DoRA can change a positive $m$ while holding the angle fixed.
The checks also account for the sign flip when $m<0$. The identity alone
implies no empirical slope across training runs.

For $T=W_0\,\mathrm{diag}(s)$, the required additive update
$D=T-W_0$ has columns $(s_j-1)(W_0)_j$. Its rank equals the rank of the
changed base columns. Changing all $d$ independent columns costs rank $d$.
With dependent columns the cost can drop. Taking $m_j=s_j\|(W_0)_j\|$
and $BA=0$ reaches $T$ for arbitrary scales on nonzero columns.

**Exact minimum.** The square witnesses have orthogonal base columns
and distinct positive scales different from one. The verifier checks that
$D^\top D$ is diagonal with positive entries $\lambda_1\ge\cdots\ge\lambda_d$
after sorting. Write the reordered columns as $\sqrt{\lambda_i}u_i$.
For any rank-at-most-$r$ candidate $X$, project onto its range with $P$.
Then

$$
\|D-X\|_F^2\ge\|(I-P)D\|_F^2
=\sum_i\lambda_i(1-\|Pu_i\|^2)\ge\sum_{i>r}\lambda_i.
$$

Indeed the projected squared lengths lie in $[0,1]$ and sum to
$\mathrm{tr}(P)\le r$. Moving their mass to the largest entries maximizes
the removed energy. Keeping those $r$ columns and zeroing the rest attains
the bound, including ties. The verifier constructs the rational factors
from the retained columns and selector rows. This proves the same minimum
over rational and real factors.

| Trainable parameters | Count |
| --- | --- |
| Full fine-tuning | $dn$ |
| LoRA | $r(d+n)$ |
| DoRA | $r(d+n)+n$ |

The fractional overhead is $n/[r(d+n)]$ for $r>0$, e.g. $1/16$ for
$d=n=4096,r=8$. At rank zero DoRA trains $n$ scalars and the ratio is undefined.

## Binary32 drift

With $v=g=(3,4)$ and $m=c=5$, the rounded unit vector has words
`3f19999a` and `3f4ccccd`. Materializing $I-uu^\top$ and multiplying by
$g$ yields $b=(-2^{-23},-2^{-22})$. Thus $b^\top v=-11/8388608$ and
$\|g\|^2-a^2-\|b\|^2=-5/70368744177664$. Both residuals are zero in exact
arithmetic.

The producer rounds each division, product, subtraction and left-to-right
accumulation to binary32. The verifier independently rounds rationals to
nearest with ties to even, decodes the stored words and checks both
residuals again on the decoded values. All 12 rounded directions have
$0<|u^\top u-1|<2^{-23}$ when evaluated exactly. Other operation orders
can give different results.

## Native checks

A four-dimensional Hadamard transform sends $(\pm1,\pm2,p,q)$ with
$5+p^2+q^2=t^2$ to a column of norm $2t$. Only the last two coordinates
change, so the last two transform columns supply a common rank-two basis.
For 16,391 columns the kernels check both norms, all four entries of
$W_0+BA-V$, and both cosine laws. The DoRA law uses $m>0$ and clears
denominators by $c^2$. For $h=g^\top v$ and $z=c^2g-hv$, the kernels check
$z^\top v=0$ and $c^4\|g\|^2=c^2h^2+\|z\|^2$.

Runtime CPU detection selects scalar, AVX2 or AVX-512F. Every available
path must agree bit for bit on ten residuals and seven intermediate
values per column. Inputs have absolute value at most 64. Dot products
are bounded by $2^{14}$ and $|z_i|\le1310720$. All vector multiply operands
fit signed 32 bits and widening products and sums fit signed 64 bits.
No additional 512-bit multiply extension is required.

Each path tests lengths 0–17, a wide residual, 255 input perturbations
and 1,088 single-bit output flips. The benchmark disables automatic
vectorization and reports median CPU time over seven trials of 2,048
calls on 1,024 cached columns. Speedups are relative to scalar on the
same run and measure the verification kernels only.

Licensed under [Apache-2.0](LICENSE).

