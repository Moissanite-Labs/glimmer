# SmoothQuant activation migration certificates

A positive diagonal change of scale preserves a linear projection exactly. Balancing each channel minimizes its larger peak. Rounding changes the objective. On the five-point W8A8 grid below, every tested value of $\alpha$ wins uniquely on at least one input.

## Run

Use Python 3.10 or newer, Make, `sha256sum` and a C11 compiler with address and undefined-behavior sanitizers on Linux. All inputs are synthetic. The checks run offline.

```sh
make check
make bench
```

`make check` verifies the hashes, regenerates the data in memory, checks the certificates and runs fault injections. It repeats the Python checks under `-I -B`, `-I -O -B` and `-I -B -W error`. It builds and runs optimized and sanitized C binaries with one thread. Use `make regenerate` to rewrite the checked-in data.

## What the scales guarantee

Write $a_j=\max_t |X_{tj}|$, $w_j=\max_k |W_{jk}|$ and $S=\operatorname{diag}(s)$. For $s_j=p_j/q_j>0$, the checker verifies $p_j\hat X_{tj}=q_j X_{tj}$ and $q_j\hat W_{jk}=p_j W_{jk}$. Each summand in $(XS^{-1})(SW)$ therefore equals its counterpart in $XW$. The checker also computes both full products on integer lattices and requires zero rational residual in every entry.

For a channel with $a,w>0$, let $u=a/s$, $v=sw$, $H=\max(u,v)$ and $s_* = \sqrt{a/w}$. Then $uv=aw$ and

$$
H^2-aw=H|u-v|=\frac{Hw}{s}|s-s_*|(s+s_*).
$$

This is strictly positive for **every** $s>0$ other than $s_*$. At $s_*$ both peaks equal $\sqrt{aw}$. Uniqueness holds per channel. A smaller channel can have slack when minimizing a single maximum over the entire tensor. The rational certificates use square ratios, including perturbations with relative size $1/(2^{150}+1)$.

For a preceding affine normalization, precompute $\gamma'_j=\gamma_j/s_j$ and $\beta'_j=\beta_j/s_j$. The usual affine evaluation gives $\gamma'_j z_j+\beta'_j=(\gamma_j z_j+\beta_j)/s_j$. RMSNorm omits the bias. With all consumers adjusted, the multiply and optional add are unchanged, giving zero extra runtime FLOPs. The check starts at the normalized value $z$.

## Quantization bounds

Round to the nearest integer with ties to even, clamp to $[-127,127]$ and multiply by the step to dequantize. A peak $P>0$ gives step $P/127$ and absolute error at most $P/254$ for inputs in range. For post-migration peaks $u_j,v_j$ and half-steps $e_j,f_j$, expanding the two rounded factors bounds each output error by

$$
\sum_j (u_j f_j + v_j e_j + e_j f_j).
$$

Per-tensor steps use the two global peaks. Per-channel steps use individual activation columns and weight rows. This can only tighten the bound. In the per-channel case the codes are invariant under positive rescaling and the dequantized output is unchanged. The checker tests both properties on the grid.

The SmoothQuant scale is $s_j=(a_jw_j)^\alpha/w_j$. Set $K=\max_j a_jw_j$. For $0\leq\alpha\leq1$, the tensor peaks are $K^{1-\alpha}$ and $K^\alpha$. For $K>1$ the activation half-step strictly decreases and the weight half-step strictly increases. At $K=1$ both stay fixed. Below 1 the directions reverse.

For **any** positive scales, $(\max_j u_j)(\max_j v_j)\ge K$. Every point on this frontier attains the minimum half-step product $K/(4\cdot127^2)$. The sum of squared half-steps is minimized at $\alpha=1/2$. Measured errors also depend on the positions of entries inside rounding bins.

### Compression and measured MSE

Take $X=[(M,1),(M/2,-1)]$ and $W=[(1,0),(1,1/2)]$, written by rows. Moving from $s=(1,1)$ to $(\sqrt M,1)$ divides the activation step by $\sqrt M$ and multiplies the weight step by $\sqrt M$. Each ratio below is the unmigrated value divided by the migrated value. MSE is the mean squared difference between a migrated tensor and its dequantization.

| $M$ | Step factor | MSE sum ratio | MSE product ratio |
|---:|---:|---:|---:|
| 16 | 4 | 265/29 | 11/5 |
| 64 | 8 | 4105/77 | 57/5 |
| 100 | 10 | 15833/257 | 3958/3655 |
| 256 | 16 | 194569/269 | 737/5 |

Squared output error also falls in all four cases. These measured reductions depend on the entries. For $X=(128,1/2)$ and $W=(1,1)^T$, the initial weight MSE is zero. The midpoint makes both MSEs positive while reducing output error.

### Optimizing the rounded projection

The eight frontier examples use $\alpha=i/4$ for $i=0,1,2,3,4$. Both $a_j/w_j$ and $a_jw_j$ are rational fourth powers. The product condition ensures rational scales on this grid. The verifier computes the complete argmin of $\|Q(\hat X)Q(\hat W)-XW\|_F^2$, including ties.

The first two examples have $X=[(A,1),(B,C)]$ and $W=[(1,D),(1,1/3)]$. In the first, measured activation MSE strictly decreases and weight MSE strictly increases. In the second, each reverses direction at least once.

| $(A,B,C,D)$ | Best grid $\alpha$ | All optimal $z=A^\alpha$ on the continuous domain | Minimum continuous squared error |
|---|---:|---|---:|
| $(16,8,-1,1)$ | $1/2$ | $(968/127,254/33)$ | $9341204/2341301769$ |
| $(81/16,27/16,1,0)$ | $1/4$ | $(14337/4064,14499/4064)$ | $58340249/599373252864$ |

[continuous.py](continuous.py) partitions $1\le z\le A$ at every half-integer crossing of $127X_{t1}z/A$ and $127W_{1k}/z$ using zero-based indices. The first channel's codes and the step product stay fixed. Each varying argument is monotone. The checker verifies that both endpoint values fit the closure of the midpoint's rounding bin, then evaluates boundary ties separately. The two proofs cover 444 open intervals and 446 singletons.

## Failure cases

* **Erasure.** With activation peaks $128,1/2,\ldots$ and unit weights, $s=1$ at $\alpha=0$. Every ordinary entry has code magnitude before rounding at most $127/256<1/2$. At $\alpha=1$ the weight rows suffer the same loss. At the midpoint, scales proportional to $(16,1,\ldots)$ give ordinary peak code 8 on each side. A common scale factor cancels from codes and dequantized products. Calibrating the activation peak to $1/2$ instead clips 128 to $1/2$.
* **Exact recovery.** With $X=(128,1/2)$ and $W=((127/112)^2/2,1/2)^T$, the midpoint scales $(1792/127,1)$ give step $1/14$ and codes $(127,7)$ on both sides. Output error is zero. The ordinary weight vanishes at $\alpha=1$ and $3/2$.
* **Singular scales.** At the midpoint, zero weight gives a positive number divided by zero or $0/0$. A zero activation peak with positive weight gives scale zero and then $0/0$ in the activation. Rational arithmetic raises an exception. Scale one on each dead channel preserves its zero contribution.
* **Binary32 drift.** For $x=7$, $s=3$, $w=9$, direct multiplication yields `427c0000` in hexadecimal. Rounding each division and multiplication gives `427bffff`. The generator packs binary32 results. The independent checker rounds rational significands with integer remainders and verifies all 12 bit pairs.

## Evidence and native engine

[generate.py](generate.py) and [verify.py](verify.py) share no project code. [data/](data/) holds 235 JSONL records and a SHA-256 manifest. Rationals are canonical strings. In [quant.jsonl](data/quant.jsonl), `i=-1` means an additional unscaled baseline, since $\alpha=0$ gives $s_j=1/w_j$. Fields `ex, ew, out` hold tensor MSEs and squared output error. Fields `pcx, pcw, pout` use channel steps. The checks cover 632 projection entries, 480 strict minimax probes, 581 affine entries, 73 quantization points and 246 clipping codes.

The [C11 verifier](native/check.c) generates separate batches of 263 projections of shape $2\times13$ by $13\times2$. It checks scalar, AVX2 and AVX-512F kernels against its own reference, selecting supported targets at runtime. It exercises empty and partial batches and compares every output bit. Corruptions cover each output array, a broken scale pair and an injected erasure.

* For the gauge check, $p,q$ divide 60. Multipliers $60q/p$ and $60p/q$ clear denominators. Dot products and channel peak products must scale by $60^2$.
* W8A8 uses input units $1/32$ and $1/16$ and relative outlier scales 1, 16 and 256. Squared errors have common denominator $(512\cdot127^2)^2$. The midpoint beats both endpoints on 262 matrices and loses to both on one.
* Signed 32-bit factors widen to 64-bit products and sums. The generator bounds all operands. Vector tails use scalar code. Unsupported targets are skipped.

`make bench` reports median process CPU time per matrix and speedup over scalar for each kernel. Seven trials rotate the order of implementations. Each trial runs 128 batches. Timings exclude fixture construction and reference checks.

[Apache-2.0](LICENSE)

