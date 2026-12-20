# Frontier portals

These are the exact claims opened by the raw model headers and official specs. Each claim has an executable check or a live runtime anchor.

## Portal 1: quantization axis

Hypothesis: every linear input dimension tiles at 256, but vocabulary rows do not.

Exact form: the input-dimension GCD is 256 across 721 matrices. The vocabulary row dimension has GCD 64 with 256.

Check: `verification/audit_safetensors_headers.py` reads every pinned header and computes both results.

## Portal 2: exact INT4 import

Hypothesis: the trained INT4 grid can move to another runtime without re-rounding if its codes and group-size-256 scales stay paired.

Exact form: dequantization uses `(q + offset) * scale` on the original 256-weight groups. Replicating a scale across smaller blocks preserves the same values. Re-quantizing after dequantization does not have this guarantee.

Check: compare packed codes and scales from the official INT4 headers with the converted artifact, then compare dequantized values tensor by tensor.

## Portal 3: one-layer streaming

Hypothesis: one language layer fits the 8 GiB build budget with room for temporary workspaces.

Exact form: each layer contains 967,888,896 bytes of BF16 weights. The build must release each layer before loading the next and must measure peak RAM rather than declare it.

Check: record peak RSS for a cold streaming pass over all 12 shards.

## Portal 4: drafter basis

Hypothesis: DFlash-2 requires the target residual basis at layers 1, 13, 25, 37, and 49.

Exact form: the assistant config names those target layers. Any residual rotation or final-norm fold must prove greedy parity before it is accepted.

Check: run plain and DFlash-2 greedy decoding from the same frozen prompt and compare the output prefix.

## Portal 5: installed MLX affine layout

Hypothesis: the frozen Tier 1 bit budget remains compatible with the installed MLX only when affine scales and biases stay BF16 and every quantized matrix keeps its input dimension last.

Exact form: at group size 64, BF16 scale plus BF16 bias adds `2*16/64 = 0.5` bit per weight. FP32 scale plus FP32 bias would add `1.0` bit per weight. The installed `mx.quantize` has no `axis` argument and requires the last dimension to be divisible by the group size.

Check: a live synthetic probe compares BF16 and FP32 inputs, checks scale/bias dtypes and finiteness, and confirms that an invalid last dimension is rejected. Final overhead must still be recomputed from the packed artifact bytes.

## Portal 6: repaired Tier 1 implementation path

Hypothesis: the strongest intact Tier 1 path is a new streaming packer driven by the frozen 17-layer allocation, not the generic gauge helper or the runbook's stale 16-layer pin list.

Exact form: layer 49 occurs exactly once, layer 51 is not double-counted, and the selected arms must reproduce `total_bits_exact = 193846362112`. Calibration, Hessian measurement, parity gates, DRQ, and cold artifact verification remain required. Their absence cannot be relabeled as a completed Tier 1 build.

Check: independently recompute the allocation from the packed bytes and reject controls that remove layer 49, double-count layer 51, transpose the quantization axis, or introduce FP32 affine overhead.

## Portal 7: exact power-of-two diagonal gauges

Hypothesis: diagonal gauges with power-of-two scales survive BF16 storage and preserve layer outputs, while arbitrary-scale folds do not.

Exact form: for the clamped diagonal `d = sqrt(dest_rms / source_rms)`, the candidate scales are `2**clip(floor(log2(d)), -4, +4)` and `2**clip(ceil(log2(d)), -4, +4)`. D_v scales v rows and the paired o columns by reciprocal scales. D_mlp scales up rows and down columns by reciprocal scales. Full G1 and U128 are outside this candidate.

Evidence: a zero-shared-code Gate 10 advocate measured max abs 0.0 on real layers 0 and 3 in BF16 and FP32 across all 16 frozen passages. Arbitrary-d combined BF16 controls measured 0.1875 and 0.25. This supports a new preregistration, not the frozen plan or a quality claim.

Check: `verification/independent/gate10-floor-ceil-2026-12-20/` preserves the independent code and receipts. The owner-approved fresh preregistration must repeat parity on fresh calibration, then compare no-gauge, floor, and ceil using the same fixed 6-bit, group-size-64 MLX quantization.

Selection uses FP64 layer-output MSE against the same original unquantized no-gauge BF16 output for every arm. The global denominator is `2 * total_tokens * 6656` across layers 0 and 3, with `total_tokens * 6656` enforced separately at each layer.

The tie set is formed against the numeric minimum using `abs(a-b) <= 1e-12 * max(1, abs(a), abs(b))`, then prefers no-gauge, floor, then ceil within that set. All unquantized parity and controls on both layers must pass before quantization starts. Any failed required check stops the run with no selected arm.
