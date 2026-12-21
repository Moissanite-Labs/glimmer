# Independent Gate A rescue evidence

These files were copied from the independent verifier's `<TMP>` workspace on 2026-12-20 so the evidence would not be lost. `SHA256SUMS` covers the copied bytes. The scripts are evidence, not a portable turnkey harness. They contain their original absolute paths and were not rerun from this directory.

## Scope

- `independent_gateA_audit.py` and `independent_gateA_result.json`: independent reproduction of arbitrary-d BF16 failures, the corrected omit-gate control, and layer-0 power-of-two variants.
- `pow2_followup.py` and `pow2_followup_result.json`: layer-0 D_v floor, ceil, literal-round, and pre-sqrt-ratio-round variants.
- `rescue_layer0.py` and `rescue_layer0_result.json`: layer-0 D_mlp floor/ceil/round and the partial exact-storage G1 search.
- `rescue_layer3.py` and `rescue_layer3_result.json`: layer-3 BF16/FP16 rescue evidence. This script did not run a layer-3 power-of-two D_v or D_mlp arm.

## Recovered power-of-two rule

The nonidentity floor/ceil arms use the frozen harness's clamped `d = sqrt(dest_rms/source_rms)` and exponent clip `[-4, +4]`:

- `d_floor = 2**floor(log2(d))`
- `d_ceil = 2**ceil(log2(d))`

Layer-0 anchors are D_v floor 108/256 and ceil 148/256 nonidentity channels. D_mlp floor is 12144/19968 and ceil is 7824/19968. All measured output max-abs differences were 0.0 on the 16 frozen passages.

The literal `2**round(log2(d))` variant is vacuous for layer-0 D_v and for both layer-3 gauges. A separate variant rounds the pre-sqrt ratio `dest_rms/source_rms`; it changes only 1/256 layer-0 D_v channels. These variants must not be conflated.

The partial G1 result is layer-0 only: 2301 of 6656 channels, max abs 0.0. It is not the frozen full-fold plan. U128 remains unresolved. No threshold or preregistration was changed.

The original historical results and source are preserved in git history.
The current script copies use explicit checks in place of Python assertions
so that the checks also execute under optimization. The checksum inventory
covers the current local copies. These historical GPU probes were not rerun.
