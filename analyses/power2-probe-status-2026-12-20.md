# Power-of-two probe status, 2026-12-20

## Nearest-rule probe completed: vacuous candidate rejected

Files: scripts/probe_power2_gauges.py and receipts/power2-gauge-probe-layer0-3.json/log. Script SHA 64230e948b1e0ff76f331faf0291438d12c4ddba45a39e793ee6c83c8bd16ad9. Final status PROBE_FINAL_WITH_DEVIATIONS_NOT_FROZEN_GATE_A.

Rule: d_p2 = 2**np.round(np.log2(d)) on the frozen clamped d, clip [0.125,8]. Layer 0: D_v 0/256 nonidentity; D_mlp 1/19968. Layer 3: D_v 0/256; D_mlp 0/19968. Candidate BF16/FP32 max abs was 0.0 because the arm was identity or near-identity. Arbitrary-d combined BF16 controls failed at 0.1875 on layer 0 and 0.25 on layer 3. No-op was exactly zero. Bit-exact storage checks had zero mismatches.

Three modes: 151 fields compared, every measurement field identical. Only peak RSS differed. Peak max 7,186,989,056 bytes below 8,589,934,592. Lead requested and received fixes so candidate thresholds are required checks and informational peak-RSS variation does not control final deviation status.

## Earlier evidence reconciled

The independent verifier confirmed that the earlier nonidentity rescue did not use nearest rounding on clamped d. It used floor/ceil on clamped d and a separate round on the pre-sqrt RMS ratio. Layer-0 only:

- D_v floor 108/256, ceil 148/256 nonidentity, max abs 0.0.
- D_mlp floor 12144/19968, ceil 7824/19968 nonidentity, max abs 0.0.
- Literal round on clamped D_v was 0/256 and vacuous.
- Round on pre-sqrt ratio changed 1/256 D_v channels and was bit-exact.
- Partial exact-storage G1 changed 2301/6656 channels and was bit-exact on layer 0 only.
- No layer-3 power-of-two D_v or D_mlp arm had been run. GATE-A-002 prose is overbroad if read as covering layer 3 and needs a scope correction after the new probe.

Original independent scripts and JSON results were preserved under verification/independent/gate-a-rescues-2026-12-20/ with SHA256SUMS and README.md. They came from <TMP> and were not rerun from the project copy.

## Active repaired probe

Child power2-probe was asked to preserve the nearest script/receipt and create a separate floor/ceil combined probe on real layers 0 and 3. Rule: d_floor=2**floor(log2(d)), d_ceil=2**ceil(log2(d)), exponent clip [-4,+4], same D_v/D_mlp geometry, no G1/U128. Layer-0 counts above are mandatory anchor checks. Both arms must be nonidentity on both layers, pass original BF16/FP32 reference thresholds, pass per-tensor BF16 bit-exact storage, and retain the arbitrary-d must-fail control. Three isolated modes and a distinct final receipt are required. No result yet.

This remains EXPLORATORY_NOT_FROZEN_GATE_A. Any real plan use needs explicit owner approval and fresh preregistration.
