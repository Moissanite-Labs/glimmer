# Capability ledger: muse-glimmer-15-quantization

## Human purpose

Produce a verifiable Muse Glimmer 1.5 checkpoint that fits the owner's hardware and preserves the registered quality gates. The work must remain reproducible by another agent on different hardware.

## Responsibilities

- Pin model, tokenizer, calibration, and evaluation inputs.
- Stream weights within the measured memory limit.
- Prove gauge and storage parity before quantization.
- Keep bit allocation and quality thresholds unchanged unless the owner approves a new preregistration.
- Reproduce important results with independent code.
- Preserve failed and partial evidence with its exact scope.
- Separate hash-only integrity reads from held-out model evaluation.

## Current implementation links

- Plan and allocation: `prereg_muse_glimmer_15_m1max.json`.
- Streaming and calibration: `scripts/streaming_mlx_pilot.py`, `scripts/calibrate_layers.py`.
- Frozen gauge failure: `receipts/gauge-parity-layer0-3.json`.
- Exact-scaling producer: `scripts/probe_power2_floor_ceil_gauges.py` and `receipts/power2-floor-ceil-probe-layer0-3.json`.
- Independent reproduction: `verification/independent/gate10-floor-ceil-2026-12-20/`.
- Research record: `verification/AUDIT_LOG.md` and `analyses/`.
- Hardware adaptation: `HANDOFF_3080_8GB.md`.

## Affected peers and mutual obligations

- M1 Max lead: completes the fresh exact-scaling preregistration and parity run.
- NVIDIA 3080 team: reviews the memory plan and reproduces the algebra and one-layer pilot before a full build.
- Repo maintainers: preserve source pins, evidence scope, and failed controls when restructuring this raw handoff.

No threshold or manifest change is valid without owner approval. No checkpoint upload is valid without an exact target and authorization. Peers must receive failed controls and unrun checks with any passing result.

## Current observation

The original arbitrary-scale BF16 gauge plan failed. A narrower floor/ceil power-of-two arm was independently reproduced on layers 0 and 3. The owner approved a fresh exact-scaling Tier 1 preregistration. The 3080 cannot fit Tier 1 directly in 8 GiB VRAM.

## Proposal

Complete the fresh no-gauge/floor/ceil comparison on the M1 Max. In parallel, have the 3080 peer review a CPU-offload and one-layer streaming pilot. Keep custom Metal and CUDA kernel work behind their respective parity gates.

## Peer response

The owner approved Exact-scaling Tier 1 and authorized this raw handoff to `Moissanite-Labs/siliglimmer`. No 3080 peer response has been recorded. This ledger does not simulate one.

## Composition evidence

A zero-shared-code advocate reproduced the exact-scaling result on real layers 0 and 3 in BF16 and FP32. Full-model composition, fresh calibration, Pareto, DRQ, final quality gates, and all 3080 runs remain untested.

## Retained lesson

Power-of-two representability can preserve BF16 storage, but a rounding rule can collapse to identity. Nonidentity counts and changed-element counts are required. Layer scope must travel with every rescue claim.

## Next action

Finish the plan scripts, freeze the plan before fresh data, verify the fresh split, and run parity plus fixed-6@64 arm selection. Ask the 3080 peer to accept or counterpropose the memory pilot contract.
