# siliglimmer

Optimization for Muse Glimmer. This branch currently contains a raw research handoff from the M1 Max work session. The owner asked for raw material now and repository structure later.

Start with `analyses/state.json`, `HANDOFF_3080_8GB.md`, and `verification/AUDIT_LOG.md`. The NVIDIA 3080 guide separates verified results from unrun work and gives the 8 GiB memory boundary.

## Raw contents

- `scripts/`: build, calibration, packer, gauge, and probe scripts.
- `verification/`: preregistration checks, audits, and independent reproduction code.
- `receipts/`: valid results, failed attempts, and gitignored logs.
- `eval/`: frozen calibration and held-out inputs.
- `cartography/`: hypotheses and executable checks.
- `analyses/`: session notes, compaction handoffs, research reviews, and owner decisions.
- `reference/`: the owner runbook and pinned public reference code and texts. See `reference/PINNED_SOURCES.json`.
- `CAPABILITY_LEDGER.md`: purpose, peer obligations, evidence, and next action.

## Evidence boundary

The original full BF16 gauge plan failed. A narrower exact-scaling probe was independently reproduced, but it is exploratory and is not a frozen Gate A pass or a quality result. Full Tier 1, Pareto, DRQ, fine-tuning, fresh calibration, and NVIDIA 3080 runs have not run.

Model weights and large Hessian caches are not uploaded. `LARGE_ARTIFACTS.json` records their sizes and verification paths. Model revisions are pinned in the preregistration and `analyses/download-complete-2026-12-20.md`.

Local home and temporary paths were redacted as `<PROJECT_ROOT>`, `<HOME>`, and `<TMP>`. Common token patterns were redacted where found. `HANDOFF_MANIFEST.json` preserves original and copied hashes. Restore the placeholders before running scripts that contain them. `HYGIENE_RECEIPT.json` records the actual publishing checks.


## Latest research snapshot: 2026-12-20T16:16Z

See [`updates/2026-12-20T1616Z/STATUS.md`](updates/2026-12-20T1616Z/STATUS.md) for the newest code, receipts, adversarial reviews, and exact r3-versus-r4 state. **The current arm runner is mid-edit and is not runnable or matched to the r3 plan. No fresh data or model outputs have run.**
