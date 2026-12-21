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

## Archived H200 cathedral experiment

The mixed four- and five-bit codec is a separate experimental research track.
[Its retrospective specification](prereg_dyadic_cathedral_h200_experimental.json)
records H200 Run 4, with a raw payload of 16,722,095,104 bytes (4.4926768 bpw)
and mean forward KL of 0.0537677. It does not satisfy the frozen M1 Max
G0-G6 preregistration (6.51 bpw, local only, KL at most 0.0055).
The original receipt used unequal control search and refinement. New staging
requires matched refinement against identity and searched SmoothQuant controls.
Their model-wide outcomes are unmeasured.

The evaluator expands weights to BF16 and requires one H200. Run 4 peaked at
80,366,088,704 bytes (80.4 GB). The GGUF baseline also totals 19,234,547,392
bytes (19.2 GB) before runtime. Neither fits entirely in an 8 GiB RTX 3080.
The baseline and DFlash sweep accept `--n-gpu-layers` and
`--n-gpu-layers-draft`, both defaulting to zero for CPU weight placement.
Partial offload still needs enough memory for the vision projector, context,
and runtime buffers. The 3080 path is unmeasured.

`bash scripts/h200.sh FULL_COMMIT --dry-run` performs a network preflight,
including Hub identity, destination and hardware price checks. Only the
explicit `--submit` option schedules a job. See the
[archived evidence](receipts/h200-run4-cathedral-7d1bfe96fc/README.md)
and [receipt version notes](receipts/README.md).
