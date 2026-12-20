# Muse Glimmer research update - 2026-12-20T16:16Z

## Read this first

This is a **raw research snapshot**, not a runnable release. It preserves the earlier GitHub handoff and adds two deliberately separate states:

| Directory | Meaning | Safe to execute? |
| --- | --- | --- |
| `r3-static-evidence/` | Exact files and receipts for plan `9cdc0dd3…43ba`. Static and synthetic checks passed | **No. Later adversarial reviews found remaining evidence-chain gaps** |
| `current-worktree/` | Latest local files at snapshot time | **No. The arm runner is mid-r4-edit and does not match the r3 plan** |
| `r4-work-in-progress/` | The single arm-runner file changed after r3 review | **No. Untested and incomplete** |

No fresh calibration set, data manifest, data-mode receipt, arm-selection result, model output, Tier 1 build, Pareto run, DRQ run, custom Metal build, fine-tune, cloud run, or NVIDIA run has been produced.

## Exact state at snapshot

| Item | SHA-256 / state |
| --- | --- |
| r3 plan | `9cdc0dd3f23b32e9d30d4f4862ca0bc43417bca2770a2fd52844fe3ee1d943ba` |
| r3 arm runner pinned by that plan | `62fa3b8883bd1f4a5d02b98e76c4b89d3f42e3f44b80b9032ad076597166ebbd` |
| Current r4-WIP arm runner | `9e4495fec478540d0dad87f503e0651f440c29499004dc525773be59ba2145ee` |
| r3 prepare script | `9fc1f933fb556489c26f1ef5a5e986756046c46cc2259ba709cee37b67c67aad` |
| r3 independent verifier | `9187f5d7b19deeaa33a096d86a3f6feeaa607bfc8a03bf0e52bdb3ed66e20630` |
| r3 live gauge helper | `149733eebd79f9b8b713d5d9d440f703f5d2d4444f90779024cd116557570a1a` |
| Local source HEAD | `1da00e02dd323ae68f129e0e1df368428deaeb1b` |
| GitHub base preserved by this snapshot | `965ad2ca9a33b991ce17a721a728e06e939340de` |

The r3 arm file was recovered byte-for-byte from the session record and its hash was checked against the plan pin before publication. The current arm file has a different hash and the r3 plan therefore **must not be used with it**.

## What is verified

Earlier handoff evidence remains in the repository root and is not re-certified here:

- Official model download/cache checks passed.
- The local baseline missed its targets. DFlash speedup was 1.450264x against a 1.8x target.
- Layer-0 streaming format checks and layers 0–3 calibration had independent reproduction evidence.
- The original arbitrary-d full BF16 Gate A **failed**. Exploratory floor/ceil bit-exact results are not a frozen Gate A pass or a quality result.

For the exact r3 plan specifically, the following static/synthetic evidence passed before its adversarial review:

- Producer and independent plan verification: 3 script pins, 1 supporting pin, 1,919 `mlx_vlm` runtime pins, 440 parent-source pins, 68 parent-data pins, 29 held-out files hashed only, and 25 evidence pins.
- Three isolated plan-mode receipts (`-I -B`, `-I -O -B`, `-I -B -W error`) with identical measurements and a passing comparison.
- Full temporary overlap replay: 36 fresh files, 68 parent files, 440 source pins, 16 WikiText rows, 2,391 tokens, and zero overlap.
- Supporting-pin must-fail, atomic metadata/rollback, receipt-chain, deterministic-image, escaped-JSON, image-path, mandatory-plan-hash, and journaled-publication recovery tests in all three modes.
- Arm and verifier self-tests in all three modes, including forged-plan, forged-metric, fabricated-check, wrong-arm, and outside-receipt rejection.

These are **static and synthetic results only**. They do not prove live MLX quantization, real parity values, live dequantized dtype, real peak RSS, or model quality.

## Owner-frozen experiment rules

1. Selection uses FP64 layer-output MSE against the same original unquantized no-gauge BF16 output for every arm. Per-layer denominator is `total_tokens * 6656`. Across layers 0 and 3 it is `2 * total_tokens * 6656`. Weight MSE is diagnostic only.
2. Tie set is measured against the numeric minimum with `abs(a-b) <= 1e-12 * max(1, abs(a), abs(b))`. Preference is `no_gauge`, `floor`, `ceil`.
3. Any failed required check stops with no selected arm and a failure status. Failure receipts never compare as PASS. `NO_ELIGIBLE_ARM` applies only when no required check failed but no arm is eligible.
4. All unquantized parity and controls on layers 0 and 3 must finish before any quantization.
5. Tier 1 remains first. Custom Metal comes later. Work is 100% local. Full G1 and U128 are omitted as arms, not from publish gates. Peak RSS must remain below 8,589,934,592 bytes. This is a Darwin `ru_maxrss` high-water mark, not a direct Metal unified-memory measurement.

## What the latest reviews taught us

The r3 reviews confirmed substantial repairs but found remaining issues:

- Arm comparison re-derived arithmetic inside receipts but could not prove the base measurements came from a real run. The planned fix is a **fresh full arm-selection execution during compare**, with three git-tracked mode receipts required to match it.
- `sys.path` shadowing and existing `.pyc` files could bypass source pins. Partial r4 code removes `scripts/` from import resolution, loads the helper by exact path, checks import origins, and uses an empty `sys.pycache_prefix`. This is not yet integrated or tested.
- MLX, NumPy, Torch, tokenizers, and safetensors also compute the result and need pins. A six-package schema has been started in the arm runner only. Producer, verifier, plan builder, measurements, and tests are not yet updated.
- Some files were hashed and then parsed in a second read. Same-byte parse fixes are only partially applied.
- A receipt error path could delete another process's receipt. This still needs removal.
- Parity/control flags need to be re-derived from their numeric evidence. Helper standalone mode, named receipt paths, prereg self-test compare, independent fresh-Python selection replay, and the dead `NO_ELIGIBLE_ARM` path also remain open or need documentation.
- Layers outside 0–3 plus the embedding are outside this arm-selection scope. Full-model content pins are still required before any full Tier 1 build.

See `reviews/REVIEWS.md` for the detailed finding ledger.

## NVIDIA 3080 8 GiB team

Start with the existing root `HANDOFF_3080_8GB.md`. No NVIDIA run has occurred.

Do not assume that the M1 Max scripts run unchanged. Tier 1 needs about 22.57 GiB for weights before workspaces. The discussed 4.5 bpw track needs about 15.6 GiB. Neither fits 8 GiB VRAM.

Use the hardware guide for the memory boundary. Treat the current exact-scaling code as research input, not a 3080 runbook.

## Next gated actions

1. Finish and integrate r4. Regenerate a new plan rather than overwriting r3 evidence.
2. Run all affected static, negative, integrity, and three-mode tests with new exclusive receipts.
3. Obtain a fresh adversarial review and resolve every finding.
4. Commit the reviewed runnable plan locally, then generate the 36 fresh calibration files plus manifest through the journaled writer.
5. Run independent data verification in three modes and commit the data/receipts before model outputs.
6. Run the three arm modes sequentially, then the fresh full comparison. Inspect all 38 required checks, 20 global controls, denominators, model/runtime pins, and peak RSS.
7. Do not automatically start Tier 1, Pareto, DRQ, custom Metal, cloud work, or publication.

## Publication hygiene and file map

- `current-worktree/`: latest local scripts, verification, receipts, cartography, and plans. It is incomplete and unstable.
- `r3-static-evidence/`: exact r3 plan, matching scripts, tests, builder, and r3 receipts. It is evidence of static checks, not approval to execute.
- `r4-work-in-progress/`: the post-review arm-runner edit alone.
- `reviews/REVIEWS.md`: adversarial finding ledger and repair status.
- `MANIFEST.json`: original and published byte counts/hashes for every payload file.
- `ORIGINAL_SHA256SUMS.txt` and `PUBLISHED_SHA256SUMS.txt`: separate evidence-chain and published-copy hashes.

Local paths and common token patterns were redacted. Redaction changes file bytes.

Receipt and plan hashes refer to the **original** bytes recorded in the manifest. They do not directly match the redacted published copies. Restore placeholders and use the original-hash manifest when analyzing the evidence chain.

No model weights, Hessian caches, quant caches, source parquets, or other large binary artifacts were added.

The intentional two-byte failed baseline JSON was not duplicated. It already exists in the earlier root handoff. The local file remains unchanged at SHA-256 `95d2b1934931691669cc35a87619518015336213dda0a60fe1b09f9b8e3e993d`.
