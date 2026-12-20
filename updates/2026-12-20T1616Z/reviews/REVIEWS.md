# Adversarial review and repair ledger

## R2 reviews (before plan `80360b25…c96c`)

| Finding | Repair made in r3 | Residual at this snapshot |
| --- | --- | --- |
| Arm compare accepted arbitrary hashes and did not re-derive arm choice | Current-context binding, exact check identities, arithmetic and tie re-derivation | Base metrics still self-reported. Fresh execution required |
| Layer weight bytes unenforced | Model index plus 48 tensor pins, hash on every streamed load, final 49-tensor reread in arm path | Helper standalone mode still needs the same mandatory policy |
| `mlx_vlm` forward code unpinned | 1,919 package/provenance files and `direct_url.json` commit checked | Other numeric packages still being added in r4 |
| Pinned helper executed before verification | Heavy imports deferred until pins passed | Shadowing, bytecode, and startup trust needed further repair |
| Escaped JSON could hide tool-name overlap | Token-boundary scanner with exact `json.loads` decoding and decoy tests | Fixed in static tests |
| Receipt/publication writes could leave partial state | Atomic arm receipt publication and journaled data-publication recovery | Helper/other writers and pre-journal crash cleanup need review |
| Images depended on host font/renderer | Fixed bitmap glyphs and fixed uncompressed DEFLATE blocks | Fixed in static tests |
| Plan hash optional | Mandatory for plan/data/auto/compare | Fixed |

## R3 arm review (plan `9cdc0dd3…43ba`)

| Severity | Finding | Status at snapshot |
| --- | --- | --- |
| High | Three hand-built receipts could pass compare without genuine execution or git custody | **Open.** Fresh full compare execution and tracked receipt/log custody are planned, not complete |
| High | `scripts/` could shadow pinned packages. Import origins were not checked | **Partial r4 code only.** `sys.path` insertion removed, exact helper loader/origin checks added. Untested |
| High | Existing `.pyc` files could be read despite `-B` | **Partial r4 code only.** Empty `sys.pycache_prefix` added. Interpreter/site startup remains explicit trust |
| Medium | MLX/NumPy/Torch/tokenizers/safetensors unpinned | **In progress.** Six-package schema started in arm runner only |
| Medium | Hash-then-parse double-read TOCTOU | **In progress.** Same-byte plan parse started. All readers not yet converted |
| Medium | Failure handler could unlink another process's valid receipt | **Open.** Delete-on-error path still present in current WIP |
| Medium | Helper standalone PASS did not require layer pins. Helper receipt writes non-atomic | **Open** |
| Low | Parity/control/bitexact flags not fully re-derived from numbers | **Open** |
| Low | `NO_ELIGIBLE_ARM` unreachable with current required eligibility flags | **Open / document or redesign** |
| Low | Compare accepted alternate plan/manifest paths | **In progress.** Named path constants added but not enforced everywhere |

## R3 plan review (same plan)

| Severity | Finding | Status at snapshot |
| --- | --- | --- |
| High | Fabricated base metrics and selected arm could pass. Compare did not re-execute | **Open.** Same fresh-execution repair required |
| Medium | Numeric stack unpinned. Quantization axis relied on library default | **In progress.** Package pins started. Explicit `axis=-1` still pending |
| Low | Prereg `self-test` compare bypassed current recomputation and plan binding | **Open** |
| Low | Fresh Python file selection was not independently replayed | **Open. Does not affect WikiText-only arm input** |
| Low | Model bytes outside layers 0–3 and embed were not pinned | **Out of current arm scope. Required before full Tier 1** |
| Low | Import swap-in/swap-back window remained | **Defense in depth. Empty bytecode cache and origin checks partially address** |
| Info | `NO_ELIGIBLE_ARM` dead path | **Open** |
| Info | Prereg receipt hash/parse double read. `direct_url.url` not checked. Pre-journal staging needs manual cleanup | **Open hardening items** |

## Confirmed repairs that had static evidence in r3

- Common original-BF16 reference, FP64 output MSE, exact per-layer/global denominators, and minimum-referenced tie rule.
- Phase-1 barrier on both layers before quantization and fail-closed required checks.
- Exact 38 required-check identities and 20 global controls.
- Model index/calibration revision agreement and live per-tensor hashing in the arm path.
- Full installed `mlx_vlm` file-set and commit provenance pins.
- Escaped-JSON metadata handling, path validation, deterministic images, mandatory plan hashes, and authenticated journal recovery.
- Atomic exclusive arm-receipt writes and a distinct failure schema.

These confirmations do not close the open findings above and do not constitute live model evidence.
