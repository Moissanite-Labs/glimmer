# Redactions and raw-evidence scope

Local paths were replaced with `<PROJECT_ROOT>`, `<HANDOFF_ROOT>`, `<HOME>`, and `<TMP>`. Common token patterns were replaced with `<REDACTED_TOKEN>`. Text line endings were normalized to LF. Restore the placeholders before running scripts that contain them.

`HANDOFF_MANIFEST.json` preserves the earliest available source hash and the final published hash for each payload file. `reference/PINNED_SOURCES.json` preserves the upstream source pins. Hash differences can come from redaction or line-ending normalization.

Historical notes remain raw because the owner explicitly requested raw work. New README, hardware, capability, and publishing notes passed `check-prose.py` and `check-prose.py --dupes`. See `PUBLISHING_CHECKS.md`.

The temporary build helper was omitted after its own scan patterns caused a false positive and its temporary-path check proved unreliable. It was not project research code. The final scan was run independently by the lead.

Four reference files have different published bytes after hygiene normalization: `reference/readmes/siliquant.md`, `reference/readmes/silqing.md`, `reference/readmes/silikernels.md`, and `reference/online-fwht/encoding_qwen4.py`. The local edit to silikernels removed three internal labels. The upstream hashes and current local byte sizes and hashes are recorded in `reference/PINNED_SOURCES.json`. The handoff manifest records the current copies and preserves historical source hashes.
