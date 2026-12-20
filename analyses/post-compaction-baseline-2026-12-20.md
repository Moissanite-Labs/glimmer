# Muse Glimmer 1.5 post-compaction baseline update, 2026-12-20

## Current state at 2026-12-20T04:48:32Z

Project: `<PROJECT_ROOT>`.

HEAD is `e82dda96f9971c16fde8ea5a2238d6496617e895`, commit `Record local baseline and runtime verification`. Nothing was pushed or uploaded. The only untracked file is `receipts/failed-homebrew-baseline-bench.json`. It is an intentionally invalid empty JSON artifact from the failed Homebrew attempt. Do not treat it as a valid result or delete the failed-attempt record.

No quantization or fine-tuning has run. `quant/` is empty. Tier 1 remains first, then custom Metal. Stay 100% local. No paid cloud run and no publish upload is authorized.

## Local runtime smoke: PASS

Process `process-20822c187046-20f3dd925378923767fd8dea` completed exit 0. Cursor 1262.

The local `llama-cli` loaded the official main GGUF and mmproj without the `inkling2` error. One 16-token smoke request reported 86.7 prompt tokens/s and 12.0 generation tokens/s. This is one uncontrolled smoke run, not a controlled benchmark.

Binary: `<PROJECT_ROOT>/llama.cpp/build/bin/llama-cli`.

Pinned source commit: `cd2112da81ab533ee19315bb1dc94c128f368a44`.

Receipt: `receipts/local-smoke-summary.json`. The raw `receipts/local-smoke.log` is empty because the CLI wrote to the terminal. The process output was inspected directly.

## Local baseline: COMPLETE_TARGETS_NOT_MET

Process `process-20822c187046-594d390ccae286a3a68cb4f8` completed exit 0. Cursor 5071.

The script itself completed and wrote all planned receipts. Exit 0 does not mean the frozen quality and speed targets passed.

- Bench: 3 entries, each with 3 samples. `receipts/baseline-bench.json` parses completely.
- Plain coding: 10.739563554284773 tokens/s.
- DFlash coding: 15.575198838261862 tokens/s.
- Recomputed speedup: 1.450263668494034x. Frozen target: at least 1.8x. Target not met.
- Plain and draft coding content matched exactly through the 128-token cap. Both finish reasons were `length`. This is not a full-response parity claim.
- DFlash accepted 92 of 494 drafted tokens for the coding request, rate 0.18623. Acceptance log: `receipts/baseline-draft-acceptance.log`.
- Vision final content was empty and did not contain `MG15-7429`. Frozen vision check not met.
- Vision `reasoning_content` did contain `MG15-7429`. Finish reason was `length`, with 64 predicted tokens at the 64-token cap. The run was truncated before final content. Do not claim the vision encoder failed to read the image.
- Telemetry remains `UNCONTROLLED_LAPTOP_NOT_CLAIMED`.
- Final G3 and G5 quant evaluations have not run. These baseline failures are not final publish-gate verdicts.

Main receipt: `receipts/baseline-summary.json`.

The actual server and bench paths point to the local build. The frozen prereg manifest still records the old Homebrew build. It was not rewritten after baseline data existed. `verification/AUDIT_LOG.md` records this runtime override.

## Independent baseline audit: PASS

New files:

- `verification/audit_baseline.py`
- `verification/baseline_audit_receipt.json`
- `verification/baseline_audit_3mode.txt`

The audit recomputes frozen parity and image hashes, matched coding requests, exact and prefix match, speedup, bench completeness, binary identity with `samefile`, model sizes, telemetry, and summary flags. It does not recompute the 19 GB of model SHA-256 digests.

All three commands passed with byte-identical output:

```bash
python3 -I -B verification/audit_baseline.py
python3 -I -O -B verification/audit_baseline.py
python3 -I -B -W error verification/audit_baseline.py
```

Output SHA-256: `1bf96bf826bf10be06af25e4184dd6f4f72a7e96665d888a294ba5ae0e7d6d2c`.

Seven negative controls all rejected altered draft output, speedup receipt, vision receipt, parity threshold, vision image, bench sample count, and binary path. The script has no bare `assert`. Guard deletion coverage is `NOT_SHOWN`: no guards were deleted in a scratch copy.

Two initial path-check attempts failed because macOS preserved different case in `Work` and `work`. The final check uses `Path.samefile` and passes. This was a checker bug, not a baseline runtime failure.

`verification/AUDIT_LOG.md` passed both:

```bash
python3 ~/.hermes/team-skills/scripts/check-prose.py verification/AUDIT_LOG.md
python3 ~/.hermes/team-skills/scripts/check-prose.py --dupes verification/AUDIT_LOG.md
```

## Failed Homebrew attempt preserved

The original failed baseline process was `process-20822c187046-bd52b376cd5d490548e34c4a`, exit 1. Homebrew build 11146 could not load `inkling2`.

Preserved local artifacts include:

- `receipts/failed-homebrew-baseline-summary.json`
- `receipts/failed-homebrew-baseline-bench.json` (intentional invalid empty JSON, untracked)
- `receipts/failed-homebrew-baseline-bench.log`
- `receipts/failed-homebrew-baseline-environment.log`
- `receipts/failed-homebrew-baseline-driver.log`
- `receipts/failed-homebrew-load-probe.log`

Logs remain ignored by the existing `.gitignore`. Valid JSON receipts and the audit files were committed.

## Remaining downloads: RUNNING

Process: `process-20822c187046-9106c669a053e055a936c9be`.

Command:

```bash
bash <PROJECT_ROOT>/scripts/download_remaining.sh
```

Log: `receipts/download-remaining.log`.

Latest output cursor: 100. Output so far only names the first repository. The process was still running at the state timestamp. Do not start a duplicate download.

At 2026-12-20T04:48:32Z, `du` reported 219M in `models/bf16` and 192M in `models/bf16/.cache`. Three incomplete shard files were about 67 MB each. These are dynamic observations, not verified completion.

The script downloads and verifies these four repositories sequentially:

1. `meta-models/Muse-Glimmer-1.5-30B` at `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` into `models/bf16`.
2. `meta-models/Muse-Glimmer-1.5-30B-assistant` at `f8417c127ef82fd30337acd210ea2a89c9f9f65c` into `models/assistant-bf16`.
3. `meta-models/Muse-Glimmer-1.5-30B-INT4` at `a40eef960bfbb0afd41ced4ba1fc168f46d968bf` into `models/int4`.
4. `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` at `1966a87abdb368b106ae19d1382667ecf6d0b928` into `models/assistant-int4`.

No remaining repository has completed verification yet. The official GGUF set was already complete and must not be redownloaded.

Monitor with `tools.process.output` using the process ID and cursor 100. On termination, inspect all remaining output and the log. Success requires the final line `Remaining official downloads and verification: PASS` and exit 0. Check each `hf cache verify` result, not just file sizes.

## Next actions after downloads

1. Record the download exit code, final cursor, per-repository verification results, sizes, and any failures in scratchpad state.
2. Review new receipt changes. Do not commit incomplete download caches.
3. Before quantization, reread `prereg_muse_glimmer_15_m1max.json` final `tier1_allocation`, `verification/AUDIT_LOG.md`, and the header and budget audit receipts.
4. Preserve axis `-1` and the 17 unique layers `[0,1,3,7,11,15,19,23,27,31,35,39,43,47,49,50,51]`.
5. Use O(1-layer) streaming and measure peak RAM under 8 GiB. Do not start custom Metal before Tier 1 verification.
6. Do not upload or publish without an exact target and explicit authorization.
