# Gate 10 independent ruling: combined floor/ceil probe

Ruling: `stands` for the scoped claim `EXPLORATORY_NOT_FROZEN_GATE_A`.

The independent advocate reproduced the combined floor and ceil D_v+D_mlp arms with zero shared code from the producer scripts. It ran real Muse Glimmer layers 0 and 3 over all 16 frozen passages in BF16 and FP32. Every candidate max-abs difference was 0.0. The arbitrary-d combined BF16 controls failed at 0.1875 on layer 0 and 0.25 on layer 3. A wrong-geometry control failed at 26.25.

The advocate matched all producer counts and changed-element totals. Layer-0 anchors are D_v floor 108/256 and ceil 148/256, and D_mlp floor 12144/19968 and ceil 7824/19968. Layer-3 counts are D_v floor 123/256 and ceil 133/256, and D_mlp floor 11575/19968 and ceil 8393/19968.

All three isolated Python modes completed. The producer comparison has 299 total fields. Of these, 298 measurement fields match and the remaining field is informational peak RSS. The advocate independently recomputed the source hashes and confirmed the layer-3 input path against the frozen receipt.

## Evidence boundary

This is a changed exploratory arm. It is not the frozen Gate A, does not resolve G1 or U128, and is not a model-quality result. Owner approval and fresh preregistration are required before plan use. Held-out data was not read.

The record is the memory-bounded advocate rerun. Peak RSS was 7,715,831,808, 7,731,249,152, and 7,717,683,200 bytes across the three modes, below 8,589,934,592. An earlier advocate draft exceeded 8 GiB and is not the record.

Two arbitrary-d endpoints differed by at most one FP64 ULP because the advocate and producer used different accumulation order. Counts, histograms, changed-element totals, and outputs matched exactly. The producer also hardcodes one probe-mode `peak_rss_below_limit` flag after enforcing the cap during the run. The compare-mode receipt computes its cap result from the measurements.

## Files

`gate10_advocate_check.py` is the independent check. The three JSON files are its mode receipts and the three logs are its mode logs. They were copied from `<TMP>` on 2026-12-20 and were not rerun from this directory. Original absolute paths remain in the evidence. `SHA256SUMS` covers the copied bytes.

A narrower duplicate clean-room run was interrupted after this full advocate ruling. It is not evidence and is not included here.
