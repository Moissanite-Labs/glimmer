# Muse Glimmer 1.5 audit log

## Scope

Evidence comes from the pinned Hugging Face repositories, the raw safetensors headers saved under `verification/safetensors_headers/`, and the local runtime receipts saved under `receipts/`. The audits use independent code from the draft verification script. No quantization has run.

## CENSUS-001: VERIFIED, exact

The BF16 headers contain 1,436 tensors and 29,776,626,688 parameters. The data size is 59,553,253,376 bytes. Each of the 52 language layers occupies 967,888,896 bytes, or 923.05078125 MiB. The category totals match the draft census.

The BF16 drafter contains 2,772,159,744 parameters. The INT4 headers confirm group size 256 for the language model and drafter, and group size 32 for the vision encoder.

## HEADER-GCD-001: literal claim not supported, core plan stands narrowed

The draft says that every dimension of all 721 quantized linear matrices has GCD 256. The raw headers show two counterexamples:

- `lm_head.weight` has shape `[202048, 6656]`.
- `model.language_model.embed_tokens.weight` has shape `[202048, 6656]`.
- `202048 = 64 * 3157`.
- `202048 % 256 = 64`.
- `6656 % 256 = 0`.

The draft script omits the vocabulary dimension from its GCD input list. Its PASS result does not cover this claim.

The strongest repaired claim was tested against every selected linear header. All 721 input dimensions have GCD 256. The 719 non-vocabulary output dimensions have GCD 256. The two vocabulary row dimensions have GCD 64 with 256.

Advocate ruling: `stands_narrowed`. Tier 1 MLX quantization may use axis `-1`, the input axis, with group size 64. It must not assume that vocabulary rows tile at 256. A format that quantizes along vocabulary rows needs 192 padded rows for a 256-row tile, or a different layout.

## QAD-001: VERIFIED, anchor

The official `qat_quantization_spec.json` and `packed_quant_config.json` confirm the packed INT4 layout. Existing group-size-256 codes and scales must be reused. Re-rounding dequantized weights at a smaller group size is outside the exact import path.

## BUDGET-001: draft layer count corrected, owner decision recorded

The stated critical set is the union of 13 global layers and layers 0, 1, 50, and 51. Layer 51 is already global. The union therefore has 16 unique layers, not 17.

Exact rational recalculation gives these budgets. Peak RAM includes the draft assumptions of a 1.8 GiB drafter and a 6 GiB reserve.

| Allocation | Effective bpw | Weights GiB | Peak GiB at 128K Q8 KV |
| --- | ---: | ---: | ---: |
| Draft 17-count replica | 6.510018 | 22.566687 | 31.306140 |
| Stated 16-layer union | 6.491134 | 22.501226 | 31.240680 |
| 17 unique layers with layer 49 added | 6.510018 | 22.566687 | 31.306140 |

The owner chose `Keep 6.51 bpw` at 2026-12-20T04:34:06.838Z. The preregistered set now has 17 unique layers and adds layer 49 because DFlash-2 reads it. The quality effect is unmeasured until the frozen evaluation runs.

`audit_budgets.py` passed all three isolated Python modes with byte-identical output. Output SHA-256 is `2143cec2db134797c4bfe97d03888ec0621aa22dc8c0834b0dcd7dbce848d571`. Payload SHA-256 is `5ba31356acb055dffcdab8d4feab844a15cdcb2f2df2548d68607e50c6b47d4c`.

The draft also rounds KV GiB before its peak-RAM sum. The new audit keeps KV as a rational number throughout. Exact 128K Q8 KV is `481/512` GiB, or 0.939453125 GiB.

## RUNTIME-001: build 11146 cannot load the official GGUF

The official main GGUF has SHA-256 `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`. Hub verification passed for all seven files in the GGUF repository.

Homebrew build 11146, commit `7fe450e19`, stops with `unknown pre-tokenizer type: 'inkling2'`. The first baseline attempt produced no performance result.

Official PR 35153 for Muse Glimmer 1.5 vision and video is merged. PR 35154 for separate sliding-window KV cache types is still open. The baseline build is pinned to master commit `cd2112da81ab533ee19315bb1dc94c128f368a44` and stays under `llama.cpp/`. Homebrew is unchanged. The baseline uses the default FP16 KV cache, so it does not depend on the open hybrid-cache PR.

## RUNTIME-002: local build loads the official GGUF

The local build at commit `cd2112da81ab533ee19315bb1dc94c128f368a44` loaded the main GGUF and vision projector. A single smoke request exited 0 and reported 86.7 prompt tokens/s and 12.0 generation tokens/s. These numbers come from one uncontrolled run, not a benchmark.

The frozen manifest still records the Homebrew build from RUNTIME-001. The baseline summary records the actual local binary paths and version. The manifest was not rewritten after the baseline data existed. The failed Homebrew artifacts are preserved under `receipts/failed-homebrew-*`.

## BASELINE-001: COMPLETE, sampled local anchor, targets not met

The local baseline completed with three bench entries and three samples per entry. The coding arms received identical frozen requests. Both coding responses stopped at the 128-token cap.

| Check | Frozen target | Observed | Status |
| --- | --- | --- | --- |
| Coding output | Exact prefix match | Exact match through 128 tokens | Pass |
| DFlash speedup | >= 1.8x | 1.450264x | Not met |
| Vision code in final content | `MG15-7429` | Empty content | Not met |

Plain coding generated 10.739564 tokens/s. DFlash coding generated 15.575199 tokens/s. DFlash accepted 92 of 494 drafted tokens, an acceptance rate of 0.18623. The exact-match result covers the saved 128-token outputs only.

The vision reasoning contained `MG15-7429`, but the response reached its 64-token cap with empty final content. This run does not show that the vision encoder failed to read the image. It shows that the frozen request did not produce the expected final content within its token cap.

`audit_baseline.py` recomputed the input hashes, matched requests, output comparisons, speedup, bench completeness, binary identity, and receipt flags. It passed under `-I -B`, `-I -O -B`, and `-I -B -W error`.

The three outputs are byte-identical with SHA-256 `1bf96bf826bf10be06af25e4184dd6f4f72a7e96665d888a294ba5ae0e7d6d2c`. All seven controls that changed the input data were rejected.

The script has no bare `assert` statements. Guard deletion coverage is `NOT_SHOWN`: no baseline audit guards were deleted in a scratch copy. This audit did not recompute the model SHA-256 digests.

These are baseline results only. Final G3 and G5 quant evaluations have not run. No publish gate is claimed.

## Runtime parity

`audit_safetensors_headers.py` passed under `-I -B`, `-I -O -B`, and `-I -B -W error`. The three outputs are byte-identical. Their SHA-256 is `a0b3c86aa4ba9eeb6c0db932113997234b680a1ca80bd2ab0bd45b68be482f14`. The reported payload SHA-256 is `4d4f96aa175754294c09ac8d806aa0ee1b82627c59574d845703f00ea700ae34`.

The script has no bare `assert` statements. Guard mutation coverage is `NOT_SHOWN`: 0 of the header-audit guards were deleted in a scratch copy. The exact vocabulary witness is checked on every run.

## DOWNLOAD-001: all pinned repositories verified after sleep/wake

The original remaining-download process exited 0 with `Remaining official downloads and verification: PASS`. A second independent `hf cache verify --fail-on-missing-files` passed for all four pinned repositories: 24 BF16 main files, 6 BF16 drafter files, 17 INT4 main files, and 8 INT4 drafter files. No nonempty incomplete payload remains. The machine sleep did not truncate or corrupt the downloads.

## MLX-FORMAT-001: installed affine layout probed, model quality not measured

`verification/audit_mlx_quantize.py` passed all three isolated Python modes with byte-identical output. Installed MLX 0.33.0 has no `axis` keyword and enforces a divisible last dimension. BF16 input produces BF16 scales and biases, exact overhead `1/2` bpw at group size 64. FP32 input produces FP32 scales and biases, exact overhead `1` bpw. Invalid last dimensions and the unsupported axis keyword were rejected. Output SHA-256 without a trailing newline is `746b0164e253abc5774cd2151542a67cc0f0a2d0939783070addae62e0b13482`.

This is a synthetic format probe only. It is not model-quality evidence. Final overhead must be recomputed from artifact bytes. Guard mutation coverage is `NOT_SHOWN`.

## PREREG-POST-001: frozen inputs unchanged after pilot output

`verify_prereg.py` now has an explicit `--post-quant` mode. Ordinary mode still rejects a nonempty `quant/`. Post mode requires the original passing pre-quant receipt and rechecks every evaluation file and the frozen Tier 1 allocation. Controls rejected ordinary mode with a nonempty directory and post mode with a missing receipt. The original three-mode output remains byte-identical to `prereg_verification_3mode.txt`.

After the pilot, all three post-quant modes passed with byte-identical output. Payload SHA-256 is `b60fb289305f258fc0da0e0cc178f84ce7b4a909274a511e8c2d4158a2ac8bd3`. The required pre-quant receipt SHA-256 is `d01eb029cd027554c1c8fc480668123fd2a9a4289e545e101659f4089646a830`.

## PILOT-001: real layer-0 streaming format pilot passes, Tier 1 not built

`scripts/streaming_mlx_pilot.py` processed the real 12-tensor BF16 layer 0 one tensor at a time. Six K/V and norm tensors are bit-exact BF16 copies. Six other matrices use an 8-bit, group-size-64 affine pilot policy with BF16 scales and biases. This is not the final Pareto/DRQ allocation. The output has 24 tensors and 517,410,816 data bytes. Recomputed pilot bpw is 8.553226605050339. Model SHA-256 is `dc48e03d4dee4bf23817b6ce9183ee15ed0fda43e91d6859609cef80b64f1b04`. `SHA256SUMS` passed.

The producer measured peak RSS 2,553,724,928 bytes, below the 8,589,934,592-byte cap. Independent peak remeasurement is `NOT_SHOWN` because the process exited.

A clean-room verifier used an independent safetensors parser and numpy decoding. It confirmed the source/output key sets, raw BF16 copies, LSB-first uint32 packing, shapes, config, index, hashes, byte count, and bpw. All six max errors matched exactly.

Two mean errors differed only by float32 reduction order. Both are within one float32 ULP of exact float64 references. One was reproduced bit-exactly by an alternative order. The producer receipt was not changed.

Verdict: `PASS_PILOT_FORMAT_ONLY_NOT_TIER1_ALLOCATION`.

Full-model streaming, the remaining frozen calibration modalities and layers, Muse gauge parity, Pareto allocation, DRQ, cold full-model load, and G0-G6 remain unrun.

## CALIBRATION-001: layer-0 frozen-text Hessian pilot passes independently

`scripts/calibrate_hessian.py` used only the 16 frozen WikiText passages after verifying their tokenizer and data hashes. It strict-loaded one real DecoderLayer with 12 BF16 tensors and captured four linear-input taps. Tapped and untouched installed outputs were exactly equal on every passage. The total is 1,384 tokens. Producer peak RSS was 6,133,055,488 bytes, below the 8 GiB cap. Independent remeasurement of that historical peak is `NOT_SHOWN`.

The pilot wrote four full FP32 `H = X^T X/N` matrices totaling 2,016,412,160 bytes including NPY headers. Shapes are 6656, 4096, 6656, and 19968 squared. All values are finite and all four symmetry errors are zero. No BF16 Hessian downcast was used.

A clean-room verifier independently captured linear inputs from the untouched installed layer with a temporary `nn.Linear.__call__` wrapper. It reproduced all 503,567,936 Hessian values bit-for-bit under the stated construction. A different reduction order stayed within 2.152e-6 block-scaled relative difference. All four file hashes and 42 receipt, metadata, prereg, and filesystem consistency checks passed.

Scope is `PASS_CALIBRATION_PILOT_ONLY`. Python, tool-trace, image, remaining-layer, gauge-parity, Pareto, DRQ, and quality-gate claims remain unrun.

## CALIBRATION-002: layers 0–3 preserve exact hidden flow and NoPE behavior

`scripts/calibrate_layers.py` extended the verified pilot through real layers 0, 1, 2, and 3 with one strict-loaded DecoderLayer resident at a time. All 64 layer/passage tapped-vs-untouched comparisons were exactly equal. Layers 0–2 used sliding attention with RoPE. Layer 3 used full attention with NoPE. Producer peak RSS was 6,106,824,704 bytes. Historical peak remeasurement is `NOT_SHOWN`.

The run wrote 16 full FP32 Hessian files totaling 8,065,648,640 bytes. Every value is finite and every symmetry error is zero. Layer-0 hashes exactly match the independently audited layer-0 pilot.

A clean-room verifier independently carried hidden states through the four untouched installed layers and captured linear inputs with a temporary wrapper. It reproduced all 2,014,271,744 Hessian values bit-for-bit under the stated construction.

A different reduction order stayed within 3.306e-6 block-scaled relative difference. Functional counters measured 32 RoPE calls on each of layers 0–2 and zero on layer 3. All hashes and 54 consistency checks passed.

Scope is `PASS_CALIBRATION_LAYERS0_3_TEXT_PILOT_ONLY`. Other modalities and layers, live gauge parity, Pareto, DRQ, and quality gates remain unrun.

## GATE-A-001: live FP32 algebra passes but the frozen BF16 gate fails

The real layer-0 and layer-3 harness passed all 11 FP32 positive arms below 1e-4. Combined max abs was 1.7643e-05 on layer 0 and 3.0518e-05 on layer 3. U128 orthogonality error was 1.11e-16. Producer peak RSS was 8,194,949,120 bytes with one DecoderLayer resident.

All 11 arbitrary-d BF16 positive arms exceeded the frozen 2e-2 threshold, with max abs from 0.125 to 0.25. The no-op BF16 arm was exactly zero. An independent harness reproduced every comparable per-passage result bit-for-bit. This is a storage-representation failure, not a forward-conversion bug.

One negative control was vacuous because it omitted attn.gate only from the weight mean while still scaling that projection. The corrected control leaves attn.gate_proj unscaled and fails at 189.9594 in FP32, so the control repair is effective. Verdict: `FAIL_LIVE_GAUGE_GATE_A`.

## GATE-A-002: tested rescues do not satisfy the original plan and all frozen thresholds

Scope correction: the nonidentity power-of-two D_v and D_mlp arms and the exact-storage G1 search were run on layer 0 only. An earlier wording of this entry omitted that layer scope.

Layer-0 D_v floor and ceil changed 108 and 148 of 256 channels. D_mlp floor and ceil changed 12144 and 7824 of 19968 channels. Partial G1 folded 2301 of 6656 channels. All were bit-exact on the 16 passages. Literal nearest-power rounding on clamped d was vacuous for layer-0 D_v and both layer-3 gauges.

These are partial or changed gauges, not the frozen arbitrary-d full-fold plan. They do not resolve U128, and no layer-3 power-of-two result existed when this entry was first written.

FP16 single gauges barely passed on layer 0, but FP16 all-combined failed at 0.02734375. Layer-3 FP16 U128-only failed at 0.0234375 and all-combined failed at 0.03125. No tested option satisfies the original full gauge plan and every frozen threshold. No threshold was changed. Owner decision is required before further gauge or Tier 1 work.

## GATE-A-003: independent exact-scaling probe stands and the owner approved a fresh preregistration

Combined floor and ceil D_v+D_mlp arms, with full G1 and U128 omitted, were bit-exact on real layers 0 and 3 in BF16 and FP32 across all 16 frozen passages. A zero-shared-code Gate 10 advocate reproduced every result in all three isolated Python modes and ruled `stands`. The producer comparison has 299 total fields: 298 measurement fields match and informational peak RSS differs.

Layer-0 D_v floor and ceil changed 108 and 148 of 256 channels, and D_mlp changed 12144 and 7824 of 19968. Layer-3 D_v changed 123 and 133 of 256, and D_mlp changed 11575 and 8393 of 19968. Arbitrary-d combined BF16 controls failed at 0.1875 on layer 0 and 0.25 on layer 3. A wrong-geometry control failed at 26.25.

These runs are exploratory, not frozen Gate A or quality evidence. The owner then approved `Exact-scaling Tier 1`: a fresh preregistration comparing no-gauge, floor, and ceil on fresh calibration, with the unchanged 6.51 bpw budget and all G0-G6 gates. Full G1 and U128 are omitted, and custom Metal stays later. Evidence is in `receipts/power2-floor-ceil-probe-layer0-3.json` and `verification/independent/gate10-floor-ceil-2026-12-20/`.

## GATE-A-004: static adversarial reviews narrow the draft exact-scaling runner

Verdict: `PARTIAL/FRAGILE` for the draft scripts, not for the exploratory gauge result. Two read-only reviews found that failed checks could coexist with PASS receipts, quantization could start before all controls finished, and several pinned inputs were not verified. They also found missing mode authentication, incomplete global controls, and an unapproved metric change. No fresh data or model outputs were run for these reviews.

The owner ruled that selection uses FP64 layer-output MSE against the same original unquantized no-gauge BF16 output for every arm. The denominator is `total_tokens * 6656` per layer and `2 * total_tokens * 6656` across layers 0 and 3. Weight-tensor MSE is diagnostic only.

Relative ties use `abs(a-b) <= 1e-12 * max(1, abs(a), abs(b))`, with no-gauge, floor, then ceil preferred. Any failed required check stops with no selected arm. Failure receipts cannot compare as PASS.

These rulings apply before the plan commit. Repairs and fresh three-mode evidence are still required. This entry is not a runner PASS.

## GATE-A-005: repaired draft passes static self-tests only

The repaired arm runner passed its deterministic self-test in all three isolated Python modes with identical output SHA-256 `2747f71be2570fad375151a460e041d9064a08c9831f207b74deef2a4940fef8`. The tests cover common-reference output MSE, relative ties, fail-closed selection, distinct receipt paths, actual mode flags, failure receipts, and exclusive writes. No model weights were loaded.

The independent verifier passed its synthetic receipt and comparison tests in all three modes with identical output SHA-256 `df9b8b4f450daec8a86dea0dadf61c3e706dae1eaa69c2cba1d37b189ed28b59`. A false mode label was also rejected without creating a receipt. Preparation passed its static data test with SHA-256 `1043c246fe05237fe63a97b63080eb1bdee6c96c547e06fcda6f2ca53fcfff96` and its supporting-pin must-fail test with SHA-256 `88d181407a7d7769cf3e10d766853ffcd957e53749b53cf99762c8572f26d903`, again identically in all three modes.

Scope is static self-test evidence only. The regenerated plan, independent plan-mode receipts, fresh data, live MLX quantization, parity values, peak RSS, and arm selection remain unverified. This entry is not a runner or Tier 1 PASS.

## GATE-A-006: second adversarial round repairs are statically verified

Two fresh read-only reviews confirmed the earlier phase and integrity repairs. They found a scoped PASS status mismatch, loose arm-receipt keys, partial-write recovery gaps, incomplete tokenizer replay, and overly broad held-out reads.

The repair uses one exact scoped PASS constant, exact measurement keys, minimum-referenced tie sets, and per-layer denominators. It also adds checked plain-layer handoff, staged publication with rollback, metadata-only readers, and live checkout verification.

The arm self-test passed in all three modes with identical SHA-256 `f0bb01eec81a20fedba4a2fba9ff2f007f55d41d35c59fd41a2ef4c3eff6147f`. The verifier self-test passed with SHA-256 `edc0b828bd2122937415b4bb1899efad72f37969302e0ccb3baf73809b8f6eb9`, and its comparison passed with SHA-256 `e886fab213140ff2e052391ad10350aebf447dcd58614481efc16e5de999b07f`.

The full temporary overlap replay passed with SHA-256 `5d41481b827435234dea75940dc9e1ee6c073bd49dba400dea8cfea263e5e903`. It replayed 36 fresh files, 68 parent files, and 440 source pins. It measured 2,391 tokens and zero overlap.

The reconstructed held-out decoded SHA-256 is `85eb95030232e9df5bab10efeed6ebabbcc6b81b4748f9f52c472220839ce4f0`. It matches the actual held-out text hash without reading held-out token IDs.

Atomic publication and rollback passed with SHA-256 `0a249dda47b6533e14415ede03ee3fdc82bcbd775ba16d4ca0c6937bf1e97379`. The producer and consumer receipt-chain test passed with SHA-256 `de2f66262f37952d9e676f009c184a613f4cce494be87dc9665d70750d39e4bc`.

Preparation retained its static result `1043c246fe05237fe63a97b63080eb1bdee6c96c547e06fcda6f2ca53fcfff96` and supporting-pin result `88d181407a7d7769cf3e10d766853ffcd957e53749b53cf99762c8572f26d903`.

Scope is static and temporary-directory evidence only. No real fresh data root, data manifest, live MLX quantization, or arm-selection run exists. A fresh review of the regenerated plan and final script hashes is still required. This is not a runner or Tier 1 PASS.

## Novelty and prior art

All findings are `N0`. No novelty claim or full-text prior-art audit is made here.
