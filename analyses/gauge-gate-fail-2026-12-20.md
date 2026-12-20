# Live Gate A failure and investigation, 2026-12-20

Project `<PROJECT_ROOT>`. HEAD remains `59b68ce091a5cc2cd58b6f19131389db660c80ed`. Gauge files are uncommitted. No threshold or frozen manifest was changed. No upload, cloud, custom Metal, Pareto, DRQ, or full Tier 1 build occurred.

## Producer result: FAIL_LIVE_GAUGE_GATE_A

Script `scripts/verify_muse_gauges_live.py`; receipt `receipts/gauge-parity-layer0-3.json`; log `receipts/gauge-parity-layer0-3.log`; output `quant/gauge-parity-layer0-3/`.

- Integrity passed: frozen tokenizer/data hashes, all layer-0/3 H hashes, embed hash, U128 orthogonality 1.11e-16.
- Peak RSS 8,194,949,120 bytes < 8,589,934,592. Exactly one DecoderLayer resident.
- All 11 FP32 positive arms passed the frozen 1e-4 threshold. Combined max abs: layer 0 1.7643e-05, layer 3 3.0518e-05. U128-only layer 3: 1.2875e-05.
- All 11 tested BF16 positive arms failed the frozen 2e-2 threshold, range 0.125–0.25. Layer-0 G1-input 0.140625, D_v 0.1875, D_mlp 0.125, combined 0.15625. Layer-3 G1-input 0.1875, D_v 0.25, D_mlp 0.125, U128 0.1875, combined 0.1875.
- No-op BF16 was exactly 0.0 on both layers.
- Five of six negative controls correctly exceeded 1e-4. `g1_input_omit_attn_gate` did not: it only omitted attn.gate from the w_col_sq mean, leaving the projection scaling essentially unchanged. A corrected control must leave attn.gate_proj weights completely unscaled while changing the norm and q/k/v columns.
- Gauge ranges: L0 G1-input d_ex 5.5714–10.5, G1-pre 1–11.25, D_v 0.7142–1.0760, D_mlp 0.6451–1.2792. L3 G1-input 9.2609–10.3214, G1-pre 1–12, D_v 0.9091–1.3195, D_mlp 0.8806–1.1772.

## Independent investigation in progress

Child `gauge-verifier` is read-only and does not import the producer. It is reproducing no-op, arbitrary-RMS D_v, G1-input, and FP32 sanity arms on a real layer-0 frozen passage. It is also testing a nonidentity power-of-two D_v rescue (`2^round(log2(d_rms))` with documented bounds), which may distinguish BF16 representation rounding from diagonal algebra. Its corrected omit-gate control leaves attn.gate_proj entirely unscaled.

Do not claim all possible gauges are impossible before this finishes. Do not relax the frozen FP32 <=1e-4 or BF16 <=2e-2 thresholds. If the blocker is confirmed, owner decision is required: revise the gauge/storage plan or thresholds through a new explicit decision, or stop the gauge track. Current evidence is not a Tier 1 quality verdict.

## Prior verified state

- Pack pilot commit `7b6dbd23fa0f7533f06dad386292361a30368c59`: independent format PASS, peak 2,553,724,928 B.
- Layer-0 calibration commit `43f39161d23a9ada46875bfc41748eeb8c9dfe3e`: independent PASS, N=1384, four FP32 H files totaling 2,016,412,160 B, 503,567,936 elements bitwise reproduced.
- Layers 0–3 calibration commit `59b68ce091a5cc2cd58b6f19131389db660c80ed`: independent PASS, 16 H files totaling 8,065,648,640 B, 2,014,271,744 elements bitwise reproduced, exact 64/64 parity, RoPE on 0–2 and NoPE on 3, peak 6,106,824,704 B.
- All four model repositories downloaded and verified twice. Baseline remains COMPLETE_TARGETS_NOT_MET (DFlash 1.450264x vs 1.8; vision final content empty at cap). No final quant G3/G5 has run.
