# Repo-first research results, 2026-12-20

Scope: Moissanite-Labs optimization and sili repositories only, including open PRs. Read-only research. No cloud, push, upload, or plan change. All findings are N0 prior art from the owner's org.

## Decisive result

No in-scope repo contains MLX, Metal, Apple, M1, ARM64, or macOS model-runtime support. Kernels target NVIDIA sm_86/sm_120a, Triton, Intel AVX2/AVX-512, or portable C11 scalar paths. No repo demonstrates the frozen arbitrary-d BF16 Gate A threshold of 0.02 on Muse or a comparable full-size model. U128 remains unresolved. Online FWHT is a different runtime and verification plan, not a frozen-gate rescue.

## Strongest leads

1. Online FWHT, siliquant PR173 and PR174.
   - PR173: https://github.com/Moissanite-Labs/siliquant/pull/173
   - Head: 38f5ed6a4e89efd097c7a167fb26c6a907ce4950
   - PR174: https://github.com/Moissanite-Labs/siliquant/pull/174
   - Head: 0b3a48581ba5051cdda6d953f93846f2cbcaafa1
   - Mechanism: rotate activations online and quantize rotated weights directly, avoiding an intermediate BF16 folded-weight copy.
   - PR173 evidence: H200 only. Online release KLD 0.068006 versus unrotated 0.107644 and weight-folded 0.096349. The separate fold-back identity arm measured 0.022557 KL before quantization. These are not M1 or Muse measurements.
   - Downloaded public reference code from the pinned release named in PR173, revision 6b07447a844f7125a6f3acfce74d6caea8e29dcb. Files matched the PR export manifest: modeling_qwen4_fwht.py SHA 098652e0fce22db3256ebcd0510fbc12ebf10c43ccbe31b7487122383ceeb701 and encoding_qwen4.py SHA 65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7. Local copies: <TMP>/muse-online-fwht-ref/.
   - Code caveat: fwht_blockwise computes in FP32 but returns to orig_dtype. FwhtSymInt4Linear then dequantizes weights to x.dtype. The study phrase "x @ Q in FP32" does not mean the whole rotation and matmul remain FP32 when the input is BF16.
   - Compatibility: requires a new MLX/Metal runtime and a newly preregistered post-quantization verification plan. It does not make arbitrary-d G1 or folded U128 BF16 storage pass.

2. Implemented gauge library, siliquant main.
   - File: https://github.com/Moissanite-Labs/siliquant/blob/main/siliquant/codecs/gauges.py
   - Main: 016bb3bc4645019b4ada8e19ed3ce3a0ec8b88ef
   - File SHA: eb062032399608b6d69771b7ef22f6503950c1af
   - Local clone is at the same main SHA.
   - Implements G1/G2 BF16-compensated RMSNorm folding, half-split RoPE, and power-of-two-head-dim WHT/D_v gauges.
   - Its built-in algebra verifier is toy-scale only, d=16 and hd=8 in float64. It does not test arbitrary-d BF16 storage of compensated weights. The torch path casts back to the original dtype. This is consistent with the live Muse failure, not evidence against it.

3. Exact storage guards and packed-scale evidence.
   - PR151: https://github.com/Moissanite-Labs/siliquant/pull/151
   - Head: b2ba6dba4c35c794ac0b18720f205e77a0814293
   - Packed storage rounds after the dot product; stored FP16 inverse scales survive a BF16 model cast. Its packed-versus-release-loader comparison differed on 1,742,557 of 4,101,120 BF16 outputs, max abs 0.125. This supports the observed storage-rounding failure.
   - PR196: https://github.com/Moissanite-Labs/siliquant/pull/196
   - Head: 9fa18d04d28ea005601743f3a42e33f9492399d0
   - Exact rational storage guards and mixed-precision allocation. Useful for checking a newly preregistered plan, not a gauge rescue by itself.

4. Mechanism certificates, silistack main.
   - Main: 40eb9ef1a1b227d52cf408700904a47f4a16bc72
   - certs/quantisation/quarot-spinquant-cayley-rotation/README.md: orthogonal rotations preserve RMSNorm in exact arithmetic, but binary16 and binary32 rounding can invalidate bitwise equality. Integer transforms with retained scales have zero defect in the certificate.
   - certs/quantisation/hadamard-incoherence/README.md: signed Hadamard usually spreads outliers, but an aligned Walsh column can concentrate them. Integer int32 FWHT checked through 8192 has zero defect. No model accuracy measured.
   - certs/quantisation/awq-salient-channel-scaling/README.md: diagonal scaling preserves unquantized output exactly and exact halving preserves grid alignment.
   - certs/arithmetic/bfloat16-tf32-mixed-precision/README.md: power-of-two scales shift the exponent exactly.
   - These support power-of-two-only diagonal gauges and explain why arbitrary BF16 folds drift.

5. Hadamard DC separation, siliquant PR178.
   - URL: https://github.com/Moissanite-Labs/siliquant/pull/178
   - Head: 4300e377e084c31dd42a11c80b004da2d708dc1b
   - Mean-centring, exact bias fold, grouped H64, and chiral Had.16.3 transpose. Lean/C11/exact-rational evidence, but no Muse or M1 frozen-gate measurement.

6. Rotation expectation setter, silikernels PR27.
   - URL: https://github.com/Moissanite-Labs/silikernels/pull/27
   - Head: 0d0bc2e49be8b2c9fe4a928f718fdda5a1290efc
   - H128 + LDLQ + two FP16 row scales at 1.92 bpw scored 179.57 PPL versus 679.41 unrotated, but FP32 reference was 37.90. Rotation helps and still misses quality by a wide margin.

## Negative or narrow results

- silikernels PR28, head 145b6c1088bb9098d5926cf32a841490cae038e0: dyadic Monarch rotation is an OBSTRUCTION on the combined gate. Crest improved, but SQNR and KL did not consistently match cyclic shift.
- sili-vertical PR2, head b598c6fbff0eed7ca9acbb33169811661fa6d507: exact-rational operators and normalized Hadamard-64 CPU simulations. No Muse runtime or frozen-gate evidence.
- sili-vertical main packer, src/sili_vertical/v5_hf_packer.py SHA de316c9a3abf9730b5f237a048c2f384bcfe2b73: streaming pack and H64 codecs are useful algorithm references. Its silimuse_30b_v2 spec targets a different Muse-Glimmer-30B revision. Full non-Qwen decoding remains downstream.
- siliquant PR204, head 62426788d0a171da6e62f3b30e4be9d5a906a0c6: shifted 4-bit grid improved the worst outlier block but lost to rotation alone by 21.5%. Author recommends against replacing the default quantizer.
- silistack research/sub2bit-mix README: calibration-only E8 allocation at 2.35 bpw reached test PPL 69.63 versus its registered threshold 55. Honest negative.
- siligemma, silqing, silitrain, sililoop, silisense, siliconcordat: no directly compatible M1 Muse gauge/storage solution. Mixed FP32/BF16 storage precedents exist but change the bit budget and plan.

## Current local candidate

A separate exploratory probe is testing only combined power-of-two D_v and D_mlp scaling on real layers 0 and 3. G1 and U128 are omitted. Rule fixed before new outputs: d_p2 = 2**round(log2(d)) with numpy ties-to-even, clipped to [0.125, 8]. Original FP32 and BF16 thresholds are measurement references only. This is NOT_FROZEN_GATE_A and requires explicit owner approval plus new preregistration before any plan use.

Child agent: power2-probe. No result yet at the time of this note.
