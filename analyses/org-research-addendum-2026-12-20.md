# Research addendum, 2026-12-20

## Local replay of the siliquant toy verifier

Ran `verify_gauge_group_algebra_py()` from local siliquant main 016bb3bc4645019b4ada8e19ed3ce3a0ec8b88ef under `python3 -I -B`, `-I -O -B`, and `-I -B -W error`. All three exited 0 with identical SHA-256 b1797d7dc49a515667b87213cce0f5c1370ccca3d174d9858e5f6a6fcd6fe6d4.

Output: G1 BF16 fold max abs 2.220446049250313e-16; G2 BF16 fold max abs 2.220446049250313e-16; G1..G4 exact max abs 1.3322676295501878e-15; H4 squared identity error 0; global Hadamard/RoPE commutator 1.0434613497856895; tied-residual norm obstruction 3.0000000000000004. Source inspection confirms d=16, hd=8, pure Python float64. This verifies only the toy algebra example, not arbitrary-d BF16 weight storage.

## PR173 kernel-parity limit found in the actual receipt

The PR173 evaluation receipt at head 38f5ed6a4e89efd097c7a167fb26c6a907ce4950 reports, under `cold_subprocess_verification.triton_vs_pytorch_parity`:

- layer0_max_abs_diff = 0.014038
- layer0_mean_abs_diff = 0.002141
- full-model max_abs_diff = 0.75
- full-model mean_abs_diff = 0.113298
- top1_match = true on the tested prompts

The STUDY.md highlights the layer-0 max and top-1 match. The full-model max abs 0.75 is also in the receipt and must travel with any citation. This is H200 Triton-versus-PyTorch evidence, not M1 MLX evidence and not frozen Gate A parity.

## Bus check

The Divan inbox check timed out at http://100.95.188.96:8787. No message was sent and no retry loop was started.
