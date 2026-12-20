# Owner mandate for Moissanite-Labs research, 2026-12-20

After the independently reproduced `FAIL_LIVE_GAUGE_GATE_A`, the owner said: "im giving you agency to use the work in the moissanite-labs org including in open PRs to come up with the best version of the model that runs on this machine".

Interpretation for execution: survey public Moissanite-Labs repositories and open PR diffs for the strongest M1 Max gauge/storage/quantization path. Look first for methods compatible with the frozen FP32 <=1e-4 and BF16 <=2e-2 gates. Do not silently relax thresholds or rewrite the frozen manifest. If a new plan is needed, return exact evidence and get explicit approval for that plan. No publication target or upload authorization was granted.

Current evidence commit: `1da00e02dd323ae68f129e0e1df368428deaeb1b`. All FP32 arms passed. Arbitrary-d BF16 arms failed 0.125–0.25 vs 0.02. Power-of-two D_v/D_mlp and partial G1 can be bit-exact but change the plan and do not solve U128. FP16 combined arms failed. Corrected omit-gate control fails at ~190, so the control is effective.

Next: mechanism-first full-text prior-art review of org repositories and open PR diffs, default novelty N0, exact URLs/commit SHAs/code paths, then a measured recommendation.
