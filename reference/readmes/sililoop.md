# SiliLoop (`Moissanite-Labs/sililoop`)

**Reusable Transformer Loop-Dynamics, Contractive Double-GS Riccati Stability, Outlier-Guarded `LoopCD-Hidden`, and Ultrametric MoE-Cache Core.**

`sililoop` extracts the reusable iterative-depth, trajectory-stabilization, and MoE hot/cold memory management operators into a standalone pure-Python + C++20/C11 header-only library — cleanly complementing [`Moissanite-Labs/holosphere`](https://github.com/Moissanite-Labs/holosphere) (which owns $SU(2) \cong S^3$ quaternion holonomy & Hopf geometry) without duplicating quantization or kernel-foundry repos.

---

## Core Subsystems

| Component | Mathematical / Systems Operator | Contract / Guarantee |
| :--- | :--- | :--- |
| **`0 B`-KV Upper-Layer Loop** (`loop_core.py`, `sililoop_core.hpp`) | Shared-KV recurrent passes over upper laminar layers (`L25..L33`, `35L -> 44L/53L`) with `O(1)` static frame collapse & zero-init `BF16` rank-`r` `tanh` gates | **`0 B`** extra KV cache across `K in {1..5}`; exact `K=1` identity (`0.0` drift); `2,695,680` params (`5.14 MiB` BF16 at `r=16`, `3` gates) |
| **`LoopCD-Hidden` + Outlier Guard** (`loopcd.py`, `sililoop_c_abi.h`) | Pre-coda hidden extrapolation $h' = h_R + \omega \cdot M_{\mathrm{out}}(h_R - h_b)$ with FP32 outlier mask $\|h_i\| > \tau_{\mathrm{out}} \cdot \mathrm{rms}(h)$ | **`1.000x` coda/head FLOPs**; keeps extreme outlier channels (e.g., `d_2027`) strictly FP32-invariant |
| **Double-GS QR Keep Projector** (`riccati.py`, `sililoop_core.hpp`) | Two-pass Modified Gram–Schmidt orthogonal projection $\Delta_{\perp} = (I - Q_{\mathrm{keep}} Q_{\mathrm{keep}}^\top)^2 \Delta$ | Preserved-subspace orthogonal leakage **`<= 1e-7`** even on nearly collinear bases |
| **Contractive Riccati-Cayley Damper** (`riccati.py`, `sililoop_core.hpp`) | Orbit return-ratio damper with `p=3` keep-subspace preservation, `p>=4` total contraction, & `8x8` Woodbury-Cayley damping | Enforces $\hat{\rho} < \varphi^{-1} = 0.618034$ and $G_3(\rho) = 1 + \rho + \rho^2 \le 2.0$ (`0`-ULP canonical trees) |
| **Norm-Gated Adaptive Halting** (`halting.py`, `sililoop_c_abi.h`) | Early exit across `K in {1..5}` using outlier-cleaned step ratio `sr_clean`, cosine alignment, and contraction checks | Rejects `K` outside `{1..5}`, $\hat{\rho} \ge 0.618034$, `step_ratio >= 1.5`, and sign inversions (`cos < 0.75`) |
| **`HYST_2` + `ClassLRU(CRF=128)` + `Monna 2^7=128`** (`moe_cache.py`, `sililoop_core.hpp`) | 8-tier exponential `CRF(half_life=128)` + `cpu_share` single-hit zero-slot filter + `max_batch` bypass + 7-bit Monna dyadic ball cohesion + physical Kirchhoff conservation verifier + `W_router` lookahead | **`0`** Kirchhoff bijection/VRAM-overlap violations; `>= 90%` single-hit chatter cut vs 1-hit LRU; top-$M$ + `(p-1)` union cold lookahead |

---

## Repository Layout

- **`include/sililoop_c_abi.h`** — Zero-dependency C11/C++20 header (`0`-ULP 7-stage binary tree reductions, `Monna 2^7=128`, `ClassLRU CRF(128)`, `LoopCD-Hidden` outlier guard, and norm-gated halting `K in {1..5}`).
- **`include/sililoop_core.hpp`** — Header-only C++20 core (`ZeroKvLoopSpec`, `orthonormalize_double_gs_f64`, `project_out_double_gs_f32`, `riccati_cayley_extrapolate_f32`, `Hyst2ClassLruCache`, `verify_hyst2_kirchhoff_invariants`, `predict_w_router_lookahead`).
- **`sililoop/`** — Pure-Python reference modules (`tree_reduce.py`, `loop_core.py`, `loopcd.py`, `riccati.py`, `halting.py`, `moe_cache.py`, `cli.py`, `errors.py`).
- **`tests/`** — C11 (`sililoop_c11_test.c`), C++20 (`sililoop_cpp_selftest.cpp`), and 3-mode isolated Python CPU parity suite (`test_sililoop_cpu.py`) verifying bit-identical `0`-ULP agreement across Python, C11, and C++20.

---

## Quickstart (CPU-Only, Zero Heavy Dependencies)

```bash
# Editable install (pure Python stdlib, zero torch required)
python3 -m pip install --no-build-isolation --no-deps -e .

# Build C11 + C++20 header tests and run CPU verification
make test-cpu

# Run full 3x isolated Python parity suite (-I -B, -I -O -B, -I -B -W error)
make test-3mode

# CLI checks (works standalone with -I or via `sililoop`)
python3 -I -B sililoop/cli.py verify-loop --passes 3
python3 -I -B sililoop/cli.py selftest
```

```python
from sililoop import (
    AdaptiveHaltConfig,
    Hyst2ClassLruCache,
    evaluate_norm_gated_halt,
    loopcd_hidden_extrap,
    orthonormalize_double_gs,
    riccati_cayley_damp,
)

# Double-GS QR keep-subspace projector + contractive Riccati-Cayley damping
q_keep = orthonormalize_double_gs([[1.0 if i == 0 else 0.0 for i in range(128)]])
damped = riccati_cayley_damp([0.0] * 128, [0.5] * 128, prev_delta=[1.0] * 128, q_keep_cols=q_keep, rho_total_guard=0.56)

# LoopCD-Hidden with FP32 outlier-channel guard (d_2027)
h_prev, h_cur = [1.0] * 2304, [2.0] * 2304
h_cur[2027] = 120.0
h_out, report = loopcd_hidden_extrap(h_prev, h_cur, omega=0.3, outlier_rms_thresh=8.0)

# Norm-gated adaptive halting (K in {1..5})
decision = evaluate_norm_gated_halt([1.0] * 256, [1.01] * 256, prev_delta=[0.05] * 256, pass_idx=3)

# HYST_2 + ClassLRU(CRF=128) + Monna 2^7=128 cache + Kirchhoff verifier
cache = Hyst2ClassLruCache(n_layers=4, n_experts=128, loop_start=1, loop_end=3, vram_budget_bytes=4 * 48 * 3_110_400)
cache.begin_layer_step(0)
cache.access_expert(0, 3, n_tokens=1)
kirchhoff = cache.verify_kirchhoff(fail_closed=True)
```

---

## License

Licensed under the **Apache License 2.0**. See [`LICENSE`](LICENSE).

