# Handoff: Phase 3 Optimization Loop (5 Iterations Accepted -> Continue Iter 6+)

## 1. Current Phase & Git SHA
- **Phase:** Phase 3 (`gemm_f32` & `gemm_q4_f32`) — **Section 4 Optimization Loop IN PROGRESS**.
- **Active Git SHA:** `2a9b225` (all 5 iterations in this thread accepted & verified; `.agent/*` state commit follows immediately).
- **Thread Rotation Trigger:** 5 optimization iterations completed in this thread (per `MASTER_PROMPT.md` Section 2.D).
- **Do NOT advance to Phase 4 yet** until Section 4's plateau stopping criteria are satisfied (`no_improve_streak >= 10` including >= 3 distinct Tier 2 + >= 2 distinct Tier 3 refactors AND `Profile-SubAgent` confirms >= 85% roofline or physical wall).

## 2. Environment & Toolchain Facts (Do Not Re-Probe)
- **GPU:** GTX 1080 (`sm_61`, 8192 MiB VRAM, 20 SMs, 8.87 TFLOPS base / ~10.3 boost, 320 GB/s GDDR5X, 96 KB SMEM/SM, 48 KB/block, 64K regs/SM).
- **CUDA/Rust:** Driver 580.196.11 (CUDA Driver API 13.0, `/usr/lib/libcuda.so.1`; NO nvcc/ptxas/cuBLAS/PyTorch). Rust 1.99.1. PTX `.version 7.8`, `.target sm_61` / `sm_52`.
- **Workspace Status:** `58/58` tests PASS, `398/398` OOB VRAM canary checks PASS, `152` `sm_52` PTX JIT modules PASS, `clippy --workspace --all-targets -- -D warnings` clean, **0 spills / 0 stack** across ALL kernels & epilogues.

## 3. Best Verified Metrics vs Roofline & Baseline (`c4a67ac`)
| Kernel / Shape | Baseline (`c4a67ac`) | Current Best (`64bf1ea` / `2a9b225`) | Gain | % Roofline |
|---|---|---|---|---|
| `gemm_f32` NN `4096^3` | 7.82 TF | **8.28–8.52 TF** (128r, 25% occ) | +6–9% | 93.3–96.0% base |
| `gemm_f32` NT `4096^3` | 4.70 TF | **8.03–8.28 TF** (128r, 25% occ) | +71–76% | 90.6–93.4% base |
| `gemm_f32` NT `128x4096x11008` | 2.54 TF | **5.79–6.13 TF** (`LargeBk32` 127r) | +128% | 65.3–69.1% base |
| `gemm_f32` NN/NT `16x4096^2` | 0.84 / 0.67 TF | **1.91 / 1.83 TF (240 / 231 GB/s)** | 2.26x / 2.75x | **75.0 / 72.1% BW** |
| `gemm_q4` NT g32 `4096^3` | 3.79 TF (250r) | **8.28 TF** (118r, 25% occ) | **2.19x** | **93.4% base** |
| `gemm_q4` NN g32 `4096^3` | 5.50 TF (210r) | **8.03 TF** (117r, 25% occ) | **1.46x** | **90.6% base** |
| `gemm_q4` NT g32 `128x4096^2` | 3.08 TF | **6.62 TF** (118r) | **2.15x** | 74.6% base |
| `gemm_q4` NT/NN `32x4096^2` | 0.79 / 1.12 TF | **3.91 / 3.81 TF** (`Skinny` 61/58r) | 4.9x / 3.4x | 44.1 / 43.0% base |
| `gemm_q4` NT/NN `8x4096^2` | 0.20 / 0.28 TF | **1.81 / 1.09 TF (72.6 / 43.7 GB/s)** | 9.1x / 3.9x | 22.7 / 13.7% BW |
| `gemm_q4` NT/NN `1x4096^2` | 7.8 / 11.0 GB/s | **235.1 / 220.7 GB/s** (`Gemv` 42/64r) | **30.1x / 20.0x** | **73.5 / 69.0% BW** |
| `gemm_q4` NT g128 `1x4096x11008` | 6.6 GB/s | **226.8 GB/s** (0.105 ms) | **34.4x** | **70.9% BW** |

## 4. Optimization Loop State & Exhausted/Done Families
- **`no_improve_streak`:** `0` (5/5 accepted: `[OPT-01]`..`[OPT-05]`).
- **Completed (do not repeat):**
  - `[OPT-01]` (Tier 1, `gemm_f32`): `BK=16` `ld.global.nc.v4`, 2D L2 snake swizzle, `4x2` warp tiling, `ld.shared.v4`, dbl-buf frags, rolled-by-2 K-loop (`<=128r`).
  - `[OPT-02]` (Tier 1, `gemm_q4`): `<=127r` (25% occ), `BK=32` coalesced loads, L2 swizzle, `4x2` warp tiling.
  - `[OPT-03]` (Tier 2, `gemm_q4`): Cooperative zero-shift `lop3.b32` (`0xEA`) magic-float-bias dequant-to-SMEM (16x fewer dequant ops, 0 `cvt`, bit-exact; `a_sum` bias-hoist rejected for `4.2e-5` cancellation at K=256).
  - `[OPT-04]` (Tier 2, `gemm_q4`): Multi-tier small-M dispatch (`Gemv` M=1, `GemvBatch` 2..8, `Skinny 32x64x16` 9..64) + `rcp.approx.f32` SiLU reg fix (all 8 epilogues `<=118r`).
  - `[OPT-05]` (Tier 2, `gemm_f32`): Multi-tier dispatch (`Skinny16 16x128x32`, `Skinny32 32x64x32`, `LargeBk32 128x128x32` NT; `64x64` rejected as slower on `128x4096x11008`).

## 5. Concrete Next Action (Start Immediately at Iter 6)
Define the 4 subagents (`Codegen-SubAgent`, `Verify-SubAgent`, `Profile-SubAgent`, `Algo-Research-SubAgent`) and execute **Iter 6 (Tier 2 — Q4 Decode & Batched-Decode Bandwidth Push toward >= 85% of 320 GB/s)**:
1. **`gemm_q4_f32` `M=1` & `M=8` & `M=32` overhaul**:
   - **NN `M=1` (`220 GB/s`)**: `BN=256` launches only `16 CTAs < 20 SMs` at `N=4096` (idling 4 SMs!). Switch to `BN=128` (`32 CTAs` -> 100% SM coverage) or Split-K to hit **260–280 GB/s**.
   - **NT `M=1` (`235 GB/s`, 73.5% BW)**: Eliminate unnecessary SMEM/barrier overhead for `M=1` (`A` is 16 KB -> fits completely in L1/const cache via `ld.global.nc.v4.f32`!), unroll K-loads (`2` or `4` `v4.u32` in flight) to push toward **265–285 GB/s (>= 85% BW)**!
   - **`M=8` (`72.6 / 43.7 GB/s`)**: Add dedicated K-parallel `GemvBatch` for NN (replacing slow `8x64` tile) and streamline NT `M=8` (`1 col/warp`, `A[8]` cached in L1/SMEM) to push `8x4096^2` from `1.81 / 1.09 TF` -> **`3.5–5.0+ TF` (150–220+ GB/s)**!
   - **`M=32` (`3.91 TF`, 44% peak)**: Upgrade `Skinny` from `32x64` (`4x4`, low FMA/LDS, 64 CTAs) to `32x128` (`4x8`, 2x higher FMA/LDS) or Split-K to push toward **5.5–6.5+ TF**!
2. **Iter 7+**: Implement **Split-K (Tier 2/3)** for tall-K low-CTA shapes (`128x4096x11008` `gemm_f32`, `128x4096^2` `gemm_q4`, `16x4096^2` `gemm_f32` 32-CTA ceiling -> push `16x4096^2` past `270 GB/s` and `128x4096x11008` past `7.5+ TF`!) and evaluate Tier 3 architectural refactors (e.g., persistent CTA kernels / cross-tile scheduling / `gemm_f32` 16-bit/register-tiling tuning) via `Algo-Research-SubAgent` once gains narrow, until the Section 4 plateau criteria are satisfied.
