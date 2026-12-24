# Handoff: Phase 3 Optimization Loop (20 Iterations Complete -> Continue Iter 21+)

## 1. Current Phase & Git SHA
- **Phase:** Phase 3 (`gemm_f32` & `gemm_q4_f32`) — **Section 4 Optimization Loop IN PROGRESS**.
- **Active Git SHA:** `6ba72b2` (17 accepted `[OPT-01]`..`[OPT-10]`, `[OPT-12]`..`[OPT-18]`; 3 rejected `[OPT-11]`, `[OPT-19]`, `[OPT-20]`; `.agent/*` handoff commit follows immediately).
- **Thread Rotation Trigger:** 5 optimization iterations completed in this thread (`[OPT-16]`..`[OPT-20]`, per `MASTER_PROMPT.md` Section 2.D).
- **Do NOT advance to Phase 4 yet** until Section 4 plateau criteria are satisfied: (1) `no_improve_streak >= 10` consecutive failed verified attempts, (2) including `>= 3` distinct Tier 2 (algorithmic) and `>= 2` distinct Tier 3 (architectural) refactors within the streak, AND (3) `Profile-SubAgent` confirms `>= 85%` hardware roofline or documents exact physical walls.

## 2. Environment & Toolchain Facts (Do Not Re-Probe)
- **GPU:** GTX 1080 (`sm_61`, 8192 MiB VRAM, 20 SMs, 8.87 TFLOPS FP32 base / ~10.3 boost, 320 GB/s GDDR5X peak / ~255 GB/s P0 or ~238 GB/s P2 sustained STREAM, 96 KB SMEM/SM, 48 KB/block, 64K regs/SM, 24 KB L1/Tex/SM, 8 KB L1 I-cache, 2 MB L2).
- **CUDA/Rust:** Driver 580.196.11 (CUDA Driver API 13.0, `/usr/lib/libcuda.so.1`; NO nvcc/ptxas/cuBLAS/PyTorch). Rust 1.99.1. PTX `.version 7.8`, `.target sm_61` / `sm_52`.
- **Workspace Status:** `66/66` tests PASS, `0` OOB VRAM canary corruptions (380+ main + 18 LargeBk32 + Split-K/Stream-K/decode checks), `152/152` `sm_52` PTX JIT variants PASS, `clippy --workspace --all-targets -- -D warnings` CLEAN, **0 spills / 0 stack** across ALL kernels & epilogues.
- **Benchmarking Discipline:** Always use clock-normalized ratios against an untouched reference kernel in the same run (or `--warmup 200 --iters 500` clock-locked) to avoid P0/P2 boost-clock drift!

## 3. Best Verified Metrics vs Roofline & Baseline (`c4a67ac`)
| Kernel / Shape | Baseline (`c4a67ac`) | Current Best (`6ba72b2`) | Gain | % Roofline |
|---|---|---|---|---|
| `gemm_f32` NN/NT `4096^3` | 7.82 / 4.70 TF | **8.68 / 8.63 TF** (128r, 25% occ) | +11% / **+82%** | **97.7 / 96.4% base** |
| `gemm_f32` NN/NT `512x4096^2` | 7.05 / 5.16 TF | **8.65 / 8.55 TF** (Stream-K) | +23% / **+66%** | **97.5 / 96.4% base** |
| `gemm_f32` NN/NT `2048^2x5504` | 7.60 / 4.98 TF | **8.41 / 8.32 TF** (2-Launch Split-DP+Tail-SK) | +11% / **+67%** | **94.8 / 93.7% base** |
| `gemm_f32` NN/NT `128x4096x11008` | 6.48 / 2.54 TF | **8.60 / 7.37 TF** (Stream-K / 3-stage `Bs`) | +33% / **+189%** | **97.0 / 83.1% base** |
| `gemm_f32` NN/NT `16x4096^2` | 106 / 84 GB/s | **245.5 / 239.6 GB/s** (`Skinny16`) | 2.31x / 2.85x | **~95 / ~92% sust BW** |
| `gemm_q4` NT/NN g32 `4096^3` | 3.79 / 5.50 TF | **8.29 / 8.10 TF** (118/117r, 25% occ) | **2.19x / 1.47x** | **93.5 / 91.3% base** |
| `gemm_q4` NT/NN g32 `512x4096^2` | 3.57 / 4.54 TF | **8.27 / 8.13 TF** (Stream-K) | **2.32x / 1.79x** | **93.3 / 91.6% base** |
| `gemm_q4` NT/NN g32 `128x4096^2` | 3.08 / 4.37 TF | **7.86 / 7.74 TF** (Stream-K) | **2.55x / 1.77x** | **88.6 / 87.2% base** |
| `gemm_q4` NT/NN `32x4096^2` | 0.79 / 1.12 TF | **5.94(g32)-6.23(g128) / 6.69-6.84 TF** | **7.9x / 6.1x** | **67-70 / 75-77% base** |
| `gemm_q4` NT/NN `8x4096^2` | 0.20 / 0.28 TF | **4.18-4.22 / 4.03(g32)-4.38(g128) TF** | **21x / 15.6x** | **47-49% TF / 65% BW** |
| `gemm_q4` NT/NN `1x4096^2` | 7.8 / 11.0 GB/s | **231-248 / 230-243 GB/s** (`40/56r`) | **30x / 22x** | **~95-96% sust BW** |
| `gemm_q4` NT/NN `1x4096x11008` | 7.8 / 11.0 GB/s | **227-245 / 236-251 GB/s** (`40/56r`) | **30x / 23x** | **98.5-99.2% sust BW** |

## 4. Optimization Loop State & Exhausted/Ruled-Out Families (Do Not Repeat)
- **`no_improve_streak`:** `2` (active consecutive reject streak: `[OPT-19]` Tier 3, `[OPT-20]` Tier 2/3; overall `17/20` accepted).
- **Shipped in Iter 16–18:**
  - `[OPT-16]` (Tier 3): Q4 `GemvBatch` NN `g>=128` cooperative pre-scaled `As_scaled[2][64][n_grp][8]` (`96r`, `16.7KB`, `31.2%` occ) + hoisted `%r_sw` (`8x4096^2` NN `g128 -> 4.26-4.38 TF`, `+6.9%`, now beats NT `g128`).
  - `[OPT-17]` (Tier 2/3): Q4 `Skinny NT 32x128x32` 2-tile (`64K`) L1-bypass `ld.global.cs.v4.u32` + 4-tile `nc.v4.f32` (`g32`) / 2-scale `nc.v2.f32` (`g64`) prefetch + spread `A/B STS` across `k=2..7` (`125/121r`, `43KB`, `25%` occ; `32x4096^2` NT `g32 -> 5.94 TF +5.1%`, `g128 -> 6.23 TF +3.5%`).
  - `[OPT-18]` (Tier 2): Q4 `Gemv1 NN` `BN=256, 1024t, wpt=16` 3-stage ring `v2.u32` + 1-step `shfl` + 4-acc SMEM reduction (`56r`, `50%` occ; `1x4096^2` NN `+2.4-4.2% -> 242.6 P0 / 229.7 P2 GB/s`, `1x4096x11008` NN `251.3 P0 / 236.0 P2 GB/s = 98.5-99.2%` sust BW).
- **Empirically Ruled Out (DO NOT REPEAT):**
  - Prior (`[OPT-01]`..`[OPT-15]`): `a_sum` bias-hoist (`4.2e-5` cancellation); F32 `64x64`; 0-SMEM `M=1` NT; Split-K `<50us`; 1-warp single-buf `32x64x16` Q4 Skinny; `32x256` & 4-CTA/SM 4-warp `nc.v2` `32x128` Q4 Skinny NT (`[OPT-11]`, 512 cols/SM > 24KB L1/Tex); persistent SK on `2048^2x5504 NT`; TLB `G=2`; `Q4 Large` `BK=32` / `k=14` A-STS; `GemvBatch` NT `C_t=2` & `140`-CTA SK on `8x4096^2`.
  - New (`[OPT-16]`..`[OPT-20]`):
    - `GemvBatch` NT `C_t=8 BN=64` (`[OPT-16]`, `-33%`: `128r/25%` occ, `cs.b32`, 80-CTA SK) & `K_step=128` dbl-buf `As[2]` (`[OPT-19]`, `-19..-35%`: `64B` half-line W, `16B` half-sector `g32` scales, 2x barriers, exposed `S(next)`).
    - `GemvBatch` NN `g32 K_step=32 As_scaled` (`[OPT-16]`, `-34.5%`: 2x barriers + 8x SMEM writes); NN `g128` `%fw<4>` split `0..4`/`4..8` async overlap (`[OPT-20]`, `+0.0%`: `4->7` `LDS.64`/row cancels overlap) & NN `g32` `.cg` L1-bypass scales (`[OPT-20]`, `-0.4..-2.1%`: L2 contention vs `.nc`).
    - `Gemv1 NN` `BN=64, 256t` (`[OPT-18]`, `-25..-32%`) & `BN=128` (`-3%`): GTX 1080 GDDR5X requires full `128B` L2 lines (`BN=256` NN, `K_step=256` NT), and 16 SMs already saturate all 8 DRAM channels.
    - Factoring scale `s` outer over `c=0..3` on `M=8` NT (4x `As` reloads = 2x SMEM-bound) & fused magic-bias FMA (`~0.5*s` IEEE-754 precision loss).

## 5. Concrete Next Action (Start Immediately at Iter 21, `no_improve_streak = 2`)
Define the 4 subagents (`Codegen-SubAgent`, `Verify-SubAgent`, `Profile-SubAgent`, `Algo-Research-SubAgent`) and execute **Iter 21+**:
1. **Iter 21 (`[OPT-21]`, Tier 2/3, Q4 `M=32 Skinny NN` + `NT`)**: Already designed by `Algo-Research-SubAgent` in Iter 19:
   - **`Skinny NN 32x128x16`** (`6.69–6.84 -> ~7.2-7.5 TF`): hoist `B/S` strides (`<=124r`), switch `B` to `ld.global.cs.b32` (L1-bypass so `A`/scales own 24KB L1/Tex), roll `k=0..3` by 2 (`6.7 -> 4.3 KB <= 8 KB` L1 I-cache), move `A STS` to `k=4..5`, and split 2-way epilogue across all `128` threads (`32` outputs/t vs `64` on 64t); keeps `21,504 B / 4 CTAs/SM = 25%` occ.
   - **`Skinny NT 32x128x32`** (`5.94–6.23 -> ~6.6-7.0 TF`): roll `k=0..3` by 2 (`~8.0 -> 5.2 KB <= 8 KB` L1 I-cache, `121-125r`, `43 KB`, `25%` occ), OR A/B test 4-warp `32x128x16` NT with L1-bypass `cg.v4.u32` (`0` L1/Tex tags, `0` shfl-transpose, 1-bar epilogue, `21.5 KB`, `4 CTAs/SM = 25%` occ — avoids `[OPT-11]`'s 24KB L1/Tex thrash!).
2. **Drive Cleanly Through Plateau Criteria (Iter 22+)**: Every kernel except `q4 M=8` (`4.18–4.38 TF`) and `q4 M=32` (`5.94–6.84 TF`) is at **88–99.2% of GTX 1080 roofline**. After `[OPT-21]`, probe the final genuine Tier 2/3 candidates (e.g., planar/bit-interleaved `Q4Block` layout or warp-specialized producer/consumer DMA+FMA split or `M=8` cooperative SMEM B-dequant `2Mx2N`) and exit Phase 3 cleanly as soon as `no_improve_streak >= 10` consecutive failed verified attempts (with `>= 3` Tier 2 + `>= 2` Tier 3 in the streak + `Profile-SubAgent` roofline wall confirmation) -> immediately start **Phase 4 (Graph Fusion & Warp-Shuffle Reductions)**!
