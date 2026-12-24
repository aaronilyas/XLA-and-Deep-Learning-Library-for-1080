# Handoff: Phase 2 Complete -> Start Phase 3 (Master `sm_52`/`sm_61` Tiled GEMM)

## 1. Current Phase & Git SHA
- **Completed:** Bootstrap (`f46b909`), Phase 1 (`ae3afe5`, `xla-runtime`), and **Phase 2 (`0f77263`, `xla-ir` + `xla-cpu-ref`)**.
- **Next Phase:** **Phase 3 — Master `sm_52`/`sm_61` Tiled GEMM (`gemm_f32` & `gemm_q4_f32`) + Section 4 Optimization Loop** in `crates/xla-codegen` and `crates/xla-bench`.

## 2. Environment & Toolchain Facts (Do Not Re-Probe)
- **GPU:** NVIDIA GeForce GTX 1080 (`sm_61`, 8192 MiB VRAM, PCIe 3.0 x16, boost 2012 MHz / 5005 MHz mem). Roofline: **8.87 TFLOPS FP32 base (~10.3 TFLOPS boost), 320 GB/s GDDR5X, 96 KB SMEM/SM, 48 KB/block, 64K regs/SM**.
- **CUDA / Driver:** Driver 580.196.11 (CUDA Driver API 13.0, `/usr/lib/libcuda.so.1`). **NO CUDA Toolkit installed** (no `nvcc`, `ptxas`, `libcublas`, no PyTorch/JAX). Use `xla-runtime::ptx::PtxModule` (`.version 7.8`, `.target sm_61` / `.target sm_52`) which populates `JitStats` (regs, spills, stack, smem, cmem0) via `cuModuleLoadDataEx` / `cuLinkCreate_v2`.
- **Rust:** `rustc 1.99.1`, `cudarc = "0.19.10"` (`cuda-12060` + `dynamic-loading`).

## 3. Verified Phase 1–2 Contracts & Metrics
- **Workspace status:** `37/37` tests PASS, `cargo clippy --workspace --all-targets -- -D warnings` clean.
- **`xla-runtime` (`crates/xla-runtime`):** `DeviceContext` (`Compute`/`Tx`/`Rx` streams, `GpuEvent`, `TimingEvent`), `VramArena` (256B aligned), `PinnedBufferPool`, `PtxModule`/`PtxKernel`.
- **`xla-ir` (`crates/xla-ir`) & `xla-cpu-ref` (`crates/xla-cpu-ref`):**
  - `DType::{F32, F16, I8, Q4Block { group_size }}` (`group_size >= 2 && even`).
  - **Canonical `Q4Block` planar byte layout (`xla_ir::q4_layout`):**
    - `[0..ceil(n/2))`: packed 4-bit nibbles (`lo = b & 0x0F` = even elem, `hi = (b >> 4) & 0x0F` = odd elem). Biased encoding `q in 0..=15`, `val = (q as f32 - 8.0) * scale`, `scale = max_abs / 7.0` (zero group -> `scale = 0.0, q = 8`).
    - `[align_up(nibble_bytes, 16)..total_bytes)`: `ceil(n/group_size)` little-endian `f32` scales (16-byte aligned for `ld.global.v4`).
    - Magic-float-bias identity verified bit-exact for all `q in 0..=15`: `f32::from_bits(0x4B00_0000 | q) - 8_388_616.0 == (q as f32) - 8.0`.
  - `Op::Gemm` supports 2D & batched ND, `transpose_lhs`/`transpose_rhs`, mixed dtypes, and `GemmEpilogue::{None, Bias, SiLU, BiasSiLU, Cast, BiasCast, BoundaryExport}`.
  - `xla_cpu_ref::{TensorData, CpuEvaluator, compare_f32, allclose_f32}` verified against `f64` (FP32/mixed GEMM max_abs `1.91e-5`, `rmse <= 2.16e-6`).
- **Optimization Loop State:** `no_improve_streak = 0`. No optimization experiments attempted yet (`EXPERIMENTS.md` empty).

## 4. Concrete Next Action
1. Set `.agent/STATE.md` Line 1 to `STATUS: IN_PROGRESS` and define the 4 subagents (`Codegen-SubAgent`, `Verify-SubAgent`, `Profile-SubAgent`, `Algo-Research-SubAgent`).
2. Delegate **Phase 3 baseline** to `Codegen-SubAgent`:
   - In `crates/xla-codegen`, implement PTX `.version 7.8` (`sm_61` + `sm_52`) code generators & launch wrappers for:
     - `gemm_f32`: 2D register-blocked SIMT GEMM (baseline 128x128 block tile, 8x8 thread tile = 256 threads/block, `BK = 8` or `16`, double-buffered shared memory with bank-conflict-free padding, vectorized `ld.global.v4.f32` where aligned with safe bounds handling for awkward non-power-of-two `M, N, K`).
     - `gemm_q4_f32`: loads packed `Q4Block` nibbles + per-group `f32` scales (canonical `Q4Layout`) into shared memory, unpacks nibbles to `f32` *in registers* right before `fma.rn.f32` (never materializes full-precision weights in VRAM). Support both `K`-contiguous (`B[N, K]` transposed) and `N`-contiguous (`B[K, N]`) layouts cleanly.
     - Fused epilogues on both kernels: `None`, `Bias`, `SiLU`, `BiasSiLU`, `Cast` to `F16`/`I8` (and `BiasCast`).
   - In `crates/xla-bench`, add GPU timing benchmark binary/harness measuring `gemm_f32` (TFLOPS, % of 8.87 TFLOPS base / ~10.3 TFLOPS boost) and `gemm_q4_f32` (effective TFLOPS & effective DRAM bandwidth GB/s vs 320 GB/s ceiling) across large square (`4096^3`), transformer projections (`M=2048/1024/512/128/16, K=2048/4096, N=2048/4096/11008`), and small-M decode shapes (`M=1, 8, 32`).
3. Run `Verify-SubAgent` to verify GPU `gemm_f32` & `gemm_q4_f32` + all epilogues against `xla-cpu-ref` on regular AND awkward prime shapes (e.g. `13x37x19`, `129x257x65`, `1x128x128`), plus `sm_52` PTX JIT compilation check. Commit verified baseline!
4. Run `Profile-SubAgent` (collect `JitStats` regs/spills/smem + benchmark metrics, append to `BENCHMARKS.csv`), then enter the **Section 4 Plateau-Driven Optimization Loop** on both `gemm_f32` and `gemm_q4_f32` (rotate thread every 5 optimization iterations per Section 2.D!).
