# Handoff: Phase 1 Complete -> Start Phase 2

## 1. Current Phase & Git SHA
- **Completed:** Bootstrap (`f46b909`) & **Phase 1 — Runtime & Memory Foundation (`xla-runtime`)** at commit `ae3afe5` (clean working tree after state commit).
- **Next Phase:** **Phase 2 — Minimal Static DAG IR & Native 4-Bit Types (`crates/xla-ir`, `crates/xla-cpu-ref`)**.

## 2. Environment & Toolchain Facts (Do Not Re-Probe)
- **GPU:** NVIDIA GeForce GTX 1080 (`sm_61`, 8192 MiB VRAM, PCIe 3.0 x16, boost 2012 MHz / 5005 MHz mem). Roofline: **8.87 TFLOPS FP32 base (~10.3 TFLOPS boost), 320 GB/s GDDR5X, 96 KB SMEM/SM, 48 KB/block, 64K regs/SM**.
- **CUDA / Driver:** Driver 580.196.11 (CUDA Driver API 13.0, `/usr/lib/libcuda.so.1`, `libnvidia-ptxjitcompiler.so.1`). **NO CUDA Toolkit installed** (no `nvcc`, `ptxas`, `libcudart`, `libnvrtc`, `libcublas`). **NO PyTorch/JAX/numpy installed.**
- **Rust & `cudarc`:** `rustc 1.99.1` / `cargo 1.99.1`. Workspace pins `cudarc = "0.19.10"` with `default-features = false, features = ["std", "driver", "dynamic-loading", "cuda-12060"]` (zero build-time CUDA dependency).
- **PTX JIT Stats:** `xla-runtime::ptx::PtxModule` compiles `.version 7.8` PTX for both `sm_61` and `sm_52` via `cuModuleLoadDataEx` (`CU_JIT_LOG_VERBOSE=1`) with automatic `cuLinkCreate_v2` fallback on `~/.nv/ComputeCache` hits so `JitStats` (regs, spills, stack, smem, cmem0) always populates.

## 3. Verified Phase 1 State & Metrics
- Workspace crates: `crates/xla-ir`, `crates/xla-runtime`, `crates/xla-codegen`, `crates/xla-cpu-ref`, `crates/xla-bench`.
- `xla-runtime` (`12/12` tests PASS, `clippy --workspace --all-targets -- -D warnings` clean):
  - `DeviceContext` (`Compute`, `Tx`, `Rx` non-blocking streams, `GpuEvent` GPU-side sync, `TimingEvent`).
  - `VramArena` (single upfront 256B-aligned `cuMemAlloc_v2`, bump/checkpoint/reset, static `slice_at`, bounds-checked `device_ptr`, overlap-checked `copy_dtod_async`, `unsafe` async host DMA).
  - `PinnedBufferPool` (power-of-two `CU_MEMHOSTALLOC_PORTABLE` slab pool, RAII `PooledPinnedBuffer`, 0 steady-state misses).
  - `PtxModule` / `PtxKernel` (`sm_52` & `sm_61` verified, `CU_JIT_MAX_REGISTERS` verified).
- **Optimization Loop State:** `no_improve_streak = 0`. No optimization iterations run yet (starts in Phase 3 GEMM).

## 4. Concrete Next Action
1. Define the 4 subagents (`Codegen-SubAgent`, `Verify-SubAgent`, `Profile-SubAgent`, `Algo-Research-SubAgent`) and set `.agent/STATE.md` Line 1 to `STATUS: IN_PROGRESS`.
2. Delegate **Phase 2** to `Codegen-SubAgent`:
   - Implement `crates/xla-ir`:
     - `DType`: `F32`, `F16`, `I8`, `Q4Block { group_size: usize }` (packed 2 weights/byte + per-group FP32 or FP16 scale — design a clean canonical byte layout that Phase 3 `gemm_q4_f32` and Phase 7 `Q4StochasticUpdate` will share!).
     - `TensorMeta { shape, strides, offset, dtype }` with stride/broadcast/contiguity/byte-size helpers.
     - Static DAG `Graph` / `GraphBuilder` (`NodeId`, inputs, params, outputs, topological order, validation, shape/dtype inference).
     - Orthogonal `Op` set: `Gemm` (with optional epilogue enum: `None`, `Bias`, `SiLU`, `BiasSiLU`, `Cast`, `BoundaryExport`), elementwise (`Add`, `Mul`, `Neg`, `Recip`, `Exp`, `Log`, `Rsqrt`, `Max`, `Cast`, `Where`), reductions (`Sum`, `MaxReduce` with `axes` & `keep_dims`), zero-copy views (`Reshape`, `Permute`, `Slice`, `Broadcast`), and pipeline boundary ops (`BoundaryExport { compress_to }`, `BoundaryImport { decompress_from }`).
   - Implement `crates/xla-cpu-ref`:
     - Complete CPU reference evaluator executing any `xla-ir::Graph` over host buffers (`TensorData`), handling arbitrary strides/views, `F16` (IEEE 754 half), `I8`, `Q4Block` quantize/dequantize, `Gemm` with epilogues, reductions, and `BoundaryExport`/`BoundaryImport` round-trips.
3. Verify Phase 2 via `Verify-SubAgent` (property tests on all ops, awkward non-power-of-two shapes, non-contiguous views, Q4 quantization error bounds, boundary compression round-trips).
4. Once `Verify-SubAgent` passes 100%, commit cleanly and rotate to a fresh thread for Phase 3 (`gemm_f32` & `gemm_q4_f32` + optimization loop).
