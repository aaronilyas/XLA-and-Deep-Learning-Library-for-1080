# Handoff: Phase 4 COMPLETE & VERIFIED -> Begin Phase 5 (Decoupled Reverse-Mode Autograd)

## 1. Current Phase & Git SHA
- **Completed:** Phases 1 (`xla-runtime`), 2 (`xla-ir`, `xla-cpu-ref`), 3 (`gemm_f32` & `gemm_q4_f32` — CLOSED at peak GTX 1080 roofline), and **Phase 4 (`xla-codegen` graph fusion, `v4` elementwise, warp-shuffle reductions, `BoundaryExport` fusion, `CompiledGraph`)**.
- **Active Git SHA:** `6bdc48b` (Phase 4 commit; `.agent/*` handoff commit immediately follows).
- **Thread Rotation Trigger:** Full architectural phase (Phase 4) completed, independently verified, and profiled (per `MASTER_PROMPT.md` Section 2.D).
- **User Schedule Directive (2026-12-24 17:32 EST in `MASTER_PROMPT.md` Section 4):** Complete Phases 4 → 7 within 6–8h at full GTX 1080 quality/accuracy/efficiency; ALWAYS run heavy verification suites with **`cargo test --release`** (identical coverage/tolerances/canaries/`sm_52` JIT, <30s vs ~13m) + `cargo clippy --workspace --all-targets -- -D warnings`; do NOT edit `gemm_f32.rs` or `gemm_q4_f32.rs`.

## 2. Environment & Verified Workspace Status (Do Not Re-Probe)
- **GPU:** GTX 1080 (`sm_61`, 8192 MiB VRAM, 20 SMs, 8.87 TF FP32 base / ~10.3 boost, 320 GB/s peak / ~238 GB/s P2 or ~255 GB/s P0 sustained STREAM, 96 KB SMEM/SM, 48 KB/block, 64K regs/SM). Driver 580.196.11 (NO nvcc/ptxas/cuBLAS/PyTorch). Rust 1.99.1.
- **Gates:** `74/74` cold-JIT (`CUDA_CACHE_DISABLE=1 cargo test --release --workspace -- --test-threads=1`) PASS (~20s), `530+` OOB VRAM canary checks (`398` Phase 3 + `132` Phase 4) 0 corrupted, `sm_61` & `sm_52` JIT PASS across ALL kernels, `0` spills / `0` stack, `clippy --workspace --all-targets -- -D warnings` CLEAN.

## 3. Verified Phase 3 & Phase 4 Roofline Metrics
- **Phase 3 GEMM (`8a91932`):**
  - `gemm_f32`: `4096^3` NN **8.68 TF** (97.7% base) / NT **8.63 TF** (96.4%), `512x4096^2` **8.65/8.55 TF**, `16x4096^2` **245.5/239.6 GB/s** (~95/92% sust BW).
  - `gemm_q4_f32`: `4096^3` NT g32 **8.29 TF** (93.5%, 2.19x) / NN **8.10 TF** (91.3%), `M=1` NT/NN decode **95–99.2% sustained STREAM BW**.
- **Phase 4 Fusion & Reductions (`6bdc48b`, `xla-bench --filter phase4`, 19–32 regs, 0 spills, 100% occ):**
  - `FusedElementwise v4` (`SiLU(x)*y+z`, 16.78M): **239.0 GB/s** (**100.4% P2 STREAM**, **3.29x** vs unfused 5k, 2x VRAM cut, 27r).
  - `FusedRmsNorm` `[4096^2]`: **233.3 GB/s** (98.0% P2, 32r); `+BoundaryExport(I8)`: **236.9 GB/s** (**1.62x vs F32**, 99.5% P2).
  - `FusedSoftmax` `[4096^2]`: **235.0 GB/s** (98.7% P2, 29r); `[512x32k]` online: **214.0 GB/s phys** (89.9% P2, 19r).
  - `FusedCrossEntropy` 1-pass `[512x32k]`: **244.2 GB/s** (**102.6% P2**, **2048 B alloc / 0 `[512,32k]` intermediate**, 26r).
  - `GeneralReduction` `Sum` inner `[4096^2]`: **245.2 GB/s** (**103.0% P2**, 26r); outer `[64x4096]`: **548.8 GB/s** (L2, 32r).
  - `Q4Quantize`/`Q4Dequantize`: bit-exact `0.000e0` max err vs `xla-cpu-ref`; `CompiledGraph` fuses Transformer block to 6 kernels & 2/2 `BoundaryExport`s.

## 4. Concrete Next Action (Phase 5 — Decoupled Reverse-Mode Autograd)
Start **Phase 5** immediately in `crates/xla-ir` (plus integration tests in `crates/xla-codegen` verifying fused backward graphs on GPU):
1. **DCE pass (`crates/xla-ir/src/dce.rs`)**: Prune unreachable nodes from `Graph::outputs()`, remapping `NodeId`s compactly while preserving topological order and metadata invariants (`Graph::validate()`).
2. **Decoupled VJP Autograd (`crates/xla-ir/src/autograd.rs`)**:
   - Given a forward `Graph`, a scalar/tensor loss `NodeId`, and an `AutogradConfig` (`AutogradMode::QLoRA` vs `AutogradMode::PretrainQ4Ste`, optional `accumulate_grads: bool` for in-place/additive `dW` accumulation across microbatches):
   - Emit **TWO cleanly decoupled backward `Graph`s** (plus saved-activation manifest for Phase 6!):
     1. **`backward_input` (`dX` graph)**: Computes upstream activation gradients (`dL/dInput` + pipeline stage boundary gradients) needed immediately by the previous pipeline stage (so pipeline bubbles stay minimal!). Uses `Gemm` with transposed `Q4Block` or `F32` weights cleanly (NOTE: `gemm_q4_f32` expects `Q4Block` on `rhs`! For `dX = dY @ W^T` where `W` is `Q4Block`, `lhs = dY (F32)` and `rhs = W (Q4Block)` with flipped `transpose_rhs` — natively executes on our 8.29 TF `gemm_q4_f32` without EVER dequantizing `W` to VRAM!!).
     2. **`backward_weight` (`dW` graph)**: Computes parameter gradients (`dL/dParam`) for all trainable parameters, supporting optional existing-gradient `acc` inputs (`Add(acc, dW)` for gradient accumulation) and **both modes**:
        - **QLoRA mode**: `Q4Block` `Parameter`s with `trainable = false` are frozen (skipped in `dW`, still used in `dX`!); trainable `F32` LoRA adapters (`A`, `B`) & `RMSNorm`/head weights receive exact FP32 gradients.
        - **4-bit Pre-training mode (STE)**: Straight-Through Estimator through `Q4Block` quantization (`Cast { to: Q4Block }` / `Q4Block` trainable `Parameter`s receive `F32` gradients computed via `dW = X^T @ dY` directly in `F32` so Phase 7 fused `AdamW + Q4StochasticUpdate` can update nibbles/scales in-place!).
   - Cover VJP rules for **ALL** `xla-ir` ops: `Gemm` (all 4 transpose combos, batched 3D+, all epilogues `None/Bias/SiLU/BiasSiLU/Cast/BiasCast/BoundaryExport`), `Add, Mul, Max, Neg, Recip, Exp, Log, Rsqrt, Cast, Where`, `Sum, MaxReduce` (with `keep_dims` true/false & arbitrary axes), `Reshape, Permute, Slice` (scatter/pad-zero via `Where`/index or clean slice-grad!), `Broadcast` (reduce-sum over broadcast axes!), `BoundaryExport` & `BoundaryImport` (with proper `scale` STE!).
   - Run **DCE** on both `backward_input` and `backward_weight`, then verify **Phase 4 `fuse_graph` + `CompiledGraph`** compiles & fuses BOTH backward subgraphs with 0 spills and `sm_52` compatibility!
3. **Verify-SubAgent Gate**: Central finite-difference gradient checks (`(f(x+eps)-f(x-eps))/(2*eps)`) across EVERY op, RMSNorm, Softmax, CrossEntropy, multi-layer QLoRA block, and 4-bit Pre-training STE block on **BOTH `xla-cpu-ref` AND GTX 1080 GPU (`CompiledGraph`)**, plus `cargo clippy --workspace --all-targets -- -D warnings` and `CUDA_CACHE_DISABLE=1 cargo test --release --workspace -- --test-threads=1`.
4. Commit Phase 5 cleanly and rotate immediately to **Phase 6 (Static Memory Planner & Auto-Rematerialization)**.
