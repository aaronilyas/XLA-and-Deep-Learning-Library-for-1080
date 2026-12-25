# Handoff: Phase 6 COMPLETE & VERIFIED -> Begin Phase 7a (SIMT FlashAttention, Fused 4-Bit AdamW & 100M Transformer Benchmark)

## 1. Current Phase & Git SHA
- **Completed:** Phases 1 (`xla-runtime`), 2 (`xla-ir`, `xla-cpu-ref`), 3 (`gemm_f32` & `gemm_q4_f32` — CLOSED at peak GTX 1080 roofline), 4 (`xla-codegen` graph fusion & warp-shuffle reductions), 5 (decoupled `dX`/`dW` autograd, QLoRA & 4-bit STE), and **Phase 6 (`bc2ea1b`: static `[first_write, last_read]` interval packing, single-alloc 3-region `K`-slot `ThreeRegionArena`, CSE-preserving budget-driven auto-remat, immutable-arena `CompiledGraph::execute_planned` with verified in-place `grad_acc` aliasing, consumer-first LIFO stage scheduling, and `PlannedTrainingStep`)**.
- **Active Git SHA:** `bc2ea1b` (Phase 6 commit; `.agent/*` handoff commit immediately follows).
- **Thread Rotation Trigger:** Full architectural phase (Phase 6) completed, independently verified (`112/112` cold-JIT `--release` tests), and profiled.
- **Schedule & Safety Rules (`MASTER_PROMPT.md` Section 4):** Complete Phase 7a & 7b at full GTX 1080 quality/accuracy/efficiency; ALWAYS run heavy suites with **`cargo test --release`** + `cargo clippy --workspace --all-targets -- -D warnings`; **NEVER modify `gemm_f32.rs` or `gemm_q4_f32.rs`**.

## 2. Environment & Verified Workspace Status (Do Not Re-Probe)
- **GPU:** GTX 1080 (`sm_61`, 8192 MiB VRAM, 20 SMs, 8.87 TF FP32 base / ~10.3 boost, 320 GB/s peak / ~238 GB/s P2 or ~255 GB/s P0 sustained STREAM, 96 KB SMEM/SM, 48 KB/block, 64K regs/SM). Driver 580.196.11 (NO nvcc/ptxas/cuBLAS/PyTorch). Rust 1.99.1.
- **Gates:** `112/112` cold-JIT (`CUDA_CACHE_DISABLE=1 cargo test --release --workspace -- --test-threads=1`) PASS, OOB canaries 0 corrupted, `sm_61` & `sm_52` JIT PASS (`206` Phase 6 kernels, `0B` spills / `0B` stack), `clippy -D warnings` CLEAN.

## 3. Verified Phase 6 Metrics (`bc2ea1b`, `xla-bench --filter phase6`)
- **O(1) Transient Scratchpad:** `11.0–18.5 MiB` across `L=6..12`, `K=1..4` (down from 396 MiB via LIFO scheduling).
- **Cheap-Remat (`0.25`):** Restores 100% 1-pass `RmsNorm` (`RmsK==L`, Fwd K `-43%`), cuts VRAM **-42.3%..-43.4%** (`1552->878.5 MiB` on `L=12`) at **+0.5% latency** (`0.17%` recmp FLOPs).
- **Tight Budget `L=6, K=4` 1F1B Pipeline:** `1827.1 -> 839.5 MiB` (**-54.1% vs naive / -48.8% vs packed**, `-800.5 MiB`) at `+9.7% ms` (`5.014 TF`); bit-exact `0.0` multi-slot isolation across 5 interleaved microbatches; `100%` in-place `grad_acc` aliasing.

## 4. Concrete Next Action (Phase 7a — SIMT FlashAttention, Fused 4-Bit AdamW & 100M Transformer Benchmark)
Implement, verify, and benchmark **Phase 7a** with roofline-first GTX 1080 PTX design (so Phase 7b can jump straight into Tier 2/3 full-stack optimization):

1. **SIMT FlashAttention Forward & Backward (`crates/xla-codegen/src/flash_attention.rs`):**
   - Pure PTX (`.version 7.8`, `sm_61` + `sm_52`), tiled strictly inside `<= 48 KB` SMEM (`<= 64` or `<= 128` regs, `0B` spills, `0B` stack, coalesced `v4` global loads, bank-conflict-free SMEM).
   - **Forward:** Online softmax (`m`, `l` running stats), writes `O` `[B, H_q, N, D]` + compact logsumexp `L = m + log(l)` `[B, H_q, N]` (`O(N)` VRAM — NEVER materializes `[B, H, N, N]`!).
     - **Causal masking with block skip** (`if causal && k_start > q_end { break; }` -> ~2x FLOP/BW savings!).
     - **Fused in-register RoPE** (optional `apply_rope: bool`, `rope_theta: f32`, `pos_offset: u32`, rotating `(x_{2i}, x_{2i+1})` pairs in registers on `Q`/`K` tiles right after load!).
     - Support `head_dim = 64` and `128`, MHA & GQA (`H_q % H_kv == 0`), and arbitrary/non-power-of-two `N` (e.g. `N = 37, 131, 512, 1024, 2048, 4096`).
   - **Backward:** Computes `dQ`, `dK`, `dV` in `O(N)` VRAM by recomputing `P = exp(S - L)` on the fly from `Q, K, V, O, dO, L` (with precomputed `D_i = sum_d(dO_id * O_id)` row-wise, causal block skip, and inverse RoPE rotation on `dQ`/`dK` when `apply_rope` is enabled!).

2. **Single-Pass Fused `AdamW` + `Q4StochasticUpdate` (`crates/xla-codegen/src/optimizer.rs`):**
   - **`AdamWF32Kernel`:** Single-pass fused FP32 AdamW updating `(w, m, v)` in-place with decoupled weight decay, bias correction (`1 - beta1^t`, `1 - beta2^t`), `v4` vectorized loads/stores (`<= 32` regs, 100% occ, targeting `>= 90%` sustained STREAM BW).
   - **`AdamWQ4StochasticKernel`:** Single-pass fused `AdamW + Q4StochasticUpdate` for `DType::Q4Block { group_size }` (`g=32, 64, 128`, arbitrary odd `numel`):
     - Reads packed 4-bit nibbles + per-group scale + FP32 `grad` + FP32 `m`/`v` (stored in Region 1 `optimizer_region`), computes the FP32 AdamW updated block weights *inside registers*, recomputes the new group scale `s_new = max(|w_new|) / 7.0` via warp shuffle (`shfl.sync`), applies **hardware-fast xorshift32 PRNG stochastic rounding** (`u in [0, 1)`, `q = clamp(floor(w_new / s_new + u), -7, 7)` or round-to-nearest-stochastic unbiased `E[q * s_new] == w_new`), and writes updated nibbles + `s_new` + `(m, v)` in-place in a single pass — **zero FP32 weight materialization in VRAM**!

3. **End-to-End ~100M-Parameter 4-Bit Transformer Training Benchmark (`crates/xla-bench/src/main.rs --filter phase7`):**
   - Assemble a full ~100M-param Llama-style 4-bit Transformer (e.g. `12 layers, D=768, H_ffn=2048, n_heads=12, head_dim=64, vocab=32000` ~ 109M params, Q4 g32 linear weights + SIMT FlashAttention w/ RoPE + SwiGLU FFN + 1-pass RMSNorm + 1-pass CrossEntropy + Phase 6 3-region `VramArena` + auto-remat + fused `AdamW` & `Q4StochasticUpdate`).
   - Benchmark & log to `.agent/BENCHMARKS.csv`:
     - FlashAttention fwd & bwd standalone TFLOPS / effective GB/s and **O(N) VRAM scaling (`N = 512, 1024, 2048, 4096`)**.
     - `AdamWF32` & `AdamWQ4Stochastic` standalone sustained GB/s (`% STREAM`).
     - End-to-end 100M 4-bit Transformer training: **tokens/sec**, **TFLOPS (% peak)**, **peak VRAM breakdown (strictly << 8 GB!)**, and **multi-step decreasing training loss curve** on synthetic next-token task!

4. **Verification & Clean Handoff to Phase 7b:**
   - `Verify-SubAgent`: exact CPU reference comparison + central finite-difference gradient checks for FlashAttention fwd/bwd (causal + non-causal + RoPE + GQA + odd `N`), O(N) VRAM proof, `AdamWF32` exact match, `Q4StochasticUpdate` statistical unbiasedness (`|E[Q] - x| < tol`) & multi-step loss convergence on 4-bit Transformer, OOB canaries, `sm_52`+`sm_61` JIT, 0 spills, `CUDA_CACHE_DISABLE=1 cargo test --release --workspace -- --test-threads=1`, `clippy -D warnings`.
   - `Profile-SubAgent`: run `xla-bench --filter phase7`, append to `.agent/BENCHMARKS.csv`, identify top Phase 7b full-stack bottlenecks (e.g., fused QKV & Gate+Up projections, FlashAttention register tiling, layout propagation, optimal remat budget for max tokens/sec under 8 GB).
   - Commit Phase 7a cleanly and programmatically spawn the fresh **Phase 7b (Full-Stack Iterative Optimization Loop -> `STATUS: COMPLETE`)** thread via `t3_thread_launch`!
