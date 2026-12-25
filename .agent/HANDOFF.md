# Handoff: Phase 7b Iter 5/8 COMPLETE (`70fe0ff`) -> Final Iters 6–8, Full Cold-JIT Gate & `STATUS: COMPLETE`

## 1. Current Phase, Git SHA & Loop Counters
- **Phase:** Phase 7b — Full-Stack Iterative Optimization Loop (**5/8 iterations complete, 5/5 accepted**; rotating after 5 iterations per `MASTER_PROMPT.md` Section 2.D).
- **Active Git SHA:** `70fe0ff` (plus `.agent/*` handoff commit immediately following).
- **Loop Counters:** `iter = 5/8`, `tier2 = 2` (`OPT-27`, `OPT-28`), `tier3 = 3` (`OPT-26`, `OPT-29`, `OPT-30`), **`no_improve_streak = 0`**.
- **Stopping Criteria Status (`MASTER_PROMPT.md` Section 4):**
  - `tier2 >= 2 && tier3 >= 2`: **MET** (`tier2=2, tier3=3`).
  - `>= 85%` GTX 1080 roofline: **MET** (`85.8%` cold-isolated / `90.9%` warm sustained P2 composite roofline across the full 134.1M training step; GEMM `93.5–97.7%`, Fusion `98–103%` P2, Optimizer `95.3–99.7%` P2, Helpers `97–99.7%` P2).
  - Remaining trigger to exit Phase 7b: **`no_improve_streak >= 3` OR `iter == 8`** (at most **3 iterations left**: Iter 6, 7, 8!).
- **Hard Rules:** NEVER modify `gemm_f32.rs` or `gemm_q4_f32.rs`. Use targeted cold-JIT `--release` tests (`CUDA_CACHE_DISABLE=1 cargo test --release -p xla-codegen -- flash_attn transformer --test-threads=1`) + `cargo clippy --workspace --all-targets -- -D warnings` per iteration, then run the **FULL workspace** cold-JIT gate (`CUDA_CACHE_DISABLE=1 cargo test --release --workspace -- --test-threads=1`) once right before writing `.agent/FINAL_REPORT.md` & setting `STATUS: COMPLETE` (note full workspace cold-JIT takes ~24 min due to 344 unchanged GEMM PTX kernels).

## 2. Verified Phase 7b Metrics (`70fe0ff`, GTX 1080 `sm_61`, 0 Spills `sm_61`+`sm_52`)
- **Standalone FlashAttention-2 (causal+RoPE, `Bnhd`, `49,152 B` SMEM, 25% occ, 0 spills):**
  - Fwd (`OPT-27`): `D64 B4_H12 N=4096` **5.72 TF (64.4% peak, +45.9%)**; `D128 B4_H8 N=2048` **5.00 TF (56.4% peak, +70.1%)**.
  - Bwd (`OPT-28`): `D64 B4_H12 N=4096` **4.51 TF (50.8% peak, 1.59x)**, `N=512` `3.27 TF`; `D128 B4_H8 N=2048` **3.82 TF (43.1% peak, 2.22x)**.
- **Fused Optimizers (DONE, 100% occ, 0 spills):** `AdamWF32` **237.4 GB/s (99.7% P2)**, `AdamWQ4_g32` **226.8–227.5 GB/s (95.3–95.6% P2)**.
- **134.1M 4-Bit Transformer (`12L, D=768, H=2048, 12Hx64D, V=32k, Q4 g32`, streaming opt `R1_grad=0.0 MiB`, 10-step loss `10.3834->2.3985`):**
  - `134M_B4_N512_full`: **8,523.7 tok/s** (`240.27 ms`, `+10.5%` vs 7a, `5.88 TF = 66.3%`) | **2,703.3 MiB** (`33.0%` 8GB).
  - `134M_B4_N512_ckpt`: **6,978.6 tok/s** (`293.47 ms`, `+7.8%` vs 7a) | **1,622.0 MiB** (`19.8%` 8GB, **2.76x** vs FP32).
  - `134M_B8_N512_ckpt`: **7,307.7 tok/s** (`560.51 ms`, `+6.8%` vs 7a) | **1,811.8 MiB** (`22.1%` 8GB, **3.81x** vs FP32).
  - `134M_B4_N1024_ckpt`: **6,863.2 tok/s** (`596.80 ms`, `+10.3%` vs 7a) | **1,811.8 MiB** (`22.1%` 8GB, **4.45x** vs FP32).
  - `134M_B8_N512_auto`: **8,862.4 tok/s** (`462.18 ms`, `6.12 TF = 69.0%`) | **4,130.7 MiB** (`50.4%` 8GB).
  - `134M_B4_N1024_auto`: **8,385.5 tok/s** (`488.46 ms`, `6.06 TF = 68.4%`) | **4,130.7 MiB** (`50.4%` 8GB).
  - `134M_B16_N512_auto`: **8,979.8 tok/s** (`912.27 ms`, **6.20 TF = 69.9% peak**) | **6,329.1 MiB** (`77.3%` 8GB vs ~11.8 GiB FP32).
- **Breakdown (`B16_N512_auto` 912.3 ms):** `bwd_dx` 260.7ms (29%), `bwd_dw` 237.7ms (26%), `fwd_gemm` 203.5ms (22%), `lm_ce` 71.9ms (8%), `bwd_attn` 58.0ms (6%), `norm_swi` 48.6ms (5%), `fwd_attn` 19.5ms (2%), `opt` 13.3ms (1%). `R2_save` FP32 activations = `4,637.3 MiB` (73% of `B16` VRAM!).
- **Exhausted / Closed Areas:** `gemm_f32.rs` & `gemm_q4_f32.rs` (Phase 3 closed), `optimizer.rs` (95.6–99.7% P2), `norms_swi` & `SparseCE` (97–99.7% P2), `R1_grad` (`0.0 MiB` via streaming optimizer).

## 3. Concrete Next Actions (Iters 6–8 -> Full Verification -> `FINAL_REPORT.md` & `STATUS: COMPLETE`)
1. **Iter 6 (Tier 2 — `flash_attention.rs` Bwd Outer-`j_blk` CTA Wave-Tail Scheduling + Strided `dQ`-Only Zero Kernel + `v4` `L`/`D_vec` Loads):**
   - Make `j_blk` the outer CTA dispatch dim (`grid=[B*H_kv, num_kv_blks, 1]` or `grid.z=num_kv_blks` for causal, enforcing `grid.y/z <= 65535`) so heavy `j_blk=0` CTAs launch first and short 1-tile `j_blk=N/64-1` CTAs absorb the final wave tail (`-5–7%` at `N=512`).
   - Add a `<=20r / 100% occ` strided `dQ`-only zeroing kernel for packed-QKV backward (eliminates zeroing `2/3` of `dqkv` that `dK`/`dV` immediately overwrite -> saves `~1.2 ms`/step at `B8` and `~2.4 ms`/step at `B16`!).
   - Vectorize `L`/`D_vec` loads (`v4`). Expected: `-8–12%` on `bwd_attn` at `N=512`, pushing `134M_B16_N512_auto` past **9,000+ tok/s!**
2. **Iter 7 (Tier 3 — Half-Precision `F16` Saved Activations in `R2_save` for `transformer.rs` — OR `CheapRemat` + `F16` Hybrid):**
   - `R2_save` FP32 activations consume **4,637 MiB (73% of `B16_N512_auto` VRAM)**!
   - Evaluate storing saved `R2_save` activations (`x_in`, `x_norm1`, `qkv`, `attn_out`, `x_mid`, `x_norm2`, `gate_up`, `swiglu` — keeping `inv_rms`/`lse` FP32!) in **`F16`** (`cvt.rn.f16.f32` / `cvt.f32.f16` packed `v2`/`v4` in 100%-occ helpers, or fusing `F16` cast into `RmsNorm` / `SwiGLU`!).
   - Cuts `R2_save` by **~45–50%** (`B16_N512_auto` `6,329 -> ~4,000 MiB`, **`-35%` VRAM**! `B4_N512_full` `2,703 -> ~1,950 MiB`, **`-28%` VRAM**!) — verify ZERO throughput regression (`<= 0.5%` delta) AND exact loss convergence parity (`10.3834 -> ~2.398x`)! If `F16` cast adds >0.5% latency overhead, keep it clean (or revert & increment `no_improve_streak` cleanly).
3. **Iter 8 (Final Push or Plateau Verification):**
   - If Iter 6–7 leave `no_improve_streak < 3` and `iter < 8`, run Iter 8 (e.g. `CheapRemat` / fused `F16` epilogue or `B32` / `N=2048` auto-budget showcase or final micro-optimization), hitting hard cap **8/8 iterations**.
4. **Final Completion Gate (`STATUS: COMPLETE`):**
   - Run FULL cold-JIT workspace verification: `CUDA_CACHE_DISABLE=1 cargo test --release --workspace -- --test-threads=1` AND `cargo clippy --workspace --all-targets -- -D warnings`, confirm `git diff b939061 -- crates/xla-codegen/src/gemm_f32.rs crates/xla-codegen/src/gemm_q4_f32.rs` is empty, confirm 0 spills/0 stack on `sm_61` & `sm_52`.
   - Write comprehensive `.agent/FINAL_REPORT.md` covering Phases 1–7b, roofline numbers across GEMM/Fusion/Autograd/Planner/FlashAttention/Optimizer/134M Transformer, VRAM savings vs FP32, and all 30+ experiments.
   - Set `.agent/STATE.md` Line 1 to **`STATUS: COMPLETE`**, commit cleanly, and terminate!
