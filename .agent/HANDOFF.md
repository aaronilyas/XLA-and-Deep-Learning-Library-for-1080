# Handoff: Phase 7a COMPLETE & VERIFIED (`b939061`) -> Begin Phase 7b (Full-Stack Optimization Loop -> `STATUS: COMPLETE`)

## 1. Current Phase & Git SHA
- **Completed:** Phases 1–6 + **Phase 7a (`b939061`)**: SIMT FlashAttention-2 fwd/bwd (`flash_attention.rs`), single-pass fused `AdamWF32` & `AdamWQ4Stochastic` (`optimizer.rs`), 134.1M-param 4-bit Llama Transformer (`transformer.rs`) on `ThreeRegionArena`, and `xla-bench --filter phase7`.
- **Active Git SHA:** `b939061` (plus `.agent/*` handoff commit immediately following).
- **Gates:** `130/130` cold-JIT (`CUDA_CACHE_DISABLE=1 cargo test --release --workspace -- --test-threads=1`) PASS, `clippy --workspace --all-targets -- -D warnings` CLEAN, `0` spills / `0` stack across `sm_61` & `sm_52`, `gemm_f32.rs` & `gemm_q4_f32.rs` 100% untouched.
- **Rules:** NEVER modify `gemm_f32.rs` or `gemm_q4_f32.rs`. Always run heavy tests with **`cargo test --release`** + `clippy -D warnings`. Commit accepted wins (`>= +1.0%` tok/s or `>= -3.0%` VRAM with 0 regression/accuracy loss); `git reset --hard` regressions.

## 2. Verified Phase 7a Baseline & Exact Component Breakdown (`b939061`, GTX 1080 `sm_61`)
- **Fused Optimizers (DONE — already at 95–99.3% P2 STREAM ceiling, 100% occ, 0 spills):**
  - `AdamWF32`: `236.2 GB/s` (99.3% P2); `AdamWQ4` `g32/g64/g128`: `226.9 / 227.5 / 234.4 GB/s` (95.3–98.5% P2). Do NOT waste iterations optimizing `optimizer.rs`.
- **FlashAttention (causal+RoPE, `Bnhd`, 0 spills, 25% occ):**
  - `D64 B4_H12`: `N=512` Fwd `0.570ms/2.82TF` Bwd `1.867ms/2.16TF`; `N=1024` Fwd `2.030ms/3.17TF` Bwd `6.077ms/2.65TF`; `N=2048` Fwd `6.749ms/3.82TF` Bwd `24.158ms/2.67TF`; `N=4096` Fwd `26.796ms/3.85TF (43.4%)` Bwd `100.302ms/2.57TF (29.0%)`, `1.50 vs 3072 MiB (2048x)`.
  - `D128 B4_H8`: `N=1024` Fwd `3.049ms/2.82TF` Bwd `12.876ms/1.67TF`; `N=2048` Fwd `11.999ms/2.86TF (32.3%)` Bwd `50.909ms/1.69TF (19.0%)`.
- **134.1M 4-Bit Transformer (`12L, D=768, H_ffn=2048, 12Hx64D, V=32k, Q4 g32`):**
  - `134M_B4_N512_full`: **`265.39 ms` | `7,716.9 tok/s` | `5.33 TF` (60.0%)** | `2,820.0 MiB` (`34.4%` 8GB vs `4,478` FP32).
    - Breakdown (`264.6 ms`): `bwd_dx` **68.0ms (26%)**, `bwd_dw` **63.2ms (24%)**, `fwd_gemm` **52.3ms (20%)**, `bwd_attn` **22.1ms (8%)**, `norms_swi` **21.6ms (8%)**, `lm_head_ce` **17.5ms (7%)**, `optimizer` **13.2ms (5%)**, `fwd_attn` **6.7ms (3%)**.
  - `134M_B4_N512_ckpt`: `316.30 ms` | `6,474.8 tok/s` | `4.47 TF` (50.4%) | `2,136.8 MiB` (`26.1%` 8GB); 10-step loss `10.3834 -> 2.3997`.
  - `134M_B8_N512_ckpt`: `598.43 ms` | `6,844.5 tok/s` | `4.72 TF` (53.3%) | `2,361.0 MiB` (`28.8%` 8GB vs `6,910` FP32).
  - `134M_B4_N1024_ckpt`: `658.15 ms` | `6,223.5 tok/s` | `4.50 TF` (50.7%) | `2,361.0 MiB` (`28.8%` 8GB vs `8,062` FP32 = 3.41x).
    - Breakdown (`659.8 ms`): `fwd_gemm` **181.7ms (28%)**, `bwd_dx` **131.3ms (20%)**, `bwd_dw` **123.3ms (19%)**, `bwd_attn` **81.5ms (12%)**, `fwd_attn` **47.4ms (7%)**, `norms_swi` **45.6ms (7%)**, `lm_head_ce` **35.8ms (5%)**, `optimizer` **13.2ms (2%)**.

## 3. Concrete Next Action: Phase 7b Full-Stack Optimization Loop
Execute high-ROI **Tier 2 & Tier 3** full-stack iterations (starting at `no_improve_streak = 0`, hard cap **8 iterations**, stopping when `(no_improve_streak >= 3 || iter == 8) && tier2 >= 2 && tier3 >= 2 && roofline & verify gates met`):

1. **Iter 1 (Tier 3 — Fused QKV & Fused Gate+Up Projections in `transformer.rs`):**
   - Pack `W_qkv [3*D, D]` and `W_gate_up [2*H, D]` as single Q4 matrices per layer (collapsing 7 linear GEMMs -> **4 wide GEMMs** in fwd, dX, and dW!).
   - Eliminates `dX_q + dX_k + dX_v` and `dX_gate + dX_up` (`36` fewer GEMMs + `36` fewer `add_inplace` per step!) AND widens GEMM `N` (`768->2304`, `2048->4096`) to hit ~8.1–8.5 TF!
   - Support fused `Bnhd` QKV strided view directly in `FlashAttnFwd`/`FlashAttnBwd` (zero split/concat copy!) and fused `SwiGLU` directly on `[T, 2*H]` `[gate|up]` layout (zero split/concat copy!).
2. **Iter 2 (Tier 2 — SIMT FlashAttention-2 Forward Overhaul in `flash_attention.rs`):**
   - Boost `D=64` & `D=128` forward (`3.17–3.85 TF -> 5.5–7.0+ TF`): widen register blocking / `v4` LDS density, cut redundant barriers/branches in causal full-unmasked blocks (fast unmasked inner loop for `k_block < diag_block` — zero per-element causal compare inside the bulk of the triangle!), precompute/hoist RoPE `cos/sin` or `freq` per thread, eliminate SMEM bank conflicts, target `<= 32 KB` SMEM (3 CTAs/SM = 37.5% occ) or `8x8`-class FMA/LDS ratio!
3. **Iter 3 (Tier 2 — SIMT FlashAttention-2 Backward Overhaul in `flash_attention.rs`):**
   - Boost `D=64` & `D=128` backward (`2.16–2.67 TF -> 4.5–6.0+ TF`): split into atomic-free `dK/dV` kernel + atomic-free `dQ` kernel (eliminating `red.global.add.f32` global atomic stalls!) OR optimize SMEM/register tiling (`<= 32 KB` SMEM / 3 CTAs/SM) + fast unmasked inner loop for strictly below-diagonal blocks `i > j`!
4. **Iter 4 (Tier 3 — Fused `Residual + RMSNorm` Fwd/Bwd + Selective/Budget-Aware Checkpointing under 8 GB VRAM):**
   - Fuse `x_mid = x_in + attn_out` directly into `RmsNormFwdInv` (and fuse residual grad pass-through into `RmsNormBwd`), cutting `norms_swi` by ~40–50%.
   - Add budget-aware selective checkpointing (`checkpoint_every_k` / cheap-remat discarding only `x_norm`/`swiglu` while keeping QKV/O/GateUp inside `4–6 GiB << 8 GB`!) so `134M_B8_N512` and `134M_B4_N1024` run at **~70–85%+ roofline (~10,000+ tok/s!)** well under 8 GB VRAM while preserving the ultra-low-VRAM `ckpt` mode!
5. **Iter 5+ (if needed):** Profile remaining bottlenecks (e.g., `lm_head_ce` chunk overlap/fusing `d_w` accumulation, `B=8, N=512` peak throughput config, launch-overhead reduction) until stopping criterion is met.
6. **Final Completion:** Run full `Verify-SubAgent` (`CUDA_CACHE_DISABLE=1 cargo test --release --workspace -- --test-threads=1`, `clippy -D warnings`, `sm_52`+`sm_61` 0 spills) + `Profile-SubAgent`, write comprehensive `.agent/FINAL_REPORT.md`, set `.agent/STATE.md` Line 1 to `STATUS: COMPLETE`, commit cleanly, and terminate!
