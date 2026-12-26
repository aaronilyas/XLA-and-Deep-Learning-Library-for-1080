//! Memory-frugal factored `Adafactor` optimizer (1D unfactored FP32, 2D factored FP32, and
//! 2D factored in-place 4-bit stochastic-rounding Q4) PTX `.version 7.8` kernels targeting
//! NVIDIA Pascal (`sm_61`, GTX 1080) and Maxwell (`sm_52`).
//!
//! Replaces `O(M * N)` FP32 AdamW first- and second-moment states with `O(M + N)` factored
//! row/column second-moment vectors `(v_r [M], v_c [N])` and zero first-moment momentum:
//! - [`AdafactorF32VectorKernel`]: 1D unfactored FP32 Adafactor (e.g., RMSNorm `gamma` `[N]`),
//!   single-pass vectorized `v4.f32` grid-stride loop + scalar tail (`<= 32` regs, `0` SMEM).
//! - [`AdafactorFactors2DKernel`]: Pass 1 for 2D `[M, N]` matrices — coalesced `32x32` tiled
//!   row/col squared-gradient reduction (`adafactor_reduce_2d`, `1024 B` SMEM) followed by
//!   fused factor EMA update + `mean(v_r_new)` reduction (`adafactor_finalize_2d`, `32 B` SMEM).
//! - [`AdafactorF32MatrixKernel`]: Pass 2 for 2D `[M, N]` FP32 weights (e.g., embeddings /
//!   LM head) using 2D coalesced tiling with zero integer division (`<= 32` regs, `0` SMEM).
//! - [`AdafactorQ4Kernel`]: Pass 2 for 2D `[M, N]` canonical planar [`xla_ir::Q4Layout`]
//!   weights with **zero FP32 weight materialization in VRAM**, `0` SMEM, and exact Murmur3
//!   `fmix32` unbiased stochastic rounding matching [`crate::optimizer::AdamWQ4StochasticKernel`].

use std::ffi::c_void;
use std::fmt::Write;

use xla_ir::q4_layout;
use xla_runtime::{BufferSlice, DeviceContext, GpuStream, JitStats, PtxKernel, PtxModule, VramArena};

use crate::arch::{occupancy_from_jit_stats, OccupancyInfo, TargetArch};
use crate::error::{CodegenError, Result};
use crate::optimizer::{AdamWParams, AdamWQ4Config, AdamWQ4Expected, OPTIMIZER_THREADS};

/// Adafactor variance floor (`eps1 = 1e-30`) added to squared-gradient statistics to prevent
/// division by zero and maintain scale invariance when gradients vanish.
pub const ADAFACTOR_EPS1: f32 = 1e-30;

/// Alignment in bytes for Region 3 scratch sub-buffers (`vr_acc`, `vc_acc`, `mean_vr`).
const SCRATCH_ALIGN: usize = 256;

/// Golden-ratio odd constant used to mix `rng_seed` into per-element Murmur3 state
/// (identical to [`crate::optimizer`]).
const SEED_MIX_MUL: u32 = 0x9E37_79B9;

const ADAFACTOR_1D_F32_KERNEL_NAME: &str = "adafactor_1d_f32";
const ADAFACTOR_REDUCE_2D_KERNEL_NAME: &str = "adafactor_reduce_2d";
const ADAFACTOR_FINALIZE_2D_KERNEL_NAME: &str = "adafactor_finalize_2d";
const ADAFACTOR_2D_F32_KERNEL_NAME: &str = "adafactor_2d_f32";

const REDUCE_2D_SMEM_BYTES: u32 = 1024;
const FINALIZE_2D_SMEM_BYTES: u32 = 32;

#[inline]
const fn align_up_256(bytes: usize) -> usize {
    (bytes + (SCRATCH_ALIGN - 1)) & !(SCRATCH_ALIGN - 1)
}

#[inline]
fn adafactor_eps1_ptx_hex() -> String {
    format!("0f{:08X}", ADAFACTOR_EPS1.to_bits())
}

#[inline]
fn adafactor_q4_kernel_name(group_size: usize) -> String {
    format!("adafactor_2d_q4_stoch_g{group_size}")
}

// ============================================================================
// Constants, Layout Helpers & Effective Beta2
// ============================================================================

/// Persistent optimizer state byte layout for a 2D `[rows, cols]` matrix under factored Adafactor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Adafactor2DLayout {
    pub rows: usize,
    pub cols: usize,
    pub vr_bytes: usize,
    pub vc_bytes: usize,
    pub total_state_bytes: usize,
}

/// Computes the persistent factored Adafactor state sizes (`v_r [rows]` and `v_c [cols]`, FP32).
#[inline]
pub fn adafactor_2d_layout(rows: usize, cols: usize) -> Adafactor2DLayout {
    let vr_bytes = rows * 4;
    let vc_bytes = cols * 4;
    Adafactor2DLayout {
        rows,
        cols,
        vr_bytes,
        vc_bytes,
        total_state_bytes: vr_bytes + vc_bytes,
    }
}

/// Persistent optimizer state size in bytes for a 1D unfactored FP32 vector `[numel]`.
#[inline]
pub fn adafactor_1d_state_bytes(numel: usize) -> usize {
    numel * 4
}

/// Exact Region 3 scratch bytes needed for Pass 1 (`vr_acc [rows] f32` 256B-aligned +
/// `vc_acc [cols] f32` 256B-aligned + `mean_vr [1] f32` 256B-aligned).
#[inline]
pub fn adafactor_scratch_bytes(rows: usize, cols: usize) -> usize {
    let vr_aligned = align_up_256(rows * 4);
    let vc_aligned = align_up_256(cols * 4);
    let mean_aligned = align_up_256(4);
    vr_aligned + vc_aligned + mean_aligned
}

/// Effective bias-corrected second-moment decay factor for Adafactor.
///
/// At `step == 1`: `b2_hat == 0.0` (zero cold-start bias). As `step -> inf`: `b2_hat -> beta2`.
#[inline]
pub fn adafactor_beta2_eff(params: AdamWParams) -> f32 {
    // b2_hat = 1.0 - (1.0 - beta2) / (1.0 - beta2^step)
    // At step == 1: b2_hat == 0.0 (zero cold-start bias!). As step -> inf: b2_hat -> beta2.
    (1.0 - (1.0 - params.beta2) * params.inv_bc2()).clamp(0.0, 1.0)
}

// ============================================================================
// Launch Argument Structs
// ============================================================================

/// Launch arguments for [`AdafactorF32VectorKernel`] (1D unfactored FP32).
#[derive(Debug, Clone, Copy)]
pub struct Adafactor1DLaunchArgs {
    /// FP32 parameter buffer (`numel * 4` bytes), updated in-place.
    pub w: BufferSlice,
    /// FP32 gradient buffer (`numel * 4` bytes), read-only.
    pub grad: BufferSlice,
    /// FP32 second-moment buffer (`numel * 4` bytes), updated in-place.
    pub v: BufferSlice,
    /// Number of scalar FP32 parameters.
    pub numel: u32,
    /// Optimizer hyperparameters.
    pub params: AdamWParams,
}

/// Launch arguments for [`AdafactorFactors2DKernel`] (Pass 1: update `v_r`, `v_c`, and `mean_vr`).
#[derive(Debug, Clone, Copy)]
pub struct AdafactorFactors2DLaunchArgs {
    /// FP32 row-major `[rows, cols]` gradient buffer (`rows * cols * 4` bytes), read-only.
    pub grad: BufferSlice,
    /// FP32 row second-moment factor (`rows * 4` bytes), updated in-place.
    pub v_r: BufferSlice,
    /// FP32 column second-moment factor (`cols * 4` bytes), updated in-place.
    pub v_c: BufferSlice,
    /// Region 3 scratch buffer (`>= adafactor_scratch_bytes(rows, cols)` bytes).
    pub scratch: BufferSlice,
    /// Number of matrix rows (`M`).
    pub rows: u32,
    /// Number of matrix columns (`N`).
    pub cols: u32,
    /// Optimizer hyperparameters.
    pub params: AdamWParams,
}

/// Launch arguments for [`AdafactorF32MatrixKernel`] (Pass 2: 2D FP32 weight update).
#[derive(Debug, Clone, Copy)]
pub struct Adafactor2DF32LaunchArgs {
    /// FP32 row-major `[rows, cols]` weight buffer (`rows * cols * 4` bytes), updated in-place.
    pub w: BufferSlice,
    /// FP32 row-major `[rows, cols]` gradient buffer (`rows * cols * 4` bytes), read-only.
    pub grad: BufferSlice,
    /// Updated FP32 row factor (`rows * 4` bytes) from Pass 1, read-only.
    pub v_r: BufferSlice,
    /// Updated FP32 column factor (`cols * 4` bytes) from Pass 1, read-only.
    pub v_c: BufferSlice,
    /// Single FP32 scalar (`>= 4` bytes) holding `mean(v_r_new)` from Pass 1, read-only.
    pub mean_vr: BufferSlice,
    /// Number of matrix rows (`M`).
    pub rows: u32,
    /// Number of matrix columns (`N`).
    pub cols: u32,
    /// Optimizer hyperparameters.
    pub params: AdamWParams,
}

/// Launch arguments for [`AdafactorQ4Kernel`] (Pass 2: 2D Q4 stochastic-rounding weight update).
#[derive(Debug, Clone, Copy)]
pub struct Adafactor2DQ4LaunchArgs {
    /// Canonical planar `Q4Block` weight buffer (`q4_layout(rows * cols, group_size).total_bytes`),
    /// updated in-place via unbiased stochastic rounding.
    pub w_q4: BufferSlice,
    /// FP32 row-major `[rows, cols]` gradient buffer (`rows * cols * 4` bytes), read-only.
    pub grad: BufferSlice,
    /// Updated FP32 row factor (`rows * 4` bytes) from Pass 1, read-only.
    pub v_r: BufferSlice,
    /// Updated FP32 column factor (`cols * 4` bytes) from Pass 1, read-only.
    pub v_c: BufferSlice,
    /// Single FP32 scalar (`>= 4` bytes) holding `mean(v_r_new)` from Pass 1, read-only.
    pub mean_vr: BufferSlice,
    /// Number of matrix rows (`M`).
    pub rows: u32,
    /// Number of matrix columns (`N`).
    pub cols: u32,
    /// Optimizer hyperparameters (including per-step `rng_seed`).
    pub params: AdamWParams,
}

// ============================================================================
// Host CPU Reference Implementations
// ============================================================================

/// Reference CPU implementation of 1D unfactored FP32 Adafactor updating `w` and `v` in-place.
pub fn adafactor_1d_f32_cpu_ref(
    w: &mut [f32],
    grad: &[f32],
    v: &mut [f32],
    params: AdamWParams,
) -> Result<()> {
    params.validate()?;
    let n = w.len();
    if grad.len() != n || v.len() != n {
        return Err(CodegenError::InvalidLaunch(format!(
            "adafactor_1d_f32_cpu_ref length mismatch: w={}, grad={}, v={}",
            w.len(),
            grad.len(),
            v.len()
        )));
    }
    let b2_hat = adafactor_beta2_eff(params);
    let one_m_b2_hat = 1.0 - b2_hat;
    let wd_scale = 1.0 - params.lr * params.weight_decay;

    for i in 0..n {
        let g = grad[i] * params.grad_scale;
        let v_new = b2_hat * v[i] + one_m_b2_hat * (g * g + ADAFACTOR_EPS1);
        let w_new = w[i] * wd_scale - params.lr * g / (v_new.sqrt() + params.eps);
        v[i] = v_new;
        w[i] = w_new;
    }
    Ok(())
}

/// Shared CPU Pass 1 for 2D factored Adafactor: updates `v_r` and `v_c` in-place and returns
/// `mean_vr = max((1 / M) * sum_i v_r_new[i], ADAFACTOR_EPS1)`.
fn adafactor_2d_factors_cpu_ref(
    grad: &[f32],
    v_r: &mut [f32],
    v_c: &mut [f32],
    rows: usize,
    cols: usize,
    params: AdamWParams,
) -> f32 {
    let b2_hat = adafactor_beta2_eff(params);
    let one_m_b2_hat = 1.0 - b2_hat;

    let mut row_sum_sq = vec![0.0f64; rows];
    let mut col_sum_sq = vec![0.0f64; cols];

    for (i, row_slot) in row_sum_sq.iter_mut().enumerate().take(rows) {
        let row_off = i * cols;
        let mut r_acc = 0.0f64;
        for (j, col_slot) in col_sum_sq.iter_mut().enumerate().take(cols) {
            let g = grad[row_off + j] * params.grad_scale;
            let g2 = f64::from(g * g);
            r_acc += g2;
            *col_slot += g2;
        }
        *row_slot = r_acc;
    }

    let inv_cols = 1.0f64 / (cols as f64);
    let inv_rows = 1.0f64 / (rows as f64);

    let mut vr_sum = 0.0f64;
    for i in 0..rows {
        let row_mean_sq = (row_sum_sq[i] * inv_cols) as f32;
        let vr_new = b2_hat * v_r[i] + one_m_b2_hat * (row_mean_sq + ADAFACTOR_EPS1);
        v_r[i] = vr_new;
        vr_sum += f64::from(vr_new);
    }
    for j in 0..cols {
        let col_mean_sq = (col_sum_sq[j] * inv_rows) as f32;
        let vc_new = b2_hat * v_c[j] + one_m_b2_hat * (col_mean_sq + ADAFACTOR_EPS1);
        v_c[j] = vc_new;
    }

    ((vr_sum * inv_rows) as f32).max(ADAFACTOR_EPS1)
}

/// Reference CPU implementation of 2D factored FP32 Adafactor updating `w`, `v_r`, and `v_c`
/// in-place for a row-major `[rows, cols]` matrix.
pub fn adafactor_2d_f32_cpu_ref(
    w: &mut [f32],
    grad: &[f32],
    v_r: &mut [f32],
    v_c: &mut [f32],
    rows: usize,
    cols: usize,
    params: AdamWParams,
) -> Result<()> {
    params.validate()?;
    let numel = rows.checked_mul(cols).ok_or_else(|| {
        CodegenError::InvalidLaunch("adafactor_2d_f32_cpu_ref rows * cols overflow".into())
    })?;
    if w.len() != numel || grad.len() != numel || v_r.len() != rows || v_c.len() != cols {
        return Err(CodegenError::InvalidLaunch(format!(
            "adafactor_2d_f32_cpu_ref shape mismatch: rows={rows}, cols={cols}, w={}, grad={}, v_r={}, v_c={}",
            w.len(),
            grad.len(),
            v_r.len(),
            v_c.len()
        )));
    }
    if numel == 0 {
        return Ok(());
    }

    let mean_vr = adafactor_2d_factors_cpu_ref(grad, v_r, v_c, rows, cols, params);
    let wd_scale = 1.0 - params.lr * params.weight_decay;

    for (i, &vr_i) in v_r.iter().enumerate().take(rows) {
        let row_off = i * cols;
        for (j, &vc_j) in v_c.iter().enumerate().take(cols) {
            let idx = row_off + j;
            let g = grad[idx] * params.grad_scale;
            let v_hat = (vr_i * (vc_j / mean_vr)).max(0.0);
            w[idx] = w[idx] * wd_scale - params.lr * g / (v_hat.sqrt() + params.eps);
        }
    }
    Ok(())
}

/// Reference CPU helper for [`AdafactorQ4Kernel`]: updates `v_r` and `v_c` in-place via 2D
/// factored Adafactor, dequantizes canonical planar `w_q4`, and returns the exact expected FP32
/// updated weights (`E[dequant(w_q4_new)]`) and new per-group Q4 scales.
#[allow(clippy::too_many_arguments)]
pub fn adafactor_2d_q4_expected_fp32_cpu_ref(
    w_q4: &[u8],
    grad: &[f32],
    v_r: &mut [f32],
    v_c: &mut [f32],
    rows: usize,
    cols: usize,
    group_size: usize,
    params: AdamWParams,
) -> Result<AdamWQ4Expected> {
    params.validate()?;
    let numel = rows.checked_mul(cols).ok_or_else(|| {
        CodegenError::InvalidLaunch(
            "adafactor_2d_q4_expected_fp32_cpu_ref rows * cols overflow".into(),
        )
    })?;
    let layout = q4_layout(numel, group_size)?;
    if w_q4.len() < layout.total_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "w_q4 buffer too small: need {} bytes, got {}",
            layout.total_bytes,
            w_q4.len()
        )));
    }
    if grad.len() != numel || v_r.len() != rows || v_c.len() != cols {
        return Err(CodegenError::InvalidLaunch(format!(
            "adafactor_2d_q4_expected_fp32_cpu_ref shape mismatch: rows={rows}, cols={cols}, grad={}, v_r={}, v_c={}",
            grad.len(),
            v_r.len(),
            v_c.len()
        )));
    }
    if numel == 0 {
        return Ok(AdamWQ4Expected {
            w_fp32: Vec::new(),
            scales: Vec::new(),
        });
    }

    let mean_vr = adafactor_2d_factors_cpu_ref(grad, v_r, v_c, rows, cols, params);
    let wd_scale = 1.0 - params.lr * params.weight_decay;

    let mut w_fp32 = Vec::with_capacity(numel);
    let mut scales = Vec::with_capacity(layout.num_blocks);

    for b in 0..layout.num_blocks {
        let s_off = layout.scales_offset + b * 4;
        let s_old = f32::from_le_bytes(w_q4[s_off..s_off + 4].try_into().expect("4-byte scale"));
        let start = b * group_size;
        let end = (start + group_size).min(numel);
        let mut max_abs = 0.0f32;
        for idx in start..end {
            let byte = w_q4[idx / 2];
            let q = if idx.is_multiple_of(2) {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            let w_old = (f32::from(q) - 8.0) * s_old;
            let i = idx / cols;
            let j = idx % cols;
            let g = grad[idx] * params.grad_scale;
            let v_hat = (v_r[i] * (v_c[j] / mean_vr)).max(0.0);
            let w_new = w_old * wd_scale - params.lr * g / (v_hat.sqrt() + params.eps);
            max_abs = max_abs.max(w_new.abs());
            w_fp32.push(w_new);
        }
        let s_new = if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 };
        scales.push(s_new);
    }

    Ok(AdamWQ4Expected { w_fp32, scales })
}

// ============================================================================
// Shared PTX Helpers
// ============================================================================

/// Emit unbiased stochastic rounding of `w_reg` into a 4-bit biased nibble `dst_q_u32` in `1..=15`
/// (or `8` when `p_sz` is true, i.e. `s_new == 0.0`).
///
/// Exact bit-identical Murmur3 `fmix32` PRNG matching [`crate::optimizer`].
#[allow(clippy::too_many_arguments)]
fn emit_stochastic_q4_round(
    out: &mut String,
    w_reg: &str,
    elem_idx_u32: &str,
    s_safe_reg: &str,
    p_sz: &str,
    dst_q_u32: &str,
    r_h: &str,
    r_ht: &str,
    s_q: &str,
    f_y: &str,
    f_lo: &str,
    f_t: &str,
    p_up: &str,
) {
    // y = (s_new == 0) ? 0.0 : clamp(w_new / s_new, -7.0, 7.0)
    writeln!(out, "    div.rn.f32 {f_y}, {w_reg}, {s_safe_reg};").unwrap();
    writeln!(out, "    selp.f32 {f_y}, 0f00000000, {f_y}, {p_sz};").unwrap();
    writeln!(out, "    max.f32 {f_y}, {f_y}, 0fC0E00000;").unwrap();
    writeln!(out, "    min.f32 {f_y}, {f_y}, 0f40E00000;").unwrap();
    // lo = floor(y), frac = y - lo
    writeln!(out, "    cvt.rmi.f32.f32 {f_lo}, {f_y};").unwrap();
    writeln!(out, "    sub.rn.f32 {f_y}, {f_y}, {f_lo};").unwrap();
    // Murmur3 fmix32 PRNG keyed by (elem_idx, seed_mix)
    writeln!(out, "    ld.param.u32 {r_ht}, [p_seed_mix];").unwrap();
    writeln!(out, "    xor.b32 {r_h}, {elem_idx_u32}, {r_ht};").unwrap();
    writeln!(out, "    add.u32 {r_h}, {r_h}, 0x9E3779B9;").unwrap();
    writeln!(out, "    shr.u32 {r_ht}, {r_h}, 16;").unwrap();
    writeln!(out, "    xor.b32 {r_h}, {r_h}, {r_ht};").unwrap();
    writeln!(out, "    mul.lo.u32 {r_h}, {r_h}, 0x85EBCA6B;").unwrap();
    writeln!(out, "    shr.u32 {r_ht}, {r_h}, 13;").unwrap();
    writeln!(out, "    xor.b32 {r_h}, {r_h}, {r_ht};").unwrap();
    writeln!(out, "    mul.lo.u32 {r_h}, {r_h}, 0xC2B2AE35;").unwrap();
    writeln!(out, "    shr.u32 {r_ht}, {r_h}, 16;").unwrap();
    writeln!(out, "    xor.b32 {r_h}, {r_h}, {r_ht};").unwrap();
    // u = (h >> 8) * 2^-24 in [0.0, 1.0)
    writeln!(out, "    shr.u32 {r_h}, {r_h}, 8;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 {f_t}, {r_h};").unwrap();
    writeln!(out, "    mul.rn.f32 {f_t}, {f_t}, 0f33800000;").unwrap();
    // k = (u < frac) ? (lo + 1.0) : lo, clamped to [-7.0, 7.0], biased by +8 -> 1..=15
    writeln!(out, "    setp.lt.f32 {p_up}, {f_t}, {f_y};").unwrap();
    writeln!(out, "    add.rn.f32 {f_t}, {f_lo}, 0f3F800000;").unwrap();
    writeln!(out, "    selp.f32 {f_lo}, {f_t}, {f_lo}, {p_up};").unwrap();
    writeln!(out, "    max.f32 {f_lo}, {f_lo}, 0fC0E00000;").unwrap();
    writeln!(out, "    min.f32 {f_lo}, {f_lo}, 0f40E00000;").unwrap();
    writeln!(out, "    cvt.rni.s32.f32 {s_q}, {f_lo};").unwrap();
    writeln!(out, "    add.s32 {s_q}, {s_q}, 8;").unwrap();
    writeln!(out, "    mov.b32 {dst_q_u32}, {s_q};").unwrap();
}

/// Emit factored 2D Adafactor delta into `delta_reg` from raw `g_reg`, `v_r[r_row]`,
/// `v_c[r_col]`, and clamped `f_mvr`:
/// `delta = (lr * (g * grad_scale)) / (sqrt(max(v_r[row] * (v_c[col] / mean_vr), 0.0)) + eps)`.
#[allow(clippy::too_many_arguments)]
fn emit_adafactor_2d_delta(
    out: &mut String,
    g_reg: &str,
    r_row: &str,
    r_col: &str,
    f_mvr: &str,
    delta_reg: &str,
    ft1: &str,
    fp0: &str,
    rd_base: &str,
    rd_off: &str,
    rd_a: &str,
) {
    // Load v_r[row] -> delta_reg (temporary)
    writeln!(out, "    mul.wide.u32 {rd_off}, {r_row}, 4;").unwrap();
    writeln!(out, "    ld.param.u64 {rd_base}, [p_vr];").unwrap();
    writeln!(out, "    add.u64 {rd_a}, {rd_base}, {rd_off};").unwrap();
    writeln!(out, "    ld.global.nc.f32 {delta_reg}, [{rd_a}];").unwrap();
    // Load v_c[col] -> ft1
    writeln!(out, "    mul.wide.u32 {rd_off}, {r_col}, 4;").unwrap();
    writeln!(out, "    ld.param.u64 {rd_base}, [p_vc];").unwrap();
    writeln!(out, "    add.u64 {rd_a}, {rd_base}, {rd_off};").unwrap();
    writeln!(out, "    ld.global.nc.f32 {ft1}, [{rd_a}];").unwrap();
    // v_hat = max(v_r * (v_c / mean_vr), 0.0)
    writeln!(out, "    div.rn.f32 {ft1}, {ft1}, {f_mvr};").unwrap();
    writeln!(out, "    mul.rn.f32 {ft1}, {delta_reg}, {ft1};").unwrap();
    writeln!(out, "    max.f32 {ft1}, {ft1}, 0f00000000;").unwrap();
    writeln!(out, "    sqrt.rn.f32 {ft1}, {ft1};").unwrap();
    writeln!(out, "    ld.param.f32 {fp0}, [p_eps];").unwrap();
    writeln!(out, "    add.rn.f32 {ft1}, {ft1}, {fp0};").unwrap();
    // delta = (lr * (g * grad_scale)) / (sqrt(v_hat) + eps)
    writeln!(out, "    ld.param.f32 {fp0}, [p_grad_scale];").unwrap();
    writeln!(out, "    mul.rn.f32 {delta_reg}, {g_reg}, {fp0};").unwrap();
    writeln!(out, "    ld.param.f32 {fp0}, [p_lr];").unwrap();
    writeln!(out, "    mul.rn.f32 {delta_reg}, {fp0}, {delta_reg};").unwrap();
    writeln!(out, "    div.rn.f32 {delta_reg}, {delta_reg}, {ft1};").unwrap();
}

/// Emit `row = idx / cols; col = idx - row * cols;` (single `div.u32`).
fn emit_idx_to_row_col(
    out: &mut String,
    r_idx: &str,
    r_cols: &str,
    r_row: &str,
    r_col: &str,
    r_tmp: &str,
) {
    writeln!(out, "    div.u32 {r_row}, {r_idx}, {r_cols};").unwrap();
    writeln!(out, "    mul.lo.u32 {r_tmp}, {r_row}, {r_cols};").unwrap();
    writeln!(out, "    sub.u32 {r_col}, {r_idx}, {r_tmp};").unwrap();
}

/// Advance `(r_row, r_col)` by 1 element in row-major `[rows, cols]` layout without division.
fn emit_advance_row_col(
    out: &mut String,
    r_row: &str,
    r_col: &str,
    r_cols: &str,
    r_tmp: &str,
    p_wrap: &str,
) {
    writeln!(out, "    add.u32 {r_col}, {r_col}, 1;").unwrap();
    writeln!(out, "    setp.eq.u32 {p_wrap}, {r_col}, {r_cols};").unwrap();
    writeln!(out, "    selp.u32 {r_col}, 0, {r_col}, {p_wrap};").unwrap();
    writeln!(out, "    add.u32 {r_tmp}, {r_row}, 1;").unwrap();
    writeln!(out, "    selp.u32 {r_row}, {r_tmp}, {r_row}, {p_wrap};").unwrap();
}

// ============================================================================
// 1. AdafactorF32VectorKernel (1D Unfactored FP32)
// ============================================================================

/// Emit PTX `.version 7.8` for single-pass vectorized 1D unfactored FP32 Adafactor
/// (`256` threads/block, `<= 32` regs, `0` SMEM, `100%` occupancy).
pub fn emit_adafactor_1d_f32_ptx(target: TargetArch) -> String {
    let eps1_hex = adafactor_eps1_ptx_hex();
    let mut out = String::with_capacity(4096);
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {ADAFACTOR_1D_F32_KERNEL_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_w,").unwrap();
    writeln!(out, "    .param .u64 p_grad,").unwrap();
    writeln!(out, "    .param .u64 p_v,").unwrap();
    writeln!(out, "    .param .u32 p_vec4_count,").unwrap();
    writeln!(out, "    .param .u32 p_numel,").unwrap();
    writeln!(out, "    .param .f32 p_b2_hat,").unwrap();
    writeln!(out, "    .param .f32 p_one_m_b2_hat,").unwrap();
    writeln!(out, "    .param .f32 p_lr,").unwrap();
    writeln!(out, "    .param .f32 p_eps,").unwrap();
    writeln!(out, "    .param .f32 p_wd_scale,").unwrap();
    writeln!(out, "    .param .f32 p_grad_scale").unwrap();
    writeln!(out, ") {{").unwrap();

    writeln!(out, "    .reg .pred %p0;").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_gdim, %r_idx, %r_stride, %r_v4, %r_numel;"
    )
    .unwrap();
    writeln!(out, "    .reg .u64 %rd_base, %rd_off, %rd_a;").unwrap();
    writeln!(
        out,
        "    .reg .f32 %fg0, %fg1, %fg2, %fg3, %fv0, %fv1, %fv2, %fv3, %fw0, %fw1, %fw2, %fw3;"
    )
    .unwrap();
    writeln!(out, "    .reg .f32 %ft0, %ft1, %fp0;").unwrap();

    writeln!(out, "    ld.param.u32 %r_v4, [p_vec4_count];").unwrap();
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_gdim, %nctaid.x;").unwrap();
    writeln!(out, "    mad.lo.u32 %r_idx, %r_bid, {OPTIMIZER_THREADS}, %r_tid;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_stride, %r_gdim, {OPTIMIZER_THREADS};").unwrap();

    // Vectorized v4.f32 grid-stride loop
    writeln!(out, "LOOP_V4:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_idx, %r_v4;").unwrap();
    writeln!(out, "    @%p0 bra TAIL_INIT;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx, 16;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_grad];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.v4.f32 {{%fv0, %fv1, %fv2, %fv3}}, [%rd_a];").unwrap();

    writeln!(out, "    ld.param.f32 %fp0, [p_grad_scale];").unwrap();
    for k in 0..4 {
        writeln!(out, "    mul.rn.f32 %fg{k}, %fg{k}, %fp0;").unwrap();
    }

    writeln!(out, "    ld.param.f32 %fp0, [p_one_m_b2_hat];").unwrap();
    writeln!(out, "    ld.param.f32 %ft1, [p_b2_hat];").unwrap();
    for k in 0..4 {
        writeln!(out, "    mul.rn.f32 %ft0, %fg{k}, %fg{k};").unwrap();
        writeln!(out, "    add.rn.f32 %ft0, %ft0, {eps1_hex};").unwrap();
        writeln!(out, "    mul.rn.f32 %ft0, %fp0, %ft0;").unwrap();
        writeln!(out, "    fma.rn.f32 %fv{k}, %ft1, %fv{k}, %ft0;").unwrap();
    }
    writeln!(out, "    st.global.v4.f32 [%rd_a], {{%fv0, %fv1, %fv2, %fv3}};").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_w];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.v4.f32 {{%fw0, %fw1, %fw2, %fw3}}, [%rd_a];").unwrap();

    for k in 0..4 {
        writeln!(out, "    ld.param.f32 %fp0, [p_lr];").unwrap();
        writeln!(out, "    mul.rn.f32 %ft0, %fp0, %fg{k};").unwrap();
        writeln!(out, "    sqrt.rn.f32 %ft1, %fv{k};").unwrap();
        writeln!(out, "    ld.param.f32 %fp0, [p_eps];").unwrap();
        writeln!(out, "    add.rn.f32 %ft1, %ft1, %fp0;").unwrap();
        writeln!(out, "    div.rn.f32 %ft0, %ft0, %ft1;").unwrap();
        writeln!(out, "    ld.param.f32 %fp0, [p_wd_scale];").unwrap();
        writeln!(out, "    mul.rn.f32 %fw{k}, %fw{k}, %fp0;").unwrap();
        writeln!(out, "    sub.rn.f32 %fw{k}, %fw{k}, %ft0;").unwrap();
    }
    writeln!(out, "    st.global.v4.f32 [%rd_a], {{%fw0, %fw1, %fw2, %fw3}};").unwrap();

    writeln!(out, "    add.u32 %r_idx, %r_idx, %r_stride;").unwrap();
    writeln!(out, "    bra LOOP_V4;").unwrap();

    // Scalar tail (handles numel % 4 != 0 or unaligned pointers)
    writeln!(out, "TAIL_INIT:").unwrap();
    writeln!(out, "    ld.param.u32 %r_numel, [p_numel];").unwrap();
    writeln!(out, "    shl.b32 %r_v4, %r_v4, 2;").unwrap();
    writeln!(out, "    mad.lo.u32 %r_idx, %r_bid, {OPTIMIZER_THREADS}, %r_tid;").unwrap();
    writeln!(out, "    add.u32 %r_idx, %r_idx, %r_v4;").unwrap();

    writeln!(out, "LOOP_TAIL:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_idx, %r_numel;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx, 4;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_grad];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg0, [%rd_a];").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fv0, [%rd_a];").unwrap();

    writeln!(out, "    ld.param.f32 %fp0, [p_grad_scale];").unwrap();
    writeln!(out, "    mul.rn.f32 %fg0, %fg0, %fp0;").unwrap();
    writeln!(out, "    mul.rn.f32 %ft0, %fg0, %fg0;").unwrap();
    writeln!(out, "    add.rn.f32 %ft0, %ft0, {eps1_hex};").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_one_m_b2_hat];").unwrap();
    writeln!(out, "    mul.rn.f32 %ft0, %fp0, %ft0;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_b2_hat];").unwrap();
    writeln!(out, "    fma.rn.f32 %fv0, %fp0, %fv0, %ft0;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fv0;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_w];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fw0, [%rd_a];").unwrap();

    writeln!(out, "    ld.param.f32 %fp0, [p_lr];").unwrap();
    writeln!(out, "    mul.rn.f32 %ft0, %fp0, %fg0;").unwrap();
    writeln!(out, "    sqrt.rn.f32 %ft1, %fv0;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_eps];").unwrap();
    writeln!(out, "    add.rn.f32 %ft1, %ft1, %fp0;").unwrap();
    writeln!(out, "    div.rn.f32 %ft0, %ft0, %ft1;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_wd_scale];").unwrap();
    writeln!(out, "    mul.rn.f32 %fw0, %fw0, %fp0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw0, %fw0, %ft0;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fw0;").unwrap();

    writeln!(out, "    add.u32 %r_idx, %r_idx, %r_stride;").unwrap();
    writeln!(out, "    bra LOOP_TAIL;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled single-pass 1D unfactored FP32 Adafactor PTX kernel.
#[derive(Debug, Clone)]
pub struct AdafactorF32VectorKernel {
    kernel: PtxKernel,
    target: TargetArch,
    sm_count: u32,
}

impl AdafactorF32VectorKernel {
    /// Emit PTX and JIT-compile [`AdafactorF32VectorKernel`] for `target`.
    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_adafactor_1d_f32_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(ADAFACTOR_1D_F32_KERNEL_NAME)?;
        let sm_count = ctx.props().sm_count.max(1) as u32;
        Ok(Self {
            kernel,
            target,
            sm_count,
        })
    }

    #[inline]
    pub fn target(&self) -> TargetArch {
        self.target
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, OPTIMIZER_THREADS, self.jit_stats(), 0)
    }

    /// Launch single-pass 1D FP32 Adafactor update on `stream`.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &Adafactor1DLaunchArgs,
    ) -> Result<()> {
        args.params.validate()?;
        let need_bytes = (args.numel as usize).checked_mul(4).ok_or_else(|| {
            CodegenError::InvalidLaunch("Adafactor1DLaunchArgs.numel byte size overflow".into())
        })?;
        for (label, slice) in [("w", args.w), ("grad", args.grad), ("v", args.v)] {
            if slice.len < need_bytes {
                return Err(CodegenError::InvalidLaunch(format!(
                    "Adafactor1D {label} buffer too small: need {need_bytes} bytes, got {}",
                    slice.len
                )));
            }
        }
        if args.numel == 0 {
            return Ok(());
        }

        let mut w_ptr = arena.device_ptr(args.w)?;
        let mut g_ptr = arena.device_ptr(args.grad)?;
        let mut v_ptr = arena.device_ptr(args.v)?;

        let aligned_16 = ((w_ptr | g_ptr | v_ptr) & 0xF) == 0;
        let mut vec4_count = if aligned_16 { args.numel / 4 } else { 0 };
        let mut numel = args.numel;

        let mut b2_hat = adafactor_beta2_eff(args.params);
        let mut one_m_b2_hat = 1.0 - b2_hat;
        let mut lr = args.params.lr;
        let mut eps = args.params.eps;
        let mut wd_scale = 1.0 - args.params.lr * args.params.weight_decay;
        let mut grad_scale = args.params.grad_scale;

        let mut params: [*mut c_void; 11] = [
            &mut w_ptr as *mut u64 as *mut c_void,
            &mut g_ptr as *mut u64 as *mut c_void,
            &mut v_ptr as *mut u64 as *mut c_void,
            &mut vec4_count as *mut u32 as *mut c_void,
            &mut numel as *mut u32 as *mut c_void,
            &mut b2_hat as *mut f32 as *mut c_void,
            &mut one_m_b2_hat as *mut f32 as *mut c_void,
            &mut lr as *mut f32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
            &mut wd_scale as *mut f32 as *mut c_void,
            &mut grad_scale as *mut f32 as *mut c_void,
        ];

        let work_items = vec4_count.max(args.numel - vec4_count * 4).max(1);
        let grid_x = work_items
            .div_ceil(OPTIMIZER_THREADS)
            .min(self.sm_count * 32)
            .max(1);

        unsafe {
            self.kernel
                .launch(stream, [grid_x, 1, 1], [OPTIMIZER_THREADS, 1, 1], 0, &mut params)?;
        }
        Ok(())
    }
}

// ============================================================================
// 2. AdafactorFactors2DKernel (Pass 1: reduce + finalize)
// ============================================================================

/// Emit PTX `.version 7.8` for `adafactor_reduce_2d`: coalesced `32x32` tiled row/col
/// squared-gradient reduction (`256` threads/CTA = `8` warps x `32` cols, `1024 B` SMEM).
pub fn emit_adafactor_reduce_2d_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(4096);
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {ADAFACTOR_REDUCE_2D_KERNEL_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_grad,").unwrap();
    writeln!(out, "    .param .u64 p_vr_acc,").unwrap();
    writeln!(out, "    .param .u64 p_vc_acc,").unwrap();
    writeln!(out, "    .param .u32 p_rows,").unwrap();
    writeln!(out, "    .param .u32 p_cols,").unwrap();
    writeln!(out, "    .param .f32 p_grad_scale").unwrap();
    writeln!(out, ") {{").unwrap();

    writeln!(out, "    .shared .align 16 .b8 smem[{REDUCE_2D_SMEM_BYTES}];").unwrap();
    writeln!(out, "    .reg .pred %p_done, %p_col, %p_row, %p_tx0, %p_w0;").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_tx, %r_ty, %r_col, %r_rows, %r_cols, %r_rt, %r_rtiles, %r_rstep, %r_rbase, %r_row, %r_shfl, %r_smem, %r_soff;"
    )
    .unwrap();
    writeln!(out, "    .reg .u64 %rd_grad, %rd_vr, %rd_base, %rd_off, %rd_t, %rd_a;").unwrap();
    writeln!(out, "    .reg .f32 %fg, %fg2, %f_cacc, %f_gscale, %ft0;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_grad, [p_grad];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_vr, [p_vr_acc];").unwrap();
    writeln!(out, "    ld.param.u32 %r_rows, [p_rows];").unwrap();
    writeln!(out, "    ld.param.u32 %r_cols, [p_cols];").unwrap();
    writeln!(out, "    ld.param.f32 %f_gscale, [p_grad_scale];").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    and.b32 %r_tx, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_ty, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_rbase, %ctaid.x;").unwrap();
    writeln!(out, "    mad.lo.u32 %r_col, %r_rbase, 32, %r_tx;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_col, %r_col, %r_cols;").unwrap();
    writeln!(out, "    setp.eq.u32 %p_tx0, %r_tx, 0;").unwrap();

    // CTA-uniform row-tile loop: row_tiles = (rows - 1) / 32 + 1 (caller guards rows >= 1)
    writeln!(out, "    sub.u32 %r_rtiles, %r_rows, 1;").unwrap();
    writeln!(out, "    shr.u32 %r_rtiles, %r_rtiles, 5;").unwrap();
    writeln!(out, "    add.u32 %r_rtiles, %r_rtiles, 1;").unwrap();
    writeln!(out, "    mov.u32 %r_rt, %ctaid.y;").unwrap();
    writeln!(out, "    mov.u32 %r_rstep, %nctaid.y;").unwrap();
    writeln!(out, "    mov.f32 %f_cacc, 0f00000000;").unwrap();

    writeln!(out, "TILE_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p_done, %r_rt, %r_rtiles;").unwrap();
    writeln!(out, "    @%p_done bra COL_REDUCE;").unwrap();
    writeln!(out, "    shl.b32 %r_rbase, %r_rt, 5;").unwrap();

    // 4 iterations of 8 rows = 32 rows per tile
    for k in 0..4u32 {
        let row_off = k * 8;
        if row_off == 0 {
            writeln!(out, "    add.u32 %r_row, %r_rbase, %r_ty;").unwrap();
        } else {
            writeln!(out, "    add.u32 %r_row, %r_rbase, %r_ty;").unwrap();
            writeln!(out, "    add.u32 %r_row, %r_row, {row_off};").unwrap();
        }
        // Warp-uniform row bounds check (safe around shfl.sync!)
        writeln!(out, "    setp.lt.u32 %p_row, %r_row, %r_rows;").unwrap();
        writeln!(out, "    @!%p_row bra ROW_DONE_{k};").unwrap();

        writeln!(out, "    mul.wide.u32 %rd_off, %r_row, %r_cols;").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_t, %r_col;").unwrap();
        writeln!(out, "    add.u64 %rd_off, %rd_off, %rd_t;").unwrap();
        writeln!(out, "    shl.b64 %rd_off, %rd_off, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_a, %rd_grad, %rd_off;").unwrap();

        writeln!(out, "    mov.f32 %fg, 0f00000000;").unwrap();
        writeln!(out, "    @%p_col ld.global.nc.f32 %fg, [%rd_a];").unwrap();
        writeln!(out, "    mul.rn.f32 %fg, %fg, %f_gscale;").unwrap();
        writeln!(out, "    mul.rn.f32 %fg2, %fg, %fg;").unwrap();
        writeln!(out, "    add.rn.f32 %f_cacc, %f_cacc, %fg2;").unwrap();

        // 5-step warp-uniform shfl.sync.down reduction along row
        for delta in [16u32, 8, 4, 2, 1] {
            writeln!(out, "    mov.b32 %r_shfl, %fg2;").unwrap();
            writeln!(
                out,
                "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
            )
            .unwrap();
            writeln!(out, "    mov.b32 %ft0, %r_shfl;").unwrap();
            writeln!(out, "    add.rn.f32 %fg2, %fg2, %ft0;").unwrap();
        }

        writeln!(out, "    @!%p_tx0 bra ROW_DONE_{k};").unwrap();
        writeln!(out, "    mul.wide.u32 %rd_off, %r_row, 4;").unwrap();
        writeln!(out, "    add.u64 %rd_a, %rd_vr, %rd_off;").unwrap();
        writeln!(out, "    red.global.add.f32 [%rd_a], %fg2;").unwrap();
        writeln!(out, "ROW_DONE_{k}:").unwrap();
    }

    writeln!(out, "    add.u32 %r_rt, %r_rt, %r_rstep;").unwrap();
    writeln!(out, "    bra TILE_LOOP;").unwrap();

    // CTA-wide reduction across 8 warps for each of the 32 columns using 1024 B SMEM (0 conflicts)
    writeln!(out, "COL_REDUCE:").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_tid, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_soff], %f_cacc;").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    writeln!(out, "    setp.eq.u32 %p_w0, %r_ty, 0;").unwrap();
    writeln!(out, "    @!%p_w0 bra DONE;").unwrap();
    for w in 1..8u32 {
        let off = w * 128;
        writeln!(out, "    ld.shared.f32 %ft0, [%r_soff+{off}];").unwrap();
        writeln!(out, "    add.rn.f32 %f_cacc, %f_cacc, %ft0;").unwrap();
    }

    writeln!(out, "    @!%p_col bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_col, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_vc_acc];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    red.global.add.f32 [%rd_a], %f_cacc;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Emit PTX `.version 7.8` for `adafactor_finalize_2d`: updates `v_r` and `v_c` in-place from
/// `vr_acc` and `vc_acc`, and accumulates `mean(v_r_new)` into `mean_vr[0]` via CTA reduction +
/// `red.global.add.f32` (`256` threads/CTA, `32 B` SMEM).
pub fn emit_adafactor_finalize_2d_ptx(target: TargetArch) -> String {
    let eps1_hex = adafactor_eps1_ptx_hex();
    let mut out = String::with_capacity(4096);
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {ADAFACTOR_FINALIZE_2D_KERNEL_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_vr_acc,").unwrap();
    writeln!(out, "    .param .u64 p_vc_acc,").unwrap();
    writeln!(out, "    .param .u64 p_vr,").unwrap();
    writeln!(out, "    .param .u64 p_vc,").unwrap();
    writeln!(out, "    .param .u64 p_mean_vr,").unwrap();
    writeln!(out, "    .param .u32 p_rows,").unwrap();
    writeln!(out, "    .param .u32 p_cols,").unwrap();
    writeln!(out, "    .param .u32 p_vr_blocks,").unwrap();
    writeln!(out, "    .param .f32 p_b2_hat,").unwrap();
    writeln!(out, "    .param .f32 p_one_m_b2_hat,").unwrap();
    writeln!(out, "    .param .f32 p_inv_rows,").unwrap();
    writeln!(out, "    .param .f32 p_inv_cols").unwrap();
    writeln!(out, ") {{").unwrap();

    writeln!(out, "    .shared .align 16 .b8 smem[{FINALIZE_2D_SMEM_BYTES}];").unwrap();
    writeln!(out, "    .reg .pred %p_is_vr, %p_in, %p_l0, %p_w0, %p_w8;").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_vr_blks, %r_idx, %r_n, %r_lane, %r_warp, %r_shfl, %r_smem, %r_soff;"
    )
    .unwrap();
    writeln!(out, "    .reg .u64 %rd_base, %rd_off, %rd_a;").unwrap();
    writeln!(out, "    .reg .f32 %f_acc, %f_v, %f_sum, %ft0, %fp0;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    ld.param.u32 %r_vr_blks, [p_vr_blocks];").unwrap();
    // CTA-uniform branch: first p_vr_blocks CTAs update v_r + mean_vr, remaining CTAs update v_c
    writeln!(out, "    setp.lt.u32 %p_is_vr, %r_bid, %r_vr_blks;").unwrap();
    writeln!(out, "    @!%p_is_vr bra DO_VC;").unwrap();

    // ---- v_r update + CTA-wide mean_vr reduction ----
    writeln!(out, "    ld.param.u32 %r_n, [p_rows];").unwrap();
    writeln!(out, "    mad.lo.u32 %r_idx, %r_bid, {OPTIMIZER_THREADS}, %r_tid;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_in, %r_idx, %r_n;").unwrap();
    writeln!(out, "    mov.f32 %f_sum, 0f00000000;").unwrap();
    writeln!(out, "    @!%p_in bra VR_REDUCE;").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_vr_acc];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f_acc, [%rd_a];").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_vr];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %f_v, [%rd_a];").unwrap();

    writeln!(out, "    ld.param.f32 %fp0, [p_inv_cols];").unwrap();
    writeln!(out, "    mul.rn.f32 %f_acc, %f_acc, %fp0;").unwrap();
    writeln!(out, "    add.rn.f32 %f_acc, %f_acc, {eps1_hex};").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_one_m_b2_hat];").unwrap();
    writeln!(out, "    mul.rn.f32 %f_acc, %fp0, %f_acc;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_b2_hat];").unwrap();
    writeln!(out, "    fma.rn.f32 %f_v, %fp0, %f_v, %f_acc;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %f_v;").unwrap();
    writeln!(out, "    mov.f32 %f_sum, %f_v;").unwrap();

    // All 256 threads in this CTA reconverge unconditionally here
    writeln!(out, "VR_REDUCE:").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    for delta in [16u32, 8, 4, 2, 1] {
        writeln!(out, "    mov.b32 %r_shfl, %f_sum;").unwrap();
        writeln!(
            out,
            "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %ft0, %r_shfl;").unwrap();
        writeln!(out, "    add.rn.f32 %f_sum, %f_sum, %ft0;").unwrap();
    }
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();
    writeln!(out, "    setp.eq.u32 %p_l0, %r_lane, 0;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_warp, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    @%p_l0 st.shared.f32 [%r_soff], %f_sum;").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    writeln!(out, "    setp.eq.u32 %p_w0, %r_warp, 0;").unwrap();
    writeln!(out, "    @!%p_w0 bra DONE;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_w8, %r_lane, 8;").unwrap();
    writeln!(out, "    mov.f32 %f_sum, 0f00000000;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_lane, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    @%p_w8 ld.shared.f32 %f_sum, [%r_soff];").unwrap();
    for delta in [4u32, 2, 1] {
        writeln!(out, "    mov.b32 %r_shfl, %f_sum;").unwrap();
        writeln!(
            out,
            "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %ft0, %r_shfl;").unwrap();
        writeln!(out, "    add.rn.f32 %f_sum, %f_sum, %ft0;").unwrap();
    }
    writeln!(out, "    @!%p_l0 bra DONE;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_inv_rows];").unwrap();
    writeln!(out, "    mul.rn.f32 %f_sum, %f_sum, %fp0;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_mean_vr];").unwrap();
    writeln!(out, "    red.global.add.f32 [%rd_base], %f_sum;").unwrap();
    writeln!(out, "    ret;").unwrap();

    // ---- v_c update ----
    writeln!(out, "DO_VC:").unwrap();
    writeln!(out, "    sub.u32 %r_bid, %r_bid, %r_vr_blks;").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [p_cols];").unwrap();
    writeln!(out, "    mad.lo.u32 %r_idx, %r_bid, {OPTIMIZER_THREADS}, %r_tid;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_in, %r_idx, %r_n;").unwrap();
    writeln!(out, "    @!%p_in bra DONE;").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_vc_acc];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f_acc, [%rd_a];").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_vc];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %f_v, [%rd_a];").unwrap();

    writeln!(out, "    ld.param.f32 %fp0, [p_inv_rows];").unwrap();
    writeln!(out, "    mul.rn.f32 %f_acc, %f_acc, %fp0;").unwrap();
    writeln!(out, "    add.rn.f32 %f_acc, %f_acc, {eps1_hex};").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_one_m_b2_hat];").unwrap();
    writeln!(out, "    mul.rn.f32 %f_acc, %fp0, %f_acc;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_b2_hat];").unwrap();
    writeln!(out, "    fma.rn.f32 %f_v, %fp0, %f_v, %f_acc;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %f_v;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled Pass-1 factored 2D Adafactor kernel pair (`adafactor_reduce_2d` +
/// `adafactor_finalize_2d`).
#[derive(Debug, Clone)]
pub struct AdafactorFactors2DKernel {
    reduce_kernel: PtxKernel,
    finalize_kernel: PtxKernel,
    target: TargetArch,
}

impl AdafactorFactors2DKernel {
    /// Emit PTX and JIT-compile both Pass-1 sub-kernels for `target`.
    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let reduce_ptx = emit_adafactor_reduce_2d_ptx(target);
        let reduce_mod = PtxModule::load(ctx, &reduce_ptx, None)?;
        let reduce_kernel = reduce_mod.kernel(ADAFACTOR_REDUCE_2D_KERNEL_NAME)?;

        let finalize_ptx = emit_adafactor_finalize_2d_ptx(target);
        let finalize_mod = PtxModule::load(ctx, &finalize_ptx, None)?;
        let finalize_kernel = finalize_mod.kernel(ADAFACTOR_FINALIZE_2D_KERNEL_NAME)?;

        Ok(Self {
            reduce_kernel,
            finalize_kernel,
            target,
        })
    }

    #[inline]
    pub fn target(&self) -> TargetArch {
        self.target
    }

    #[inline]
    pub fn reduce_jit_stats(&self) -> &JitStats {
        self.reduce_kernel.jit_stats()
    }

    #[inline]
    pub fn finalize_jit_stats(&self) -> &JitStats {
        self.finalize_kernel.jit_stats()
    }

    #[inline]
    pub fn reduce_occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(
            self.target,
            OPTIMIZER_THREADS,
            self.reduce_jit_stats(),
            REDUCE_2D_SMEM_BYTES,
        )
    }

    #[inline]
    pub fn finalize_occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(
            self.target,
            OPTIMIZER_THREADS,
            self.finalize_jit_stats(),
            FINALIZE_2D_SMEM_BYTES,
        )
    }

    /// Returns the 4-byte `mean_vr` sub-slice inside `scratch` populated by [`Self::launch`],
    /// ready to pass into [`Adafactor2DF32LaunchArgs::mean_vr`] or
    /// [`Adafactor2DQ4LaunchArgs::mean_vr`].
    pub fn mean_vr_slice(scratch: BufferSlice, rows: usize, cols: usize) -> Result<BufferSlice> {
        let need = adafactor_scratch_bytes(rows, cols);
        if scratch.len < need {
            return Err(CodegenError::InvalidLaunch(format!(
                "AdafactorFactors2D scratch too small for mean_vr_slice: need {need} bytes, got {}",
                scratch.len
            )));
        }
        let vr_aligned = align_up_256(rows * 4);
        let vc_aligned = align_up_256(cols * 4);
        let mean_vr_off = vr_aligned + vc_aligned;
        Ok(scratch.subslice(mean_vr_off, 4)?)
    }

    /// Launch Pass 1: zero scratch prefix, reduce row/col squared gradients, update `v_r`/`v_c`
    /// in-place, and write `mean(v_r_new)` into `Self::mean_vr_slice(args.scratch, rows, cols)`.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &AdafactorFactors2DLaunchArgs,
    ) -> Result<()> {
        args.params.validate()?;
        let rows_usize = args.rows as usize;
        let cols_usize = args.cols as usize;
        let numel = rows_usize.checked_mul(cols_usize).ok_or_else(|| {
            CodegenError::InvalidLaunch("AdafactorFactors2D rows * cols overflow".into())
        })?;
        let grad_bytes = numel.checked_mul(4).ok_or_else(|| {
            CodegenError::InvalidLaunch("AdafactorFactors2D grad byte size overflow".into())
        })?;
        let vr_bytes = rows_usize.checked_mul(4).ok_or_else(|| {
            CodegenError::InvalidLaunch("AdafactorFactors2D v_r byte size overflow".into())
        })?;
        let vc_bytes = cols_usize.checked_mul(4).ok_or_else(|| {
            CodegenError::InvalidLaunch("AdafactorFactors2D v_c byte size overflow".into())
        })?;
        let scratch_need = adafactor_scratch_bytes(rows_usize, cols_usize);

        if args.grad.len < grad_bytes {
            return Err(CodegenError::InvalidLaunch(format!(
                "AdafactorFactors2D grad buffer too small: need {grad_bytes} bytes, got {}",
                args.grad.len
            )));
        }
        if args.v_r.len < vr_bytes {
            return Err(CodegenError::InvalidLaunch(format!(
                "AdafactorFactors2D v_r buffer too small: need {vr_bytes} bytes, got {}",
                args.v_r.len
            )));
        }
        if args.v_c.len < vc_bytes {
            return Err(CodegenError::InvalidLaunch(format!(
                "AdafactorFactors2D v_c buffer too small: need {vc_bytes} bytes, got {}",
                args.v_c.len
            )));
        }
        if args.scratch.len < scratch_need {
            return Err(CodegenError::InvalidLaunch(format!(
                "AdafactorFactors2D scratch buffer too small: need {scratch_need} bytes, got {}",
                args.scratch.len
            )));
        }
        if args.rows == 0 || args.cols == 0 {
            return Ok(());
        }

        let vr_aligned = align_up_256(vr_bytes);
        let vc_aligned = align_up_256(vc_bytes);
        let mean_vr_off = vr_aligned + vc_aligned;

        let scratch_prefix = args.scratch.subslice(0, scratch_need)?;
        arena.memset_zero_async(scratch_prefix, stream)?;

        let vr_acc_slice = args.scratch.subslice(0, vr_bytes)?;
        let vc_acc_slice = args.scratch.subslice(vr_aligned, vc_bytes)?;
        let mean_vr_slice = args.scratch.subslice(mean_vr_off, 4)?;

        let mut grad_ptr = arena.device_ptr(args.grad)?;
        let mut vr_acc_ptr = arena.device_ptr(vr_acc_slice)?;
        let mut vc_acc_ptr = arena.device_ptr(vc_acc_slice)?;
        let mut vr_ptr = arena.device_ptr(args.v_r)?;
        let mut vc_ptr = arena.device_ptr(args.v_c)?;
        let mut mean_vr_ptr = arena.device_ptr(mean_vr_slice)?;

        let mut rows = args.rows;
        let mut cols = args.cols;
        let mut grad_scale = args.params.grad_scale;

        // 1. Reduce squared gradients along rows and columns
        let mut reduce_params: [*mut c_void; 6] = [
            &mut grad_ptr as *mut u64 as *mut c_void,
            &mut vr_acc_ptr as *mut u64 as *mut c_void,
            &mut vc_acc_ptr as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
            &mut grad_scale as *mut f32 as *mut c_void,
        ];
        let grid_x_red = args.cols.div_ceil(32).max(1);
        let grid_y_red = args.rows.div_ceil(32).clamp(1, 65535);
        unsafe {
            self.reduce_kernel.launch(
                stream,
                [grid_x_red, grid_y_red, 1],
                [OPTIMIZER_THREADS, 1, 1],
                0,
                &mut reduce_params,
            )?;
        }

        // 2. Finalize v_r, v_c EMA and reduce mean_vr
        let mut vr_blocks = args.rows.div_ceil(OPTIMIZER_THREADS).max(1);
        let vc_blocks = args.cols.div_ceil(OPTIMIZER_THREADS).max(1);
        let total_fin_blocks = vr_blocks.checked_add(vc_blocks).ok_or_else(|| {
            CodegenError::InvalidLaunch("AdafactorFactors2D finalize grid overflow".into())
        })?;

        let mut b2_hat = adafactor_beta2_eff(args.params);
        let mut one_m_b2_hat = 1.0 - b2_hat;
        let mut inv_rows = 1.0 / (args.rows as f32);
        let mut inv_cols = 1.0 / (args.cols as f32);

        let mut finalize_params: [*mut c_void; 12] = [
            &mut vr_acc_ptr as *mut u64 as *mut c_void,
            &mut vc_acc_ptr as *mut u64 as *mut c_void,
            &mut vr_ptr as *mut u64 as *mut c_void,
            &mut vc_ptr as *mut u64 as *mut c_void,
            &mut mean_vr_ptr as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
            &mut vr_blocks as *mut u32 as *mut c_void,
            &mut b2_hat as *mut f32 as *mut c_void,
            &mut one_m_b2_hat as *mut f32 as *mut c_void,
            &mut inv_rows as *mut f32 as *mut c_void,
            &mut inv_cols as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.finalize_kernel.launch(
                stream,
                [total_fin_blocks, 1, 1],
                [OPTIMIZER_THREADS, 1, 1],
                0,
                &mut finalize_params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 3. AdafactorF32MatrixKernel (Pass 2: 2D FP32 Matrix Update)
// ============================================================================

/// Emit PTX `.version 7.8` for Pass-2 2D FP32 Adafactor matrix update
/// (`256` threads/CTA = `8` rows x `32` cols, `<= 32` regs, `0` SMEM, `100%` occupancy).
pub fn emit_adafactor_2d_f32_ptx(target: TargetArch) -> String {
    let eps1_hex = adafactor_eps1_ptx_hex();
    let mut out = String::with_capacity(4096);
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {ADAFACTOR_2D_F32_KERNEL_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_w,").unwrap();
    writeln!(out, "    .param .u64 p_grad,").unwrap();
    writeln!(out, "    .param .u64 p_vr,").unwrap();
    writeln!(out, "    .param .u64 p_vc,").unwrap();
    writeln!(out, "    .param .u64 p_mean_vr,").unwrap();
    writeln!(out, "    .param .u32 p_rows,").unwrap();
    writeln!(out, "    .param .u32 p_cols,").unwrap();
    writeln!(out, "    .param .f32 p_lr,").unwrap();
    writeln!(out, "    .param .f32 p_eps,").unwrap();
    writeln!(out, "    .param .f32 p_wd_scale,").unwrap();
    writeln!(out, "    .param .f32 p_grad_scale").unwrap();
    writeln!(out, ") {{").unwrap();

    writeln!(out, "    .reg .pred %p_col, %p_done, %p_row;").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_tx, %r_ty, %r_col, %r_rows, %r_cols, %r_rt, %r_rtiles, %r_rstep, %r_row;"
    )
    .unwrap();
    writeln!(out, "    .reg .u64 %rd_w, %rd_grad, %rd_vr, %rd_base, %rd_off, %rd_t, %rd_a;").unwrap();
    writeln!(out, "    .reg .f32 %f_mvr, %f_vc_norm, %f_vr, %fg, %fw, %ft0, %ft1, %fp0;").unwrap();

    writeln!(out, "    ld.param.u32 %r_rows, [p_rows];").unwrap();
    writeln!(out, "    ld.param.u32 %r_cols, [p_cols];").unwrap();
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    and.b32 %r_tx, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_ty, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_row, %ctaid.x;").unwrap();
    writeln!(out, "    mad.lo.u32 %r_col, %r_row, 32, %r_tx;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_col, %r_col, %r_cols;").unwrap();
    writeln!(out, "    @!%p_col bra DONE;").unwrap();

    // Hoist mean_vr clamp and v_c[col] / mean_vr once per thread
    writeln!(out, "    ld.param.u64 %rd_base, [p_mean_vr];").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f_mvr, [%rd_base];").unwrap();
    writeln!(out, "    max.f32 %f_mvr, %f_mvr, {eps1_hex};").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_off, %r_col, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_vc];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %ft0, [%rd_a];").unwrap();
    writeln!(out, "    div.rn.f32 %f_vc_norm, %ft0, %f_mvr;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_w, [p_w];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_grad, [p_grad];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_vr, [p_vr];").unwrap();

    // Row-tile loop: 8 rows per tile (1 row per warp), row_tiles = (rows - 1) / 8 + 1
    writeln!(out, "    sub.u32 %r_rtiles, %r_rows, 1;").unwrap();
    writeln!(out, "    shr.u32 %r_rtiles, %r_rtiles, 3;").unwrap();
    writeln!(out, "    add.u32 %r_rtiles, %r_rtiles, 1;").unwrap();
    writeln!(out, "    mov.u32 %r_rt, %ctaid.y;").unwrap();
    writeln!(out, "    mov.u32 %r_rstep, %nctaid.y;").unwrap();

    writeln!(out, "ROW_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p_done, %r_rt, %r_rtiles;").unwrap();
    writeln!(out, "    @%p_done bra DONE;").unwrap();
    writeln!(out, "    shl.b32 %r_row, %r_rt, 3;").unwrap();
    writeln!(out, "    add.u32 %r_row, %r_row, %r_ty;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_row, %r_row, %r_rows;").unwrap();
    writeln!(out, "    @!%p_row bra NEXT_ROW;").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_off, %r_row, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_vr, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f_vr, [%rd_a];").unwrap();

    // 64-bit byte offset: ((u64)row * (u64)cols + (u64)col) * 4
    writeln!(out, "    mul.wide.u32 %rd_off, %r_row, %r_cols;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_t, %r_col;").unwrap();
    writeln!(out, "    add.u64 %rd_off, %rd_off, %rd_t;").unwrap();
    writeln!(out, "    shl.b64 %rd_off, %rd_off, 2;").unwrap();

    writeln!(out, "    add.u64 %rd_a, %rd_grad, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg, [%rd_a];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_w, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fw, [%rd_a];").unwrap();

    writeln!(out, "    mul.rn.f32 %ft1, %f_vr, %f_vc_norm;").unwrap();
    writeln!(out, "    max.f32 %ft1, %ft1, 0f00000000;").unwrap();
    writeln!(out, "    sqrt.rn.f32 %ft1, %ft1;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_eps];").unwrap();
    writeln!(out, "    add.rn.f32 %ft1, %ft1, %fp0;").unwrap();

    writeln!(out, "    ld.param.f32 %fp0, [p_grad_scale];").unwrap();
    writeln!(out, "    mul.rn.f32 %fg, %fg, %fp0;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_lr];").unwrap();
    writeln!(out, "    mul.rn.f32 %ft0, %fp0, %fg;").unwrap();
    writeln!(out, "    div.rn.f32 %ft0, %ft0, %ft1;").unwrap();

    writeln!(out, "    ld.param.f32 %fp0, [p_wd_scale];").unwrap();
    writeln!(out, "    mul.rn.f32 %fw, %fw, %fp0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw, %fw, %ft0;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fw;").unwrap();

    writeln!(out, "NEXT_ROW:").unwrap();
    writeln!(out, "    add.u32 %r_rt, %r_rt, %r_rstep;").unwrap();
    writeln!(out, "    bra ROW_LOOP;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled Pass-2 2D FP32 Adafactor matrix update kernel.
#[derive(Debug, Clone)]
pub struct AdafactorF32MatrixKernel {
    kernel: PtxKernel,
    target: TargetArch,
}

impl AdafactorF32MatrixKernel {
    /// Emit PTX and JIT-compile [`AdafactorF32MatrixKernel`] for `target`.
    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_adafactor_2d_f32_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(ADAFACTOR_2D_F32_KERNEL_NAME)?;
        Ok(Self { kernel, target })
    }

    #[inline]
    pub fn target(&self) -> TargetArch {
        self.target
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, OPTIMIZER_THREADS, self.jit_stats(), 0)
    }

    /// Launch Pass-2 2D FP32 Adafactor weight update on `stream`.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &Adafactor2DF32LaunchArgs,
    ) -> Result<()> {
        args.params.validate()?;
        let rows_usize = args.rows as usize;
        let cols_usize = args.cols as usize;
        let numel = rows_usize.checked_mul(cols_usize).ok_or_else(|| {
            CodegenError::InvalidLaunch("Adafactor2DF32 rows * cols overflow".into())
        })?;
        let mat_bytes = numel.checked_mul(4).ok_or_else(|| {
            CodegenError::InvalidLaunch("Adafactor2DF32 matrix byte size overflow".into())
        })?;
        let vr_bytes = rows_usize.checked_mul(4).ok_or_else(|| {
            CodegenError::InvalidLaunch("Adafactor2DF32 v_r byte size overflow".into())
        })?;
        let vc_bytes = cols_usize.checked_mul(4).ok_or_else(|| {
            CodegenError::InvalidLaunch("Adafactor2DF32 v_c byte size overflow".into())
        })?;

        for (label, slice, need) in [
            ("w", args.w, mat_bytes),
            ("grad", args.grad, mat_bytes),
            ("v_r", args.v_r, vr_bytes),
            ("v_c", args.v_c, vc_bytes),
            ("mean_vr", args.mean_vr, 4),
        ] {
            if slice.len < need {
                return Err(CodegenError::InvalidLaunch(format!(
                    "Adafactor2DF32 {label} buffer too small: need {need} bytes, got {}",
                    slice.len
                )));
            }
        }
        if args.rows == 0 || args.cols == 0 {
            return Ok(());
        }

        let mut w_ptr = arena.device_ptr(args.w)?;
        let mut g_ptr = arena.device_ptr(args.grad)?;
        let mut vr_ptr = arena.device_ptr(args.v_r)?;
        let mut vc_ptr = arena.device_ptr(args.v_c)?;
        let mut mean_vr_ptr = arena.device_ptr(args.mean_vr)?;

        let mut rows = args.rows;
        let mut cols = args.cols;
        let mut lr = args.params.lr;
        let mut eps = args.params.eps;
        let mut wd_scale = 1.0 - args.params.lr * args.params.weight_decay;
        let mut grad_scale = args.params.grad_scale;

        let mut params: [*mut c_void; 11] = [
            &mut w_ptr as *mut u64 as *mut c_void,
            &mut g_ptr as *mut u64 as *mut c_void,
            &mut vr_ptr as *mut u64 as *mut c_void,
            &mut vc_ptr as *mut u64 as *mut c_void,
            &mut mean_vr_ptr as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
            &mut lr as *mut f32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
            &mut wd_scale as *mut f32 as *mut c_void,
            &mut grad_scale as *mut f32 as *mut c_void,
        ];

        let grid_x = args.cols.div_ceil(32).max(1);
        let grid_y = args.rows.div_ceil(8).clamp(1, 65535);
        unsafe {
            self.kernel.launch(
                stream,
                [grid_x, grid_y, 1],
                [OPTIMIZER_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 4. AdafactorQ4Kernel (Pass 2: 2D Q4 Stochastic-Rounding Update)
// ============================================================================

fn emit_adafactor_q4_entry_header(out: &mut String, kernel_name: &str, target: TargetArch) {
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    writeln!(out, "    .param .u64 p_wq4,").unwrap();
    writeln!(out, "    .param .u64 p_grad,").unwrap();
    writeln!(out, "    .param .u64 p_vr,").unwrap();
    writeln!(out, "    .param .u64 p_vc,").unwrap();
    writeln!(out, "    .param .u64 p_mean_vr,").unwrap();
    writeln!(out, "    .param .u64 p_scales_off,").unwrap();
    writeln!(out, "    .param .u32 p_cols,").unwrap();
    writeln!(out, "    .param .u32 p_numel,").unwrap();
    writeln!(out, "    .param .u32 p_num_blocks,").unwrap();
    writeln!(out, "    .param .u32 p_align_flags,").unwrap();
    writeln!(out, "    .param .u32 p_seed_mix,").unwrap();
    writeln!(out, "    .param .f32 p_lr,").unwrap();
    writeln!(out, "    .param .f32 p_eps,").unwrap();
    writeln!(out, "    .param .f32 p_wd_scale,").unwrap();
    writeln!(out, "    .param .f32 p_grad_scale").unwrap();
    writeln!(out, ") {{").unwrap();
}

/// Emit specialized zero-SMEM warp-level PTX for `group_size = 32` (half-warp, 16 lanes/group)
/// and `group_size = 64` (full warp, 32 lanes/group), each lane owning `1` packed byte = `2` elems.
fn emit_adafactor_q4_g32_g64_ptx(
    group_size: usize,
    kernel_name: &str,
    target: TargetArch,
) -> String {
    debug_assert!(group_size == 32 || group_size == 64);
    let gs = group_size as u32;
    let bytes_per_grp = gs / 2;
    let grps_per_cta: u32 = if group_size == 32 { 16 } else { 8 };
    let bfly_deltas: &[u32] = if group_size == 32 {
        &[8, 4, 2, 1]
    } else {
        &[16, 8, 4, 2, 1]
    };
    let eps1_hex = adafactor_eps1_ptx_hex();

    let mut out = String::with_capacity(8192);
    emit_adafactor_q4_entry_header(&mut out, kernel_name, target);

    writeln!(
        out,
        "    .reg .pred %p_done, %p_grp, %p0, %p1, %p_full, %p_fast, %p_wrap, %p_sz, %p_up, %p_pack4, %p_st4, %p_l0;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_gdim, %r_sub, %r_grp, %r_gstride, %r_end, %r_nblk, %r_numel, %r_cols;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_gbase, %r_idx0, %r_idx1, %r_bidx, %r_row, %r_col, %r_b, %r_q0, %r_q1, %r_outb, %r_shfl, %r_t0, %r_t1;"
    )
    .unwrap();
    writeln!(out, "    .reg .s32 %s_q;").unwrap();
    writeln!(out, "    .reg .u64 %rd_base, %rd_off, %rd_a, %rd_soff;").unwrap();
    writeln!(
        out,
        "    .reg .f32 %fg0, %fg1, %fw0, %fw1, %f_sold, %f_mvr, %f_max, %f_snew, %f_ssafe, %ft0, %ft1, %fp0;"
    )
    .unwrap();

    writeln!(out, "    ld.param.u32 %r_numel, [p_numel];").unwrap();
    writeln!(out, "    ld.param.u32 %r_nblk, [p_num_blocks];").unwrap();
    writeln!(out, "    ld.param.u32 %r_cols, [p_cols];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_mean_vr];").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f_mvr, [%rd_base];").unwrap();
    writeln!(out, "    max.f32 %f_mvr, %f_mvr, {eps1_hex};").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_gdim, %nctaid.x;").unwrap();

    if group_size == 32 {
        writeln!(out, "    and.b32 %r_sub, %r_tid, 15;").unwrap();
        writeln!(out, "    shr.u32 %r_t0, %r_tid, 4;").unwrap();
        // Round loop bound up to even so both half-warps exit together (100% uniform shfl.sync).
        writeln!(out, "    add.u32 %r_end, %r_nblk, 1;").unwrap();
        writeln!(out, "    and.b32 %r_end, %r_end, 0xFFFFFFFE;").unwrap();
    } else {
        writeln!(out, "    and.b32 %r_sub, %r_tid, 31;").unwrap();
        writeln!(out, "    shr.u32 %r_t0, %r_tid, 5;").unwrap();
        writeln!(out, "    mov.u32 %r_end, %r_nblk;").unwrap();
    }
    writeln!(out, "    mad.lo.u32 %r_grp, %r_bid, {grps_per_cta}, %r_t0;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_gstride, %r_gdim, {grps_per_cta};").unwrap();

    writeln!(out, "GRP_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p_done, %r_grp, %r_end;").unwrap();
    writeln!(out, "    @%p_done bra DONE;").unwrap();

    writeln!(out, "    setp.lt.u32 %p_grp, %r_grp, %r_nblk;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_gbase, %r_grp, {gs};").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_sub, 1;").unwrap();
    writeln!(out, "    add.u32 %r_idx0, %r_gbase, %r_t0;").unwrap();
    writeln!(out, "    add.u32 %r_idx1, %r_idx0, 1;").unwrap();
    writeln!(out, "    mad.lo.u32 %r_bidx, %r_grp, {bytes_per_grp}, %r_sub;").unwrap();

    writeln!(out, "    setp.lt.u32 %p0, %r_idx0, %r_numel;").unwrap();
    writeln!(out, "    and.pred %p0, %p0, %p_grp;").unwrap();
    writeln!(out, "    setp.lt.u32 %p1, %r_idx1, %r_numel;").unwrap();
    writeln!(out, "    and.pred %p1, %p1, %p_grp;").unwrap();

    writeln!(out, "    sub.u32 %r_t0, %r_numel, %r_gbase;").unwrap();
    writeln!(out, "    setp.ge.u32 %p_full, %r_t0, {gs};").unwrap();
    writeln!(out, "    and.pred %p_full, %p_full, %p_grp;").unwrap();

    // Load old group scale (64-bit byte offset)
    writeln!(out, "    ld.param.u64 %rd_base, [p_scales_off];").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_grp, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_soff, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    mov.f32 %f_sold, 0f00000000;").unwrap();
    writeln!(out, "    @!%p_grp bra SKIP_SCALE_LD;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_soff;").unwrap();
    writeln!(out, "    ld.global.f32 %f_sold, [%rd_a];").unwrap();
    writeln!(out, "SKIP_SCALE_LD:").unwrap();

    writeln!(out, "    mov.f32 %fw0, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %fw1, 0f00000000;").unwrap();

    // Fast coalesced v2.f32 grad load when both elements in bounds and grad is 8B aligned
    writeln!(out, "    ld.param.u32 %r_t0, [p_align_flags];").unwrap();
    writeln!(out, "    and.b32 %r_t0, %r_t0, 2;").unwrap();
    writeln!(out, "    setp.ne.u32 %p_fast, %r_t0, 0;").unwrap();
    writeln!(out, "    and.pred %p_fast, %p_fast, %p1;").unwrap();
    writeln!(out, "    @!%p_fast bra SCALAR_LOAD;").unwrap();

    // Coalesced v2 path
    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_bidx;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.u8 %r_b, [%rd_a];").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx0, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_grad];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.v2.f32 {{%fg0, %fg1}}, [%rd_a];").unwrap();

    // Element 0
    emit_idx_to_row_col(&mut out, "%r_idx0", "%r_cols", "%r_row", "%r_col", "%r_t0");
    emit_adafactor_2d_delta(
        &mut out, "%fg0", "%r_row", "%r_col", "%f_mvr", "%ft0", "%ft1", "%fp0", "%rd_base",
        "%rd_off", "%rd_a",
    );
    writeln!(out, "    and.b32 %r_t0, %r_b, 15;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %fw0, %r_t0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw0, %fw0, 0f41000000;").unwrap();
    writeln!(out, "    mul.rn.f32 %fw0, %fw0, %f_sold;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_wd_scale];").unwrap();
    writeln!(out, "    mul.rn.f32 %fw0, %fw0, %fp0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw0, %fw0, %ft0;").unwrap();

    // Element 1 (advance row/col by 1 without division)
    emit_advance_row_col(&mut out, "%r_row", "%r_col", "%r_cols", "%r_t0", "%p_wrap");
    emit_adafactor_2d_delta(
        &mut out, "%fg1", "%r_row", "%r_col", "%f_mvr", "%ft0", "%ft1", "%fp0", "%rd_base",
        "%rd_off", "%rd_a",
    );
    writeln!(out, "    shr.u32 %r_t0, %r_b, 4;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %fw1, %r_t0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw1, %fw1, 0f41000000;").unwrap();
    writeln!(out, "    mul.rn.f32 %fw1, %fw1, %f_sold;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_wd_scale];").unwrap();
    writeln!(out, "    mul.rn.f32 %fw1, %fw1, %fp0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw1, %fw1, %ft0;").unwrap();
    writeln!(out, "    bra AFTER_UPDATE;").unwrap();

    // Scalar guarded path (odd tail or unaligned grad)
    writeln!(out, "SCALAR_LOAD:").unwrap();
    writeln!(out, "    @!%p0 bra AFTER_UPDATE;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_bidx;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.u8 %r_b, [%rd_a];").unwrap();

    // Element 0
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx0, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_grad];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg0, [%rd_a];").unwrap();
    emit_idx_to_row_col(&mut out, "%r_idx0", "%r_cols", "%r_row", "%r_col", "%r_t0");
    emit_adafactor_2d_delta(
        &mut out, "%fg0", "%r_row", "%r_col", "%f_mvr", "%ft0", "%ft1", "%fp0", "%rd_base",
        "%rd_off", "%rd_a",
    );
    writeln!(out, "    and.b32 %r_t0, %r_b, 15;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %fw0, %r_t0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw0, %fw0, 0f41000000;").unwrap();
    writeln!(out, "    mul.rn.f32 %fw0, %fw0, %f_sold;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_wd_scale];").unwrap();
    writeln!(out, "    mul.rn.f32 %fw0, %fw0, %fp0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw0, %fw0, %ft0;").unwrap();

    // Element 1 (if p1)
    writeln!(out, "    @!%p1 bra AFTER_UPDATE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx1, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_grad];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg1, [%rd_a];").unwrap();
    emit_advance_row_col(&mut out, "%r_row", "%r_col", "%r_cols", "%r_t0", "%p_wrap");
    emit_adafactor_2d_delta(
        &mut out, "%fg1", "%r_row", "%r_col", "%f_mvr", "%ft0", "%ft1", "%fp0", "%rd_base",
        "%rd_off", "%rd_a",
    );
    writeln!(out, "    shr.u32 %r_t0, %r_b, 4;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %fw1, %r_t0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw1, %fw1, 0f41000000;").unwrap();
    writeln!(out, "    mul.rn.f32 %fw1, %fw1, %f_sold;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_wd_scale];").unwrap();
    writeln!(out, "    mul.rn.f32 %fw1, %fw1, %fp0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw1, %fw1, %ft0;").unwrap();

    // Warp butterfly max_abs reduction (0 SMEM, 0 bar.sync)
    writeln!(out, "AFTER_UPDATE:").unwrap();
    writeln!(out, "    abs.f32 %ft0, %fw0;").unwrap();
    writeln!(out, "    abs.f32 %ft1, %fw1;").unwrap();
    writeln!(out, "    max.f32 %f_max, %ft0, %ft1;").unwrap();
    for &delta in bfly_deltas {
        writeln!(out, "    mov.b32 %r_shfl, %f_max;").unwrap();
        writeln!(
            out,
            "    shfl.sync.bfly.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %ft0, %r_shfl;").unwrap();
        writeln!(out, "    max.f32 %f_max, %f_max, %ft0;").unwrap();
    }

    writeln!(out, "    div.rn.f32 %f_snew, %f_max, 0f40E00000;").unwrap();
    writeln!(out, "    setp.eq.f32 %p_sz, %f_snew, 0f00000000;").unwrap();
    writeln!(out, "    selp.f32 %f_ssafe, 0f3F800000, %f_snew, %p_sz;").unwrap();

    // Unbiased stochastic rounding for both elements
    emit_stochastic_q4_round(
        &mut out, "%fw0", "%r_idx0", "%f_ssafe", "%p_sz", "%r_q0", "%r_t0", "%r_t1", "%s_q",
        "%ft0", "%ft1", "%fp0", "%p_up",
    );
    emit_stochastic_q4_round(
        &mut out, "%fw1", "%r_idx1", "%f_ssafe", "%p_sz", "%r_q1", "%r_t0", "%r_t1", "%s_q",
        "%ft0", "%ft1", "%fp0", "%p_up",
    );
    writeln!(out, "    selp.u32 %r_q1, %r_q1, 0, %p1;").unwrap();
    writeln!(out, "    and.b32 %r_q0, %r_q0, 15;").unwrap();
    writeln!(out, "    shl.b32 %r_q1, %r_q1, 4;").unwrap();
    writeln!(out, "    or.b32 %r_outb, %r_q0, %r_q1;").unwrap();

    // Pack 4 consecutive bytes across 4 lanes into u32 (unconditional for uniform shfl.sync)
    writeln!(
        out,
        "    shfl.sync.down.b32 %r_shfl, %r_outb, 1, 31, 0xffffffff;"
    )
    .unwrap();
    writeln!(out, "    shl.b32 %r_shfl, %r_shfl, 8;").unwrap();
    writeln!(out, "    or.b32 %r_t0, %r_outb, %r_shfl;").unwrap();
    writeln!(
        out,
        "    shfl.sync.down.b32 %r_shfl, %r_t0, 2, 31, 0xffffffff;"
    )
    .unwrap();
    writeln!(out, "    shl.b32 %r_shfl, %r_shfl, 16;").unwrap();
    writeln!(out, "    or.b32 %r_t1, %r_t0, %r_shfl;").unwrap();

    // Store packed nibbles (coalesced u32 on full aligned groups, u8 on tail/unaligned)
    writeln!(out, "    ld.param.u32 %r_t0, [p_align_flags];").unwrap();
    writeln!(out, "    and.b32 %r_t0, %r_t0, 1;").unwrap();
    writeln!(out, "    setp.ne.u32 %p_pack4, %r_t0, 0;").unwrap();
    writeln!(out, "    and.pred %p_pack4, %p_pack4, %p_full;").unwrap();
    writeln!(out, "    @!%p_pack4 bra STORE_BYTE;").unwrap();
    writeln!(out, "    and.b32 %r_t0, %r_sub, 3;").unwrap();
    writeln!(out, "    setp.eq.u32 %p_st4, %r_t0, 0;").unwrap();
    writeln!(out, "    @!%p_st4 bra STORE_SCALE;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_bidx;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.u32 [%rd_a], %r_t1;").unwrap();
    writeln!(out, "    bra STORE_SCALE;").unwrap();

    writeln!(out, "STORE_BYTE:").unwrap();
    writeln!(out, "    @!%p0 bra STORE_SCALE;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_bidx;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.u8 [%rd_a], %r_outb;").unwrap();

    writeln!(out, "STORE_SCALE:").unwrap();
    writeln!(out, "    setp.eq.u32 %p_l0, %r_sub, 0;").unwrap();
    writeln!(out, "    and.pred %p_l0, %p_l0, %p_grp;").unwrap();
    writeln!(out, "    @!%p_l0 bra NEXT_GRP;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_soff;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %f_snew;").unwrap();

    writeln!(out, "NEXT_GRP:").unwrap();
    writeln!(out, "    add.u32 %r_grp, %r_grp, %r_gstride;").unwrap();
    writeln!(out, "    bra GRP_LOOP;").unwrap();
    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Emit specialized zero-SMEM warp-level PTX for `group_size = 128` (32 lanes/group, 4 elems/lane,
/// coalesced `v4.f32` `grad` + `ld.global.u16` + 1-shuffle coalesced `st.global.u32`).
fn emit_adafactor_q4_g128_ptx(kernel_name: &str, target: TargetArch) -> String {
    let eps1_hex = adafactor_eps1_ptx_hex();
    let mut out = String::with_capacity(10240);
    emit_adafactor_q4_entry_header(&mut out, kernel_name, target);

    writeln!(
        out,
        "    .reg .pred %p_done, %p_full, %p_fast, %p_k, %p_sz, %p_up, %p_pack, %p_ev, %p_l0;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_gdim, %r_lane, %r_grp, %r_gstride, %r_nblk, %r_numel, %r_cols;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_gbase, %r_idx0, %r_bidx, %r_row, %r_col, %r_b16, %r_u16, %r_u32, %r_shfl, %r_t0, %r_t1, %r_idxk;"
    )
    .unwrap();
    writeln!(out, "    .reg .s32 %s_q;").unwrap();
    writeln!(out, "    .reg .u64 %rd_base, %rd_off, %rd_a, %rd_soff;").unwrap();
    writeln!(
        out,
        "    .reg .f32 %fg0, %fg1, %fg2, %fg3, %f_sold, %f_mvr, %f_max, %f_snew, %f_ssafe, %ft0, %ft1, %fp0;"
    )
    .unwrap();

    writeln!(out, "    ld.param.u32 %r_numel, [p_numel];").unwrap();
    writeln!(out, "    ld.param.u32 %r_nblk, [p_num_blocks];").unwrap();
    writeln!(out, "    ld.param.u32 %r_cols, [p_cols];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_mean_vr];").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f_mvr, [%rd_base];").unwrap();
    writeln!(out, "    max.f32 %f_mvr, %f_mvr, {eps1_hex};").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_gdim, %nctaid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_t0, %r_tid, 5;").unwrap();
    writeln!(out, "    mad.lo.u32 %r_grp, %r_bid, 8, %r_t0;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_gstride, %r_gdim, 8;").unwrap();

    writeln!(out, "GRP_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p_done, %r_grp, %r_nblk;").unwrap();
    writeln!(out, "    @%p_done bra DONE;").unwrap();

    writeln!(out, "    shl.b32 %r_gbase, %r_grp, 7;").unwrap(); // grp * 128
    writeln!(out, "    shl.b32 %r_t0, %r_lane, 2;").unwrap();
    writeln!(out, "    add.u32 %r_idx0, %r_gbase, %r_t0;").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_grp, 6;").unwrap(); // grp * 64
    writeln!(out, "    shl.b32 %r_t1, %r_lane, 1;").unwrap();
    writeln!(out, "    add.u32 %r_bidx, %r_t0, %r_t1;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_scales_off];").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_grp, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_soff, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_soff;").unwrap();
    writeln!(out, "    ld.global.f32 %f_sold, [%rd_a];").unwrap();

    // Full-group + 16B grad + 4B wq4 alignment check (warp-uniform!)
    writeln!(out, "    sub.u32 %r_t0, %r_numel, %r_gbase;").unwrap();
    writeln!(out, "    setp.ge.u32 %p_full, %r_t0, 128;").unwrap();
    writeln!(out, "    ld.param.u32 %r_t0, [p_align_flags];").unwrap();
    writeln!(out, "    and.b32 %r_t0, %r_t0, 5;").unwrap(); // bit0 (wq4 4B) & bit2 (grad 16B)
    writeln!(out, "    setp.eq.u32 %p_fast, %r_t0, 5;").unwrap();
    writeln!(out, "    and.pred %p_fast, %p_fast, %p_full;").unwrap();
    writeln!(out, "    @!%p_fast bra TAIL_PATH;").unwrap();

    // Fast v4 path: load 4 grads + 2 nibble bytes, overwrite %fg0..%fg3 with updated w_new
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx0, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_grad];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_bidx;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.u16 %r_b16, [%rd_a];").unwrap();

    emit_idx_to_row_col(&mut out, "%r_idx0", "%r_cols", "%r_row", "%r_col", "%r_t0");
    for k in 0..4u32 {
        if k > 0 {
            emit_advance_row_col(&mut out, "%r_row", "%r_col", "%r_cols", "%r_t0", "%p_k");
        }
        let fg = format!("%fg{k}");
        emit_adafactor_2d_delta(
            &mut out, &fg, "%r_row", "%r_col", "%f_mvr", "%ft0", "%ft1", "%fp0", "%rd_base",
            "%rd_off", "%rd_a",
        );
        let bit_off = k * 4;
        writeln!(out, "    bfe.u32 %r_t0, %r_b16, {bit_off}, 4;").unwrap();
        writeln!(out, "    cvt.rn.f32.u32 %ft1, %r_t0;").unwrap();
        writeln!(out, "    sub.rn.f32 %ft1, %ft1, 0f41000000;").unwrap();
        writeln!(out, "    mul.rn.f32 %ft1, %ft1, %f_sold;").unwrap();
        writeln!(out, "    ld.param.f32 %fp0, [p_wd_scale];").unwrap();
        writeln!(out, "    mul.rn.f32 %ft1, %ft1, %fp0;").unwrap();
        writeln!(out, "    sub.rn.f32 {fg}, %ft1, %ft0;").unwrap();
    }
    writeln!(out, "    bra REDUCE_MAX;").unwrap();

    // Scalar guarded tail path (partial last group or unaligned buffers)
    writeln!(out, "TAIL_PATH:").unwrap();
    for k in 0..4 {
        writeln!(out, "    mov.f32 %fg{k}, 0f00000000;").unwrap();
    }
    for k in 0..4u32 {
        let fg = format!("%fg{k}");
        writeln!(out, "    add.u32 %r_idxk, %r_idx0, {k};").unwrap();
        writeln!(out, "    setp.lt.u32 %p_k, %r_idxk, %r_numel;").unwrap();
        writeln!(out, "    @!%p_k bra TAIL_K{k}_DONE;").unwrap();

        writeln!(out, "    mul.wide.u32 %rd_off, %r_idxk, 4;").unwrap();
        writeln!(out, "    ld.param.u64 %rd_base, [p_grad];").unwrap();
        writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
        writeln!(out, "    ld.global.nc.f32 {fg}, [%rd_a];").unwrap();

        emit_idx_to_row_col(&mut out, "%r_idxk", "%r_cols", "%r_row", "%r_col", "%r_t0");
        emit_adafactor_2d_delta(
            &mut out, &fg, "%r_row", "%r_col", "%f_mvr", "%ft0", "%ft1", "%fp0", "%rd_base",
            "%rd_off", "%rd_a",
        );

        writeln!(out, "    shr.u32 %r_t0, %r_idxk, 1;").unwrap();
        writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_off, %r_t0;").unwrap();
        writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
        writeln!(out, "    ld.global.u8 %r_t1, [%rd_a];").unwrap();
        if k % 2 == 0 {
            writeln!(out, "    and.b32 %r_t1, %r_t1, 15;").unwrap();
        } else {
            writeln!(out, "    shr.u32 %r_t1, %r_t1, 4;").unwrap();
        }
        writeln!(out, "    cvt.rn.f32.u32 %ft1, %r_t1;").unwrap();
        writeln!(out, "    sub.rn.f32 %ft1, %ft1, 0f41000000;").unwrap();
        writeln!(out, "    mul.rn.f32 %ft1, %ft1, %f_sold;").unwrap();
        writeln!(out, "    ld.param.f32 %fp0, [p_wd_scale];").unwrap();
        writeln!(out, "    mul.rn.f32 %ft1, %ft1, %fp0;").unwrap();
        writeln!(out, "    sub.rn.f32 {fg}, %ft1, %ft0;").unwrap();
        writeln!(out, "TAIL_K{k}_DONE:").unwrap();
    }

    // 32-lane warp butterfly max_abs reduction
    writeln!(out, "REDUCE_MAX:").unwrap();
    writeln!(out, "    abs.f32 %ft0, %fg0;").unwrap();
    writeln!(out, "    abs.f32 %ft1, %fg1;").unwrap();
    writeln!(out, "    max.f32 %f_max, %ft0, %ft1;").unwrap();
    writeln!(out, "    abs.f32 %ft0, %fg2;").unwrap();
    writeln!(out, "    abs.f32 %ft1, %fg3;").unwrap();
    writeln!(out, "    max.f32 %ft0, %ft0, %ft1;").unwrap();
    writeln!(out, "    max.f32 %f_max, %f_max, %ft0;").unwrap();
    for delta in [16u32, 8, 4, 2, 1] {
        writeln!(out, "    mov.b32 %r_shfl, %f_max;").unwrap();
        writeln!(
            out,
            "    shfl.sync.bfly.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %ft0, %r_shfl;").unwrap();
        writeln!(out, "    max.f32 %f_max, %f_max, %ft0;").unwrap();
    }

    writeln!(out, "    div.rn.f32 %f_snew, %f_max, 0f40E00000;").unwrap();
    writeln!(out, "    setp.eq.f32 %p_sz, %f_snew, 0f00000000;").unwrap();
    writeln!(out, "    selp.f32 %f_ssafe, 0f3F800000, %f_snew, %p_sz;").unwrap();

    // Stochastic round all 4 weights and pack into %r_u16
    writeln!(out, "    mov.u32 %r_u16, 0;").unwrap();
    for k in 0..4u32 {
        writeln!(out, "    add.u32 %r_idxk, %r_idx0, {k};").unwrap();
        emit_stochastic_q4_round(
            &mut out,
            &format!("%fg{k}"),
            "%r_idxk",
            "%f_ssafe",
            "%p_sz",
            "%r_shfl",
            "%r_t0",
            "%r_t1",
            "%s_q",
            "%ft0",
            "%ft1",
            "%fp0",
            "%p_up",
        );
        writeln!(out, "    setp.lt.u32 %p_k, %r_idxk, %r_numel;").unwrap();
        writeln!(out, "    selp.u32 %r_shfl, %r_shfl, 0, %p_k;").unwrap();
        writeln!(out, "    and.b32 %r_shfl, %r_shfl, 15;").unwrap();
        if k > 0 {
            writeln!(out, "    shl.b32 %r_shfl, %r_shfl, {};", k * 4).unwrap();
        }
        writeln!(out, "    or.b32 %r_u16, %r_u16, %r_shfl;").unwrap();
    }

    // 1-step warp shuffle packs 2 lanes' u16 into u32 for 64B coalesced stores
    writeln!(
        out,
        "    shfl.sync.down.b32 %r_shfl, %r_u16, 1, 31, 0xffffffff;"
    )
    .unwrap();
    writeln!(out, "    shl.b32 %r_shfl, %r_shfl, 16;").unwrap();
    writeln!(out, "    or.b32 %r_u32, %r_u16, %r_shfl;").unwrap();

    writeln!(out, "    ld.param.u32 %r_t0, [p_align_flags];").unwrap();
    writeln!(out, "    and.b32 %r_t0, %r_t0, 1;").unwrap();
    writeln!(out, "    setp.ne.u32 %p_pack, %r_t0, 0;").unwrap();
    writeln!(out, "    and.pred %p_pack, %p_pack, %p_full;").unwrap();
    writeln!(out, "    @!%p_pack bra STORE_TAIL_BYTES;").unwrap();
    writeln!(out, "    and.b32 %r_t0, %r_lane, 1;").unwrap();
    writeln!(out, "    setp.eq.u32 %p_ev, %r_t0, 0;").unwrap();
    writeln!(out, "    @!%p_ev bra STORE_SCALE;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_bidx;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.u32 [%rd_a], %r_u32;").unwrap();
    writeln!(out, "    bra STORE_SCALE;").unwrap();

    writeln!(out, "STORE_TAIL_BYTES:").unwrap();
    writeln!(out, "    setp.lt.u32 %p_k, %r_idx0, %r_numel;").unwrap();
    writeln!(out, "    @!%p_k bra STORE_SCALE;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_bidx;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    and.b32 %r_t0, %r_u16, 255;").unwrap();
    writeln!(out, "    st.global.u8 [%rd_a], %r_t0;").unwrap();

    writeln!(out, "    add.u32 %r_idxk, %r_idx0, 2;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_k, %r_idxk, %r_numel;").unwrap();
    writeln!(out, "    @!%p_k bra STORE_SCALE;").unwrap();
    writeln!(out, "    shr.u32 %r_t0, %r_u16, 8;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, 1;").unwrap();
    writeln!(out, "    st.global.u8 [%rd_a], %r_t0;").unwrap();

    writeln!(out, "STORE_SCALE:").unwrap();
    writeln!(out, "    setp.eq.u32 %p_l0, %r_lane, 0;").unwrap();
    writeln!(out, "    @!%p_l0 bra NEXT_GRP;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_soff;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %f_snew;").unwrap();

    writeln!(out, "NEXT_GRP:").unwrap();
    writeln!(out, "    add.u32 %r_grp, %r_grp, %r_gstride;").unwrap();
    writeln!(out, "    bra GRP_LOOP;").unwrap();
    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Emit general zero-VRAM-materialization, zero-SMEM PTX for any even `group_size >= 2`
/// (covers `{2, 4, 8, 16}` with 1 thread/group and any other even `g >= 32` with 1 warp/group).
fn emit_adafactor_q4_general_ptx(
    group_size: usize,
    kernel_name: &str,
    target: TargetArch,
) -> String {
    let gs = group_size as u32;
    let use_warp = group_size >= 32;
    let eps1_hex = adafactor_eps1_ptx_hex();
    let mut out = String::with_capacity(8192);
    emit_adafactor_q4_entry_header(&mut out, kernel_name, target);

    writeln!(
        out,
        "    .reg .pred %p_done, %p_loop, %p1, %p_wrap, %p_sz, %p_up, %p_l0;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_gdim, %r_grp, %r_gstride, %r_nblk, %r_numel, %r_cols;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_gbase, %r_end, %r_npairs, %r_p, %r_idx0, %r_idx1, %r_bidx, %r_row, %r_col;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_b, %r_q0, %r_q1, %r_outb, %r_t0, %r_t1;"
    )
    .unwrap();
    if use_warp {
        writeln!(out, "    .reg .u32 %r_lane, %r_shfl;").unwrap();
    }
    writeln!(out, "    .reg .s32 %s_q;").unwrap();
    writeln!(out, "    .reg .u64 %rd_base, %rd_off, %rd_a, %rd_soff;").unwrap();
    writeln!(
        out,
        "    .reg .f32 %fg, %fw, %f_sold, %f_mvr, %f_max, %f_snew, %f_ssafe, %ft0, %ft1, %fp0;"
    )
    .unwrap();

    writeln!(out, "    ld.param.u32 %r_numel, [p_numel];").unwrap();
    writeln!(out, "    ld.param.u32 %r_nblk, [p_num_blocks];").unwrap();
    writeln!(out, "    ld.param.u32 %r_cols, [p_cols];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_mean_vr];").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f_mvr, [%rd_base];").unwrap();
    writeln!(out, "    max.f32 %f_mvr, %f_mvr, {eps1_hex};").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_gdim, %nctaid.x;").unwrap();

    if use_warp {
        writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
        writeln!(out, "    shr.u32 %r_t0, %r_tid, 5;").unwrap();
        writeln!(out, "    mad.lo.u32 %r_grp, %r_bid, 8, %r_t0;").unwrap();
        writeln!(out, "    mul.lo.u32 %r_gstride, %r_gdim, 8;").unwrap();
    } else {
        writeln!(
            out,
            "    mad.lo.u32 %r_grp, %r_bid, {OPTIMIZER_THREADS}, %r_tid;"
        )
        .unwrap();
        writeln!(
            out,
            "    mul.lo.u32 %r_gstride, %r_gdim, {OPTIMIZER_THREADS};"
        )
        .unwrap();
    }

    writeln!(out, "GRP_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p_done, %r_grp, %r_nblk;").unwrap();
    writeln!(out, "    @%p_done bra DONE;").unwrap();

    writeln!(out, "    mul.lo.u32 %r_gbase, %r_grp, {gs};").unwrap();
    writeln!(out, "    add.u32 %r_end, %r_gbase, {gs};").unwrap();
    writeln!(out, "    min.u32 %r_end, %r_end, %r_numel;").unwrap();
    writeln!(out, "    sub.u32 %r_t0, %r_end, %r_gbase;").unwrap();
    writeln!(out, "    add.u32 %r_t0, %r_t0, 1;").unwrap();
    writeln!(out, "    shr.u32 %r_npairs, %r_t0, 1;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_scales_off];").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_grp, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_soff, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_soff;").unwrap();
    writeln!(out, "    ld.global.f32 %f_sold, [%rd_a];").unwrap();

    let step = if use_warp { 32 } else { 1 };

    // Pass 1: compute max_abs across the group without mutating w_q4
    writeln!(out, "    mov.f32 %f_max, 0f00000000;").unwrap();
    if use_warp {
        writeln!(out, "    mov.u32 %r_p, %r_lane;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_p, 0;").unwrap();
    }
    writeln!(out, "PASS1_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p_loop, %r_p, %r_npairs;").unwrap();
    writeln!(out, "    @%p_loop bra PASS1_DONE;").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_p, 1;").unwrap();
    writeln!(out, "    add.u32 %r_idx0, %r_gbase, %r_t0;").unwrap();
    writeln!(out, "    add.u32 %r_idx1, %r_idx0, 1;").unwrap();
    writeln!(out, "    shr.u32 %r_bidx, %r_idx0, 1;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_bidx;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.u8 %r_b, [%rd_a];").unwrap();

    // Element 0
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx0, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_grad];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg, [%rd_a];").unwrap();
    emit_idx_to_row_col(&mut out, "%r_idx0", "%r_cols", "%r_row", "%r_col", "%r_t0");
    emit_adafactor_2d_delta(
        &mut out, "%fg", "%r_row", "%r_col", "%f_mvr", "%ft0", "%ft1", "%fp0", "%rd_base",
        "%rd_off", "%rd_a",
    );
    writeln!(out, "    and.b32 %r_t0, %r_b, 15;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %fw, %r_t0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw, %fw, 0f41000000;").unwrap();
    writeln!(out, "    mul.rn.f32 %fw, %fw, %f_sold;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_wd_scale];").unwrap();
    writeln!(out, "    mul.rn.f32 %fw, %fw, %fp0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw, %fw, %ft0;").unwrap();
    writeln!(out, "    abs.f32 %ft0, %fw;").unwrap();
    writeln!(out, "    max.f32 %f_max, %f_max, %ft0;").unwrap();

    // Element 1 if idx1 < end
    writeln!(out, "    setp.lt.u32 %p1, %r_idx1, %r_end;").unwrap();
    writeln!(out, "    @!%p1 bra PASS1_NEXT;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx1, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_grad];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg, [%rd_a];").unwrap();
    emit_advance_row_col(&mut out, "%r_row", "%r_col", "%r_cols", "%r_t0", "%p_wrap");
    emit_adafactor_2d_delta(
        &mut out, "%fg", "%r_row", "%r_col", "%f_mvr", "%ft0", "%ft1", "%fp0", "%rd_base",
        "%rd_off", "%rd_a",
    );
    writeln!(out, "    shr.u32 %r_t0, %r_b, 4;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %fw, %r_t0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw, %fw, 0f41000000;").unwrap();
    writeln!(out, "    mul.rn.f32 %fw, %fw, %f_sold;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_wd_scale];").unwrap();
    writeln!(out, "    mul.rn.f32 %fw, %fw, %fp0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw, %fw, %ft0;").unwrap();
    writeln!(out, "    abs.f32 %ft0, %fw;").unwrap();
    writeln!(out, "    max.f32 %f_max, %f_max, %ft0;").unwrap();

    writeln!(out, "PASS1_NEXT:").unwrap();
    writeln!(out, "    add.u32 %r_p, %r_p, {step};").unwrap();
    writeln!(out, "    bra PASS1_LOOP;").unwrap();

    writeln!(out, "PASS1_DONE:").unwrap();
    if use_warp {
        for delta in [16u32, 8, 4, 2, 1] {
            writeln!(out, "    mov.b32 %r_shfl, %f_max;").unwrap();
            writeln!(
                out,
                "    shfl.sync.bfly.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
            )
            .unwrap();
            writeln!(out, "    mov.b32 %ft0, %r_shfl;").unwrap();
            writeln!(out, "    max.f32 %f_max, %f_max, %ft0;").unwrap();
        }
    }
    writeln!(out, "    div.rn.f32 %f_snew, %f_max, 0f40E00000;").unwrap();
    writeln!(out, "    setp.eq.f32 %p_sz, %f_snew, 0f00000000;").unwrap();
    writeln!(out, "    selp.f32 %f_ssafe, 0f3F800000, %f_snew, %p_sz;").unwrap();

    // Pass 2: recompute bit-exact w_new, stochastic round, and write packed nibbles
    if use_warp {
        writeln!(out, "    mov.u32 %r_p, %r_lane;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_p, 0;").unwrap();
    }
    writeln!(out, "PASS2_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p_loop, %r_p, %r_npairs;").unwrap();
    writeln!(out, "    @%p_loop bra PASS2_DONE;").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_p, 1;").unwrap();
    writeln!(out, "    add.u32 %r_idx0, %r_gbase, %r_t0;").unwrap();
    writeln!(out, "    add.u32 %r_idx1, %r_idx0, 1;").unwrap();
    writeln!(out, "    shr.u32 %r_bidx, %r_idx0, 1;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_bidx;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.u8 %r_b, [%rd_a];").unwrap();

    // Element 0 recompute + stochastic round
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx0, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_grad];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg, [%rd_a];").unwrap();
    emit_idx_to_row_col(&mut out, "%r_idx0", "%r_cols", "%r_row", "%r_col", "%r_t0");
    emit_adafactor_2d_delta(
        &mut out, "%fg", "%r_row", "%r_col", "%f_mvr", "%ft0", "%ft1", "%fp0", "%rd_base",
        "%rd_off", "%rd_a",
    );
    writeln!(out, "    and.b32 %r_t0, %r_b, 15;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %fw, %r_t0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw, %fw, 0f41000000;").unwrap();
    writeln!(out, "    mul.rn.f32 %fw, %fw, %f_sold;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_wd_scale];").unwrap();
    writeln!(out, "    mul.rn.f32 %fw, %fw, %fp0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw, %fw, %ft0;").unwrap();
    emit_stochastic_q4_round(
        &mut out, "%fw", "%r_idx0", "%f_ssafe", "%p_sz", "%r_q0", "%r_t0", "%r_t1", "%s_q",
        "%ft0", "%ft1", "%fp0", "%p_up",
    );

    // Element 1 recompute + stochastic round (or 0 if OOB)
    writeln!(out, "    mov.u32 %r_q1, 0;").unwrap();
    writeln!(out, "    setp.lt.u32 %p1, %r_idx1, %r_end;").unwrap();
    writeln!(out, "    @!%p1 bra PASS2_PACK;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx1, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_grad];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg, [%rd_a];").unwrap();
    emit_advance_row_col(&mut out, "%r_row", "%r_col", "%r_cols", "%r_t0", "%p_wrap");
    emit_adafactor_2d_delta(
        &mut out, "%fg", "%r_row", "%r_col", "%f_mvr", "%ft0", "%ft1", "%fp0", "%rd_base",
        "%rd_off", "%rd_a",
    );
    writeln!(out, "    shr.u32 %r_t0, %r_b, 4;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %fw, %r_t0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw, %fw, 0f41000000;").unwrap();
    writeln!(out, "    mul.rn.f32 %fw, %fw, %f_sold;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_wd_scale];").unwrap();
    writeln!(out, "    mul.rn.f32 %fw, %fw, %fp0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw, %fw, %ft0;").unwrap();
    emit_stochastic_q4_round(
        &mut out, "%fw", "%r_idx1", "%f_ssafe", "%p_sz", "%r_q1", "%r_t0", "%r_t1", "%s_q",
        "%ft0", "%ft1", "%fp0", "%p_up",
    );

    writeln!(out, "PASS2_PACK:").unwrap();
    writeln!(out, "    and.b32 %r_q0, %r_q0, 15;").unwrap();
    writeln!(out, "    shl.b32 %r_q1, %r_q1, 4;").unwrap();
    writeln!(out, "    or.b32 %r_outb, %r_q0, %r_q1;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_bidx;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.u8 [%rd_a], %r_outb;").unwrap();

    writeln!(out, "    add.u32 %r_p, %r_p, {step};").unwrap();
    writeln!(out, "    bra PASS2_LOOP;").unwrap();

    writeln!(out, "PASS2_DONE:").unwrap();
    if use_warp {
        writeln!(out, "    setp.eq.u32 %p_l0, %r_lane, 0;").unwrap();
        writeln!(out, "    @!%p_l0 bra NEXT_GRP;").unwrap();
    }
    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_soff;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %f_snew;").unwrap();

    writeln!(out, "NEXT_GRP:").unwrap();
    writeln!(out, "    add.u32 %r_grp, %r_grp, %r_gstride;").unwrap();
    writeln!(out, "    bra GRP_LOOP;").unwrap();
    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Emit PTX `.version 7.8` for [`AdafactorQ4Kernel`].
pub fn emit_adafactor_2d_q4_ptx(cfg: AdamWQ4Config) -> Result<String> {
    cfg.validate()?;
    let name = adafactor_q4_kernel_name(cfg.group_size);
    let ptx = match cfg.group_size {
        32 | 64 => emit_adafactor_q4_g32_g64_ptx(cfg.group_size, &name, cfg.arch),
        128 => emit_adafactor_q4_g128_ptx(&name, cfg.arch),
        g => emit_adafactor_q4_general_ptx(g, &name, cfg.arch),
    };
    Ok(ptx)
}

/// Compiled Pass-2 fused 2D factored Adafactor + unbiased 4-bit stochastic rounding kernel
/// operating directly in-place on canonical planar `Q4Block` weight buffers.
#[derive(Debug, Clone)]
pub struct AdafactorQ4Kernel {
    kernel: PtxKernel,
    config: AdamWQ4Config,
    sm_count: u32,
}

impl AdafactorQ4Kernel {
    /// Validate `cfg`, emit PTX, and JIT-compile [`AdafactorQ4Kernel`].
    pub fn compile(ctx: &DeviceContext, cfg: AdamWQ4Config) -> Result<Self> {
        let ptx = emit_adafactor_2d_q4_ptx(cfg)?;
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(&adafactor_q4_kernel_name(cfg.group_size))?;
        let sm_count = ctx.props().sm_count.max(1) as u32;
        Ok(Self {
            kernel,
            config: cfg,
            sm_count,
        })
    }

    #[inline]
    pub fn config(&self) -> AdamWQ4Config {
        self.config
    }

    #[inline]
    pub fn group_size(&self) -> usize {
        self.config.group_size
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.config.arch, OPTIMIZER_THREADS, self.jit_stats(), 0)
    }

    /// Launch Pass-2 in-place 2D factored Adafactor + Q4 stochastic rounding update on `stream`.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &Adafactor2DQ4LaunchArgs,
    ) -> Result<()> {
        args.params.validate()?;
        let rows_usize = args.rows as usize;
        let cols_usize = args.cols as usize;
        let numel_usize = rows_usize.checked_mul(cols_usize).ok_or_else(|| {
            CodegenError::InvalidLaunch("Adafactor2DQ4 rows * cols overflow".into())
        })?;
        let mut numel = u32::try_from(numel_usize).map_err(|_| {
            CodegenError::InvalidLaunch("Adafactor2DQ4 rows * cols exceeds u32::MAX".into())
        })?;
        let layout = q4_layout(numel_usize, self.config.group_size)?;
        let grad_bytes = numel_usize.checked_mul(4).ok_or_else(|| {
            CodegenError::InvalidLaunch("Adafactor2DQ4 grad byte size overflow".into())
        })?;
        let vr_bytes = rows_usize.checked_mul(4).ok_or_else(|| {
            CodegenError::InvalidLaunch("Adafactor2DQ4 v_r byte size overflow".into())
        })?;
        let vc_bytes = cols_usize.checked_mul(4).ok_or_else(|| {
            CodegenError::InvalidLaunch("Adafactor2DQ4 v_c byte size overflow".into())
        })?;

        for (label, slice, need) in [
            ("w_q4", args.w_q4, layout.total_bytes),
            ("grad", args.grad, grad_bytes),
            ("v_r", args.v_r, vr_bytes),
            ("v_c", args.v_c, vc_bytes),
            ("mean_vr", args.mean_vr, 4),
        ] {
            if slice.len < need {
                return Err(CodegenError::InvalidLaunch(format!(
                    "Adafactor2DQ4 {label} buffer too small: need {need} bytes, got {}",
                    slice.len
                )));
            }
        }
        if numel == 0 {
            return Ok(());
        }

        let mut scales_off = layout.scales_offset as u64;
        let mut num_blocks = u32::try_from(layout.num_blocks)
            .map_err(|_| CodegenError::InvalidLaunch("Q4 num_blocks exceeds u32".into()))?;

        let mut wq4_ptr = arena.device_ptr(args.w_q4)?;
        let mut g_ptr = arena.device_ptr(args.grad)?;
        let mut vr_ptr = arena.device_ptr(args.v_r)?;
        let mut vc_ptr = arena.device_ptr(args.v_c)?;
        let mut mean_vr_ptr = arena.device_ptr(args.mean_vr)?;

        let mut align_flags: u32 = 0;
        if (wq4_ptr & 0x3) == 0 {
            align_flags |= 1;
        }
        if (g_ptr & 0x7) == 0 {
            align_flags |= 2;
        }
        if (g_ptr & 0xF) == 0 {
            align_flags |= 4;
        }

        let mut cols = args.cols;
        let mut seed_mix = args.params.rng_seed.wrapping_mul(SEED_MIX_MUL);
        let mut lr = args.params.lr;
        let mut eps = args.params.eps;
        let mut wd_scale = 1.0 - args.params.lr * args.params.weight_decay;
        let mut grad_scale = args.params.grad_scale;

        let mut params: [*mut c_void; 15] = [
            &mut wq4_ptr as *mut u64 as *mut c_void,
            &mut g_ptr as *mut u64 as *mut c_void,
            &mut vr_ptr as *mut u64 as *mut c_void,
            &mut vc_ptr as *mut u64 as *mut c_void,
            &mut mean_vr_ptr as *mut u64 as *mut c_void,
            &mut scales_off as *mut u64 as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
            &mut numel as *mut u32 as *mut c_void,
            &mut num_blocks as *mut u32 as *mut c_void,
            &mut align_flags as *mut u32 as *mut c_void,
            &mut seed_mix as *mut u32 as *mut c_void,
            &mut lr as *mut f32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
            &mut wd_scale as *mut f32 as *mut c_void,
            &mut grad_scale as *mut f32 as *mut c_void,
        ];

        let grps_per_cta: u32 = match self.config.group_size {
            32 => 16,
            64 | 128 => 8,
            g if g < 32 => OPTIMIZER_THREADS,
            _ => 8,
        };
        let grid_x = num_blocks
            .div_ceil(grps_per_cta)
            .min(self.sm_count * 32)
            .max(1);

        unsafe {
            self.kernel
                .launch(stream, [grid_x, 1, 1], [OPTIMIZER_THREADS, 1, 1], 0, &mut params)?;
        }
        Ok(())
    }
}

// ============================================================================
// Pure-CPU Unit Tests
// ============================================================================

#[cfg(test)]
mod cpu_tests {
    use super::*;
    use xla_cpu_ref::quantize_q4_bytes;

    #[test]
    fn layout_and_scratch_math_exact() {
        let lay = adafactor_2d_layout(28_672, 4_096);
        assert_eq!(lay.rows, 28_672);
        assert_eq!(lay.cols, 4_096);
        assert_eq!(lay.vr_bytes, 28_672 * 4);
        assert_eq!(lay.vc_bytes, 4_096 * 4);
        assert_eq!(lay.total_state_bytes, (28_672 + 4_096) * 4);
        assert_eq!(adafactor_1d_state_bytes(4_096), 16_384);

        // Scratch alignment: rows=1 -> 4B -> 256B, cols=65 -> 260B -> 512B, mean_vr -> 256B
        assert_eq!(adafactor_scratch_bytes(1, 65), 256 + 512 + 256);
        // Exact multiple of 256B: rows=64 -> 256B, cols=128 -> 512B, mean_vr -> 256B
        assert_eq!(adafactor_scratch_bytes(64, 128), 256 + 512 + 256);

        let scratch = BufferSlice::new(1024, adafactor_scratch_bytes(1, 65));
        let mean_slice = AdafactorFactors2DKernel::mean_vr_slice(scratch, 1, 65).unwrap();
        assert_eq!(mean_slice.offset, 1024 + 256 + 512);
        assert_eq!(mean_slice.len, 4);

        let tiny = BufferSlice::new(0, adafactor_scratch_bytes(1, 65) - 1);
        assert!(AdafactorFactors2DKernel::mean_vr_slice(tiny, 1, 65).is_err());
    }

    #[test]
    fn beta2_eff_cold_start_and_asymptote() {
        let mut p = AdamWParams {
            beta2: 0.999,
            step: 1,
            ..Default::default()
        };
        assert_eq!(adafactor_beta2_eff(p), 0.0);

        p.step = 2;
        let expected_s2 = 1.0 - (1.0 - 0.999f32) / (1.0 - 0.999f32 * 0.999f32);
        assert!((adafactor_beta2_eff(p) - expected_s2).abs() < 1e-6);

        p.step = 100_000;
        assert!((adafactor_beta2_eff(p) - 0.999).abs() < 1e-6);
    }

    #[test]
    fn adafactor_1d_cpu_ref_matches_hand_computed() {
        let mut w = vec![1.0f32, -2.0];
        let grad = vec![4.0f32, -6.0];
        let mut v = vec![0.5f32, 0.25];
        let params = AdamWParams {
            lr: 0.1,
            beta1: 0.0,
            beta2: 0.5,
            eps: 1e-8,
            weight_decay: 0.1,
            step: 1,
            grad_scale: 0.5,
            rng_seed: 0,
        };
        // Step 1: b2_hat = 0.0, one_m_b2_hat = 1.0, wd_scale = 0.99
        // g = [2.0, -3.0]
        // v_new = [4.0 + 1e-30, 9.0 + 1e-30]
        // w_new = [1.0 * 0.99 - 0.1 * 2.0 / (2.0 + 1e-8), -2.0 * 0.99 - 0.1 * (-3.0) / (3.0 + 1e-8)]
        //       = [0.99 - 0.1, -1.98 + 0.1] = [0.89, -1.88]
        adafactor_1d_f32_cpu_ref(&mut w, &grad, &mut v, params).unwrap();
        assert!((v[0] - 4.0).abs() < 1e-6);
        assert!((v[1] - 9.0).abs() < 1e-6);
        assert!((w[0] - 0.89).abs() < 1e-6);
        assert!((w[1] - (-1.88)).abs() < 1e-6);

        // Step 2: b2_hat = 1 - 0.5 / (1 - 0.25) = 1/3, one_m_b2_hat = 2/3
        let params2 = AdamWParams { step: 2, ..params };
        let b2_hat = 1.0f32 / 3.0;
        let v0_exp = b2_hat * v[0] + (1.0 - b2_hat) * (4.0 + ADAFACTOR_EPS1);
        let w0_exp = w[0] * 0.99 - 0.1 * 2.0 / (v0_exp.sqrt() + 1e-8);
        adafactor_1d_f32_cpu_ref(&mut w, &grad, &mut v, params2).unwrap();
        assert!((v[0] - v0_exp).abs() < 1e-6);
        assert!((w[0] - w0_exp).abs() < 1e-6);
    }

    #[test]
    fn adafactor_2d_f32_and_q4_cpu_ref_match_hand_computed() {
        // 2x2 matrix:
        // grad = [[1, 3], [2, 4]], grad_scale = 1.0, step = 1 (b2_hat = 0.0)
        // row_mean_sq = [(1 + 9)/2, (4 + 16)/2] = [5.0, 10.0]
        // col_mean_sq = [(1 + 4)/2, (9 + 16)/2] = [2.5, 12.5]
        // mean_vr = (5 + 10) / 2 = 7.5
        // v_hat[i,j] = v_r[i] * (v_c[j] / 7.5):
        //   (0,0): 5 * 2.5 / 7.5 = 5/3
        //   (0,1): 5 * 12.5 / 7.5 = 25/3
        //   (1,0): 10 * 2.5 / 7.5 = 10/3
        //   (1,1): 10 * 12.5 / 7.5 = 50/3
        let rows = 2;
        let cols = 2;
        let mut w = vec![1.0f32, -1.0, 0.5, 2.0];
        let grad = vec![1.0f32, 3.0, 2.0, 4.0];
        let mut v_r = vec![99.0f32, 99.0]; // overwritten at step=1 since b2_hat=0
        let mut v_c = vec![99.0f32, 99.0];
        let params = AdamWParams {
            lr: 0.1,
            beta1: 0.0,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            step: 1,
            grad_scale: 1.0,
            rng_seed: 7,
        };
        adafactor_2d_f32_cpu_ref(&mut w, &grad, &mut v_r, &mut v_c, rows, cols, params).unwrap();

        assert!((v_r[0] - 5.0).abs() < 1e-6);
        assert!((v_r[1] - 10.0).abs() < 1e-6);
        assert!((v_c[0] - 2.5).abs() < 1e-6);
        assert!((v_c[1] - 12.5).abs() < 1e-6);

        let v_hat_exp = [5.0f32 / 3.0, 25.0 / 3.0, 10.0 / 3.0, 50.0 / 3.0];
        let w_init = [1.0f32, -1.0, 0.5, 2.0];
        for idx in 0..4 {
            let exp = w_init[idx] - 0.1 * grad[idx] / (v_hat_exp[idx].sqrt() + 1e-8);
            assert!(
                (w[idx] - exp).abs() < 1e-6,
                "idx={idx}: got {}, exp {exp}",
                w[idx]
            );
        }

        // Verify Q4 expected CPU ref matches 2D F32 ref on dequantized Q4 weights
        let w_q4 = quantize_q4_bytes(&w_init, 4).unwrap();
        let mut vr_q4 = vec![0.0f32; rows];
        let mut vc_q4 = vec![0.0f32; cols];
        let exp_q4 = adafactor_2d_q4_expected_fp32_cpu_ref(
            &w_q4, &grad, &mut vr_q4, &mut vc_q4, rows, cols, 4, params,
        )
        .unwrap();
        assert!((vr_q4[0] - 5.0).abs() < 1e-6 && (vc_q4[1] - 12.5).abs() < 1e-6);
        assert_eq!(exp_q4.scales.len(), 1);
        let max_abs = exp_q4
            .w_fp32
            .iter()
            .map(|x| x.abs())
            .fold(0.0f32, f32::max);
        assert!((exp_q4.scales[0] - max_abs / 7.0).abs() < 1e-6);
    }

    #[test]
    fn zero_gradient_stability_no_nan_or_inf() {
        let params = AdamWParams {
            lr: 1e-3,
            beta1: 0.0,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            step: 1,
            grad_scale: 1.0,
            rng_seed: 1,
        };

        // 1D zero-gradient
        let mut w1 = vec![0.0f32, 1.5, -0.75];
        let g1 = vec![0.0f32; 3];
        let mut v1 = vec![0.0f32; 3];
        adafactor_1d_f32_cpu_ref(&mut w1, &g1, &mut v1, params).unwrap();
        for (&wi, &vi) in w1.iter().zip(v1.iter()) {
            assert!(wi.is_finite() && vi.is_finite() && vi >= ADAFACTOR_EPS1);
        }

        // 2D F32 zero-gradient
        let mut w2 = vec![0.0f32, 1.0, -2.0, 0.5, 0.25, -0.1];
        let g2 = vec![0.0f32; 6];
        let mut vr = vec![0.0f32; 2];
        let mut vc = vec![0.0f32; 3];
        adafactor_2d_f32_cpu_ref(&mut w2, &g2, &mut vr, &mut vc, 2, 3, params).unwrap();
        for &val in w2.iter().chain(vr.iter()).chain(vc.iter()) {
            assert!(val.is_finite(), "non-finite value under zero grad: {val}");
        }
        assert_eq!(vr[0], ADAFACTOR_EPS1);
        assert_eq!(vc[0], ADAFACTOR_EPS1);

        // 2D Q4 all-zero weights & zero-gradient -> scale 0.0, all finite
        let w_zeros = vec![0.0f32; 8];
        let w_q4 = quantize_q4_bytes(&w_zeros, 4).unwrap();
        let g_zeros = vec![0.0f32; 8];
        let mut vr_q = vec![0.0f32; 2];
        let mut vc_q = vec![0.0f32; 4];
        let exp = adafactor_2d_q4_expected_fp32_cpu_ref(
            &w_q4, &g_zeros, &mut vr_q, &mut vc_q, 2, 4, 4, params,
        )
        .unwrap();
        assert!(exp.w_fp32.iter().all(|&x| x == 0.0));
        assert!(exp.scales.iter().all(|&s| s == 0.0));
    }

    #[test]
    fn ptx_emitters_cover_both_targets_and_all_group_sizes() {
        for target in [TargetArch::Sm61, TargetArch::Sm52] {
            let hdr = format!(".version 7.8\n.target {}", target.ptx_target());
            assert!(emit_adafactor_1d_f32_ptx(target).starts_with(&hdr));
            assert!(emit_adafactor_reduce_2d_ptx(target).starts_with(&hdr));
            assert!(emit_adafactor_finalize_2d_ptx(target).starts_with(&hdr));
            assert!(emit_adafactor_2d_f32_ptx(target).starts_with(&hdr));
            for gs in [2usize, 4, 8, 16, 32, 64, 128] {
                let ptx = emit_adafactor_2d_q4_ptx(AdamWQ4Config {
                    group_size: gs,
                    arch: target,
                })
                .unwrap();
                assert!(ptx.starts_with(&hdr));
                assert!(ptx.contains(&format!("adafactor_2d_q4_stoch_g{gs}")));
            }
        }
    }
}
