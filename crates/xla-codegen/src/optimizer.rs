//! Single-pass fused `AdamW` (FP32) and `Q4StochasticUpdate` (4-bit in-place stochastic
//! rounding AdamW) PTX kernels targeting NVIDIA Pascal (`sm_61`, GTX 1080) and Maxwell (`sm_52`).
//!
//! Features:
//! - [`AdamWF32Kernel`]: single-pass vectorized `v4` grid-stride loop (`256` threads/block,
//!   `<= 32` registers, `0` local spills, `0` stack, `0` SMEM, `100%` occupancy) with exact
//!   scalar tail for arbitrary `numel` and unaligned fallback.
//! - [`AdamWQ4StochasticKernel`]: single-pass fused decoupled AdamW + unbiased 4-bit stochastic
//!   rounding operating directly in-place on canonical planar [`xla_ir::Q4Layout`] buffers with
//!   **zero FP32 weight materialization in VRAM**.
//!   - `group_size = 32`: 16 lanes (half-warp) per group, 2 elems/lane, `ld/st.global.v2.f32`,
//!     4-step `shfl.sync.bfly.b32` (`8, 4, 2, 1`), 2-step `shfl.sync.down.b32` coalesced `u32`
//!     nibble store, `0` SMEM, `0` `bar.sync`.
//!   - `group_size = 64`: 32 lanes (full warp) per group, 2 elems/lane, `ld/st.global.v2.f32`,
//!     5-step `shfl.sync.bfly.b32` (`16, 8, 4, 2, 1`), coalesced `u32` nibble store, `0` SMEM.
//!   - `group_size = 128`: 32 lanes (full warp) per group, 4 elems/lane, `ld/st.global.v4.f32`,
//!     `ld.global.u16`, 5-step `shfl.sync.bfly.b32`, 1-step `shfl.sync.down.b32` coalesced `u32`
//!     nibble store, `0` SMEM.
//!   - General even `group_size >= 2`: zero-VRAM-materialization, zero-SMEM fallback supporting
//!     any even `group_size >= 2` (1 thread/group for `g < 32`, 1 warp/group for `g >= 32`).

use std::ffi::c_void;
use std::fmt::Write;

use xla_ir::q4_layout;
use xla_runtime::{BufferSlice, DeviceContext, GpuStream, JitStats, PtxKernel, PtxModule, VramArena};

use crate::arch::{occupancy_from_jit_stats, OccupancyInfo, TargetArch};
use crate::error::{CodegenError, Result};

/// Threads per block for all optimizer kernels (`8` warps).
pub const OPTIMIZER_THREADS: u32 = 256;

const ADAMW_F32_KERNEL_NAME: &str = "adamw_f32";

/// Golden-ratio odd constant used to mix `rng_seed` into per-element Murmur3 state.
const SEED_MIX_MUL: u32 = 0x9E37_79B9;

// ============================================================================
// Optimizer Selection Enum
// ============================================================================

/// Optimizer state representation & placement for [`crate::Transformer4BitEngine`].
///
/// Defaults to [`OptimizerKind::AdamWFp32`] for 100% backward compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum OptimizerKind {
    /// Standard FP32 AdamW moments `(m, v)` in VRAM (`8.0 B/param`).
    #[default]
    AdamWFp32,
    /// Blockwise 8-bit quantized `(m, v)` in VRAM (`block_size=256`, `~2.03 B/param`).
    AdamW8Bit,
    /// Blockwise 4-bit packed `(m, v)` in VRAM (`block_size=128`, `~1.06 B/param`).
    AdamW4Bit,
    /// Factored row/column second-moment Adafactor in VRAM (`~0.02 B/param`, zero `m` buffer).
    Adafactor,
    /// Blockwise 8-bit `(m, v)` offloaded to host DDR4 with async double-buffered PCIe streaming (`~2.03 B/param` host RAM).
    AdamW8BitCpuOffload,
    /// Blockwise 4-bit `(m, v)` offloaded to host DDR4 with async double-buffered PCIe streaming (`~1.06 B/param` host RAM).
    AdamW4BitCpuOffload,
}

impl OptimizerKind {
    /// Returns `true` if optimizer state lives in host DDR4 RAM with async PCIe streaming.
    #[inline]
    pub const fn is_cpu_offloaded(self) -> bool {
        matches!(
            self,
            OptimizerKind::AdamW8BitCpuOffload | OptimizerKind::AdamW4BitCpuOffload
        )
    }

    /// Returns `true` if this optimizer uses 8-bit blockwise `(m, v)` states.
    #[inline]
    pub const fn is_8bit(self) -> bool {
        matches!(
            self,
            OptimizerKind::AdamW8Bit | OptimizerKind::AdamW8BitCpuOffload
        )
    }

    /// Returns `true` if this optimizer uses 4-bit blockwise `(m, v)` states.
    #[inline]
    pub const fn is_4bit(self) -> bool {
        matches!(
            self,
            OptimizerKind::AdamW4Bit | OptimizerKind::AdamW4BitCpuOffload
        )
    }

    /// Returns `true` if this optimizer uses factored Adafactor states.
    #[inline]
    pub const fn is_adafactor(self) -> bool {
        matches!(self, OptimizerKind::Adafactor)
    }

    /// Stable binary tag used by Checkpoint v2.
    #[inline]
    pub const fn to_tag(self) -> u8 {
        match self {
            OptimizerKind::AdamWFp32 => 0,
            OptimizerKind::AdamW8Bit => 1,
            OptimizerKind::AdamW4Bit => 2,
            OptimizerKind::Adafactor => 3,
            OptimizerKind::AdamW8BitCpuOffload => 4,
            OptimizerKind::AdamW4BitCpuOffload => 5,
        }
    }

    /// Reconstructs [`OptimizerKind`] from a Checkpoint v2 binary tag.
    pub fn from_tag(tag: u8) -> Result<Self> {
        match tag {
            0 => Ok(OptimizerKind::AdamWFp32),
            1 => Ok(OptimizerKind::AdamW8Bit),
            2 => Ok(OptimizerKind::AdamW4Bit),
            3 => Ok(OptimizerKind::Adafactor),
            4 => Ok(OptimizerKind::AdamW8BitCpuOffload),
            5 => Ok(OptimizerKind::AdamW4BitCpuOffload),
            other => Err(CodegenError::Checkpoint(format!(
                "unknown OptimizerKind tag {other}"
            ))),
        }
    }

    /// Short human-readable label for benchmark tables and diagnostics.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            OptimizerKind::AdamWFp32 => "adamw_fp32",
            OptimizerKind::AdamW8Bit => "adamw_8bit",
            OptimizerKind::AdamW4Bit => "adamw_4bit",
            OptimizerKind::Adafactor => "adafactor",
            OptimizerKind::AdamW8BitCpuOffload => "adamw_8bit_offload",
            OptimizerKind::AdamW4BitCpuOffload => "adamw_4bit_offload",
        }
    }
}

// ============================================================================
// Public Hyperparameters & Launch Args
// ============================================================================

/// Hyperparameters for decoupled AdamW (FP32 and Q4 stochastic rounding).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamWParams {
    /// Learning rate.
    pub lr: f32,
    /// First-moment exponential decay rate (`0.0 <= beta1 < 1.0`).
    pub beta1: f32,
    /// Second-moment exponential decay rate (`0.0 <= beta2 < 1.0`).
    pub beta2: f32,
    /// Numerical stability epsilon (`eps > 0.0`).
    pub eps: f32,
    /// Decoupled weight decay coefficient.
    pub weight_decay: f32,
    /// 1-indexed optimizer step (`step >= 1`).
    pub step: u32,
    /// Gradient scale multiplier (e.g. `1.0 / grad_accum_steps`; default `1.0`).
    pub grad_scale: f32,
    /// Per-step PRNG seed for Q4 stochastic rounding (varied on every step).
    pub rng_seed: u32,
}

impl Default for AdamWParams {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            step: 1,
            grad_scale: 1.0,
            rng_seed: 0,
        }
    }
}

impl AdamWParams {
    /// Validates `step >= 1`, `0.0 <= beta1 < 1.0`, `0.0 <= beta2 < 1.0`, `eps > 0.0`,
    /// and finiteness of all floating-point hyperparameters.
    pub fn validate(&self) -> Result<()> {
        if self.step < 1 {
            return Err(CodegenError::InvalidLaunch(format!(
                "AdamWParams.step must be >= 1, got {}",
                self.step
            )));
        }
        if !self.beta1.is_finite() || !(0.0..1.0).contains(&self.beta1) {
            return Err(CodegenError::InvalidLaunch(format!(
                "AdamWParams.beta1 must satisfy 0.0 <= beta1 < 1.0, got {}",
                self.beta1
            )));
        }
        if !self.beta2.is_finite() || !(0.0..1.0).contains(&self.beta2) {
            return Err(CodegenError::InvalidLaunch(format!(
                "AdamWParams.beta2 must satisfy 0.0 <= beta2 < 1.0, got {}",
                self.beta2
            )));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(CodegenError::InvalidLaunch(format!(
                "AdamWParams.eps must be finite and > 0.0, got {}",
                self.eps
            )));
        }
        if !self.lr.is_finite() || !self.weight_decay.is_finite() || !self.grad_scale.is_finite() {
            return Err(CodegenError::InvalidLaunch(format!(
                "AdamWParams lr/weight_decay/grad_scale must be finite (lr={}, wd={}, grad_scale={})",
                self.lr, self.weight_decay, self.grad_scale
            )));
        }
        Ok(())
    }

    /// First-moment bias-correction reciprocal `1.0 / (1.0 - beta1^step)`.
    #[inline]
    pub fn inv_bc1(&self) -> f32 {
        let s = self.step.min(i32::MAX as u32) as i32;
        1.0 / (1.0 - self.beta1.powi(s))
    }

    /// Second-moment bias-correction reciprocal `1.0 / (1.0 - beta2^step)`.
    #[inline]
    pub fn inv_bc2(&self) -> f32 {
        let s = self.step.min(i32::MAX as u32) as i32;
        1.0 / (1.0 - self.beta2.powi(s))
    }
}

/// Launch arguments for [`AdamWF32Kernel`].
#[derive(Debug, Clone, Copy)]
pub struct AdamWF32LaunchArgs {
    /// FP32 parameter buffer (`numel * 4` bytes), updated in-place.
    pub w: BufferSlice,
    /// FP32 gradient buffer (`numel * 4` bytes), read-only.
    pub grad: BufferSlice,
    /// FP32 first-moment buffer (`numel * 4` bytes), updated in-place.
    pub m: BufferSlice,
    /// FP32 second-moment buffer (`numel * 4` bytes), updated in-place.
    pub v: BufferSlice,
    /// Number of scalar FP32 parameters.
    pub numel: u32,
    /// Optimizer hyperparameters.
    pub params: AdamWParams,
}

/// Compile-time configuration for [`AdamWQ4StochasticKernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AdamWQ4Config {
    /// Q4 quantization block size (`>= 2` and even; specialized warp paths for `32, 64, 128`).
    pub group_size: usize,
    /// Target PTX architecture (`sm_61` or `sm_52`).
    pub arch: TargetArch,
}

impl AdamWQ4Config {
    /// Validates `group_size >= 2 && group_size % 2 == 0`.
    pub fn validate(&self) -> Result<()> {
        if self.group_size < 2 || !self.group_size.is_multiple_of(2) {
            return Err(CodegenError::InvalidConfig(format!(
                "AdamWQ4Config.group_size must be >= 2 and even, got {}",
                self.group_size
            )));
        }
        Ok(())
    }

    /// PTX entry-point symbol name for this configuration.
    pub fn kernel_name(&self) -> String {
        format!("adamw_q4_stoch_g{}", self.group_size)
    }
}

/// Launch arguments for [`AdamWQ4StochasticKernel`].
#[derive(Debug, Clone, Copy)]
pub struct AdamWQ4LaunchArgs {
    /// Canonical planar `Q4Block` weight buffer (`q4_layout(numel, group_size).total_bytes`),
    /// updated in-place via unbiased stochastic rounding.
    pub w_q4: BufferSlice,
    /// FP32 gradient buffer (`numel * 4` bytes), read-only.
    pub grad: BufferSlice,
    /// FP32 first-moment buffer (`numel * 4` bytes), updated in-place.
    pub m: BufferSlice,
    /// FP32 second-moment buffer (`numel * 4` bytes), updated in-place.
    pub v: BufferSlice,
    /// Number of logical weight elements.
    pub numel: u32,
    /// Optimizer hyperparameters (including per-step `rng_seed`).
    pub params: AdamWParams,
}

/// Expected exact FP32 output of one [`AdamWQ4StochasticKernel`] step prior to stochastic rounding.
#[derive(Debug, Clone)]
pub struct AdamWQ4Expected {
    /// Exact FP32 updated weights (`E[dequant(w_q4_new)]`).
    pub w_fp32: Vec<f32>,
    /// Exact updated per-group Q4 scales (`max_abs(group) / 7.0`, or `0.0` for all-zero group).
    pub scales: Vec<f32>,
}

// ============================================================================
// CPU Reference Helpers
// ============================================================================

/// Reference CPU implementation of decoupled FP32 AdamW updating `w`, `m`, and `v` in-place.
pub fn adamw_f32_cpu_ref(
    w: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    params: AdamWParams,
) -> Result<()> {
    params.validate()?;
    let n = w.len();
    if grad.len() != n || m.len() != n || v.len() != n {
        return Err(CodegenError::InvalidLaunch(format!(
            "adamw_f32_cpu_ref length mismatch: w={}, grad={}, m={}, v={}",
            w.len(),
            grad.len(),
            m.len(),
            v.len()
        )));
    }
    let inv_bc1 = params.inv_bc1();
    let inv_bc2 = params.inv_bc2();
    let one_m_b1 = 1.0 - params.beta1;
    let one_m_b2 = 1.0 - params.beta2;
    let wd_scale = 1.0 - params.lr * params.weight_decay;

    for i in 0..n {
        let g = grad[i] * params.grad_scale;
        let m_new = params.beta1 * m[i] + one_m_b1 * g;
        let v_new = params.beta2 * v[i] + one_m_b2 * g * g;
        let m_hat = m_new * inv_bc1;
        let v_hat = v_new * inv_bc2;
        let w_new = w[i] * wd_scale - params.lr * m_hat / (v_hat.sqrt() + params.eps);
        m[i] = m_new;
        v[i] = v_new;
        w[i] = w_new;
    }
    Ok(())
}

/// Reference CPU helper for [`AdamWQ4StochasticKernel`]: dequantizes canonical planar `w_q4_bytes`,
/// updates `m` and `v` in-place using decoupled AdamW, and returns the exact expected FP32 updated
/// weights and new per-group Q4 scales.
pub fn adamw_q4_expected_fp32_cpu_ref(
    w_q4_bytes: &[u8],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    numel: usize,
    group_size: usize,
    params: AdamWParams,
) -> Result<AdamWQ4Expected> {
    params.validate()?;
    let layout = q4_layout(numel, group_size)?;
    if w_q4_bytes.len() < layout.total_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "w_q4 buffer too small: need {} bytes, got {}",
            layout.total_bytes,
            w_q4_bytes.len()
        )));
    }
    if grad.len() != numel || m.len() != numel || v.len() != numel {
        return Err(CodegenError::InvalidLaunch(format!(
            "adamw_q4_expected_fp32_cpu_ref length mismatch: numel={numel}, grad={}, m={}, v={}",
            grad.len(),
            m.len(),
            v.len()
        )));
    }

    let inv_bc1 = params.inv_bc1();
    let inv_bc2 = params.inv_bc2();
    let one_m_b1 = 1.0 - params.beta1;
    let one_m_b2 = 1.0 - params.beta2;
    let wd_scale = 1.0 - params.lr * params.weight_decay;

    let mut w_fp32 = Vec::with_capacity(numel);
    let mut scales = Vec::with_capacity(layout.num_blocks);

    for b in 0..layout.num_blocks {
        let s_off = layout.scales_offset + b * 4;
        let s_old = f32::from_le_bytes(
            w_q4_bytes[s_off..s_off + 4]
                .try_into()
                .expect("4-byte scale"),
        );
        let start = b * group_size;
        let end = (start + group_size).min(numel);
        let mut max_abs = 0.0f32;
        for i in start..end {
            let byte = w_q4_bytes[i / 2];
            let q = if i.is_multiple_of(2) {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            let w_old = (f32::from(q) - 8.0) * s_old;
            let g = grad[i] * params.grad_scale;
            let m_new = params.beta1 * m[i] + one_m_b1 * g;
            let v_new = params.beta2 * v[i] + one_m_b2 * g * g;
            let m_hat = m_new * inv_bc1;
            let v_hat = v_new * inv_bc2;
            let w_new = w_old * wd_scale - params.lr * m_hat / (v_hat.sqrt() + params.eps);
            m[i] = m_new;
            v[i] = v_new;
            max_abs = max_abs.max(w_new.abs());
            w_fp32.push(w_new);
        }
        let s_new = if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 };
        scales.push(s_new);
    }

    Ok(AdamWQ4Expected { w_fp32, scales })
}

// ============================================================================
// PTX Emission Helpers
// ============================================================================

/// Emit exact FP32 decoupled AdamW step for a single element already in registers:
/// updates `m_reg`, `v_reg`, and computes `w_reg = w_old * wd_scale - lr * m_hat / (sqrt(v_hat) + eps)`.
///
/// Uses `ld.param.f32` directly so Maxwell/Pascal constant-bank folding keeps register count low.
#[allow(clippy::too_many_arguments)]
fn emit_adamw_scalar_math(
    out: &mut String,
    w_reg: &str,
    g_reg: &str,
    m_reg: &str,
    v_reg: &str,
    ft0: &str,
    ft1: &str,
    fp0: &str,
) {
    // g = grad * grad_scale
    writeln!(out, "    ld.param.f32 {fp0}, [p_grad_scale];").unwrap();
    writeln!(out, "    mul.rn.f32 {g_reg}, {g_reg}, {fp0};").unwrap();
    // m_new = beta1 * m + (1 - beta1) * g
    writeln!(out, "    ld.param.f32 {fp0}, [p_one_m_b1];").unwrap();
    writeln!(out, "    mul.rn.f32 {ft0}, {fp0}, {g_reg};").unwrap();
    writeln!(out, "    ld.param.f32 {fp0}, [p_beta1];").unwrap();
    writeln!(out, "    fma.rn.f32 {m_reg}, {fp0}, {m_reg}, {ft0};").unwrap();
    // v_new = beta2 * v + (1 - beta2) * g * g
    writeln!(out, "    mul.rn.f32 {ft0}, {g_reg}, {g_reg};").unwrap();
    writeln!(out, "    ld.param.f32 {fp0}, [p_one_m_b2];").unwrap();
    writeln!(out, "    mul.rn.f32 {ft0}, {fp0}, {ft0};").unwrap();
    writeln!(out, "    ld.param.f32 {fp0}, [p_beta2];").unwrap();
    writeln!(out, "    fma.rn.f32 {v_reg}, {fp0}, {v_reg}, {ft0};").unwrap();
    // delta = lr * (m_new * inv_bc1) / (sqrt(v_new * inv_bc2) + eps)
    writeln!(out, "    ld.param.f32 {fp0}, [p_inv_bc1];").unwrap();
    writeln!(out, "    mul.rn.f32 {ft0}, {m_reg}, {fp0};").unwrap();
    writeln!(out, "    ld.param.f32 {fp0}, [p_lr];").unwrap();
    writeln!(out, "    mul.rn.f32 {ft0}, {fp0}, {ft0};").unwrap();
    writeln!(out, "    ld.param.f32 {fp0}, [p_inv_bc2];").unwrap();
    writeln!(out, "    mul.rn.f32 {ft1}, {v_reg}, {fp0};").unwrap();
    writeln!(out, "    sqrt.rn.f32 {ft1}, {ft1};").unwrap();
    writeln!(out, "    ld.param.f32 {fp0}, [p_eps];").unwrap();
    writeln!(out, "    add.rn.f32 {ft1}, {ft1}, {fp0};").unwrap();
    writeln!(out, "    div.rn.f32 {ft0}, {ft0}, {ft1};").unwrap();
    // w_new = w * wd_scale - delta
    writeln!(out, "    ld.param.f32 {fp0}, [p_wd_scale];").unwrap();
    writeln!(out, "    mul.rn.f32 {w_reg}, {w_reg}, {fp0};").unwrap();
    writeln!(out, "    sub.rn.f32 {w_reg}, {w_reg}, {ft0};").unwrap();
}

/// Emit unbiased stochastic rounding of `w_reg` into a 4-bit biased nibble `dst_q` in `1..=15`
/// (or `8` when `p_sz` is true, i.e. `s_new == 0.0`).
///
/// Uses a bijective Murmur3 `fmix32` PRNG keyed by `(elem_idx, p_seed_mix)` producing a
/// 24-bit uniform float `u in [0.0, 1.0)`.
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

// ============================================================================
// AdamWF32Kernel PTX Emitter & Wrapper
// ============================================================================

/// Emit PTX `.version 7.8` for single-pass vectorized FP32 decoupled AdamW (`256` threads/block).
pub fn emit_adamw_f32_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(4096);
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {ADAMW_F32_KERNEL_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_w,").unwrap();
    writeln!(out, "    .param .u64 p_grad,").unwrap();
    writeln!(out, "    .param .u64 p_m,").unwrap();
    writeln!(out, "    .param .u64 p_v,").unwrap();
    writeln!(out, "    .param .u32 p_vec4_count,").unwrap();
    writeln!(out, "    .param .u32 p_numel,").unwrap();
    writeln!(out, "    .param .f32 p_beta1,").unwrap();
    writeln!(out, "    .param .f32 p_one_m_b1,").unwrap();
    writeln!(out, "    .param .f32 p_beta2,").unwrap();
    writeln!(out, "    .param .f32 p_one_m_b2,").unwrap();
    writeln!(out, "    .param .f32 p_inv_bc1,").unwrap();
    writeln!(out, "    .param .f32 p_inv_bc2,").unwrap();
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
        "    .reg .f32 %fg0, %fg1, %fg2, %fg3, %fm0, %fm1, %fm2, %fm3, %fv0, %fv1, %fv2, %fv3;"
    )
    .unwrap();
    writeln!(out, "    .reg .f32 %ft0, %ft1, %fp0;").unwrap();

    writeln!(out, "    ld.param.u32 %r_v4, [p_vec4_count];").unwrap();
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_gdim, %nctaid.x;").unwrap();
    writeln!(out, "    mad.lo.u32 %r_idx, %r_bid, {OPTIMIZER_THREADS}, %r_tid;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_stride, %r_gdim, {OPTIMIZER_THREADS};").unwrap();

    // Vectorized v4 grid-stride loop (peak 12 data regs, overlapping w load with sqrt/div)
    writeln!(out, "LOOP_V4:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_idx, %r_v4;").unwrap();
    writeln!(out, "    @%p0 bra TAIL_INIT;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx, 16;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_grad];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_m];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.v4.f32 {{%fm0, %fm1, %fm2, %fm3}}, [%rd_a];").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.v4.f32 {{%fv0, %fv1, %fv2, %fv3}}, [%rd_a];").unwrap();

    // Scale grad and update m, v
    writeln!(out, "    ld.param.f32 %fp0, [p_grad_scale];").unwrap();
    for k in 0..4 {
        writeln!(out, "    mul.rn.f32 %fg{k}, %fg{k}, %fp0;").unwrap();
    }
    writeln!(out, "    ld.param.f32 %fp0, [p_one_m_b1];").unwrap();
    writeln!(out, "    ld.param.f32 %ft1, [p_beta1];").unwrap();
    for k in 0..4 {
        writeln!(out, "    mul.rn.f32 %ft0, %fp0, %fg{k};").unwrap();
        writeln!(out, "    fma.rn.f32 %fm{k}, %ft1, %fm{k}, %ft0;").unwrap();
    }
    writeln!(out, "    ld.param.u64 %rd_base, [p_m];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.v4.f32 [%rd_a], {{%fm0, %fm1, %fm2, %fm3}};").unwrap();

    writeln!(out, "    ld.param.f32 %fp0, [p_one_m_b2];").unwrap();
    writeln!(out, "    ld.param.f32 %ft1, [p_beta2];").unwrap();
    for k in 0..4 {
        writeln!(out, "    mul.rn.f32 %ft0, %fg{k}, %fg{k};").unwrap();
        writeln!(out, "    mul.rn.f32 %ft0, %fp0, %ft0;").unwrap();
        writeln!(out, "    fma.rn.f32 %fv{k}, %ft1, %fv{k}, %ft0;").unwrap();
    }
    writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.v4.f32 [%rd_a], {{%fv0, %fv1, %fv2, %fv3}};").unwrap();

    // Reuse %fg0..%fg3 to issue w load while computing lr * m_hat / (sqrt(v_hat) + eps) into %fm0..%fm3
    writeln!(out, "    ld.param.u64 %rd_base, [p_w];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];").unwrap();

    for k in 0..4 {
        writeln!(out, "    ld.param.f32 %fp0, [p_inv_bc1];").unwrap();
        writeln!(out, "    mul.rn.f32 %ft0, %fm{k}, %fp0;").unwrap();
        writeln!(out, "    ld.param.f32 %fp0, [p_lr];").unwrap();
        writeln!(out, "    mul.rn.f32 %ft0, %fp0, %ft0;").unwrap();
        writeln!(out, "    ld.param.f32 %fp0, [p_inv_bc2];").unwrap();
        writeln!(out, "    mul.rn.f32 %ft1, %fv{k}, %fp0;").unwrap();
        writeln!(out, "    sqrt.rn.f32 %ft1, %ft1;").unwrap();
        writeln!(out, "    ld.param.f32 %fp0, [p_eps];").unwrap();
        writeln!(out, "    add.rn.f32 %ft1, %ft1, %fp0;").unwrap();
        writeln!(out, "    div.rn.f32 %fm{k}, %ft0, %ft1;").unwrap();
    }

    writeln!(out, "    ld.param.f32 %fp0, [p_wd_scale];").unwrap();
    for k in 0..4 {
        writeln!(out, "    mul.rn.f32 %fg{k}, %fg{k}, %fp0;").unwrap();
        writeln!(out, "    sub.rn.f32 %fg{k}, %fg{k}, %fm{k};").unwrap();
    }
    writeln!(out, "    st.global.v4.f32 [%rd_a], {{%fg0, %fg1, %fg2, %fg3}};").unwrap();

    writeln!(out, "    add.u32 %r_idx, %r_idx, %r_stride;").unwrap();
    writeln!(out, "    bra LOOP_V4;").unwrap();

    // Scalar tail (handles numel % 4 != 0, or entire tensor if pointers are not 16B aligned)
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

    writeln!(out, "    ld.param.u64 %rd_base, [p_m];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fm0, [%rd_a];").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fv0, [%rd_a];").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_w];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fg1, [%rd_a];").unwrap();

    emit_adamw_scalar_math(&mut out, "%fg1", "%fg0", "%fm0", "%fv0", "%ft0", "%ft1", "%fp0");

    writeln!(out, "    st.global.f32 [%rd_a], %fg1;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_m];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fm0;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fv0;").unwrap();

    writeln!(out, "    add.u32 %r_idx, %r_idx, %r_stride;").unwrap();
    writeln!(out, "    bra LOOP_TAIL;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled single-pass FP32 decoupled AdamW PTX kernel.
#[derive(Debug, Clone)]
pub struct AdamWF32Kernel {
    kernel: PtxKernel,
    target: TargetArch,
    sm_count: u32,
}

impl AdamWF32Kernel {
    /// Emit PTX and JIT-compile [`AdamWF32Kernel`] for `target`.
    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_adamw_f32_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(ADAMW_F32_KERNEL_NAME)?;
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

    /// Launch single-pass FP32 AdamW update on `stream`.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &AdamWF32LaunchArgs,
    ) -> Result<()> {
        args.params.validate()?;
        let need_bytes = (args.numel as usize).checked_mul(4).ok_or_else(|| {
            CodegenError::InvalidLaunch("AdamWF32LaunchArgs.numel byte size overflow".into())
        })?;
        for (label, slice) in [
            ("w", args.w),
            ("grad", args.grad),
            ("m", args.m),
            ("v", args.v),
        ] {
            if slice.len < need_bytes {
                return Err(CodegenError::InvalidLaunch(format!(
                    "AdamWF32 {label} buffer too small: need {need_bytes} bytes, got {}",
                    slice.len
                )));
            }
        }
        if args.numel == 0 {
            return Ok(());
        }

        let mut w_ptr = arena.device_ptr(args.w)?;
        let mut g_ptr = arena.device_ptr(args.grad)?;
        let mut m_ptr = arena.device_ptr(args.m)?;
        let mut v_ptr = arena.device_ptr(args.v)?;

        let aligned_16 = ((w_ptr | g_ptr | m_ptr | v_ptr) & 0xF) == 0;
        let mut vec4_count = if aligned_16 { args.numel / 4 } else { 0 };
        let mut numel = args.numel;

        let mut beta1 = args.params.beta1;
        let mut one_m_b1 = 1.0 - args.params.beta1;
        let mut beta2 = args.params.beta2;
        let mut one_m_b2 = 1.0 - args.params.beta2;
        let mut inv_bc1 = args.params.inv_bc1();
        let mut inv_bc2 = args.params.inv_bc2();
        let mut lr = args.params.lr;
        let mut eps = args.params.eps;
        let mut wd_scale = 1.0 - args.params.lr * args.params.weight_decay;
        let mut grad_scale = args.params.grad_scale;

        let mut params: [*mut c_void; 16] = [
            &mut w_ptr as *mut u64 as *mut c_void,
            &mut g_ptr as *mut u64 as *mut c_void,
            &mut m_ptr as *mut u64 as *mut c_void,
            &mut v_ptr as *mut u64 as *mut c_void,
            &mut vec4_count as *mut u32 as *mut c_void,
            &mut numel as *mut u32 as *mut c_void,
            &mut beta1 as *mut f32 as *mut c_void,
            &mut one_m_b1 as *mut f32 as *mut c_void,
            &mut beta2 as *mut f32 as *mut c_void,
            &mut one_m_b2 as *mut f32 as *mut c_void,
            &mut inv_bc1 as *mut f32 as *mut c_void,
            &mut inv_bc2 as *mut f32 as *mut c_void,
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
// AdamWQ4StochasticKernel PTX Emitters & Wrapper
// ============================================================================

fn emit_q4_entry_header(out: &mut String, kernel_name: &str, target: TargetArch) {
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    writeln!(out, "    .param .u64 p_wq4,").unwrap();
    writeln!(out, "    .param .u64 p_grad,").unwrap();
    writeln!(out, "    .param .u64 p_m,").unwrap();
    writeln!(out, "    .param .u64 p_v,").unwrap();
    writeln!(out, "    .param .u32 p_numel,").unwrap();
    writeln!(out, "    .param .u32 p_scales_off,").unwrap();
    writeln!(out, "    .param .u32 p_num_blocks,").unwrap();
    writeln!(out, "    .param .u32 p_align_flags,").unwrap();
    writeln!(out, "    .param .u32 p_seed_mix,").unwrap();
    writeln!(out, "    .param .f32 p_beta1,").unwrap();
    writeln!(out, "    .param .f32 p_one_m_b1,").unwrap();
    writeln!(out, "    .param .f32 p_beta2,").unwrap();
    writeln!(out, "    .param .f32 p_one_m_b2,").unwrap();
    writeln!(out, "    .param .f32 p_inv_bc1,").unwrap();
    writeln!(out, "    .param .f32 p_inv_bc2,").unwrap();
    writeln!(out, "    .param .f32 p_lr,").unwrap();
    writeln!(out, "    .param .f32 p_eps,").unwrap();
    writeln!(out, "    .param .f32 p_wd_scale,").unwrap();
    writeln!(out, "    .param .f32 p_grad_scale").unwrap();
    writeln!(out, ") {{").unwrap();
}

/// Emit specialized zero-SMEM warp-level PTX for `group_size = 32` (half-warp, 16 lanes/group)
/// and `group_size = 64` (full warp, 32 lanes/group), each lane owning `1` packed byte = `2` elems.
fn emit_adamw_q4_g32_g64_ptx(group_size: usize, kernel_name: &str, target: TargetArch) -> String {
    debug_assert!(group_size == 32 || group_size == 64);
    let gs = group_size as u32;
    let bytes_per_grp = gs / 2;
    let grps_per_cta: u32 = if group_size == 32 { 16 } else { 8 };
    let bfly_deltas: &[u32] = if group_size == 32 {
        &[8, 4, 2, 1]
    } else {
        &[16, 8, 4, 2, 1]
    };

    let mut out = String::with_capacity(8192);
    emit_q4_entry_header(&mut out, kernel_name, target);

    writeln!(
        out,
        "    .reg .pred %p_done, %p_grp, %p0, %p1, %p_full, %p_fast, %p_sz, %p_up, %p_pack4, %p_st4, %p_l0;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_gdim, %r_sub, %r_grp, %r_gstride, %r_end, %r_nblk, %r_numel;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_gbase, %r_idx0, %r_idx1, %r_bidx, %r_soff, %r_b, %r_q0, %r_q1, %r_outb, %r_shfl, %r_t0, %r_t1;"
    )
    .unwrap();
    writeln!(out, "    .reg .s32 %s_q;").unwrap();
    writeln!(out, "    .reg .u64 %rd_base, %rd_off, %rd_a;").unwrap();
    writeln!(
        out,
        "    .reg .f32 %fg0, %fg1, %fm0, %fm1, %fv0, %fv1, %fw0, %fw1, %f_sold, %f_max, %f_snew, %f_ssafe, %ft0, %ft1, %fp0;"
    )
    .unwrap();

    writeln!(out, "    ld.param.u32 %r_numel, [p_numel];").unwrap();
    writeln!(out, "    ld.param.u32 %r_nblk, [p_num_blocks];").unwrap();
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

    // Overflow-safe full-group predicate: p_grp && (numel - gbase >= gs)
    writeln!(out, "    sub.u32 %r_t0, %r_numel, %r_gbase;").unwrap();
    writeln!(out, "    setp.ge.u32 %p_full, %r_t0, {gs};").unwrap();
    writeln!(out, "    and.pred %p_full, %p_full, %p_grp;").unwrap();

    // Load old group scale (only if p_grp)
    writeln!(out, "    ld.param.u32 %r_t0, [p_scales_off];").unwrap();
    writeln!(out, "    shl.b32 %r_t1, %r_grp, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_t0, %r_t1;").unwrap();
    writeln!(out, "    mov.f32 %f_sold, 0f00000000;").unwrap();
    writeln!(out, "    @!%p_grp bra SKIP_SCALE_LD;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_soff;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %f_sold, [%rd_a];").unwrap();
    writeln!(out, "SKIP_SCALE_LD:").unwrap();

    writeln!(out, "    mov.f32 %fw0, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %fw1, 0f00000000;").unwrap();

    // Fast coalesced v2.f32 path when both elements in bounds and g/m/v are 8B-aligned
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

    writeln!(out, "    ld.param.u64 %rd_base, [p_m];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.v2.f32 {{%fm0, %fm1}}, [%rd_a];").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.v2.f32 {{%fv0, %fv1}}, [%rd_a];").unwrap();

    // Dequantize both nibbles in registers
    writeln!(out, "    and.b32 %r_t0, %r_b, 15;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %fw0, %r_t0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw0, %fw0, 0f41000000;").unwrap();
    writeln!(out, "    mul.rn.f32 %fw0, %fw0, %f_sold;").unwrap();

    writeln!(out, "    shr.u32 %r_t0, %r_b, 4;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %fw1, %r_t0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw1, %fw1, 0f41000000;").unwrap();
    writeln!(out, "    mul.rn.f32 %fw1, %fw1, %f_sold;").unwrap();

    emit_adamw_scalar_math(&mut out, "%fw0", "%fg0", "%fm0", "%fv0", "%ft0", "%ft1", "%fp0");
    emit_adamw_scalar_math(&mut out, "%fw1", "%fg1", "%fm1", "%fv1", "%ft0", "%ft1", "%fp0");

    writeln!(out, "    ld.param.u64 %rd_base, [p_m];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.v2.f32 [%rd_a], {{%fm0, %fm1}};").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.v2.f32 [%rd_a], {{%fv0, %fv1}};").unwrap();
    writeln!(out, "    bra AFTER_UPDATE;").unwrap();

    // Scalar guarded path (odd tail or unaligned g/m/v)
    writeln!(out, "SCALAR_LOAD:").unwrap();
    writeln!(out, "    @!%p0 bra AFTER_UPDATE;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_bidx;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.u8 %r_b, [%rd_a];").unwrap();

    // Element 0
    writeln!(out, "    and.b32 %r_t0, %r_b, 15;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %fw0, %r_t0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw0, %fw0, 0f41000000;").unwrap();
    writeln!(out, "    mul.rn.f32 %fw0, %fw0, %f_sold;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx0, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_grad];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg0, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_m];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fm0, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fv0, [%rd_a];").unwrap();
    emit_adamw_scalar_math(&mut out, "%fw0", "%fg0", "%fm0", "%fv0", "%ft0", "%ft1", "%fp0");
    writeln!(out, "    ld.param.u64 %rd_base, [p_m];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fm0;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fv0;").unwrap();

    // Element 1 (only if p1)
    writeln!(out, "    @!%p1 bra AFTER_UPDATE;").unwrap();
    writeln!(out, "    shr.u32 %r_t0, %r_b, 4;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %fw1, %r_t0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw1, %fw1, 0f41000000;").unwrap();
    writeln!(out, "    mul.rn.f32 %fw1, %fw1, %f_sold;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx1, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_grad];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg1, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_m];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fm1, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fv1, [%rd_a];").unwrap();
    emit_adamw_scalar_math(&mut out, "%fw1", "%fg1", "%fm1", "%fv1", "%ft0", "%ft1", "%fp0");
    writeln!(out, "    ld.param.u64 %rd_base, [p_m];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fm1;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fv1;").unwrap();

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

    // s_new = max_abs / 7.0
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
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_soff;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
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
/// coalesced `v4.f32` `grad/m/v` + `ld.global.u16` + 1-shuffle coalesced `st.global.u32`).
fn emit_adamw_q4_g128_ptx(kernel_name: &str, target: TargetArch) -> String {
    let mut out = String::with_capacity(12288);
    emit_q4_entry_header(&mut out, kernel_name, target);

    writeln!(
        out,
        "    .reg .pred %p_done, %p_full, %p_fast, %p_k, %p_sz, %p_up, %p_pack, %p_ev, %p_l0;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_gdim, %r_lane, %r_grp, %r_gstride, %r_nblk, %r_numel;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_gbase, %r_idx0, %r_bidx, %r_soff, %r_b16, %r_u16, %r_u32, %r_shfl, %r_t0, %r_t1, %r_idxk;"
    )
    .unwrap();
    writeln!(out, "    .reg .s32 %s_q;").unwrap();
    writeln!(out, "    .reg .u64 %rd_base, %rd_off, %rd_a;").unwrap();
    writeln!(
        out,
        "    .reg .f32 %fg0, %fg1, %fg2, %fg3, %fm0, %fm1, %fm2, %fm3, %fv0, %fv1, %fv2, %fv3;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %f_sold, %f_max, %f_snew, %f_ssafe, %ft0, %ft1, %fp0;"
    )
    .unwrap();

    writeln!(out, "    ld.param.u32 %r_numel, [p_numel];").unwrap();
    writeln!(out, "    ld.param.u32 %r_nblk, [p_num_blocks];").unwrap();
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

    writeln!(out, "    ld.param.u32 %r_t0, [p_scales_off];").unwrap();
    writeln!(out, "    shl.b32 %r_t1, %r_grp, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_t0, %r_t1;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_soff;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %f_sold, [%rd_a];").unwrap();

    // Full-group + 16B g/m/v + 4B wq4 alignment check (warp-uniform!)
    writeln!(out, "    sub.u32 %r_t0, %r_numel, %r_gbase;").unwrap();
    writeln!(out, "    setp.ge.u32 %p_full, %r_t0, 128;").unwrap();
    writeln!(out, "    ld.param.u32 %r_t0, [p_align_flags];").unwrap();
    writeln!(out, "    and.b32 %r_t0, %r_t0, 5;").unwrap(); // bit0 (wq4 4B) & bit2 (gmv 16B)
    writeln!(out, "    setp.eq.u32 %p_fast, %r_t0, 5;").unwrap();
    writeln!(out, "    and.pred %p_fast, %p_fast, %p_full;").unwrap();
    writeln!(out, "    @!%p_fast bra TAIL_PATH;").unwrap();

    // Fast v4 path: update m and v first, compute deltas into %fm0..%fm3, then load u16 nibbles
    // and compute updated weights directly into %fg0..%fg3 (peak live = 12 FP32 data regs!).
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx0, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_grad];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_m];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.v4.f32 {{%fm0, %fm1, %fm2, %fm3}}, [%rd_a];").unwrap();

    writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.v4.f32 {{%fv0, %fv1, %fv2, %fv3}}, [%rd_a];").unwrap();

    writeln!(out, "    ld.param.f32 %fp0, [p_grad_scale];").unwrap();
    for k in 0..4 {
        writeln!(out, "    mul.rn.f32 %fg{k}, %fg{k}, %fp0;").unwrap();
    }
    writeln!(out, "    ld.param.f32 %fp0, [p_one_m_b1];").unwrap();
    writeln!(out, "    ld.param.f32 %ft1, [p_beta1];").unwrap();
    for k in 0..4 {
        writeln!(out, "    mul.rn.f32 %ft0, %fp0, %fg{k};").unwrap();
        writeln!(out, "    fma.rn.f32 %fm{k}, %ft1, %fm{k}, %ft0;").unwrap();
    }
    writeln!(out, "    ld.param.u64 %rd_base, [p_m];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.v4.f32 [%rd_a], {{%fm0, %fm1, %fm2, %fm3}};").unwrap();

    writeln!(out, "    ld.param.f32 %fp0, [p_one_m_b2];").unwrap();
    writeln!(out, "    ld.param.f32 %ft1, [p_beta2];").unwrap();
    for k in 0..4 {
        writeln!(out, "    mul.rn.f32 %ft0, %fg{k}, %fg{k};").unwrap();
        writeln!(out, "    mul.rn.f32 %ft0, %fp0, %ft0;").unwrap();
        writeln!(out, "    fma.rn.f32 %fv{k}, %ft1, %fv{k}, %ft0;").unwrap();
    }
    writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.v4.f32 [%rd_a], {{%fv0, %fv1, %fv2, %fv3}};").unwrap();

    // Load 2 packed nibble bytes (4 nibbles) while computing AdamW deltas into %fm0..%fm3
    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_bidx;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.u16 %r_b16, [%rd_a];").unwrap();

    for k in 0..4 {
        writeln!(out, "    ld.param.f32 %fp0, [p_inv_bc1];").unwrap();
        writeln!(out, "    mul.rn.f32 %ft0, %fm{k}, %fp0;").unwrap();
        writeln!(out, "    ld.param.f32 %fp0, [p_lr];").unwrap();
        writeln!(out, "    mul.rn.f32 %ft0, %fp0, %ft0;").unwrap();
        writeln!(out, "    ld.param.f32 %fp0, [p_inv_bc2];").unwrap();
        writeln!(out, "    mul.rn.f32 %ft1, %fv{k}, %fp0;").unwrap();
        writeln!(out, "    sqrt.rn.f32 %ft1, %ft1;").unwrap();
        writeln!(out, "    ld.param.f32 %fp0, [p_eps];").unwrap();
        writeln!(out, "    add.rn.f32 %ft1, %ft1, %fp0;").unwrap();
        writeln!(out, "    div.rn.f32 %fm{k}, %ft0, %ft1;").unwrap();
    }

    // Dequantize 4 nibbles and store updated weights in %fg0..%fg3
    writeln!(out, "    ld.param.f32 %fp0, [p_wd_scale];").unwrap();
    for k in 0..4 {
        let bit_off = k * 4;
        writeln!(out, "    bfe.u32 %r_t0, %r_b16, {bit_off}, 4;").unwrap();
        writeln!(out, "    cvt.rn.f32.u32 %ft0, %r_t0;").unwrap();
        writeln!(out, "    sub.rn.f32 %ft0, %ft0, 0f41000000;").unwrap();
        writeln!(out, "    mul.rn.f32 %ft0, %ft0, %f_sold;").unwrap();
        writeln!(out, "    mul.rn.f32 %ft0, %ft0, %fp0;").unwrap();
        writeln!(out, "    sub.rn.f32 %fg{k}, %ft0, %fm{k};").unwrap();
    }
    writeln!(out, "    bra REDUCE_MAX;").unwrap();

    // Scalar guarded tail path (partial last group or unaligned buffers)
    writeln!(out, "TAIL_PATH:").unwrap();
    for k in 0..4 {
        writeln!(out, "    mov.f32 %fg{k}, 0f00000000;").unwrap();
    }
    for k in 0..4u32 {
        writeln!(out, "    add.u32 %r_idxk, %r_idx0, {k};").unwrap();
        writeln!(out, "    setp.lt.u32 %p_k, %r_idxk, %r_numel;").unwrap();
        writeln!(out, "    @!%p_k bra TAIL_K{k}_DONE;").unwrap();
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
        writeln!(out, "    cvt.rn.f32.u32 %fg{k}, %r_t1;").unwrap();
        writeln!(out, "    sub.rn.f32 %fg{k}, %fg{k}, 0f41000000;").unwrap();
        writeln!(out, "    mul.rn.f32 %fg{k}, %fg{k}, %f_sold;").unwrap();

        writeln!(out, "    mul.wide.u32 %rd_off, %r_idxk, 4;").unwrap();
        writeln!(out, "    ld.param.u64 %rd_base, [p_grad];").unwrap();
        writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
        writeln!(out, "    ld.global.nc.f32 %fm0, [%rd_a];").unwrap();
        writeln!(out, "    ld.param.u64 %rd_base, [p_m];").unwrap();
        writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
        writeln!(out, "    ld.global.f32 %fm1, [%rd_a];").unwrap();
        writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
        writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
        writeln!(out, "    ld.global.f32 %fv0, [%rd_a];").unwrap();

        emit_adamw_scalar_math(
            &mut out,
            &format!("%fg{k}"),
            "%fm0",
            "%fm1",
            "%fv0",
            "%ft0",
            "%ft1",
            "%fp0",
        );

        writeln!(out, "    ld.param.u64 %rd_base, [p_m];").unwrap();
        writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
        writeln!(out, "    st.global.f32 [%rd_a], %fm1;").unwrap();
        writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
        writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
        writeln!(out, "    st.global.f32 [%rd_a], %fv0;").unwrap();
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
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_soff;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %f_snew;").unwrap();

    writeln!(out, "NEXT_GRP:").unwrap();
    writeln!(out, "    add.u32 %r_grp, %r_grp, %r_gstride;").unwrap();
    writeln!(out, "    bra GRP_LOOP;").unwrap();
    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Emit general zero-VRAM-materialization, zero-SMEM PTX fallback for any even `group_size >= 2`.
///
/// - For `group_size < 32`: 1 thread per group (`256` groups/CTA).
/// - For `group_size >= 32`: 1 warp per group (`8` groups/CTA) with 5-step `shfl.sync.bfly.b32`.
///
/// Pass 1 updates `m`, `v` in-place and reduces `max_abs` without touching `w_q4`.
/// Pass 2 recomputes bit-identical `w_new` from unchanged `w_q4` + freshly-updated `m, v` (hot in
/// L1), applies unbiased stochastic rounding, and writes packed nibble bytes + new scale.
fn emit_adamw_q4_general_ptx(group_size: usize, kernel_name: &str, target: TargetArch) -> String {
    let gs = group_size as u32;
    let use_warp = group_size >= 32;
    let mut out = String::with_capacity(8192);
    emit_q4_entry_header(&mut out, kernel_name, target);

    writeln!(out, "    .reg .pred %p_done, %p_loop, %p1, %p_sz, %p_up, %p_l0;").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_gdim, %r_grp, %r_gstride, %r_nblk, %r_numel;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_gbase, %r_end, %r_npairs, %r_p, %r_idx0, %r_idx1, %r_bidx, %r_soff;"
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
    writeln!(out, "    .reg .u64 %rd_base, %rd_off, %rd_a;").unwrap();
    writeln!(
        out,
        "    .reg .f32 %fg, %fm, %fv, %fw, %f_sold, %f_max, %f_snew, %f_ssafe, %ft0, %ft1, %fp0;"
    )
    .unwrap();

    writeln!(out, "    ld.param.u32 %r_numel, [p_numel];").unwrap();
    writeln!(out, "    ld.param.u32 %r_nblk, [p_num_blocks];").unwrap();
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

    writeln!(out, "    ld.param.u32 %r_t0, [p_scales_off];").unwrap();
    writeln!(out, "    shl.b32 %r_t1, %r_grp, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_t0, %r_t1;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_soff;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %f_sold, [%rd_a];").unwrap();

    // Pass 1: update m/v and reduce max_abs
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
    writeln!(out, "    and.b32 %r_t0, %r_b, 15;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %fw, %r_t0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw, %fw, 0f41000000;").unwrap();
    writeln!(out, "    mul.rn.f32 %fw, %fw, %f_sold;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx0, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_grad];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_m];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fm, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fv, [%rd_a];").unwrap();
    emit_adamw_scalar_math(&mut out, "%fw", "%fg", "%fm", "%fv", "%ft0", "%ft1", "%fp0");
    writeln!(out, "    ld.param.u64 %rd_base, [p_m];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fm;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fv;").unwrap();
    writeln!(out, "    abs.f32 %ft0, %fw;").unwrap();
    writeln!(out, "    max.f32 %f_max, %f_max, %ft0;").unwrap();

    // Element 1 if idx1 < end
    writeln!(out, "    setp.lt.u32 %p1, %r_idx1, %r_end;").unwrap();
    writeln!(out, "    @!%p1 bra PASS1_NEXT;").unwrap();
    writeln!(out, "    shr.u32 %r_t0, %r_b, 4;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %fw, %r_t0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw, %fw, 0f41000000;").unwrap();
    writeln!(out, "    mul.rn.f32 %fw, %fw, %f_sold;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx1, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_grad];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_m];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fm, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fv, [%rd_a];").unwrap();
    emit_adamw_scalar_math(&mut out, "%fw", "%fg", "%fm", "%fv", "%ft0", "%ft1", "%fp0");
    writeln!(out, "    ld.param.u64 %rd_base, [p_m];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fm;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fv;").unwrap();
    writeln!(out, "    abs.f32 %ft0, %fw;").unwrap();
    writeln!(out, "    max.f32 %f_max, %f_max, %ft0;").unwrap();

    writeln!(out, "PASS1_NEXT:").unwrap();
    let step = if use_warp { 32 } else { 1 };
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

    // Pass 2: recompute bit-exact w_new from unchanged w_q4 + updated (m, v), stochastic round & store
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
    writeln!(out, "    and.b32 %r_t0, %r_b, 15;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %fw, %r_t0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw, %fw, 0f41000000;").unwrap();
    writeln!(out, "    mul.rn.f32 %fw, %fw, %f_sold;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx0, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_m];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fm, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fv, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_inv_bc1];").unwrap();
    writeln!(out, "    mul.rn.f32 %ft0, %fm, %fp0;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_lr];").unwrap();
    writeln!(out, "    mul.rn.f32 %ft0, %fp0, %ft0;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_inv_bc2];").unwrap();
    writeln!(out, "    mul.rn.f32 %ft1, %fv, %fp0;").unwrap();
    writeln!(out, "    sqrt.rn.f32 %ft1, %ft1;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_eps];").unwrap();
    writeln!(out, "    add.rn.f32 %ft1, %ft1, %fp0;").unwrap();
    writeln!(out, "    div.rn.f32 %ft0, %ft0, %ft1;").unwrap();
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
    writeln!(out, "    shr.u32 %r_t0, %r_b, 4;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %fw, %r_t0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw, %fw, 0f41000000;").unwrap();
    writeln!(out, "    mul.rn.f32 %fw, %fw, %f_sold;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx1, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_m];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fm, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_v];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fv, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_inv_bc1];").unwrap();
    writeln!(out, "    mul.rn.f32 %ft0, %fm, %fp0;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_lr];").unwrap();
    writeln!(out, "    mul.rn.f32 %ft0, %fp0, %ft0;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_inv_bc2];").unwrap();
    writeln!(out, "    mul.rn.f32 %ft1, %fv, %fp0;").unwrap();
    writeln!(out, "    sqrt.rn.f32 %ft1, %ft1;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_eps];").unwrap();
    writeln!(out, "    add.rn.f32 %ft1, %ft1, %fp0;").unwrap();
    writeln!(out, "    div.rn.f32 %ft0, %ft0, %ft1;").unwrap();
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
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_soff;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %f_snew;").unwrap();

    writeln!(out, "NEXT_GRP:").unwrap();
    writeln!(out, "    add.u32 %r_grp, %r_grp, %r_gstride;").unwrap();
    writeln!(out, "    bra GRP_LOOP;").unwrap();
    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Emit PTX `.version 7.8` for [`AdamWQ4StochasticKernel`].
pub fn emit_adamw_q4_stochastic_ptx(config: AdamWQ4Config) -> Result<String> {
    config.validate()?;
    let name = config.kernel_name();
    let ptx = match config.group_size {
        32 | 64 => emit_adamw_q4_g32_g64_ptx(config.group_size, &name, config.arch),
        128 => emit_adamw_q4_g128_ptx(&name, config.arch),
        g => emit_adamw_q4_general_ptx(g, &name, config.arch),
    };
    Ok(ptx)
}

/// Compiled single-pass fused AdamW + unbiased 4-bit stochastic rounding kernel operating
/// directly in-place on canonical planar `Q4Block` weight buffers.
#[derive(Debug, Clone)]
pub struct AdamWQ4StochasticKernel {
    kernel: PtxKernel,
    config: AdamWQ4Config,
    sm_count: u32,
}

impl AdamWQ4StochasticKernel {
    /// Validate `config`, emit PTX, and JIT-compile [`AdamWQ4StochasticKernel`].
    pub fn compile(ctx: &DeviceContext, config: AdamWQ4Config) -> Result<Self> {
        let ptx = emit_adamw_q4_stochastic_ptx(config)?;
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(&config.kernel_name())?;
        let sm_count = ctx.props().sm_count.max(1) as u32;
        Ok(Self {
            kernel,
            config,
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

    /// Launch fused in-place AdamW + Q4 stochastic rounding update on `stream`.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &AdamWQ4LaunchArgs,
    ) -> Result<()> {
        args.params.validate()?;
        let numel_usize = args.numel as usize;
        let layout = q4_layout(numel_usize, self.config.group_size)?;
        let f32_bytes = numel_usize.checked_mul(4).ok_or_else(|| {
            CodegenError::InvalidLaunch("AdamWQ4LaunchArgs.numel byte size overflow".into())
        })?;

        if args.w_q4.len < layout.total_bytes {
            return Err(CodegenError::InvalidLaunch(format!(
                "AdamWQ4 w_q4 buffer too small: need {} bytes (scales_offset={}), got {}",
                layout.total_bytes,
                layout.scales_offset,
                args.w_q4.len
            )));
        }
        for (label, slice) in [("grad", args.grad), ("m", args.m), ("v", args.v)] {
            if slice.len < f32_bytes {
                return Err(CodegenError::InvalidLaunch(format!(
                    "AdamWQ4 {label} buffer too small: need {f32_bytes} bytes, got {}",
                    slice.len
                )));
            }
        }
        if args.numel == 0 {
            return Ok(());
        }

        let mut scales_off = u32::try_from(layout.scales_offset).map_err(|_| {
            CodegenError::InvalidLaunch("Q4 scales_offset exceeds u32".into())
        })?;
        let mut num_blocks = u32::try_from(layout.num_blocks).map_err(|_| {
            CodegenError::InvalidLaunch("Q4 num_blocks exceeds u32".into())
        })?;

        let mut wq4_ptr = arena.device_ptr(args.w_q4)?;
        let mut g_ptr = arena.device_ptr(args.grad)?;
        let mut m_ptr = arena.device_ptr(args.m)?;
        let mut v_ptr = arena.device_ptr(args.v)?;

        let mut align_flags: u32 = 0;
        if (wq4_ptr & 0x3) == 0 {
            align_flags |= 1;
        }
        if ((g_ptr | m_ptr | v_ptr) & 0x7) == 0 {
            align_flags |= 2;
        }
        if ((g_ptr | m_ptr | v_ptr) & 0xF) == 0 {
            align_flags |= 4;
        }

        let mut numel = args.numel;
        let mut seed_mix = args.params.rng_seed.wrapping_mul(SEED_MIX_MUL);
        let mut beta1 = args.params.beta1;
        let mut one_m_b1 = 1.0 - args.params.beta1;
        let mut beta2 = args.params.beta2;
        let mut one_m_b2 = 1.0 - args.params.beta2;
        let mut inv_bc1 = args.params.inv_bc1();
        let mut inv_bc2 = args.params.inv_bc2();
        let mut lr = args.params.lr;
        let mut eps = args.params.eps;
        let mut wd_scale = 1.0 - args.params.lr * args.params.weight_decay;
        let mut grad_scale = args.params.grad_scale;

        let mut params: [*mut c_void; 19] = [
            &mut wq4_ptr as *mut u64 as *mut c_void,
            &mut g_ptr as *mut u64 as *mut c_void,
            &mut m_ptr as *mut u64 as *mut c_void,
            &mut v_ptr as *mut u64 as *mut c_void,
            &mut numel as *mut u32 as *mut c_void,
            &mut scales_off as *mut u32 as *mut c_void,
            &mut num_blocks as *mut u32 as *mut c_void,
            &mut align_flags as *mut u32 as *mut c_void,
            &mut seed_mix as *mut u32 as *mut c_void,
            &mut beta1 as *mut f32 as *mut c_void,
            &mut one_m_b1 as *mut f32 as *mut c_void,
            &mut beta2 as *mut f32 as *mut c_void,
            &mut one_m_b2 as *mut f32 as *mut c_void,
            &mut inv_bc1 as *mut f32 as *mut c_void,
            &mut inv_bc2 as *mut f32 as *mut c_void,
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
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use xla_cpu_ref::{dequantize_q4_bytes, quantize_q4_bytes};

    fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i.wrapping_mul(37).wrapping_add(seed * 101)) % 1009) as f32;
                (x / 504.0 - 1.0) * scale
            })
            .collect()
    }

    fn f32_as_bytes(s: &[f32]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
    }

    fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
        let (chunks, rem) = bytes.as_chunks::<4>();
        assert!(rem.is_empty());
        chunks.iter().map(|&c| f32::from_le_bytes(c)).collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| {
                assert!(x.is_finite() && y.is_finite(), "non-finite value: {x} vs {y}");
                (x - y).abs()
            })
            .fold(0.0f32, f32::max)
    }

    fn extract_q4_scales(bytes: &[u8], numel: usize, group_size: usize) -> Vec<f32> {
        let layout = q4_layout(numel, group_size).unwrap();
        (0..layout.num_blocks)
            .map(|b| {
                let off = layout.scales_offset + b * 4;
                f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
            })
            .collect()
    }

    #[test]
    fn adamw_params_and_config_validation() {
        assert!(AdamWParams::default().validate().is_ok());

        let mut p = AdamWParams {
            step: 0,
            ..Default::default()
        };
        assert!(p.validate().is_err());

        p.step = 1;
        p.beta1 = -0.01;
        assert!(p.validate().is_err());
        p.beta1 = 1.0;
        assert!(p.validate().is_err());
        p.beta1 = 0.0;
        assert!(p.validate().is_ok());

        p.beta2 = 1.0;
        assert!(p.validate().is_err());
        p.beta2 = 0.999;

        p.eps = 0.0;
        assert!(p.validate().is_err());
        p.eps = -1e-8;
        assert!(p.validate().is_err());

        assert!(AdamWQ4Config {
            group_size: 1,
            arch: TargetArch::Sm61
        }
        .validate()
        .is_err());
        assert!(AdamWQ4Config {
            group_size: 3,
            arch: TargetArch::Sm61
        }
        .validate()
        .is_err());
        assert!(AdamWQ4Config {
            group_size: 2,
            arch: TargetArch::Sm61
        }
        .validate()
        .is_ok());
    }

    #[test]
    fn adamw_f32_multi_step_aligned_and_odd_matches_cpu_ref() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");
        let kernel = AdamWF32Kernel::compile(&ctx, TargetArch::Sm61).expect("compile adamw_f32");

        for &numel in &[1usize, 7, 131, 4096, 4099] {
            let mut w_ref = det_f32(numel, 1, 2.0);
            let mut m_ref = det_f32(numel, 2, 0.25);
            let mut v_ref: Vec<f32> = det_f32(numel, 3, 0.5).into_iter().map(|x| x * x).collect();

            arena.reset();
            let w_dev = arena.alloc_aligned(numel * 4).unwrap();
            let g_dev = arena.alloc_aligned(numel * 4).unwrap();
            let m_dev = arena.alloc_aligned(numel * 4).unwrap();
            let v_dev = arena.alloc_aligned(numel * 4).unwrap();
            unsafe {
                arena
                    .copy_htod_async(w_dev, f32_as_bytes(&w_ref), ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_htod_async(m_dev, f32_as_bytes(&m_ref), ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_htod_async(v_dev, f32_as_bytes(&v_ref), ctx.compute_stream())
                    .unwrap();
            }

            for step in 1..=5u32 {
                let grad = det_f32(numel, 10 + step as usize, 1.5);
                let params = AdamWParams {
                    lr: 3e-3,
                    beta1: 0.9,
                    beta2: 0.999,
                    eps: 1e-8,
                    weight_decay: 0.05,
                    step,
                    grad_scale: 0.25,
                    rng_seed: step,
                };
                adamw_f32_cpu_ref(&mut w_ref, &grad, &mut m_ref, &mut v_ref, params).unwrap();

                unsafe {
                    arena
                        .copy_htod_async(g_dev, f32_as_bytes(&grad), ctx.compute_stream())
                        .unwrap();
                }
                let args = AdamWF32LaunchArgs {
                    w: w_dev,
                    grad: g_dev,
                    m: m_dev,
                    v: v_dev,
                    numel: numel as u32,
                    params,
                };
                kernel.launch(&arena, ctx.compute_stream(), &args).unwrap();
            }

            let mut w_out = vec![0u8; numel * 4];
            let mut m_out = vec![0u8; numel * 4];
            let mut v_out = vec![0u8; numel * 4];
            unsafe {
                arena
                    .copy_dtoh_async(&mut w_out, w_dev, ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_dtoh_async(&mut m_out, m_dev, ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_dtoh_async(&mut v_out, v_dev, ctx.compute_stream())
                    .unwrap();
            }
            ctx.compute_stream().synchronize().unwrap();

            let dw = max_abs_diff(&bytes_to_f32_vec(&w_out), &w_ref);
            let dm = max_abs_diff(&bytes_to_f32_vec(&m_out), &m_ref);
            let dv = max_abs_diff(&bytes_to_f32_vec(&v_out), &v_ref);
            assert!(
                dw < 1e-6 && dm < 1e-6 && dv < 1e-6,
                "adamw_f32 numel={numel} mismatch: dw={dw:.3e} dm={dm:.3e} dv={dv:.3e}"
            );
        }
    }

    #[test]
    fn adamw_q4_exact_moments_and_scales_all_group_sizes_and_odd_sizes() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");

        let group_sizes = [32usize, 64, 128, 16, 48, 256];
        let numels = [1usize, 31, 33, 63, 65, 127, 129, 1027];

        for &gs in &group_sizes {
            let kernel = AdamWQ4StochasticKernel::compile(
                &ctx,
                AdamWQ4Config {
                    group_size: gs,
                    arch: TargetArch::Sm61,
                },
            )
            .unwrap_or_else(|e| panic!("compile q4 g={gs} failed: {e}"));

            for &numel in &numels {
                let w_init = det_f32(numel, 3 + gs, 2.0);
                let w_q4_init = quantize_q4_bytes(&w_init, gs).unwrap();
                let grad = det_f32(numel, 17 + numel, 1.2);
                let m_init = det_f32(numel, 23, 0.2);
                let v_init: Vec<f32> = det_f32(numel, 29, 0.4)
                    .into_iter()
                    .map(|x| x * x)
                    .collect();

                let params = AdamWParams {
                    lr: 5e-3,
                    beta1: 0.9,
                    beta2: 0.999,
                    eps: 1e-8,
                    weight_decay: 0.02,
                    step: 3,
                    grad_scale: 0.5,
                    rng_seed: 42 + numel as u32,
                };

                let mut m_ref = m_init.clone();
                let mut v_ref = v_init.clone();
                let expected = adamw_q4_expected_fp32_cpu_ref(
                    &w_q4_init,
                    &grad,
                    &mut m_ref,
                    &mut v_ref,
                    numel,
                    gs,
                    params,
                )
                .unwrap();

                arena.reset();
                let wq4_dev = arena.alloc_aligned(w_q4_init.len()).unwrap();
                let g_dev = arena.alloc_aligned(numel * 4).unwrap();
                let m_dev = arena.alloc_aligned(numel * 4).unwrap();
                let v_dev = arena.alloc_aligned(numel * 4).unwrap();
                unsafe {
                    arena
                        .copy_htod_async(wq4_dev, &w_q4_init, ctx.compute_stream())
                        .unwrap();
                    arena
                        .copy_htod_async(g_dev, f32_as_bytes(&grad), ctx.compute_stream())
                        .unwrap();
                    arena
                        .copy_htod_async(m_dev, f32_as_bytes(&m_init), ctx.compute_stream())
                        .unwrap();
                    arena
                        .copy_htod_async(v_dev, f32_as_bytes(&v_init), ctx.compute_stream())
                        .unwrap();
                }

                let args = AdamWQ4LaunchArgs {
                    w_q4: wq4_dev,
                    grad: g_dev,
                    m: m_dev,
                    v: v_dev,
                    numel: numel as u32,
                    params,
                };
                kernel.launch(&arena, ctx.compute_stream(), &args).unwrap();

                let mut wq4_out = vec![0u8; w_q4_init.len()];
                let mut m_out = vec![0u8; numel * 4];
                let mut v_out = vec![0u8; numel * 4];
                unsafe {
                    arena
                        .copy_dtoh_async(&mut wq4_out, wq4_dev, ctx.compute_stream())
                        .unwrap();
                    arena
                        .copy_dtoh_async(&mut m_out, m_dev, ctx.compute_stream())
                        .unwrap();
                    arena
                        .copy_dtoh_async(&mut v_out, v_dev, ctx.compute_stream())
                        .unwrap();
                }
                ctx.compute_stream().synchronize().unwrap();

                let dm = max_abs_diff(&bytes_to_f32_vec(&m_out), &m_ref);
                let dv = max_abs_diff(&bytes_to_f32_vec(&v_out), &v_ref);
                let got_scales = extract_q4_scales(&wq4_out, numel, gs);
                let ds = max_abs_diff(&got_scales, &expected.scales);
                assert!(
                    dm < 1e-6 && dv < 1e-6 && ds < 1e-6,
                    "adamw_q4 g={gs} numel={numel} mismatch: dm={dm:.3e} dv={dv:.3e} ds={ds:.3e}"
                );

                // Every dequantized weight must be within 1.0 * scale (+1e-5) of exact FP32 target
                let w_deq = dequantize_q4_bytes(&wq4_out, numel, gs).unwrap();
                for (i, (&got, &exp)) in w_deq.iter().zip(expected.w_fp32.iter()).enumerate() {
                    let s = expected.scales[i / gs];
                    assert!(
                        (got - exp).abs() <= s + 1e-5,
                        "adamw_q4 g={gs} numel={numel} i={i}: |{got} - {exp}| > scale={s}"
                    );
                }
            }
        }
    }

    #[test]
    fn adamw_q4_stochastic_unbiasedness_and_sub_lsb_drift() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");

        // Part 1: M = 2000 independent rng_seeds across g = 32, 64, 128 -> verify
        // |mean(dequant(w_q4)) - w_expected_fp32| < 0.015 * scale
        for &gs in &[32usize, 64, 128] {
            let kernel = AdamWQ4StochasticKernel::compile(
                &ctx,
                AdamWQ4Config {
                    group_size: gs,
                    arch: TargetArch::Sm61,
                },
            )
            .unwrap();
            let numel = gs * 2;
            let w_init = det_f32(numel, 5 + gs, 1.4);
            let w_q4_init = quantize_q4_bytes(&w_init, gs).unwrap();
            // Tiny gradients causing sub-LSB updates where deterministic rounding would stall
            let grad = det_f32(numel, 19 + gs, 0.05);
            let m_init = vec![0.0f32; numel];
            let v_init = vec![0.0f32; numel];
            let base_params = AdamWParams {
                lr: 0.02, // ~0.1 * LSB since scale ~ 0.2
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.01,
                step: 1,
                grad_scale: 1.0,
                rng_seed: 0,
            };

            let mut m_ref = m_init.clone();
            let mut v_ref = v_init.clone();
            let expected = adamw_q4_expected_fp32_cpu_ref(
                &w_q4_init,
                &grad,
                &mut m_ref,
                &mut v_ref,
                numel,
                gs,
                base_params,
            )
            .unwrap();

            arena.reset();
            let wq4_dev = arena.alloc_aligned(w_q4_init.len()).unwrap();
            let g_dev = arena.alloc_aligned(numel * 4).unwrap();
            let m_dev = arena.alloc_aligned(numel * 4).unwrap();
            let v_dev = arena.alloc_aligned(numel * 4).unwrap();
            unsafe {
                arena
                    .copy_htod_async(g_dev, f32_as_bytes(&grad), ctx.compute_stream())
                    .unwrap();
            }

            let trials = 2000usize;
            let mut sum = vec![0.0f64; numel];
            let mut wq4_out = vec![0u8; w_q4_init.len()];

            for seed in 0..trials {
                unsafe {
                    arena
                        .copy_htod_async(wq4_dev, &w_q4_init, ctx.compute_stream())
                        .unwrap();
                    arena
                        .copy_htod_async(m_dev, f32_as_bytes(&m_init), ctx.compute_stream())
                        .unwrap();
                    arena
                        .copy_htod_async(v_dev, f32_as_bytes(&v_init), ctx.compute_stream())
                        .unwrap();
                }
                let params = AdamWParams {
                    rng_seed: (seed as u32).wrapping_add(100),
                    ..base_params
                };
                kernel
                    .launch(
                        &arena,
                        ctx.compute_stream(),
                        &AdamWQ4LaunchArgs {
                            w_q4: wq4_dev,
                            grad: g_dev,
                            m: m_dev,
                            v: v_dev,
                            numel: numel as u32,
                            params,
                        },
                    )
                    .unwrap();
                unsafe {
                    arena
                        .copy_dtoh_async(&mut wq4_out, wq4_dev, ctx.compute_stream())
                        .unwrap();
                }
                ctx.compute_stream().synchronize().unwrap();
                let w_deq = dequantize_q4_bytes(&wq4_out, numel, gs).unwrap();
                for i in 0..numel {
                    sum[i] += f64::from(w_deq[i]);
                }
            }

            let mut max_rel_err = 0.0f64;
            let mut sum_rel_err = 0.0f64;
            let mut signed_bias = 0.0f64;
            for (i, &total) in sum.iter().enumerate() {
                let mean = total / (trials as f64);
                let scale = f64::from(expected.scales[i / gs]);
                let diff = mean - f64::from(expected.w_fp32[i]);
                let rel = diff.abs() / scale;
                max_rel_err = max_rel_err.max(rel);
                sum_rel_err += rel;
                signed_bias += diff / scale;
            }
            let mean_rel_err = sum_rel_err / (numel as f64);
            let mean_signed_bias = signed_bias / (numel as f64);
            eprintln!(
                "[STAT] g={gs} M={trials}: mean_|err|/s={mean_rel_err:.5}, signed_bias/s={mean_signed_bias:+.5}, max_|err|/s={max_rel_err:.5}"
            );
            assert!(
                mean_rel_err < 0.015,
                "unbiasedness mean_rel_err failed g={gs}: {mean_rel_err:.5} >= 0.015"
            );
            assert!(
                mean_signed_bias.abs() < 0.005,
                "unbiasedness signed_bias failed g={gs}: {mean_signed_bias:+.5}"
            );
            assert!(
                max_rel_err < 0.045,
                "unbiasedness max_rel_err failed g={gs}: {max_rel_err:.5} >= 0.045"
            );
        }

        // Part 2: Sub-LSB multi-step accumulation over 200 steps!
        // Pin group max at +-7.0 (scale == 1.0, LSB == 1.0), and apply constant tiny update
        // lr = 0.01 (1% of 1 LSB!) across 200 steps on 62 interior weights initialized to 0.0.
        // Deterministic rounding would stay stuck at 0.0 forever; unbiased stochastic rounding
        // must drift smoothly to ~ -2.0 in expectation!
        let gs = 64usize;
        let num_groups = 16usize;
        let numel = gs * num_groups;
        let kernel = AdamWQ4StochasticKernel::compile(
            &ctx,
            AdamWQ4Config {
                group_size: gs,
                arch: TargetArch::Sm61,
            },
        )
        .unwrap();

        let mut w_init = vec![0.0f32; numel];
        let mut grad = vec![1.0f32; numel];
        for g in 0..num_groups {
            // Anchor scale = 1.0 with element 0 of each group at +7.0 and zero grad
            w_init[g * gs] = 7.0;
            grad[g * gs] = 0.0;
        }
        let w_q4_init = quantize_q4_bytes(&w_init, gs).unwrap();
        let zeros = vec![0.0f32; numel];

        arena.reset();
        let wq4_dev = arena.alloc_aligned(w_q4_init.len()).unwrap();
        let g_dev = arena.alloc_aligned(numel * 4).unwrap();
        let m_dev = arena.alloc_aligned(numel * 4).unwrap();
        let v_dev = arena.alloc_aligned(numel * 4).unwrap();
        unsafe {
            arena
                .copy_htod_async(wq4_dev, &w_q4_init, ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(g_dev, f32_as_bytes(&grad), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(m_dev, f32_as_bytes(&zeros), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(v_dev, f32_as_bytes(&zeros), ctx.compute_stream())
                .unwrap();
        }

        let steps = 200u32;
        let lr = 0.01f32; // 0.01 << 0.5 * scale (scale = 1.0)
        for step in 1..=steps {
            let params = AdamWParams {
                lr,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.0,
                step,
                grad_scale: 1.0,
                rng_seed: step.wrapping_mul(17),
            };
            kernel
                .launch(
                    &arena,
                    ctx.compute_stream(),
                    &AdamWQ4LaunchArgs {
                        w_q4: wq4_dev,
                        grad: g_dev,
                        m: m_dev,
                        v: v_dev,
                        numel: numel as u32,
                        params,
                    },
                )
                .unwrap();
        }
        let mut wq4_out = vec![0u8; w_q4_init.len()];
        unsafe {
            arena
                .copy_dtoh_async(&mut wq4_out, wq4_dev, ctx.compute_stream())
                .unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();
        let w_final = dequantize_q4_bytes(&wq4_out, numel, gs).unwrap();

        let mut acc = 0.0f64;
        let mut cnt = 0usize;
        for g in 0..num_groups {
            for j in 1..gs {
                acc += f64::from(w_final[g * gs + j]);
                cnt += 1;
            }
        }
        let avg_w = acc / (cnt as f64);
        let expected_w = -(f64::from(steps) * f64::from(lr)); // -2.0
        assert!(
            (avg_w - expected_w).abs() < 0.15,
            "sub-LSB 200-step drift failed: avg_w={avg_w:.4}, expected={expected_w:.4}"
        );
    }

    #[test]
    fn adamw_q4_zero_block_edge_case_no_nan_or_inf() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut arena = VramArena::new(&ctx, 4 * 1024 * 1024).expect("arena");

        for &gs in &[32usize, 64, 128, 16] {
            let kernel = AdamWQ4StochasticKernel::compile(
                &ctx,
                AdamWQ4Config {
                    group_size: gs,
                    arch: TargetArch::Sm61,
                },
            )
            .unwrap();
            let numel = gs * 2 + 3;
            let zeros = vec![0.0f32; numel];
            let w_q4_init = quantize_q4_bytes(&zeros, gs).unwrap();

            arena.reset();
            let wq4_dev = arena.alloc_aligned(w_q4_init.len()).unwrap();
            let g_dev = arena.alloc_aligned(numel * 4).unwrap();
            let m_dev = arena.alloc_aligned(numel * 4).unwrap();
            let v_dev = arena.alloc_aligned(numel * 4).unwrap();
            unsafe {
                arena
                    .copy_htod_async(wq4_dev, &w_q4_init, ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_htod_async(g_dev, f32_as_bytes(&zeros), ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_htod_async(m_dev, f32_as_bytes(&zeros), ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_htod_async(v_dev, f32_as_bytes(&zeros), ctx.compute_stream())
                    .unwrap();
            }

            kernel
                .launch(
                    &arena,
                    ctx.compute_stream(),
                    &AdamWQ4LaunchArgs {
                        w_q4: wq4_dev,
                        grad: g_dev,
                        m: m_dev,
                        v: v_dev,
                        numel: numel as u32,
                        params: AdamWParams::default(),
                    },
                )
                .unwrap();

            let mut wq4_out = vec![0u8; w_q4_init.len()];
            unsafe {
                arena
                    .copy_dtoh_async(&mut wq4_out, wq4_dev, ctx.compute_stream())
                    .unwrap();
            }
            ctx.compute_stream().synchronize().unwrap();

            let scales = extract_q4_scales(&wq4_out, numel, gs);
            for &s in &scales {
                assert_eq!(s, 0.0, "expected 0.0 scale for zero block (g={gs}), got {s}");
            }
            for i in 0..numel {
                let b = wq4_out[i / 2];
                let q = if i % 2 == 0 { b & 0xF } else { (b >> 4) & 0xF };
                assert_eq!(q, 8, "expected q=8 for zero block (g={gs}, i={i}), got {q}");
            }
            let deq = dequantize_q4_bytes(&wq4_out, numel, gs).unwrap();
            assert!(deq.iter().all(|&x| x == 0.0 && x.is_finite()));
        }
    }

    #[test]
    fn optimizer_oob_canary_guards_f32_and_q4() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut arena = VramArena::new(&ctx, 8 * 1024 * 1024).expect("arena");
        const CANARY_U8: u8 = 0xA5;
        const CANARY_PAD: usize = 64;

        // 1. AdamWF32 OOB canary test on odd numel = 131
        let f32_kernel = AdamWF32Kernel::compile(&ctx, TargetArch::Sm61).unwrap();
        let numel_f32 = 131usize;
        let data_bytes = numel_f32 * 4;
        let total_bytes = data_bytes + CANARY_PAD;

        let mut w_buf = vec![CANARY_U8; total_bytes];
        let mut m_buf = vec![CANARY_U8; total_bytes];
        let mut v_buf = vec![CANARY_U8; total_bytes];
        let w_init = det_f32(numel_f32, 1, 1.0);
        let g_init = det_f32(numel_f32, 2, 1.0);
        let m_init = det_f32(numel_f32, 3, 0.1);
        let v_init: Vec<f32> = det_f32(numel_f32, 4, 0.2)
            .into_iter()
            .map(|x| x * x)
            .collect();
        w_buf[..data_bytes].copy_from_slice(f32_as_bytes(&w_init));
        m_buf[..data_bytes].copy_from_slice(f32_as_bytes(&m_init));
        v_buf[..data_bytes].copy_from_slice(f32_as_bytes(&v_init));

        arena.reset();
        let w_dev = arena.alloc_aligned(total_bytes).unwrap();
        let g_dev = arena.alloc_aligned(data_bytes).unwrap();
        let m_dev = arena.alloc_aligned(total_bytes).unwrap();
        let v_dev = arena.alloc_aligned(total_bytes).unwrap();
        unsafe {
            arena
                .copy_htod_async(w_dev, &w_buf, ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(g_dev, f32_as_bytes(&g_init), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(m_dev, &m_buf, ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(v_dev, &v_buf, ctx.compute_stream())
                .unwrap();
        }
        f32_kernel
            .launch(
                &arena,
                ctx.compute_stream(),
                &AdamWF32LaunchArgs {
                    w: w_dev,
                    grad: g_dev,
                    m: m_dev,
                    v: v_dev,
                    numel: numel_f32 as u32,
                    params: AdamWParams::default(),
                },
            )
            .unwrap();
        let mut w_chk = vec![0u8; total_bytes];
        let mut m_chk = vec![0u8; total_bytes];
        let mut v_chk = vec![0u8; total_bytes];
        unsafe {
            arena
                .copy_dtoh_async(&mut w_chk, w_dev, ctx.compute_stream())
                .unwrap();
            arena
                .copy_dtoh_async(&mut m_chk, m_dev, ctx.compute_stream())
                .unwrap();
            arena
                .copy_dtoh_async(&mut v_chk, v_dev, ctx.compute_stream())
                .unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();
        assert!(w_chk[data_bytes..].iter().all(|&b| b == CANARY_U8));
        assert!(m_chk[data_bytes..].iter().all(|&b| b == CANARY_U8));
        assert!(v_chk[data_bytes..].iter().all(|&b| b == CANARY_U8));

        // 2. AdamWQ4Stochastic OOB canary test across g = 32, 64, 128, 16 with odd numels
        for &(gs, numel) in &[(32usize, 33usize), (64, 65), (128, 129), (16, 19)] {
            let k = AdamWQ4StochasticKernel::compile(
                &ctx,
                AdamWQ4Config {
                    group_size: gs,
                    arch: TargetArch::Sm61,
                },
            )
            .unwrap();
            let layout = q4_layout(numel, gs).unwrap();
            let w_init = det_f32(numel, 5 + gs, 1.5);
            let mut wq4_buf = quantize_q4_bytes(&w_init, gs).unwrap();
            // Fill padding between nibble_bytes and scales_offset with canary too!
            for b in &mut wq4_buf[layout.nibble_bytes..layout.scales_offset] {
                *b = CANARY_U8;
            }
            wq4_buf.resize(layout.total_bytes + CANARY_PAD, CANARY_U8);

            let f32_bytes = numel * 4;
            let f32_total = f32_bytes + CANARY_PAD;
            let g_init = det_f32(numel, 7 + gs, 1.0);
            let mut m_buf = vec![CANARY_U8; f32_total];
            let mut v_buf = vec![CANARY_U8; f32_total];
            let zeros = vec![0.0f32; numel];
            m_buf[..f32_bytes].copy_from_slice(f32_as_bytes(&zeros));
            v_buf[..f32_bytes].copy_from_slice(f32_as_bytes(&zeros));

            arena.reset();
            let wq4_dev = arena.alloc_aligned(wq4_buf.len()).unwrap();
            let g_dev = arena.alloc_aligned(f32_bytes).unwrap();
            let m_dev = arena.alloc_aligned(f32_total).unwrap();
            let v_dev = arena.alloc_aligned(f32_total).unwrap();
            unsafe {
                arena
                    .copy_htod_async(wq4_dev, &wq4_buf, ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_htod_async(g_dev, f32_as_bytes(&g_init), ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_htod_async(m_dev, &m_buf, ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_htod_async(v_dev, &v_buf, ctx.compute_stream())
                    .unwrap();
            }
            k.launch(
                &arena,
                ctx.compute_stream(),
                &AdamWQ4LaunchArgs {
                    w_q4: wq4_dev,
                    grad: g_dev,
                    m: m_dev,
                    v: v_dev,
                    numel: numel as u32,
                    params: AdamWParams::default(),
                },
            )
            .unwrap();

            let mut wq4_chk = vec![0u8; wq4_buf.len()];
            let mut m_chk = vec![0u8; f32_total];
            let mut v_chk = vec![0u8; f32_total];
            unsafe {
                arena
                    .copy_dtoh_async(&mut wq4_chk, wq4_dev, ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_dtoh_async(&mut m_chk, m_dev, ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_dtoh_async(&mut v_chk, v_dev, ctx.compute_stream())
                    .unwrap();
            }
            ctx.compute_stream().synchronize().unwrap();

            assert!(
                wq4_chk[layout.nibble_bytes..layout.scales_offset]
                    .iter()
                    .all(|&b| b == CANARY_U8),
                "g={gs} numel={numel}: OOB write into Q4 alignment gap!"
            );
            assert!(
                wq4_chk[layout.total_bytes..]
                    .iter()
                    .all(|&b| b == CANARY_U8),
                "g={gs} numel={numel}: OOB write past Q4 scales!"
            );
            assert!(
                m_chk[f32_bytes..].iter().all(|&b| b == CANARY_U8),
                "g={gs} numel={numel}: OOB write past m!"
            );
            assert!(
                v_chk[f32_bytes..].iter().all(|&b| b == CANARY_U8),
                "g={gs} numel={numel}: OOB write past v!"
            );
        }
    }

    #[test]
    fn optimizer_jit_stats_sm61_and_sm52_zero_spills_high_occupancy() {
        let ctx = DeviceContext::new(0).expect("CUDA init");

        for arch in [TargetArch::Sm61, TargetArch::Sm52] {
            let k_f32 = AdamWF32Kernel::compile(&ctx, arch)
                .unwrap_or_else(|e| panic!("compile adamw_f32 {arch} failed: {e}"));
            let s = k_f32.jit_stats();
            let regs = s.registers.expect("registers reported");
            let occ = k_f32.occupancy().expect("occupancy");
            eprintln!(
                "[JIT] adamw_f32 ({arch}): regs={regs}, smem={}, spills={}/{}, stack={}, occ={:.1}%",
                s.smem_bytes.unwrap_or(0),
                s.spill_stores_bytes.unwrap_or(0),
                s.spill_loads_bytes.unwrap_or(0),
                s.stack_frame_bytes.unwrap_or(0),
                occ.percent()
            );
            assert_eq!(s.spill_stores_bytes.unwrap_or(0), 0, "adamw_f32 {arch} spilled stores");
            assert_eq!(s.spill_loads_bytes.unwrap_or(0), 0, "adamw_f32 {arch} spilled loads");
            assert_eq!(s.stack_frame_bytes.unwrap_or(0), 0, "adamw_f32 {arch} used stack");
            assert!(regs <= 32, "adamw_f32 {arch} regs={regs} > 32");
            assert!(occ.percent() >= 100.0 - 1e-6);

            for &gs in &[32usize, 64, 128, 16, 48] {
                let k_q4 = AdamWQ4StochasticKernel::compile(
                    &ctx,
                    AdamWQ4Config {
                        group_size: gs,
                        arch,
                    },
                )
                .unwrap_or_else(|e| panic!("compile adamw_q4 g={gs} {arch} failed: {e}"));
                let s = k_q4.jit_stats();
                let regs = s.registers.expect("registers reported");
                let occ = k_q4.occupancy().expect("occupancy");
                eprintln!(
                    "[JIT] adamw_q4_g{gs} ({arch}): regs={regs}, smem={}, spills={}/{}, stack={}, occ={:.1}%",
                    s.smem_bytes.unwrap_or(0),
                    s.spill_stores_bytes.unwrap_or(0),
                    s.spill_loads_bytes.unwrap_or(0),
                    s.stack_frame_bytes.unwrap_or(0),
                    occ.percent()
                );
                assert_eq!(
                    s.spill_stores_bytes.unwrap_or(0),
                    0,
                    "adamw_q4_g{gs} {arch} spilled stores"
                );
                assert_eq!(
                    s.spill_loads_bytes.unwrap_or(0),
                    0,
                    "adamw_q4_g{gs} {arch} spilled loads"
                );
                assert_eq!(
                    s.stack_frame_bytes.unwrap_or(0),
                    0,
                    "adamw_q4_g{gs} {arch} used stack"
                );
                assert_eq!(
                    s.smem_bytes.unwrap_or(0),
                    0,
                    "adamw_q4_g{gs} {arch} expected 0 SMEM"
                );
                assert!(
                    regs <= 48,
                    "adamw_q4_g{gs} {arch} regs={regs} > 48"
                );
                assert!(
                    occ.percent() >= 62.5 - 1e-6,
                    "adamw_q4_g{gs} {arch} occ={:.1}% < 62.5%",
                    occ.percent()
                );
            }
        }
    }
}
