//! Roofline-first SIMT FlashAttention-2 Forward & Backward PTX kernels targeting
//! NVIDIA Pascal (`sm_61`, GTX 1080) and Maxwell (`sm_52`).
//!
//! Features:
//! - Head dimensions `D = 64` and `D = 128`
//! - Both `Bhnd` (`[B, H, N, D]`) and zero-transpose `Bnhd` (`[B, N, H, D]`) layouts
//! - MHA and GQA (`num_q_heads % num_kv_heads == 0`) with zero atomics on `dK`/`dV`
//! - Exact causal masking with full future-block skipping (~2x speedup)
//! - Fused in-register RoPE (Forward rotation on `Q`/`K`, exact Inverse RoPE on `dQ`/`dK`) with
//!   Cody-Waite range reduction modulo `2*pi` for high precision up to `N >= 4096`
//! - Half-warp butterfly online softmax (`shfl.sync.bfly.b32`, 0 SMEM / 0 `bar.sync` for softmax)
//! - Strictly `O(B * H_q * N)` VRAM overhead (`L` + `D_vec`, zero `[B, H, N, N]` materialization)
//! - `<= 48 KB` SMEM (2 CTAs/SM), `0` local spills, `0` stack frame bytes on `sm_61` and `sm_52`.

use std::ffi::c_void;
use std::fmt::Write;

use xla_runtime::{BufferSlice, DeviceContext, GpuStream, JitStats, PtxKernel, PtxModule, VramArena};

use crate::arch::{occupancy_from_jit_stats, OccupancyInfo, TargetArch};
use crate::elementwise::f32_hex;
use crate::error::{CodegenError, Result};

/// Threads per block for all FlashAttention kernels (`16 x 16` = 8 warps).
pub const FLASH_ATTN_THREADS: u32 = 256;

/// `log2(e)` in IEEE-754 FP32 (`1.4426950408889634`).
const LOG2E_F32: f32 = std::f32::consts::LOG2_E;
/// `ln(2)` in IEEE-754 FP32 (`0.6931471805599453`).
const LN2_F32: f32 = std::f32::consts::LN_2;
/// `1 / (2 * pi)` in IEEE-754 FP32.
const INV_TWO_PI_F32: f32 = (1.0 / (2.0 * std::f64::consts::PI)) as f32;
/// High exact part of `2 * pi` (`201 / 32 = 6.28125`) for 2-term Cody-Waite range reduction.
const TWO_PI_HI_F32: f32 = 6.28125_f32;
/// Low residual part of `2 * pi` (`2*pi - 6.28125`) for 2-term Cody-Waite range reduction.
const TWO_PI_LO_F32: f32 = (2.0 * std::f64::consts::PI - 6.28125_f64) as f32;

// ============================================================================
// Public Configuration & Launch Types
// ============================================================================

/// Contiguous tensor memory layout for `Q`, `K`, `V`, `O`, `dO`, `dQ`, `dK`, `dV`.
///
/// Note: `lse` (`L`) and `d_vec` (`D`) are ALWAYS `[B, H_q, N]` contiguous regardless of layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlashAttnLayout {
    /// `[B, H, N, D]` contiguous.
    Bhnd,
    /// `[B, N, H, D]` contiguous (zero-transpose layout for Transformer projections).
    Bnhd,
}

impl FlashAttnLayout {
    #[inline]
    const fn tag(self) -> &'static str {
        match self {
            FlashAttnLayout::Bhnd => "bhnd",
            FlashAttnLayout::Bnhd => "bnhd",
        }
    }
}

/// Compile-time configuration for FlashAttention Forward & Backward PTX kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FlashAttnConfig {
    /// Per-head feature dimension (`64` or `128`).
    pub head_dim: u32,
    /// Enable causal masking (`col > row` masked to `-inf`) and future KV block skipping.
    pub causal: bool,
    /// Fuse in-register RoPE rotation on `Q`/`K` (and inverse RoPE on `dQ`/`dK` in backward).
    pub apply_rope: bool,
    /// Tensor layout (`Bhnd` or `Bnhd`).
    pub layout: FlashAttnLayout,
    /// Target PTX architecture (`sm_61` or `sm_52`).
    pub arch: TargetArch,
}

impl FlashAttnConfig {
    /// Validates `head_dim` (`64` or `128`).
    pub fn validate(&self) -> Result<()> {
        match self.head_dim {
            64 | 128 => Ok(()),
            d => Err(CodegenError::InvalidConfig(format!(
                "FlashAttention supports head_dim 64 or 128, got {d}"
            ))),
        }
    }

    /// Forward tile `(Br, Bc)` for this `head_dim`.
    #[inline]
    pub const fn fwd_tile(&self) -> (u32, u32) {
        match self.head_dim {
            64 => (64, 32),
            _ => (32, 32),
        }
    }

    /// Backward tile `(Br, Bc)` for this `head_dim`.
    #[inline]
    pub const fn bwd_tile(&self) -> (u32, u32) {
        match self.head_dim {
            64 => (32, 32),
            _ => (16, 16),
        }
    }

    /// Static shared memory bytes required by the forward kernel.
    #[inline]
    pub const fn fwd_smem_bytes(&self) -> u32 {
        match self.head_dim {
            64 => {
                // Qs[64][68] + Ks[32][68] + Vs[32][68] + Ps[64][36]
                (64 * 68 + 32 * 68 + 32 * 68 + 64 * 36) * 4
            }
            _ => {
                // Qs[32][132] + KVs[32][132] + Ps[32][36]
                (32 * 132 + 32 * 132 + 32 * 36) * 4
            }
        }
    }

    /// Static shared memory bytes required by the backward main kernel.
    #[inline]
    pub const fn bwd_smem_bytes(&self) -> u32 {
        match self.head_dim {
            64 => {
                // Ks[32][68] + Vs[32][68] + Qs[32][68] + dOs[32][68] + Ps[32][36] + dSs[32][36] + Ls[32] + Ds[32]
                (32 * 68 * 4 + 32 * 36 * 2 + 32 * 2) * 4
            }
            _ => {
                // Ks[16][132] + Vs[16][132] + Qs[16][132] + dOs[16][132] + Ps[16][20] + dSs[16][20] + Ls[16] + Ds[16]
                (16 * 132 * 4 + 16 * 20 * 2 + 16 * 2) * 4
            }
        }
    }

    /// Canonical forward kernel entry name.
    pub fn fwd_kernel_name(&self) -> String {
        format!(
            "flash_attn_fwd_d{}_{}_{}_{}_{}",
            self.head_dim,
            if self.causal { "causal" } else { "full" },
            if self.apply_rope { "rope" } else { "norope" },
            self.layout.tag(),
            self.arch.ptx_target()
        )
    }

    /// Canonical backward preprocess (`D_vec = sum(dO * O)`) kernel entry name.
    pub fn bwd_preprocess_kernel_name(&self) -> String {
        format!(
            "flash_attn_bwd_pre_d{}_{}_{}",
            self.head_dim,
            self.layout.tag(),
            self.arch.ptx_target()
        )
    }

    /// Canonical backward main kernel entry name.
    pub fn bwd_kernel_name(&self) -> String {
        format!(
            "flash_attn_bwd_d{}_{}_{}_{}_{}",
            self.head_dim,
            if self.causal { "causal" } else { "full" },
            if self.apply_rope { "rope" } else { "norope" },
            self.layout.tag(),
            self.arch.ptx_target()
        )
    }
}

/// Runtime launch arguments for [`FlashAttnFwdKernel`].
#[derive(Debug, Clone, Copy)]
pub struct FlashAttnFwdLaunchArgs {
    pub q: BufferSlice,
    pub k: BufferSlice,
    pub v: BufferSlice,
    pub o: BufferSlice,
    /// Log-sum-exp output `L` of shape `[B, H_q, N]` F32 contiguous.
    pub lse: BufferSlice,
    pub batch: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub seq_len: u32,
    /// Softmax attention scale (default: `1.0 / (head_dim as f32).sqrt()`).
    pub scale: f32,
    /// RoPE base frequency `theta` (default: `10000.0`).
    pub rope_theta: f32,
    /// Starting sequence position offset for RoPE (default: `0`).
    pub pos_offset: u32,
}

impl FlashAttnFwdLaunchArgs {
    /// Convenience constructor using default `scale = 1 / sqrt(head_dim)`, `rope_theta = 10000.0`,
    /// and `pos_offset = 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        q: BufferSlice,
        k: BufferSlice,
        v: BufferSlice,
        o: BufferSlice,
        lse: BufferSlice,
        batch: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        seq_len: u32,
        head_dim: u32,
    ) -> Self {
        Self {
            q,
            k,
            v,
            o,
            lse,
            batch,
            num_q_heads,
            num_kv_heads,
            seq_len,
            scale: 1.0 / (head_dim as f32).sqrt(),
            rope_theta: 10_000.0,
            pos_offset: 0,
        }
    }
}

/// Runtime launch arguments for [`FlashAttnBwdKernel`].
#[derive(Debug, Clone, Copy)]
pub struct FlashAttnBwdLaunchArgs {
    pub q: BufferSlice,
    pub k: BufferSlice,
    pub v: BufferSlice,
    pub o: BufferSlice,
    pub d_o: BufferSlice,
    /// Saved log-sum-exp `L` from forward pass (`[B, H_q, N]` F32 contiguous).
    pub lse: BufferSlice,
    /// Scratch buffer `D_vec` (`[B, H_q, N]` F32 contiguous, strictly `O(B * H_q * N)`).
    pub d_vec: BufferSlice,
    pub dq: BufferSlice,
    pub dk: BufferSlice,
    pub dv: BufferSlice,
    pub batch: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub seq_len: u32,
    pub scale: f32,
    pub rope_theta: f32,
    pub pos_offset: u32,
}

/// Optional explicit per-token row strides (in `f32` elements) for zero-copy strided
/// [`FlashAttnLayout::Bnhd`] `Q`, `K`, `V` (and `dQ`, `dK`, `dV`) tensors, such as a fused
/// packed QKV projection output `[B, N, D_q + D_k + D_v]`.
///
/// Output `O` and upstream gradient `dO` remain contiguous `[B, N, H_q, D]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FlashAttnQkvStrides {
    /// Row stride in `f32` elements between consecutive tokens in `Q` (and `dQ` in backward).
    pub q_row_stride_elems: u32,
    /// Row stride in `f32` elements between consecutive tokens in `K` (and `dK` in backward).
    pub k_row_stride_elems: u32,
    /// Row stride in `f32` elements between consecutive tokens in `V` (and `dV` in backward).
    pub v_row_stride_elems: u32,
}

impl FlashAttnQkvStrides {
    /// Row strides for a fused packed QKV buffer of shape `[B, N, D_q + 2 * D_kv]`
    /// where `D_q = num_q_heads * head_dim` and `D_kv = num_kv_heads * head_dim`.
    #[inline]
    pub const fn packed_qkv(num_q_heads: u32, num_kv_heads: u32, head_dim: u32) -> Self {
        let total = (num_q_heads + 2 * num_kv_heads) * head_dim;
        Self {
            q_row_stride_elems: total,
            k_row_stride_elems: total,
            v_row_stride_elems: total,
        }
    }
}

/// Splits a fused packed QKV buffer `[B, N, D_q + 2 * D_kv]` into zero-copy `(q, k, v)`
/// [`BufferSlice`] views and matching [`FlashAttnQkvStrides`].
pub fn flash_attn_packed_qkv_views(
    qkv: BufferSlice,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
) -> Result<(BufferSlice, BufferSlice, BufferSlice, FlashAttnQkvStrides)> {
    let d_q_bytes = (num_q_heads as usize)
        .checked_mul(head_dim as usize)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| CodegenError::InvalidLaunch("packed QKV D_q overflow".into()))?;
    let d_kv_bytes = (num_kv_heads as usize)
        .checked_mul(head_dim as usize)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| CodegenError::InvalidLaunch("packed QKV D_kv overflow".into()))?;
    let v_off = d_q_bytes
        .checked_add(d_kv_bytes)
        .ok_or_else(|| CodegenError::InvalidLaunch("packed QKV offset overflow".into()))?;
    if qkv.len < v_off + d_kv_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "packed QKV buffer too small: {} bytes, need >= {}",
            qkv.len,
            v_off + d_kv_bytes
        )));
    }
    let q = qkv;
    let k = qkv.subslice(d_q_bytes, qkv.len - d_q_bytes)?;
    let v = qkv.subslice(v_off, qkv.len - v_off)?;
    let strides = FlashAttnQkvStrides::packed_qkv(num_q_heads, num_kv_heads, head_dim);
    Ok((q, k, v, strides))
}

/// Byte size of the `L` (log-sum-exp) buffer: strictly `O(B * H_q * N)` (`B * H_q * N * 4`).
#[inline]
pub fn flash_attn_lse_bytes(batch: u32, num_q_heads: u32, seq_len: u32) -> usize {
    (batch as usize)
        .saturating_mul(num_q_heads as usize)
        .saturating_mul(seq_len as usize)
        .saturating_mul(4)
}

/// Byte size of the backward scratch `D_vec` workspace: strictly `O(B * H_q * N)` (`B * H_q * N * 4`).
#[inline]
pub fn flash_attn_workspace_bytes(batch: u32, num_q_heads: u32, seq_len: u32) -> usize {
    flash_attn_lse_bytes(batch, num_q_heads, seq_len)
}

// ============================================================================
// Shared PTX Emission Helpers
// ============================================================================

/// Emits 64-bit byte-offset calculation for the `(b, h)` head base pointer and 32-bit row byte stride.
///
/// Uses scratch registers `%r_hidx`, `%rd_tmp0`, `%rd_tmp1`.
#[allow(clippy::too_many_arguments)]
fn emit_head_base_and_stride(
    out: &mut String,
    layout: FlashAttnLayout,
    head_dim: u32,
    b_reg: &str,
    h_reg: &str,
    num_heads_reg: &str,
    seq_len_reg: &str,
    out_off_rd: &str,
    out_row_stride_r: &str,
) {
    let d_shift = if head_dim == 64 { 8u32 } else { 9u32 }; // 64*4=256 (<<8), 128*4=512 (<<9)
    match layout {
        FlashAttnLayout::Bhnd => {
            writeln!(out, "    mad.lo.u32 %r_hidx, {b_reg}, {num_heads_reg}, {h_reg};").unwrap();
            writeln!(out, "    mul.wide.u32 {out_off_rd}, %r_hidx, {seq_len_reg};").unwrap();
            writeln!(out, "    shl.b64 {out_off_rd}, {out_off_rd}, {d_shift};").unwrap();
            writeln!(out, "    mov.u32 {out_row_stride_r}, {};", head_dim * 4).unwrap();
        }
        FlashAttnLayout::Bnhd => {
            writeln!(out, "    mul.wide.u32 %rd_tmp0, {b_reg}, {seq_len_reg};").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_tmp1, {num_heads_reg};").unwrap();
            writeln!(out, "    mul.lo.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_tmp1, {h_reg};").unwrap();
            writeln!(out, "    add.u64 {out_off_rd}, %rd_tmp0, %rd_tmp1;").unwrap();
            writeln!(out, "    shl.b64 {out_off_rd}, {out_off_rd}, {d_shift};").unwrap();
            writeln!(out, "    shl.b32 {out_row_stride_r}, {num_heads_reg}, {d_shift};").unwrap();
        }
    }
}

/// Emits 64-bit byte-offset calculation for `(b, h)` in `Bnhd` layout with an explicit 32-bit
/// per-token byte stride `row_stride_r`.
///
/// Uses scratch registers `%rd_tmp0`, `%rd_tmp1`.
#[allow(clippy::too_many_arguments)]
fn emit_bnhd_head_base_with_stride(
    out: &mut String,
    head_dim: u32,
    b_reg: &str,
    h_reg: &str,
    seq_len_reg: &str,
    row_stride_r: &str,
    out_off_rd: &str,
) {
    let d_shift = if head_dim == 64 { 8u32 } else { 9u32 };
    writeln!(out, "    mul.wide.u32 %rd_tmp0, {b_reg}, {seq_len_reg};").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, {row_stride_r};").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, {h_reg};").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp1, %rd_tmp1, {d_shift};").unwrap();
    writeln!(out, "    add.u64 {out_off_rd}, %rd_tmp0, %rd_tmp1;").unwrap();
}

/// Emits in-register RoPE rotation (forward or inverse) on pair `(x0, x1)` using precomputed `freq_reg`
/// and float position `pos_f_reg`.
///
/// Uses scratch regs `%f_ang`, `%f_t`, `%f_nt`, `%f_sin`, `%f_cos`, `%f_r0`, `%f_r1`, `%f_nsin`.
fn emit_rope_pair(
    out: &mut String,
    x0: &str,
    x1: &str,
    pos_f_reg: &str,
    freq_reg: &str,
    inverse: bool,
) {
    let inv_2pi = f32_hex(INV_TWO_PI_F32);
    let two_pi_hi = f32_hex(TWO_PI_HI_F32);
    let two_pi_lo = f32_hex(TWO_PI_LO_F32);

    writeln!(out, "    mul.rn.f32 %f_ang, {pos_f_reg}, {freq_reg};").unwrap();
    writeln!(out, "    mul.rn.f32 %f_t, %f_ang, {inv_2pi};").unwrap();
    writeln!(out, "    cvt.rni.f32.f32 %f_t, %f_t;").unwrap();
    writeln!(out, "    neg.f32 %f_nt, %f_t;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_ang, %f_nt, {two_pi_hi}, %f_ang;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_ang, %f_nt, {two_pi_lo}, %f_ang;").unwrap();
    writeln!(out, "    sin.approx.f32 %f_sin, %f_ang;").unwrap();
    writeln!(out, "    cos.approx.f32 %f_cos, %f_ang;").unwrap();

    if !inverse {
        // Forward: x0' = x0*cos - x1*sin, x1' = x0*sin + x1*cos
        writeln!(out, "    mul.rn.f32 %f_r0, {x0}, %f_cos;").unwrap();
        writeln!(out, "    neg.f32 %f_nsin, %f_sin;").unwrap();
        writeln!(out, "    fma.rn.f32 %f_r0, {x1}, %f_nsin, %f_r0;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_r1, {x0}, %f_sin;").unwrap();
        writeln!(out, "    fma.rn.f32 {x1}, {x1}, %f_cos, %f_r1;").unwrap();
        writeln!(out, "    mov.f32 {x0}, %f_r0;").unwrap();
    } else {
        // Inverse: dx0 = dx0'*cos + dx1'*sin, dx1 = -dx0'*sin + dx1'*cos
        writeln!(out, "    mul.rn.f32 %f_r0, {x0}, %f_cos;").unwrap();
        writeln!(out, "    fma.rn.f32 %f_r0, {x1}, %f_sin, %f_r0;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_r1, {x1}, %f_cos;").unwrap();
        writeln!(out, "    neg.f32 %f_nsin, %f_sin;").unwrap();
        writeln!(out, "    fma.rn.f32 {x1}, {x0}, %f_nsin, %f_r1;").unwrap();
        writeln!(out, "    mov.f32 {x0}, %f_r0;").unwrap();
    }
}

/// Emits loading a `[rows x D]` tile from global memory into shared memory (`st.shared.v4.f32`),
/// optionally applying forward RoPE in registers and zeroing OOB rows (`row >= seq_len`).
#[allow(clippy::too_many_arguments)]
fn emit_load_tile_to_smem(
    out: &mut String,
    base_rd: &str,
    row_stride_r: &str,
    start_row_r: &str,
    smem_off_bytes: u32,
    rows: u32,
    smem_stride_floats: u32,
    d_chunks: u32,
    apply_rope: bool,
    label_prefix: &str,
) {
    let iters = rows / 16;
    let smem_row_bytes = smem_stride_floats * 4;
    for it in 0..iters {
        let row_add = it * 16;
        if row_add == 0 {
            writeln!(out, "    mov.u32 %r_lr, %r_ty;").unwrap();
        } else {
            writeln!(out, "    add.u32 %r_lr, %r_ty, {row_add};").unwrap();
        }
        writeln!(out, "    add.u32 %r_gr, {start_row_r}, %r_lr;").unwrap();
        writeln!(out, "    mad.lo.u32 %r_soff, %r_lr, {smem_row_bytes}, %r_smem;").unwrap();
        if smem_off_bytes > 0 {
            writeln!(out, "    add.u32 %r_soff, %r_soff, {smem_off_bytes};").unwrap();
        }
        writeln!(out, "    add.u32 %r_soff, %r_soff, %r_tx16;").unwrap();

        writeln!(out, "    setp.lt.u32 %p_in, %r_gr, %r_seq_len;").unwrap();
        writeln!(out, "    @!%p_in bra {label_prefix}_Z_{it};").unwrap();

        writeln!(out, "    mad.wide.u32 %rd_addr, %r_gr, {row_stride_r}, {base_rd};").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tx16;").unwrap();
        if apply_rope {
            writeln!(out, "    add.u32 %r_pos, %r_gr, %r_pos_off;").unwrap();
            writeln!(out, "    cvt.rn.f32.u32 %f_pos, %r_pos;").unwrap();
        }
        for c in 0..d_chunks {
            let chunk_off = c * 256;
            if chunk_off == 0 {
                writeln!(
                    out,
                    "    ld.global.nc.v4.f32 {{%f_ld0, %f_ld1, %f_ld2, %f_ld3}}, [%rd_addr];"
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "    ld.global.nc.v4.f32 {{%f_ld0, %f_ld1, %f_ld2, %f_ld3}}, [%rd_addr+{chunk_off}];"
                )
                .unwrap();
            }
            if apply_rope {
                emit_rope_pair(
                    out,
                    "%f_ld0",
                    "%f_ld1",
                    "%f_pos",
                    &format!("%f_freq_{c}_0"),
                    false,
                );
                emit_rope_pair(
                    out,
                    "%f_ld2",
                    "%f_ld3",
                    "%f_pos",
                    &format!("%f_freq_{c}_1"),
                    false,
                );
            }
            if chunk_off == 0 {
                writeln!(
                    out,
                    "    st.shared.v4.f32 [%r_soff], {{%f_ld0, %f_ld1, %f_ld2, %f_ld3}};"
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "    st.shared.v4.f32 [%r_soff+{chunk_off}], {{%f_ld0, %f_ld1, %f_ld2, %f_ld3}};"
                )
                .unwrap();
            }
        }
        writeln!(out, "    bra {label_prefix}_DONE_{it};").unwrap();
        writeln!(out, "{label_prefix}_Z_{it}:").unwrap();
        writeln!(out, "    mov.f32 %f_ld0, 0f00000000;").unwrap();
        for c in 0..d_chunks {
            let chunk_off = c * 256;
            if chunk_off == 0 {
                writeln!(
                    out,
                    "    st.shared.v4.f32 [%r_soff], {{%f_ld0, %f_ld0, %f_ld0, %f_ld0}};"
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "    st.shared.v4.f32 [%r_soff+{chunk_off}], {{%f_ld0, %f_ld0, %f_ld0, %f_ld0}};"
                )
                .unwrap();
            }
        }
        writeln!(out, "{label_prefix}_DONE_{it}:").unwrap();
    }
}

/// Emits precomputation of RoPE frequencies `freq_{c}_{0,1}` for each `v4` chunk owned by `tx`.
fn emit_precompute_rope_freqs(out: &mut String, d_chunks: u32) {
    for c in 0..d_chunks {
        let base_pair = c * 32;
        writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 1;").unwrap();
        if base_pair > 0 {
            writeln!(out, "    add.u32 %r_tmp0, %r_tmp0, {base_pair};").unwrap();
        }
        writeln!(out, "    cvt.rn.f32.u32 %f_tmp0, %r_tmp0;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_tmp0, %f_tmp0, %f_rope_step;").unwrap();
        writeln!(out, "    ex2.approx.f32 %f_freq_{c}_0, %f_tmp0;").unwrap();

        writeln!(out, "    add.u32 %r_tmp0, %r_tmp0, 1;").unwrap();
        writeln!(out, "    cvt.rn.f32.u32 %f_tmp0, %r_tmp0;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_tmp0, %f_tmp0, %f_rope_step;").unwrap();
        writeln!(out, "    ex2.approx.f32 %f_freq_{c}_1, %f_tmp0;").unwrap();
    }
}

// ============================================================================
// 1. Forward PTX Generator & Kernel
// ============================================================================

/// Emits PTX `.version 7.8` source for the FlashAttention-2 Forward kernel.
pub fn emit_flash_attn_fwd_ptx(config: FlashAttnConfig, kernel_name: &str) -> Result<String> {
    config.validate()?;

    let d = config.head_dim;
    let (br, bc) = config.fwd_tile();
    let mr = br / 16; // 4 for D=64, 2 for D=128
    let mc = bc / 16; // 2 for both D=64 and D=128
    let d_chunks = d / 64; // 1 for D=64, 2 for D=128
    let q_stride = d + 4; // 68 or 132
    let kv_stride = d + 4; // 68 or 132
    let p_stride = bc + 4; // 36
    let q_row_bytes = q_stride * 4;
    let kv_row_bytes = kv_stride * 4;
    let p_row_bytes = p_stride * 4;

    let off_q: u32 = 0;
    let off_k: u32 = br * q_row_bytes;
    let (off_v, off_p, total_smem) = if d == 64 {
        let ov = off_k + bc * kv_row_bytes;
        let op = ov + bc * kv_row_bytes;
        let tot = op + br * p_row_bytes;
        (ov, op, tot)
    } else {
        // Shared KVs buffer for D=128
        let ov = off_k;
        let op = off_k + bc * kv_row_bytes;
        let tot = op + br * p_row_bytes;
        (ov, op, tot)
    };
    debug_assert_eq!(total_smem, config.fwd_smem_bytes());

    let log2e_hex = f32_hex(LOG2E_F32);
    let ln2_hex = f32_hex(LN2_F32);

    let mut out = String::with_capacity(16 * 1024);
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", config.arch.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    writeln!(out, "    .param .u64 p_q,").unwrap();
    writeln!(out, "    .param .u64 p_k,").unwrap();
    writeln!(out, "    .param .u64 p_v,").unwrap();
    writeln!(out, "    .param .u64 p_o,").unwrap();
    writeln!(out, "    .param .u64 p_lse,").unwrap();
    writeln!(out, "    .param .u32 p_num_q_heads,").unwrap();
    writeln!(out, "    .param .u32 p_num_kv_heads,").unwrap();
    writeln!(out, "    .param .u32 p_gqa_ratio,").unwrap();
    writeln!(out, "    .param .u32 p_seq_len,").unwrap();
    writeln!(out, "    .param .f32 p_scale,").unwrap();
    writeln!(out, "    .param .f32 p_rope_step,").unwrap();
    writeln!(out, "    .param .u32 p_pos_offset,").unwrap();
    writeln!(out, "    .param .u32 p_q_rstride_bytes,").unwrap();
    writeln!(out, "    .param .u32 p_k_rstride_bytes,").unwrap();
    writeln!(out, "    .param .u32 p_v_rstride_bytes").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(out, "    .shared .align 16 .b8 smem[{total_smem}];").unwrap();

    // Register declarations
    writeln!(out, "    .reg .pred %p_in, %p_loop, %p_m0, %p_m1, %p_tmp, %p_tx0;").unwrap();
    writeln!(out, "    .reg .u32 %r_tid, %r_ty, %r_tx, %r_tx16, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    .reg .u32 %r_b, %r_hq, %r_hkv, %r_hq_cnt, %r_hkv_cnt, %r_gqa;").unwrap();
    writeln!(out, "    .reg .u32 %r_seq_len, %r_q_start, %r_k_blk, %r_num_k_blks, %r_k_start;").unwrap();
    writeln!(out, "    .reg .u32 %r_q_rstride, %r_kv_rstride, %r_hidx, %r_pos_off, %r_pos;").unwrap();
    writeln!(out, "    .reg .u32 %r_lr, %r_gr, %r_row, %r_col0, %r_col1, %r_k, %r_shfl;").unwrap();
    writeln!(out, "    .reg .u32 %r_q_smem_base, %r_k0_smem_base, %r_k1_smem_base;").unwrap();
    writeln!(out, "    .reg .u32 %r_v_smem_base, %r_p_smem_base, %r_tmp0, %r_tmp1;").unwrap();
    writeln!(out, "    .reg .u64 %rd_q, %rd_k, %rd_v, %rd_o, %rd_lse, %rd_addr;").unwrap();
    writeln!(out, "    .reg .u64 %rd_tx16, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(out, "    .reg .f32 %f_scale, %f_rope_step, %f_pos, %f_tmp0, %f_tmp1;").unwrap();
    writeln!(out, "    .reg .f32 %f_ld0, %f_ld1, %f_ld2, %f_ld3;").unwrap();
    writeln!(out, "    .reg .f32 %f_q0, %f_q1, %f_q2, %f_q3;").unwrap();
    writeln!(out, "    .reg .f32 %f_k0_0, %f_k0_1, %f_k0_2, %f_k0_3;").unwrap();
    writeln!(out, "    .reg .f32 %f_k1_0, %f_k1_1, %f_k1_2, %f_k1_3;").unwrap();
    writeln!(out, "    .reg .f32 %f_v0, %f_v1, %f_v2, %f_v3;").unwrap();
    writeln!(out, "    .reg .f32 %f_p0, %f_p1, %f_mij, %f_mnew, %f_alpha, %f_lij, %f_peer, %f_inv_l;").unwrap();
    if config.apply_rope {
        writeln!(out, "    .reg .f32 %f_ang, %f_t, %f_nt, %f_sin, %f_cos, %f_r0, %f_r1, %f_nsin;").unwrap();
        for c in 0..d_chunks {
            writeln!(out, "    .reg .f32 %f_freq_{c}_0, %f_freq_{c}_1;").unwrap();
        }
    }
    if d == 128 {
        for r in 0..mr {
            writeln!(out, "    .reg .f32 %f_pv{r}_0, %f_pv{r}_1, %f_pv{r}_2, %f_pv{r}_3;").unwrap();
        }
    }
    for r in 0..mr {
        writeln!(out, "    .reg .f32 %f_m_{r}, %f_l_{r};").unwrap();
        writeln!(out, "    .reg .f32 %f_s_{r}_0, %f_s_{r}_1;").unwrap();
        for c in 0..d_chunks {
            writeln!(
                out,
                "    .reg .f32 %f_o_{r}_{c}_0, %f_o_{r}_{c}_1, %f_o_{r}_{c}_2, %f_o_{r}_{c}_3;"
            )
            .unwrap();
        }
    }

    // Load parameters
    writeln!(out, "    ld.param.u64 %rd_q, [p_q];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_k, [p_k];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_v, [p_v];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_o, [p_o];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_lse, [p_lse];").unwrap();
    writeln!(out, "    ld.param.u32 %r_hq_cnt, [p_num_q_heads];").unwrap();
    writeln!(out, "    ld.param.u32 %r_hkv_cnt, [p_num_kv_heads];").unwrap();
    writeln!(out, "    ld.param.u32 %r_gqa, [p_gqa_ratio];").unwrap();
    writeln!(out, "    ld.param.u32 %r_seq_len, [p_seq_len];").unwrap();
    writeln!(out, "    ld.param.f32 %f_scale, [p_scale];").unwrap();
    if config.apply_rope {
        writeln!(out, "    ld.param.f32 %f_rope_step, [p_rope_step];").unwrap();
        writeln!(out, "    ld.param.u32 %r_pos_off, [p_pos_offset];").unwrap();
    }

    // Coordinates
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    shr.u32 %r_ty, %r_tid, 4;").unwrap();
    writeln!(out, "    and.b32 %r_tx, %r_tid, 15;").unwrap();
    writeln!(out, "    shl.b32 %r_tx16, %r_tx, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tx16, %r_tx16;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    writeln!(out, "    mov.u32 %r_tmp0, %ctaid.x;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_q_start, %r_tmp0, {br};").unwrap();
    writeln!(out, "    mov.u32 %r_hq, %ctaid.y;").unwrap();
    writeln!(out, "    mov.u32 %r_b, %ctaid.z;").unwrap();
    writeln!(out, "    div.u32 %r_hkv, %r_hq, %r_gqa;").unwrap();

    // Advance Q/O, K/V, LSE pointers to (b, h)
    let d_shift = if d == 64 { 8u32 } else { 9u32 };
    match config.layout {
        FlashAttnLayout::Bhnd => {
            emit_head_base_and_stride(
                &mut out,
                config.layout,
                d,
                "%r_b",
                "%r_hq",
                "%r_hq_cnt",
                "%r_seq_len",
                "%rd_tmp0",
                "%r_q_rstride",
            );
            writeln!(out, "    add.u64 %rd_q, %rd_q, %rd_tmp0;").unwrap();
            writeln!(out, "    add.u64 %rd_o, %rd_o, %rd_tmp0;").unwrap();

            emit_head_base_and_stride(
                &mut out,
                config.layout,
                d,
                "%r_b",
                "%r_hkv",
                "%r_hkv_cnt",
                "%r_seq_len",
                "%rd_tmp0",
                "%r_kv_rstride",
            );
            writeln!(out, "    add.u64 %rd_k, %rd_k, %rd_tmp0;").unwrap();
            writeln!(out, "    add.u64 %rd_v, %rd_v, %rd_tmp0;").unwrap();
        }
        FlashAttnLayout::Bnhd => {
            writeln!(out, "    ld.param.u32 %r_q_rstride, [p_q_rstride_bytes];").unwrap();
            emit_bnhd_head_base_with_stride(
                &mut out,
                d,
                "%r_b",
                "%r_hq",
                "%r_seq_len",
                "%r_q_rstride",
                "%rd_tmp0",
            );
            writeln!(out, "    add.u64 %rd_q, %rd_q, %rd_tmp0;").unwrap();

            writeln!(out, "    shl.b32 %r_tmp1, %r_hq_cnt, {d_shift};").unwrap();
            emit_bnhd_head_base_with_stride(
                &mut out,
                d,
                "%r_b",
                "%r_hq",
                "%r_seq_len",
                "%r_tmp1",
                "%rd_tmp0",
            );
            writeln!(out, "    add.u64 %rd_o, %rd_o, %rd_tmp0;").unwrap();

            writeln!(out, "    ld.param.u32 %r_kv_rstride, [p_k_rstride_bytes];").unwrap();
            emit_bnhd_head_base_with_stride(
                &mut out,
                d,
                "%r_b",
                "%r_hkv",
                "%r_seq_len",
                "%r_kv_rstride",
                "%rd_tmp0",
            );
            writeln!(out, "    add.u64 %rd_k, %rd_k, %rd_tmp0;").unwrap();

            writeln!(out, "    ld.param.u32 %r_kv_rstride, [p_v_rstride_bytes];").unwrap();
            emit_bnhd_head_base_with_stride(
                &mut out,
                d,
                "%r_b",
                "%r_hkv",
                "%r_seq_len",
                "%r_kv_rstride",
                "%rd_tmp0",
            );
            writeln!(out, "    add.u64 %rd_v, %rd_v, %rd_tmp0;").unwrap();
        }
    }

    writeln!(out, "    mad.lo.u32 %r_hidx, %r_b, %r_hq_cnt, %r_hq;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp0, %r_hidx, %r_seq_len;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp0, %rd_tmp0, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_lse, %rd_lse, %rd_tmp0;").unwrap();

    if config.apply_rope {
        emit_precompute_rope_freqs(&mut out, d_chunks);
    }

    // Load Q tile into Qs
    emit_load_tile_to_smem(
        &mut out,
        "%rd_q",
        "%r_q_rstride",
        "%r_q_start",
        off_q,
        br,
        q_stride,
        d_chunks,
        config.apply_rope,
        "LD_Q",
    );
    // After LD_Q, global Q is dead; reuse %r_q_rstride as contiguous O row byte stride for epilogue.
    if config.layout == FlashAttnLayout::Bnhd {
        writeln!(out, "    shl.b32 %r_q_rstride, %r_hq_cnt, {d_shift};").unwrap();
    }

    // Precompute per-thread SMEM base pointers for matmuls
    // Qs[ty * MR][0]
    writeln!(out, "    mul.lo.u32 %r_tmp0, %r_ty, {};", mr * q_row_bytes).unwrap();
    writeln!(out, "    add.u32 %r_q_smem_base, %r_smem, %r_tmp0;").unwrap();
    if off_q > 0 {
        writeln!(out, "    add.u32 %r_q_smem_base, %r_q_smem_base, {off_q};").unwrap();
    }
    // Ks[tx][0] and Ks[tx + 16][0]
    writeln!(out, "    mul.lo.u32 %r_tmp0, %r_tx, {kv_row_bytes};").unwrap();
    writeln!(out, "    add.u32 %r_k0_smem_base, %r_smem, {off_k};").unwrap();
    writeln!(out, "    add.u32 %r_k0_smem_base, %r_k0_smem_base, %r_tmp0;").unwrap();
    writeln!(
        out,
        "    add.u32 %r_k1_smem_base, %r_k0_smem_base, {};",
        16 * kv_row_bytes
    )
    .unwrap();
    // Vs[0][tx * 4]
    writeln!(out, "    add.u32 %r_v_smem_base, %r_smem, {off_v};").unwrap();
    writeln!(out, "    add.u32 %r_v_smem_base, %r_v_smem_base, %r_tx16;").unwrap();
    // Ps[ty * MR][0]
    writeln!(out, "    mul.lo.u32 %r_tmp0, %r_ty, {};", mr * p_row_bytes).unwrap();
    writeln!(out, "    add.u32 %r_p_smem_base, %r_smem, {off_p};").unwrap();
    writeln!(out, "    add.u32 %r_p_smem_base, %r_p_smem_base, %r_tmp0;").unwrap();

    // Initialize O, m, l
    for r in 0..mr {
        writeln!(out, "    mov.f32 %f_m_{r}, 0fFF800000;").unwrap();
        writeln!(out, "    mov.f32 %f_l_{r}, 0f00000000;").unwrap();
        for c in 0..d_chunks {
            for j in 0..4 {
                writeln!(out, "    mov.f32 %f_o_{r}_{c}_{j}, 0f00000000;").unwrap();
            }
        }
    }

    // Compute number of KV blocks (with causal future-block skip!)
    writeln!(out, "    add.u32 %r_tmp0, %r_seq_len, {};", bc - 1).unwrap();
    writeln!(out, "    div.u32 %r_num_k_blks, %r_tmp0, {bc};").unwrap();
    if config.causal {
        writeln!(out, "    add.u32 %r_tmp0, %r_q_start, {};", br + bc - 1).unwrap();
        writeln!(out, "    div.u32 %r_tmp1, %r_tmp0, {bc};").unwrap();
        writeln!(out, "    min.u32 %r_num_k_blks, %r_num_k_blks, %r_tmp1;").unwrap();
    }

    // Main KV block loop
    writeln!(out, "    mov.u32 %r_k_blk, 0;").unwrap();
    writeln!(out, "K_LOOP:").unwrap();
    writeln!(out, "    setp.lt.u32 %p_loop, %r_k_blk, %r_num_k_blks;").unwrap();
    writeln!(out, "    @!%p_loop bra K_LOOP_END;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_k_start, %r_k_blk, {bc};").unwrap();

    // Load K tile into Ks (with RoPE if enabled)
    if config.layout == FlashAttnLayout::Bnhd {
        writeln!(out, "    ld.param.u32 %r_kv_rstride, [p_k_rstride_bytes];").unwrap();
    }
    emit_load_tile_to_smem(
        &mut out,
        "%rd_k",
        "%r_kv_rstride",
        "%r_k_start",
        off_k,
        bc,
        kv_stride,
        d_chunks,
        config.apply_rope,
        "LD_K",
    );
    // For D=64, Vs is separate so load V right here before the single bar.sync!
    if d == 64 {
        if config.layout == FlashAttnLayout::Bnhd {
            writeln!(out, "    ld.param.u32 %r_kv_rstride, [p_v_rstride_bytes];").unwrap();
        }
        emit_load_tile_to_smem(
            &mut out,
            "%rd_v",
            "%r_kv_rstride",
            "%r_k_start",
            off_v,
            bc,
            kv_stride,
            d_chunks,
            false,
            "LD_V",
        );
    }
    writeln!(out, "    bar.sync 0;").unwrap();

    // 1. S = Q @ K^T (each thread owns MR x 2)
    for r in 0..mr {
        writeln!(out, "    mov.f32 %f_s_{r}_0, 0f00000000;").unwrap();
        writeln!(out, "    mov.f32 %f_s_{r}_1, 0f00000000;").unwrap();
    }
    writeln!(out, "    mov.u32 %r_k, 0;").unwrap();
    writeln!(out, "S_K_LOOP:").unwrap();
    writeln!(out, "    add.u32 %r_tmp0, %r_k0_smem_base, %r_k;").unwrap();
    writeln!(out, "    ld.shared.v4.f32 {{%f_k0_0, %f_k0_1, %f_k0_2, %f_k0_3}}, [%r_tmp0];").unwrap();
    writeln!(out, "    add.u32 %r_tmp1, %r_k1_smem_base, %r_k;").unwrap();
    writeln!(out, "    ld.shared.v4.f32 {{%f_k1_0, %f_k1_1, %f_k1_2, %f_k1_3}}, [%r_tmp1];").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_q_smem_base, %r_k;").unwrap();
    for r in 0..mr {
        let roff = r * q_row_bytes;
        if roff == 0 {
            writeln!(out, "    ld.shared.v4.f32 {{%f_q0, %f_q1, %f_q2, %f_q3}}, [%r_soff];").unwrap();
        } else {
            writeln!(out, "    ld.shared.v4.f32 {{%f_q0, %f_q1, %f_q2, %f_q3}}, [%r_soff+{roff}];").unwrap();
        }
        for u in 0..4 {
            writeln!(out, "    fma.rn.f32 %f_s_{r}_0, %f_q{u}, %f_k0_{u}, %f_s_{r}_0;").unwrap();
            writeln!(out, "    fma.rn.f32 %f_s_{r}_1, %f_q{u}, %f_k1_{u}, %f_s_{r}_1;").unwrap();
        }
    }
    writeln!(out, "    add.u32 %r_k, %r_k, 16;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_tmp, %r_k, {};", d * 4).unwrap();
    writeln!(out, "    @%p_tmp bra S_K_LOOP;").unwrap();

    // 2. Online Softmax + Rescale O + Write Ps (half-warp butterfly, ZERO SMEM / ZERO bar.sync!)
    writeln!(out, "    add.u32 %r_col0, %r_k_start, %r_tx;").unwrap();
    writeln!(out, "    add.u32 %r_col1, %r_col0, 16;").unwrap();
    debug_assert_eq!(mc, 2);

    for r in 0..mr {
        // row = q_start + ty * MR + r
        writeln!(out, "    mad.lo.u32 %r_row, %r_ty, {mr}, %r_q_start;").unwrap();
        if r > 0 {
            writeln!(out, "    add.u32 %r_row, %r_row, {r};").unwrap();
        }
        writeln!(out, "    mul.rn.f32 %f_s_{r}_0, %f_s_{r}_0, %f_scale;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_s_{r}_1, %f_s_{r}_1, %f_scale;").unwrap();

        // Mask OOB (and causal col > row)
        writeln!(out, "    setp.ge.u32 %p_m0, %r_col0, %r_seq_len;").unwrap();
        writeln!(out, "    setp.ge.u32 %p_m1, %r_col1, %r_seq_len;").unwrap();
        if config.causal {
            writeln!(out, "    setp.gt.u32 %p_tmp, %r_col0, %r_row;").unwrap();
            writeln!(out, "    or.pred %p_m0, %p_m0, %p_tmp;").unwrap();
            writeln!(out, "    setp.gt.u32 %p_tmp, %r_col1, %r_row;").unwrap();
            writeln!(out, "    or.pred %p_m1, %p_m1, %p_tmp;").unwrap();
        }
        writeln!(out, "    selp.f32 %f_s_{r}_0, 0fFF800000, %f_s_{r}_0, %p_m0;").unwrap();
        writeln!(out, "    selp.f32 %f_s_{r}_1, 0fFF800000, %f_s_{r}_1, %p_m1;").unwrap();

        // Row max across 16 half-warp threads
        writeln!(out, "    max.f32 %f_mij, %f_s_{r}_0, %f_s_{r}_1;").unwrap();
        for delta in [8u32, 4, 2, 1] {
            writeln!(out, "    mov.b32 %r_shfl, %f_mij;").unwrap();
            writeln!(
                out,
                "    shfl.sync.bfly.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
            )
            .unwrap();
            writeln!(out, "    mov.b32 %f_peer, %r_shfl;").unwrap();
            writeln!(out, "    max.f32 %f_mij, %f_mij, %f_peer;").unwrap();
        }
        writeln!(out, "    max.f32 %f_mnew, %f_m_{r}, %f_mij;").unwrap();

        // NaN-safe alpha = exp(m_old - m_new)
        writeln!(out, "    sub.rn.f32 %f_tmp0, %f_m_{r}, %f_mnew;").unwrap();
        writeln!(out, "    setp.eq.f32 %p_tmp, %f_m_{r}, %f_mnew;").unwrap();
        writeln!(out, "    selp.f32 %f_tmp0, 0f00000000, %f_tmp0, %p_tmp;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_tmp0, %f_tmp0, {log2e_hex};").unwrap();
        writeln!(out, "    ex2.approx.f32 %f_alpha, %f_tmp0;").unwrap();

        // NaN-safe p0 = exp(s0 - m_new), p1 = exp(s1 - m_new)
        writeln!(out, "    sub.rn.f32 %f_tmp0, %f_s_{r}_0, %f_mnew;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_tmp0, %f_tmp0, {log2e_hex};").unwrap();
        writeln!(out, "    ex2.approx.f32 %f_p0, %f_tmp0;").unwrap();
        writeln!(out, "    setp.eq.f32 %p_tmp, %f_s_{r}_0, 0fFF800000;").unwrap();
        writeln!(out, "    selp.f32 %f_p0, 0f00000000, %f_p0, %p_tmp;").unwrap();

        writeln!(out, "    sub.rn.f32 %f_tmp0, %f_s_{r}_1, %f_mnew;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_tmp0, %f_tmp0, {log2e_hex};").unwrap();
        writeln!(out, "    ex2.approx.f32 %f_p1, %f_tmp0;").unwrap();
        writeln!(out, "    setp.eq.f32 %p_tmp, %f_s_{r}_1, 0fFF800000;").unwrap();
        writeln!(out, "    selp.f32 %f_p1, 0f00000000, %f_p1, %p_tmp;").unwrap();

        // Row sum l_ij across 16 half-warp threads
        writeln!(out, "    add.rn.f32 %f_lij, %f_p0, %f_p1;").unwrap();
        for delta in [8u32, 4, 2, 1] {
            writeln!(out, "    mov.b32 %r_shfl, %f_lij;").unwrap();
            writeln!(
                out,
                "    shfl.sync.bfly.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
            )
            .unwrap();
            writeln!(out, "    mov.b32 %f_peer, %r_shfl;").unwrap();
            writeln!(out, "    add.rn.f32 %f_lij, %f_lij, %f_peer;").unwrap();
        }
        writeln!(out, "    fma.rn.f32 %f_l_{r}, %f_l_{r}, %f_alpha, %f_lij;").unwrap();
        writeln!(out, "    mov.f32 %f_m_{r}, %f_mnew;").unwrap();

        // Rescale O accumulators by alpha
        for c in 0..d_chunks {
            for j in 0..4 {
                writeln!(out, "    mul.rn.f32 %f_o_{r}_{c}_{j}, %f_o_{r}_{c}_{j}, %f_alpha;").unwrap();
            }
        }

        // Write p0, p1 into Ps[ty * MR + r][tx] and Ps[ty * MR + r][tx + 16]
        writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 2;").unwrap();
        writeln!(out, "    add.u32 %r_soff, %r_p_smem_base, %r_tmp0;").unwrap();
        let proff = r * p_row_bytes;
        if proff == 0 {
            writeln!(out, "    st.shared.f32 [%r_soff], %f_p0;").unwrap();
            writeln!(out, "    st.shared.f32 [%r_soff+64], %f_p1;").unwrap();
        } else {
            writeln!(out, "    st.shared.f32 [%r_soff+{proff}], %f_p0;").unwrap();
            writeln!(out, "    st.shared.f32 [%r_soff+{}], %f_p1;", proff + 64).unwrap();
        }
    }

    // For D=128, load V into shared KVs after all threads finish reading Ks
    if d == 128 {
        writeln!(out, "    bar.sync 0;").unwrap();
        if config.layout == FlashAttnLayout::Bnhd {
            writeln!(out, "    ld.param.u32 %r_kv_rstride, [p_v_rstride_bytes];").unwrap();
        }
        emit_load_tile_to_smem(
            &mut out,
            "%rd_v",
            "%r_kv_rstride",
            "%r_k_start",
            off_v,
            bc,
            kv_stride,
            d_chunks,
            false,
            "LD_V",
        );
    }
    writeln!(out, "    bar.sync 0;").unwrap();

    // 3. O += P @ V
    if d == 64 {
        // Loop k = 0..BC step 1: 1 v4 load of V + 4 scalar broadcast loads of P (minimal regs!)
        writeln!(out, "    mov.u32 %r_k, 0;").unwrap();
        writeln!(out, "PV_LOOP:").unwrap();
        writeln!(out, "    mad.lo.u32 %r_tmp0, %r_k, {kv_row_bytes}, %r_v_smem_base;").unwrap();
        writeln!(out, "    ld.shared.v4.f32 {{%f_v0, %f_v1, %f_v2, %f_v3}}, [%r_tmp0];").unwrap();
        writeln!(out, "    shl.b32 %r_tmp1, %r_k, 2;").unwrap();
        writeln!(out, "    add.u32 %r_soff, %r_p_smem_base, %r_tmp1;").unwrap();
        for r in 0..mr {
            let proff = r * p_row_bytes;
            if proff == 0 {
                writeln!(out, "    ld.shared.f32 %f_p0, [%r_soff];").unwrap();
            } else {
                writeln!(out, "    ld.shared.f32 %f_p0, [%r_soff+{proff}];").unwrap();
            }
            for j in 0..4 {
                writeln!(out, "    fma.rn.f32 %f_o_{r}_0_{j}, %f_p0, %f_v{j}, %f_o_{r}_0_{j};").unwrap();
            }
        }
        writeln!(out, "    add.u32 %r_k, %r_k, 1;").unwrap();
        writeln!(out, "    setp.lt.u32 %p_tmp, %r_k, {bc};").unwrap();
        writeln!(out, "    @%p_tmp bra PV_LOOP;").unwrap();
    } else {
        // D=128: Loop k = 0..BC step 4, v4 loads for both Ps and Vs
        writeln!(out, "    mov.u32 %r_k, 0;").unwrap();
        writeln!(out, "PV_LOOP:").unwrap();
        writeln!(out, "    shl.b32 %r_tmp1, %r_k, 2;").unwrap();
        writeln!(out, "    add.u32 %r_soff, %r_p_smem_base, %r_tmp1;").unwrap();
        for r in 0..mr {
            let proff = r * p_row_bytes;
            if proff == 0 {
                writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%f_pv{r}_0, %f_pv{r}_1, %f_pv{r}_2, %f_pv{r}_3}}, [%r_soff];"
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%f_pv{r}_0, %f_pv{r}_1, %f_pv{r}_2, %f_pv{r}_3}}, [%r_soff+{proff}];"
                )
                .unwrap();
            }
        }
        writeln!(out, "    mad.lo.u32 %r_tmp0, %r_k, {kv_row_bytes}, %r_v_smem_base;").unwrap();
        for u in 0..4u32 {
            let v_row_off = u * kv_row_bytes;
            for c in 0..d_chunks {
                let total_off = v_row_off + c * 256;
                if total_off == 0 {
                    writeln!(out, "    ld.shared.v4.f32 {{%f_v0, %f_v1, %f_v2, %f_v3}}, [%r_tmp0];").unwrap();
                } else {
                    writeln!(
                        out,
                        "    ld.shared.v4.f32 {{%f_v0, %f_v1, %f_v2, %f_v3}}, [%r_tmp0+{total_off}];"
                    )
                    .unwrap();
                }
                for r in 0..mr {
                    for j in 0..4 {
                        writeln!(
                            out,
                            "    fma.rn.f32 %f_o_{r}_{c}_{j}, %f_pv{r}_{u}, %f_v{j}, %f_o_{r}_{c}_{j};"
                        )
                        .unwrap();
                    }
                }
            }
        }
        writeln!(out, "    add.u32 %r_k, %r_k, 4;").unwrap();
        writeln!(out, "    setp.lt.u32 %p_tmp, %r_k, {bc};").unwrap();
        writeln!(out, "    @%p_tmp bra PV_LOOP;").unwrap();
    }

    writeln!(out, "    bar.sync 0;").unwrap();
    writeln!(out, "    add.u32 %r_k_blk, %r_k_blk, 1;").unwrap();
    writeln!(out, "    bra K_LOOP;").unwrap();
    writeln!(out, "K_LOOP_END:").unwrap();

    // Epilogue: normalize O by l (guarded l == 0 -> 0) and write O & L
    writeln!(out, "    setp.eq.u32 %p_tx0, %r_tx, 0;").unwrap();
    for r in 0..mr {
        writeln!(out, "    mad.lo.u32 %r_row, %r_ty, {mr}, %r_q_start;").unwrap();
        if r > 0 {
            writeln!(out, "    add.u32 %r_row, %r_row, {r};").unwrap();
        }
        writeln!(out, "    setp.lt.u32 %p_in, %r_row, %r_seq_len;").unwrap();
        writeln!(out, "    @!%p_in bra SKIP_OUT_{r};").unwrap();

        // inv_l = (l == 0.0) ? 0.0 : (1.0 / l)
        writeln!(out, "    setp.eq.f32 %p_tmp, %f_l_{r}, 0f00000000;").unwrap();
        writeln!(out, "    div.rn.f32 %f_inv_l, 0f3F800000, %f_l_{r};").unwrap();
        writeln!(out, "    selp.f32 %f_inv_l, 0f00000000, %f_inv_l, %p_tmp;").unwrap();

        writeln!(out, "    mad.wide.u32 %rd_addr, %r_row, %r_q_rstride, %rd_o;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tx16;").unwrap();
        for c in 0..d_chunks {
            for j in 0..4 {
                writeln!(out, "    mul.rn.f32 %f_o_{r}_{c}_{j}, %f_o_{r}_{c}_{j}, %f_inv_l;").unwrap();
            }
            let chunk_off = c * 256;
            if chunk_off == 0 {
                writeln!(
                    out,
                    "    st.global.v4.f32 [%rd_addr], {{%f_o_{r}_{c}_0, %f_o_{r}_{c}_1, %f_o_{r}_{c}_2, %f_o_{r}_{c}_3}};"
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "    st.global.v4.f32 [%rd_addr+{chunk_off}], {{%f_o_{r}_{c}_0, %f_o_{r}_{c}_1, %f_o_{r}_{c}_2, %f_o_{r}_{c}_3}};"
                )
                .unwrap();
            }
        }

        // Write LSE = m + ln(l) from tx == 0
        writeln!(out, "    @!%p_tx0 bra SKIP_OUT_{r};").unwrap();
        writeln!(out, "    lg2.approx.f32 %f_tmp0, %f_l_{r};").unwrap();
        writeln!(out, "    fma.rn.f32 %f_tmp1, %f_tmp0, {ln2_hex}, %f_m_{r};").unwrap();
        writeln!(out, "    selp.f32 %f_tmp1, 0fFF800000, %f_tmp1, %p_tmp;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_addr, %r_row, 4, %rd_lse;").unwrap();
        writeln!(out, "    st.global.f32 [%rd_addr], %f_tmp1;").unwrap();
        writeln!(out, "SKIP_OUT_{r}:").unwrap();
    }

    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    Ok(out)
}

/// Compiled FlashAttention-2 Forward PTX kernel.
#[derive(Debug, Clone)]
pub struct FlashAttnFwdKernel {
    config: FlashAttnConfig,
    ptx: String,
    kernel: PtxKernel,
    smem_bytes: u32,
}

impl FlashAttnFwdKernel {
    /// Generates PTX and JIT-compiles the FlashAttention-2 forward kernel.
    pub fn compile(ctx: &DeviceContext, config: FlashAttnConfig) -> Result<Self> {
        config.validate()?;
        let name = config.fwd_kernel_name();
        let ptx = emit_flash_attn_fwd_ptx(config, &name)?;
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(&name)?;
        let smem_bytes = kernel
            .jit_stats()
            .smem_bytes
            .unwrap_or_else(|| config.fwd_smem_bytes());
        Ok(Self {
            config,
            ptx,
            kernel,
            smem_bytes,
        })
    }

    #[inline]
    pub fn config(&self) -> FlashAttnConfig {
        self.config
    }

    #[inline]
    pub fn ptx(&self) -> &str {
        &self.ptx
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn smem_bytes(&self) -> u32 {
        self.smem_bytes
    }

    /// Theoretical SM occupancy for this compiled kernel on its configured architecture.
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(
            self.config.arch,
            FLASH_ATTN_THREADS,
            self.jit_stats(),
            self.smem_bytes,
        )
    }

    /// Launches the forward kernel asynchronously on `stream` (contiguous `Bhnd` or `Bnhd`).
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &FlashAttnFwdLaunchArgs,
    ) -> Result<()> {
        self.launch_with_strides(arena, stream, args, None)
    }

    /// Launches the forward kernel asynchronously on `stream` with optional explicit per-token
    /// row strides for zero-copy strided [`FlashAttnLayout::Bnhd`] `Q`, `K`, `V` tensors.
    pub fn launch_with_strides(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &FlashAttnFwdLaunchArgs,
        strides: Option<FlashAttnQkvStrides>,
    ) -> Result<()> {
        validate_common_launch(
            self.config,
            args.batch,
            args.num_q_heads,
            args.num_kv_heads,
            args.seq_len,
            args.rope_theta,
        )?;
        let (mut q_rstride_bytes, mut k_rstride_bytes, mut v_rstride_bytes, q_req, k_req, v_req) =
            resolve_qkv_strides_and_bytes(
                self.config,
                args.batch,
                args.num_q_heads,
                args.num_kv_heads,
                args.seq_len,
                strides,
            )?;
        let o_bytes = tensor_bytes(
            args.batch,
            args.num_q_heads,
            args.seq_len,
            self.config.head_dim,
        )?;
        let lse_bytes = flash_attn_lse_bytes(args.batch, args.num_q_heads, args.seq_len);

        check_slice_len("q", args.q, q_req)?;
        check_slice_len("k", args.k, k_req)?;
        check_slice_len("v", args.v, v_req)?;
        check_slice_len("o", args.o, o_bytes)?;
        check_slice_len("lse", args.lse, lse_bytes)?;

        let mut p_q = arena.device_ptr(args.q)?;
        let mut p_k = arena.device_ptr(args.k)?;
        let mut p_v = arena.device_ptr(args.v)?;
        let mut p_o = arena.device_ptr(args.o)?;
        let mut p_lse = arena.device_ptr(args.lse)?;
        check_align16("q", p_q)?;
        check_align16("k", p_k)?;
        check_align16("v", p_v)?;
        check_align16("o", p_o)?;

        let mut num_q_heads = args.num_q_heads;
        let mut num_kv_heads = args.num_kv_heads;
        let mut gqa_ratio = args.num_q_heads / args.num_kv_heads;
        let mut seq_len = args.seq_len;
        let mut scale = args.scale;
        let mut rope_step = compute_rope_step(self.config.head_dim, args.rope_theta);
        let mut pos_offset = args.pos_offset;

        let (br, _bc) = self.config.fwd_tile();
        let grid = [args.seq_len.div_ceil(br), args.num_q_heads, args.batch];
        let block = [FLASH_ATTN_THREADS, 1, 1];

        let mut params: [*mut c_void; 15] = [
            (&mut p_q as *mut u64).cast(),
            (&mut p_k as *mut u64).cast(),
            (&mut p_v as *mut u64).cast(),
            (&mut p_o as *mut u64).cast(),
            (&mut p_lse as *mut u64).cast(),
            (&mut num_q_heads as *mut u32).cast(),
            (&mut num_kv_heads as *mut u32).cast(),
            (&mut gqa_ratio as *mut u32).cast(),
            (&mut seq_len as *mut u32).cast(),
            (&mut scale as *mut f32).cast(),
            (&mut rope_step as *mut f32).cast(),
            (&mut pos_offset as *mut u32).cast(),
            (&mut q_rstride_bytes as *mut u32).cast(),
            (&mut k_rstride_bytes as *mut u32).cast(),
            (&mut v_rstride_bytes as *mut u32).cast(),
        ];

        unsafe {
            self.kernel.launch(stream, grid, block, 0, &mut params)?;
        }
        Ok(())
    }
}

// ============================================================================
// 2. Backward Pass 1 (`preprocess_d`): D_vec[b, h_q, i] = sum_d dO * O
// ============================================================================

/// Emits PTX `.version 7.8` source for the backward `D_vec` preprocess kernel.
///
/// Uses `256` threads = `16` half-warps (16 rows per CTA), `v4` loads, half-warp butterfly
/// reduction, `0` bytes shared memory, and `<= 32` registers.
pub fn emit_flash_attn_bwd_preprocess_ptx(
    config: FlashAttnConfig,
    kernel_name: &str,
) -> Result<String> {
    config.validate()?;
    let d = config.head_dim;
    let d_chunks = d / 64;

    let mut out = String::with_capacity(4096);
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", config.arch.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    writeln!(out, "    .param .u64 p_o,").unwrap();
    writeln!(out, "    .param .u64 p_do,").unwrap();
    writeln!(out, "    .param .u64 p_dvec,").unwrap();
    writeln!(out, "    .param .u32 p_num_q_heads,").unwrap();
    writeln!(out, "    .param .u32 p_seq_len").unwrap();
    writeln!(out, ") {{").unwrap();

    writeln!(out, "    .reg .pred %p_in, %p_tx0;").unwrap();
    writeln!(out, "    .reg .u32 %r_tid, %r_ty, %r_tx, %r_tx16, %r_row, %r_b, %r_hq;").unwrap();
    writeln!(out, "    .reg .u32 %r_hq_cnt, %r_seq_len, %r_rstride, %r_hidx, %r_shfl, %r_tmp0;").unwrap();
    writeln!(out, "    .reg .u64 %rd_o, %rd_do, %rd_dvec, %rd_addr_o, %rd_addr_do, %rd_tx16;").unwrap();
    writeln!(out, "    .reg .u64 %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(out, "    .reg .f32 %f_sum, %f_peer;").unwrap();
    writeln!(out, "    .reg .f32 %f_o0, %f_o1, %f_o2, %f_o3;").unwrap();
    writeln!(out, "    .reg .f32 %f_do0, %f_do1, %f_do2, %f_do3;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_o, [p_o];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_do, [p_do];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_dvec, [p_dvec];").unwrap();
    writeln!(out, "    ld.param.u32 %r_hq_cnt, [p_num_q_heads];").unwrap();
    writeln!(out, "    ld.param.u32 %r_seq_len, [p_seq_len];").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    shr.u32 %r_ty, %r_tid, 4;").unwrap();
    writeln!(out, "    and.b32 %r_tx, %r_tid, 15;").unwrap();
    writeln!(out, "    shl.b32 %r_tx16, %r_tx, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tx16, %r_tx16;").unwrap();

    writeln!(out, "    mov.u32 %r_tmp0, %ctaid.x;").unwrap();
    writeln!(out, "    mad.lo.u32 %r_row, %r_tmp0, 16, %r_ty;").unwrap();
    writeln!(out, "    mov.u32 %r_hq, %ctaid.y;").unwrap();
    writeln!(out, "    mov.u32 %r_b, %ctaid.z;").unwrap();

    emit_head_base_and_stride(
        &mut out,
        config.layout,
        d,
        "%r_b",
        "%r_hq",
        "%r_hq_cnt",
        "%r_seq_len",
        "%rd_tmp0",
        "%r_rstride",
    );
    writeln!(out, "    add.u64 %rd_o, %rd_o, %rd_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_do, %rd_do, %rd_tmp0;").unwrap();

    writeln!(out, "    mov.f32 %f_sum, 0f00000000;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_in, %r_row, %r_seq_len;").unwrap();
    writeln!(out, "    @!%p_in bra DO_SHFL;").unwrap();

    writeln!(out, "    mad.wide.u32 %rd_addr_o, %r_row, %r_rstride, %rd_o;").unwrap();
    writeln!(out, "    add.u64 %rd_addr_o, %rd_addr_o, %rd_tx16;").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_addr_do, %r_row, %r_rstride, %rd_do;").unwrap();
    writeln!(out, "    add.u64 %rd_addr_do, %rd_addr_do, %rd_tx16;").unwrap();

    for c in 0..d_chunks {
        let off = c * 256;
        if off == 0 {
            writeln!(out, "    ld.global.nc.v4.f32 {{%f_o0, %f_o1, %f_o2, %f_o3}}, [%rd_addr_o];").unwrap();
            writeln!(out, "    ld.global.nc.v4.f32 {{%f_do0, %f_do1, %f_do2, %f_do3}}, [%rd_addr_do];").unwrap();
        } else {
            writeln!(out, "    ld.global.nc.v4.f32 {{%f_o0, %f_o1, %f_o2, %f_o3}}, [%rd_addr_o+{off}];").unwrap();
            writeln!(out, "    ld.global.nc.v4.f32 {{%f_do0, %f_do1, %f_do2, %f_do3}}, [%rd_addr_do+{off}];").unwrap();
        }
        for u in 0..4 {
            writeln!(out, "    fma.rn.f32 %f_sum, %f_o{u}, %f_do{u}, %f_sum;").unwrap();
        }
    }

    // Half-warp butterfly sum (uniform across all 256 threads)
    writeln!(out, "DO_SHFL:").unwrap();
    for delta in [8u32, 4, 2, 1] {
        writeln!(out, "    mov.b32 %r_shfl, %f_sum;").unwrap();
        writeln!(
            out,
            "    shfl.sync.bfly.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_peer, %r_shfl;").unwrap();
        writeln!(out, "    add.rn.f32 %f_sum, %f_sum, %f_peer;").unwrap();
    }

    writeln!(out, "    setp.eq.u32 %p_tx0, %r_tx, 0;").unwrap();
    writeln!(out, "    and.pred %p_tx0, %p_tx0, %p_in;").unwrap();
    writeln!(out, "    @!%p_tx0 bra DONE;").unwrap();
    writeln!(out, "    mad.lo.u32 %r_hidx, %r_b, %r_hq_cnt, %r_hq;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp0, %r_hidx, %r_seq_len;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_row;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp0, %rd_tmp0, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_dvec, %rd_dvec, %rd_tmp0;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_dvec], %f_sum;").unwrap();
    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    Ok(out)
}

// ============================================================================
// 3. Backward Pass 2 (`bwd`): dQ, dK, dV (KV-outer CTA, GQA loop, inverse RoPE)
// ============================================================================

/// Emits PTX `.version 7.8` source for the FlashAttention-2 Backward main kernel.
pub fn emit_flash_attn_bwd_ptx(config: FlashAttnConfig, kernel_name: &str) -> Result<String> {
    config.validate()?;

    let d = config.head_dim;
    let (br, bc) = config.bwd_tile();
    debug_assert_eq!(br, bc);
    let mr = br / 16; // 2 for D=64, 1 for D=128
    let mc = bc / 16; // 2 for D=64, 1 for D=128
    let d_chunks = d / 64; // 1 for D=64, 2 for D=128

    let kv_stride = d + 4; // 68 or 132
    let q_stride = d + 4; // 68 or 132
    let p_stride = bc + 4; // 36 or 20
    let kv_row_bytes = kv_stride * 4;
    let q_row_bytes = q_stride * 4;
    let p_row_bytes = p_stride * 4;

    let off_k: u32 = 0;
    let off_v: u32 = off_k + bc * kv_row_bytes;
    let off_q: u32 = off_v + bc * kv_row_bytes;
    let off_do: u32 = off_q + br * q_row_bytes;
    let off_p: u32 = off_do + br * q_row_bytes;
    let off_ds: u32 = off_p + br * p_row_bytes;
    let off_l: u32 = off_ds + br * p_row_bytes;
    let off_d: u32 = off_l + br * 4;
    let total_smem: u32 = off_d + br * 4;
    debug_assert_eq!(total_smem, config.bwd_smem_bytes());

    let log2e_hex = f32_hex(LOG2E_F32);

    let mut out = String::with_capacity(20 * 1024);
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", config.arch.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    writeln!(out, "    .param .u64 p_q,").unwrap();
    writeln!(out, "    .param .u64 p_k,").unwrap();
    writeln!(out, "    .param .u64 p_v,").unwrap();
    writeln!(out, "    .param .u64 p_do,").unwrap();
    writeln!(out, "    .param .u64 p_lse,").unwrap();
    writeln!(out, "    .param .u64 p_dvec,").unwrap();
    writeln!(out, "    .param .u64 p_dq,").unwrap();
    writeln!(out, "    .param .u64 p_dk,").unwrap();
    writeln!(out, "    .param .u64 p_dv,").unwrap();
    writeln!(out, "    .param .u32 p_num_q_heads,").unwrap();
    writeln!(out, "    .param .u32 p_num_kv_heads,").unwrap();
    writeln!(out, "    .param .u32 p_gqa_ratio,").unwrap();
    writeln!(out, "    .param .u32 p_seq_len,").unwrap();
    writeln!(out, "    .param .f32 p_scale,").unwrap();
    writeln!(out, "    .param .f32 p_rope_step,").unwrap();
    writeln!(out, "    .param .u32 p_pos_offset,").unwrap();
    writeln!(out, "    .param .u32 p_q_rstride_bytes,").unwrap();
    writeln!(out, "    .param .u32 p_k_rstride_bytes,").unwrap();
    writeln!(out, "    .param .u32 p_v_rstride_bytes").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(out, "    .shared .align 16 .b8 smem[{total_smem}];").unwrap();

    // Register declarations
    writeln!(out, "    .reg .pred %p_in, %p_loop, %p_hq_loop, %p_tmp, %p_mask;").unwrap();
    writeln!(out, "    .reg .u32 %r_tid, %r_ty, %r_tx, %r_tx16, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    .reg .u32 %r_b, %r_hkv, %r_hq, %r_hq_end, %r_hq_cnt, %r_hkv_cnt, %r_gqa;").unwrap();
    writeln!(out, "    .reg .u32 %r_seq_len, %r_j_blk, %r_j_start, %r_i_blk, %r_i_start, %r_num_i_blks;").unwrap();
    writeln!(out, "    .reg .u32 %r_q_rstride, %r_o_rstride, %r_kv_rstride, %r_hidx, %r_pos_off, %r_pos;").unwrap();
    writeln!(out, "    .reg .u32 %r_lr, %r_gr, %r_row, %r_col, %r_k, %r_tmp0, %r_tmp1;").unwrap();
    writeln!(out, "    .reg .u32 %r_qs_row, %r_dos_row, %r_ks_c0, %r_vs_c0;").unwrap();
    if mc == 2 {
        writeln!(out, "    .reg .u32 %r_ks_c1, %r_vs_c1;").unwrap();
    }
    writeln!(out, "    .reg .u64 %rd_q_root, %rd_do_root, %rd_dq_root, %rd_lse_root, %rd_dvec_root;").unwrap();
    writeln!(out, "    .reg .u64 %rd_q, %rd_k, %rd_v, %rd_do, %rd_lse, %rd_dvec, %rd_dq, %rd_dk, %rd_dv;").unwrap();
    writeln!(out, "    .reg .u64 %rd_addr, %rd_tx16, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(out, "    .reg .f32 %f_scale, %f_rope_step, %f_pos, %f_tmp0, %f_tmp1;").unwrap();
    writeln!(out, "    .reg .f32 %f_ld0, %f_ld1, %f_ld2, %f_ld3;").unwrap();
    writeln!(out, "    .reg .f32 %f_a0, %f_a1, %f_a2, %f_a3;").unwrap();
    writeln!(out, "    .reg .f32 %f_b0_0, %f_b0_1, %f_b0_2, %f_b0_3;").unwrap();
    if mc == 2 {
        writeln!(out, "    .reg .f32 %f_b1_0, %f_b1_1, %f_b1_2, %f_b1_3;").unwrap();
    }
    writeln!(out, "    .reg .f32 %f_lval, %f_dval, %f_pval, %f_dsval, %f_pval1;").unwrap();
    if config.apply_rope {
        writeln!(out, "    .reg .f32 %f_ang, %f_t, %f_nt, %f_sin, %f_cos, %f_r0, %f_r1, %f_nsin;").unwrap();
        for c in 0..d_chunks {
            writeln!(out, "    .reg .f32 %f_freq_{c}_0, %f_freq_{c}_1;").unwrap();
        }
    }
    // Persistent dK, dV accumulators (8 regs each for BOTH D=64 and D=128)
    for m in 0..mc {
        for c in 0..d_chunks {
            writeln!(
                out,
                "    .reg .f32 %f_dk_{m}_{c}_0, %f_dk_{m}_{c}_1, %f_dk_{m}_{c}_2, %f_dk_{m}_{c}_3;"
            )
            .unwrap();
            writeln!(
                out,
                "    .reg .f32 %f_dv_{m}_{c}_0, %f_dv_{m}_{c}_1, %f_dv_{m}_{c}_2, %f_dv_{m}_{c}_3;"
            )
            .unwrap();
        }
    }
    // Per-i-block temporary S/P, dP, and dQ_part accumulators
    for r in 0..mr {
        for m in 0..mc {
            writeln!(out, "    .reg .f32 %f_s_{r}_{m}, %f_dp_{r}_{m};").unwrap();
        }
        for c in 0..d_chunks {
            writeln!(
                out,
                "    .reg .f32 %f_dq_{r}_{c}_0, %f_dq_{r}_{c}_1, %f_dq_{r}_{c}_2, %f_dq_{r}_{c}_3;"
            )
            .unwrap();
        }
    }

    // Load parameters
    writeln!(out, "    ld.param.u64 %rd_q_root, [p_q];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_k, [p_k];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_v, [p_v];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_do_root, [p_do];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_lse_root, [p_lse];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_dvec_root, [p_dvec];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_dq_root, [p_dq];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_dk, [p_dk];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_dv, [p_dv];").unwrap();
    writeln!(out, "    ld.param.u32 %r_hq_cnt, [p_num_q_heads];").unwrap();
    writeln!(out, "    ld.param.u32 %r_hkv_cnt, [p_num_kv_heads];").unwrap();
    writeln!(out, "    ld.param.u32 %r_gqa, [p_gqa_ratio];").unwrap();
    writeln!(out, "    ld.param.u32 %r_seq_len, [p_seq_len];").unwrap();
    writeln!(out, "    ld.param.f32 %f_scale, [p_scale];").unwrap();
    if config.apply_rope {
        writeln!(out, "    ld.param.f32 %f_rope_step, [p_rope_step];").unwrap();
        writeln!(out, "    ld.param.u32 %r_pos_off, [p_pos_offset];").unwrap();
    }

    // Thread & CTA coordinates
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    shr.u32 %r_ty, %r_tid, 4;").unwrap();
    writeln!(out, "    and.b32 %r_tx, %r_tid, 15;").unwrap();
    writeln!(out, "    shl.b32 %r_tx16, %r_tx, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tx16, %r_tx16;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    writeln!(out, "    mov.u32 %r_j_blk, %ctaid.x;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_j_start, %r_j_blk, {bc};").unwrap();
    writeln!(out, "    mov.u32 %r_hkv, %ctaid.y;").unwrap();
    writeln!(out, "    mov.u32 %r_b, %ctaid.z;").unwrap();

    // Advance K, V, dK, dV to (b, h_kv)
    let d_shift = if d == 64 { 8u32 } else { 9u32 };
    match config.layout {
        FlashAttnLayout::Bhnd => {
            emit_head_base_and_stride(
                &mut out,
                config.layout,
                d,
                "%r_b",
                "%r_hkv",
                "%r_hkv_cnt",
                "%r_seq_len",
                "%rd_tmp0",
                "%r_kv_rstride",
            );
            writeln!(out, "    add.u64 %rd_k, %rd_k, %rd_tmp0;").unwrap();
            writeln!(out, "    add.u64 %rd_v, %rd_v, %rd_tmp0;").unwrap();
            writeln!(out, "    add.u64 %rd_dk, %rd_dk, %rd_tmp0;").unwrap();
            writeln!(out, "    add.u64 %rd_dv, %rd_dv, %rd_tmp0;").unwrap();
        }
        FlashAttnLayout::Bnhd => {
            writeln!(out, "    ld.param.u32 %r_kv_rstride, [p_k_rstride_bytes];").unwrap();
            emit_bnhd_head_base_with_stride(
                &mut out,
                d,
                "%r_b",
                "%r_hkv",
                "%r_seq_len",
                "%r_kv_rstride",
                "%rd_tmp0",
            );
            writeln!(out, "    add.u64 %rd_k, %rd_k, %rd_tmp0;").unwrap();
            writeln!(out, "    add.u64 %rd_dk, %rd_dk, %rd_tmp0;").unwrap();

            writeln!(out, "    ld.param.u32 %r_kv_rstride, [p_v_rstride_bytes];").unwrap();
            emit_bnhd_head_base_with_stride(
                &mut out,
                d,
                "%r_b",
                "%r_hkv",
                "%r_seq_len",
                "%r_kv_rstride",
                "%rd_tmp0",
            );
            writeln!(out, "    add.u64 %rd_v, %rd_v, %rd_tmp0;").unwrap();
            writeln!(out, "    add.u64 %rd_dv, %rd_dv, %rd_tmp0;").unwrap();
        }
    }

    if config.apply_rope {
        emit_precompute_rope_freqs(&mut out, d_chunks);
    }

    // Load K_j (with forward RoPE if enabled) and V_j ONCE into SMEM
    if config.layout == FlashAttnLayout::Bnhd {
        writeln!(out, "    ld.param.u32 %r_kv_rstride, [p_k_rstride_bytes];").unwrap();
    }
    emit_load_tile_to_smem(
        &mut out,
        "%rd_k",
        "%r_kv_rstride",
        "%r_j_start",
        off_k,
        bc,
        kv_stride,
        d_chunks,
        config.apply_rope,
        "LD_KJ",
    );
    if config.layout == FlashAttnLayout::Bnhd {
        writeln!(out, "    ld.param.u32 %r_kv_rstride, [p_v_rstride_bytes];").unwrap();
    }
    emit_load_tile_to_smem(
        &mut out,
        "%rd_v",
        "%r_kv_rstride",
        "%r_j_start",
        off_v,
        bc,
        kv_stride,
        d_chunks,
        false,
        "LD_VJ",
    );

    // Precompute SMEM base offsets for S = Q @ K^T and dP = dO @ V^T
    writeln!(out, "    mul.lo.u32 %r_tmp0, %r_ty, {};", mr * q_row_bytes).unwrap();
    writeln!(out, "    add.u32 %r_qs_row, %r_smem, {off_q};").unwrap();
    writeln!(out, "    add.u32 %r_qs_row, %r_qs_row, %r_tmp0;").unwrap();
    writeln!(out, "    add.u32 %r_dos_row, %r_smem, {off_do};").unwrap();
    writeln!(out, "    add.u32 %r_dos_row, %r_dos_row, %r_tmp0;").unwrap();

    writeln!(out, "    mul.lo.u32 %r_tmp0, %r_tx, {kv_row_bytes};").unwrap();
    writeln!(out, "    add.u32 %r_ks_c0, %r_smem, {off_k};").unwrap();
    writeln!(out, "    add.u32 %r_ks_c0, %r_ks_c0, %r_tmp0;").unwrap();
    writeln!(out, "    add.u32 %r_vs_c0, %r_smem, {off_v};").unwrap();
    writeln!(out, "    add.u32 %r_vs_c0, %r_vs_c0, %r_tmp0;").unwrap();
    if mc == 2 {
        writeln!(out, "    add.u32 %r_ks_c1, %r_ks_c0, {};", 16 * kv_row_bytes).unwrap();
        writeln!(out, "    add.u32 %r_vs_c1, %r_vs_c0, {};", 16 * kv_row_bytes).unwrap();
    }

    // Zero persistent dK_j, dV_j accumulators
    for m in 0..mc {
        for c in 0..d_chunks {
            for j in 0..4 {
                writeln!(out, "    mov.f32 %f_dk_{m}_{c}_{j}, 0f00000000;").unwrap();
                writeln!(out, "    mov.f32 %f_dv_{m}_{c}_{j}, 0f00000000;").unwrap();
            }
        }
    }

    // num_i_blks = ceil(N / Br)
    writeln!(out, "    add.u32 %r_tmp0, %r_seq_len, {};", br - 1).unwrap();
    writeln!(out, "    div.u32 %r_num_i_blks, %r_tmp0, {br};").unwrap();

    // Outer loop over GQA query heads: h_q in [h_kv * gqa_ratio, (h_kv + 1) * gqa_ratio)
    writeln!(out, "    mul.lo.u32 %r_hq, %r_hkv, %r_gqa;").unwrap();
    writeln!(out, "    add.u32 %r_hq_end, %r_hq, %r_gqa;").unwrap();
    writeln!(out, "HQ_LOOP:").unwrap();
    writeln!(out, "    setp.lt.u32 %p_hq_loop, %r_hq, %r_hq_end;").unwrap();
    writeln!(out, "    @!%p_hq_loop bra HQ_LOOP_END;").unwrap();

    // Compute per-h_q base pointers for Q, dO, dQ, LSE, D_vec
    match config.layout {
        FlashAttnLayout::Bhnd => {
            emit_head_base_and_stride(
                &mut out,
                config.layout,
                d,
                "%r_b",
                "%r_hq",
                "%r_hq_cnt",
                "%r_seq_len",
                "%rd_tmp0",
                "%r_q_rstride",
            );
            writeln!(out, "    mov.u32 %r_o_rstride, %r_q_rstride;").unwrap();
            writeln!(out, "    add.u64 %rd_q, %rd_q_root, %rd_tmp0;").unwrap();
            writeln!(out, "    add.u64 %rd_do, %rd_do_root, %rd_tmp0;").unwrap();
            writeln!(out, "    add.u64 %rd_dq, %rd_dq_root, %rd_tmp0;").unwrap();
        }
        FlashAttnLayout::Bnhd => {
            writeln!(out, "    ld.param.u32 %r_q_rstride, [p_q_rstride_bytes];").unwrap();
            emit_bnhd_head_base_with_stride(
                &mut out,
                d,
                "%r_b",
                "%r_hq",
                "%r_seq_len",
                "%r_q_rstride",
                "%rd_tmp0",
            );
            writeln!(out, "    add.u64 %rd_q, %rd_q_root, %rd_tmp0;").unwrap();
            writeln!(out, "    add.u64 %rd_dq, %rd_dq_root, %rd_tmp0;").unwrap();

            writeln!(out, "    shl.b32 %r_o_rstride, %r_hq_cnt, {d_shift};").unwrap();
            emit_bnhd_head_base_with_stride(
                &mut out,
                d,
                "%r_b",
                "%r_hq",
                "%r_seq_len",
                "%r_o_rstride",
                "%rd_tmp0",
            );
            writeln!(out, "    add.u64 %rd_do, %rd_do_root, %rd_tmp0;").unwrap();
        }
    }

    writeln!(out, "    mad.lo.u32 %r_hidx, %r_b, %r_hq_cnt, %r_hq;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp0, %r_hidx, %r_seq_len;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp0, %rd_tmp0, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_lse, %rd_lse_root, %rd_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_dvec, %rd_dvec_root, %rd_tmp0;").unwrap();

    // Inner loop over Q-row blocks (causal skip starts at i_blk = j_blk since Br == Bc!)
    if config.causal {
        writeln!(out, "    mov.u32 %r_i_blk, %r_j_blk;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_i_blk, 0;").unwrap();
    }
    writeln!(out, "I_LOOP:").unwrap();
    writeln!(out, "    setp.lt.u32 %p_loop, %r_i_blk, %r_num_i_blks;").unwrap();
    writeln!(out, "    @!%p_loop bra I_LOOP_END;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_i_start, %r_i_blk, {br};").unwrap();

    // Synchronize before overwriting Qs/dOs/Ls/Ds (and ensure initial Ks/Vs are visible on iter 0)
    writeln!(out, "    bar.sync 0;").unwrap();

    // Load Q_i (with forward RoPE if enabled) and dO_i
    emit_load_tile_to_smem(
        &mut out,
        "%rd_q",
        "%r_q_rstride",
        "%r_i_start",
        off_q,
        br,
        q_stride,
        d_chunks,
        config.apply_rope,
        "LD_QI",
    );
    emit_load_tile_to_smem(
        &mut out,
        "%rd_do",
        "%r_o_rstride",
        "%r_i_start",
        off_do,
        br,
        q_stride,
        d_chunks,
        false,
        "LD_DOI",
    );

    // Load L_i and D_i into SMEM (first BR threads)
    writeln!(out, "    setp.lt.u32 %p_tmp, %r_tid, {br};").unwrap();
    writeln!(out, "    @!%p_tmp bra SKIP_LD_LD;").unwrap();
    writeln!(out, "    add.u32 %r_gr, %r_i_start, %r_tid;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_tid, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    mov.f32 %f_lval, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %f_dval, 0f00000000;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_in, %r_gr, %r_seq_len;").unwrap();
    writeln!(out, "    @!%p_in bra ST_LD_SMEM;").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_addr, %r_gr, 4, %rd_lse;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f_lval, [%rd_addr];").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_addr, %r_gr, 4, %rd_dvec;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f_dval, [%rd_addr];").unwrap();
    writeln!(out, "ST_LD_SMEM:").unwrap();
    writeln!(out, "    st.shared.f32 [%r_soff+{off_l}], %f_lval;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_soff+{off_d}], %f_dval;").unwrap();
    writeln!(out, "SKIP_LD_LD:").unwrap();

    writeln!(out, "    bar.sync 0;").unwrap();

    // 1. S_ij = Q_i @ K_j^T
    for r in 0..mr {
        for m in 0..mc {
            writeln!(out, "    mov.f32 %f_s_{r}_{m}, 0f00000000;").unwrap();
        }
    }
    writeln!(out, "    mov.u32 %r_k, 0;").unwrap();
    writeln!(out, "BWD_S_LOOP:").unwrap();
    writeln!(out, "    add.u32 %r_tmp0, %r_ks_c0, %r_k;").unwrap();
    writeln!(out, "    ld.shared.v4.f32 {{%f_b0_0, %f_b0_1, %f_b0_2, %f_b0_3}}, [%r_tmp0];").unwrap();
    if mc == 2 {
        writeln!(out, "    add.u32 %r_tmp1, %r_ks_c1, %r_k;").unwrap();
        writeln!(out, "    ld.shared.v4.f32 {{%f_b1_0, %f_b1_1, %f_b1_2, %f_b1_3}}, [%r_tmp1];").unwrap();
    }
    writeln!(out, "    add.u32 %r_soff, %r_qs_row, %r_k;").unwrap();
    for r in 0..mr {
        let roff = r * q_row_bytes;
        if roff == 0 {
            writeln!(out, "    ld.shared.v4.f32 {{%f_a0, %f_a1, %f_a2, %f_a3}}, [%r_soff];").unwrap();
        } else {
            writeln!(out, "    ld.shared.v4.f32 {{%f_a0, %f_a1, %f_a2, %f_a3}}, [%r_soff+{roff}];").unwrap();
        }
        for u in 0..4 {
            writeln!(out, "    fma.rn.f32 %f_s_{r}_0, %f_a{u}, %f_b0_{u}, %f_s_{r}_0;").unwrap();
            if mc == 2 {
                writeln!(out, "    fma.rn.f32 %f_s_{r}_1, %f_a{u}, %f_b1_{u}, %f_s_{r}_1;").unwrap();
            }
        }
    }
    writeln!(out, "    add.u32 %r_k, %r_k, 16;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_tmp, %r_k, {};", d * 4).unwrap();
    writeln!(out, "    @%p_tmp bra BWD_S_LOOP;").unwrap();

    // Compute P_ij = masked ? 0.0 : exp(S_ij * scale - L_i) -> keep in %f_s_{r}_{m} & store to Ps
    for r in 0..mr {
        writeln!(out, "    mad.lo.u32 %r_lr, %r_ty, {mr}, {r};").unwrap();
        writeln!(out, "    add.u32 %r_row, %r_i_start, %r_lr;").unwrap();
        writeln!(out, "    shl.b32 %r_tmp0, %r_lr, 2;").unwrap();
        writeln!(out, "    add.u32 %r_tmp0, %r_smem, %r_tmp0;").unwrap();
        writeln!(out, "    ld.shared.f32 %f_lval, [%r_tmp0+{off_l}];").unwrap();

        writeln!(out, "    mad.lo.u32 %r_soff, %r_lr, {p_row_bytes}, %r_smem;").unwrap();
        writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 2;").unwrap();
        writeln!(out, "    add.u32 %r_soff, %r_soff, %r_tmp0;").unwrap();

        for m in 0..mc {
            let col_off = m * 16;
            writeln!(out, "    add.u32 %r_col, %r_j_start, %r_tx;").unwrap();
            if col_off > 0 {
                writeln!(out, "    add.u32 %r_col, %r_col, {col_off};").unwrap();
            }
            writeln!(out, "    setp.ge.u32 %p_mask, %r_row, %r_seq_len;").unwrap();
            writeln!(out, "    setp.ge.u32 %p_tmp, %r_col, %r_seq_len;").unwrap();
            writeln!(out, "    or.pred %p_mask, %p_mask, %p_tmp;").unwrap();
            if config.causal {
                writeln!(out, "    setp.gt.u32 %p_tmp, %r_col, %r_row;").unwrap();
                writeln!(out, "    or.pred %p_mask, %p_mask, %p_tmp;").unwrap();
            }
            writeln!(out, "    mul.rn.f32 %f_tmp0, %f_s_{r}_{m}, %f_scale;").unwrap();
            writeln!(out, "    sub.rn.f32 %f_tmp0, %f_tmp0, %f_lval;").unwrap();
            writeln!(out, "    mul.rn.f32 %f_tmp0, %f_tmp0, {log2e_hex};").unwrap();
            writeln!(out, "    ex2.approx.f32 %f_s_{r}_{m}, %f_tmp0;").unwrap();
            writeln!(out, "    selp.f32 %f_s_{r}_{m}, 0f00000000, %f_s_{r}_{m}, %p_mask;").unwrap();
            writeln!(
                out,
                "    st.shared.f32 [%r_soff+{}], %f_s_{r}_{m};",
                off_p + col_off * 4
            )
            .unwrap();
        }
    }

    // 2. dP_ij = dO_i @ V_j^T
    for r in 0..mr {
        for m in 0..mc {
            writeln!(out, "    mov.f32 %f_dp_{r}_{m}, 0f00000000;").unwrap();
        }
    }
    writeln!(out, "    mov.u32 %r_k, 0;").unwrap();
    writeln!(out, "BWD_DP_LOOP:").unwrap();
    writeln!(out, "    add.u32 %r_tmp0, %r_vs_c0, %r_k;").unwrap();
    writeln!(out, "    ld.shared.v4.f32 {{%f_b0_0, %f_b0_1, %f_b0_2, %f_b0_3}}, [%r_tmp0];").unwrap();
    if mc == 2 {
        writeln!(out, "    add.u32 %r_tmp1, %r_vs_c1, %r_k;").unwrap();
        writeln!(out, "    ld.shared.v4.f32 {{%f_b1_0, %f_b1_1, %f_b1_2, %f_b1_3}}, [%r_tmp1];").unwrap();
    }
    writeln!(out, "    add.u32 %r_soff, %r_dos_row, %r_k;").unwrap();
    for r in 0..mr {
        let roff = r * q_row_bytes;
        if roff == 0 {
            writeln!(out, "    ld.shared.v4.f32 {{%f_a0, %f_a1, %f_a2, %f_a3}}, [%r_soff];").unwrap();
        } else {
            writeln!(out, "    ld.shared.v4.f32 {{%f_a0, %f_a1, %f_a2, %f_a3}}, [%r_soff+{roff}];").unwrap();
        }
        for u in 0..4 {
            writeln!(out, "    fma.rn.f32 %f_dp_{r}_0, %f_a{u}, %f_b0_{u}, %f_dp_{r}_0;").unwrap();
            if mc == 2 {
                writeln!(out, "    fma.rn.f32 %f_dp_{r}_1, %f_a{u}, %f_b1_{u}, %f_dp_{r}_1;").unwrap();
            }
        }
    }
    writeln!(out, "    add.u32 %r_k, %r_k, 16;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_tmp, %r_k, {};", d * 4).unwrap();
    writeln!(out, "    @%p_tmp bra BWD_DP_LOOP;").unwrap();

    // Compute dS_ij = P_ij * (dP_ij - D_i) * scale -> store to dSs
    for r in 0..mr {
        writeln!(out, "    mad.lo.u32 %r_lr, %r_ty, {mr}, {r};").unwrap();
        writeln!(out, "    shl.b32 %r_tmp0, %r_lr, 2;").unwrap();
        writeln!(out, "    add.u32 %r_tmp0, %r_smem, %r_tmp0;").unwrap();
        writeln!(out, "    ld.shared.f32 %f_dval, [%r_tmp0+{off_d}];").unwrap();

        writeln!(out, "    mad.lo.u32 %r_soff, %r_lr, {p_row_bytes}, %r_smem;").unwrap();
        writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 2;").unwrap();
        writeln!(out, "    add.u32 %r_soff, %r_soff, %r_tmp0;").unwrap();

        for m in 0..mc {
            let col_off = m * 16;
            writeln!(out, "    sub.rn.f32 %f_tmp0, %f_dp_{r}_{m}, %f_dval;").unwrap();
            writeln!(out, "    mul.rn.f32 %f_tmp0, %f_s_{r}_{m}, %f_tmp0;").unwrap();
            writeln!(out, "    mul.rn.f32 %f_dsval, %f_tmp0, %f_scale;").unwrap();
            writeln!(
                out,
                "    st.shared.f32 [%r_soff+{}], %f_dsval;",
                off_ds + col_off * 4
            )
            .unwrap();
        }
    }

    writeln!(out, "    bar.sync 0;").unwrap();

    // 3. dV_j += P_ij^T @ dO_i  (thread owns rows ty*MC + m, cols c*64 + tx*4..+3)
    writeln!(out, "    mov.u32 %r_k, 0;").unwrap();
    writeln!(out, "BWD_DV_LOOP:").unwrap();
    // Load P[r_k][ty*MC .. +MC]
    writeln!(out, "    mad.lo.u32 %r_tmp0, %r_k, {p_row_bytes}, %r_smem;").unwrap();
    writeln!(out, "    mad.lo.u32 %r_tmp0, %r_ty, {}, %r_tmp0;", mc * 4).unwrap();
    if mc == 2 {
        writeln!(out, "    ld.shared.v2.f32 {{%f_pval, %f_pval1}}, [%r_tmp0+{off_p}];").unwrap();
    } else {
        writeln!(out, "    ld.shared.f32 %f_pval, [%r_tmp0+{off_p}];").unwrap();
    }
    writeln!(out, "    mad.lo.u32 %r_soff, %r_k, {q_row_bytes}, %r_smem;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_tx16;").unwrap();
    for c in 0..d_chunks {
        let off = off_do + c * 256;
        writeln!(out, "    ld.shared.v4.f32 {{%f_a0, %f_a1, %f_a2, %f_a3}}, [%r_soff+{off}];").unwrap();
        for u in 0..4 {
            writeln!(out, "    fma.rn.f32 %f_dv_0_{c}_{u}, %f_pval, %f_a{u}, %f_dv_0_{c}_{u};").unwrap();
            if mc == 2 {
                writeln!(out, "    fma.rn.f32 %f_dv_1_{c}_{u}, %f_pval1, %f_a{u}, %f_dv_1_{c}_{u};").unwrap();
            }
        }
    }
    writeln!(out, "    add.u32 %r_k, %r_k, 1;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_tmp, %r_k, {br};").unwrap();
    writeln!(out, "    @%p_tmp bra BWD_DV_LOOP;").unwrap();

    // 4. dK_j += dS_ij^T @ Q_i
    writeln!(out, "    mov.u32 %r_k, 0;").unwrap();
    writeln!(out, "BWD_DK_LOOP:").unwrap();
    writeln!(out, "    mad.lo.u32 %r_tmp0, %r_k, {p_row_bytes}, %r_smem;").unwrap();
    writeln!(out, "    mad.lo.u32 %r_tmp0, %r_ty, {}, %r_tmp0;", mc * 4).unwrap();
    if mc == 2 {
        writeln!(out, "    ld.shared.v2.f32 {{%f_pval, %f_pval1}}, [%r_tmp0+{off_ds}];").unwrap();
    } else {
        writeln!(out, "    ld.shared.f32 %f_pval, [%r_tmp0+{off_ds}];").unwrap();
    }
    writeln!(out, "    mad.lo.u32 %r_soff, %r_k, {q_row_bytes}, %r_smem;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_tx16;").unwrap();
    for c in 0..d_chunks {
        let off = off_q + c * 256;
        writeln!(out, "    ld.shared.v4.f32 {{%f_a0, %f_a1, %f_a2, %f_a3}}, [%r_soff+{off}];").unwrap();
        for u in 0..4 {
            writeln!(out, "    fma.rn.f32 %f_dk_0_{c}_{u}, %f_pval, %f_a{u}, %f_dk_0_{c}_{u};").unwrap();
            if mc == 2 {
                writeln!(out, "    fma.rn.f32 %f_dk_1_{c}_{u}, %f_pval1, %f_a{u}, %f_dk_1_{c}_{u};").unwrap();
            }
        }
    }
    writeln!(out, "    add.u32 %r_k, %r_k, 1;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_tmp, %r_k, {br};").unwrap();
    writeln!(out, "    @%p_tmp bra BWD_DK_LOOP;").unwrap();

    // 5. dQ_part = dS_ij @ K_j (with inverse RoPE if enabled) -> red.global.add.f32 into dQ
    for r in 0..mr {
        for c in 0..d_chunks {
            for j in 0..4 {
                writeln!(out, "    mov.f32 %f_dq_{r}_{c}_{j}, 0f00000000;").unwrap();
            }
        }
    }
    writeln!(out, "    mov.u32 %r_k, 0;").unwrap();
    writeln!(out, "BWD_DQ_LOOP:").unwrap();
    writeln!(out, "    mul.lo.u32 %r_tmp0, %r_ty, {};", mr * p_row_bytes).unwrap();
    writeln!(out, "    add.u32 %r_tmp0, %r_smem, %r_tmp0;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp1, %r_k, 2;").unwrap();
    writeln!(out, "    add.u32 %r_tmp0, %r_tmp0, %r_tmp1;").unwrap();
    writeln!(out, "    ld.shared.f32 %f_pval, [%r_tmp0+{off_ds}];").unwrap();
    if mr == 2 {
        writeln!(
            out,
            "    ld.shared.f32 %f_pval1, [%r_tmp0+{}];",
            off_ds + p_row_bytes
        )
        .unwrap();
    }
    writeln!(out, "    mad.lo.u32 %r_soff, %r_k, {kv_row_bytes}, %r_smem;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_tx16;").unwrap();
    for c in 0..d_chunks {
        let off = off_k + c * 256;
        if off == 0 {
            writeln!(out, "    ld.shared.v4.f32 {{%f_a0, %f_a1, %f_a2, %f_a3}}, [%r_soff];").unwrap();
        } else {
            writeln!(out, "    ld.shared.v4.f32 {{%f_a0, %f_a1, %f_a2, %f_a3}}, [%r_soff+{off}];").unwrap();
        }
        for u in 0..4 {
            writeln!(out, "    fma.rn.f32 %f_dq_0_{c}_{u}, %f_pval, %f_a{u}, %f_dq_0_{c}_{u};").unwrap();
            if mr == 2 {
                writeln!(out, "    fma.rn.f32 %f_dq_1_{c}_{u}, %f_pval1, %f_a{u}, %f_dq_1_{c}_{u};").unwrap();
            }
        }
    }
    writeln!(out, "    add.u32 %r_k, %r_k, 1;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_tmp, %r_k, {bc};").unwrap();
    writeln!(out, "    @%p_tmp bra BWD_DQ_LOOP;").unwrap();

    // Inverse RoPE on dQ_part (if apply_rope) + atomic add into global dQ
    for r in 0..mr {
        writeln!(out, "    mad.lo.u32 %r_row, %r_ty, {mr}, %r_i_start;").unwrap();
        if r > 0 {
            writeln!(out, "    add.u32 %r_row, %r_row, {r};").unwrap();
        }
        writeln!(out, "    setp.lt.u32 %p_in, %r_row, %r_seq_len;").unwrap();
        writeln!(out, "    @!%p_in bra SKIP_DQ_{r};").unwrap();

        if config.apply_rope {
            writeln!(out, "    add.u32 %r_pos, %r_row, %r_pos_off;").unwrap();
            writeln!(out, "    cvt.rn.f32.u32 %f_pos, %r_pos;").unwrap();
            for c in 0..d_chunks {
                emit_rope_pair(
                    &mut out,
                    &format!("%f_dq_{r}_{c}_0"),
                    &format!("%f_dq_{r}_{c}_1"),
                    "%f_pos",
                    &format!("%f_freq_{c}_0"),
                    true,
                );
                emit_rope_pair(
                    &mut out,
                    &format!("%f_dq_{r}_{c}_2"),
                    &format!("%f_dq_{r}_{c}_3"),
                    "%f_pos",
                    &format!("%f_freq_{c}_1"),
                    true,
                );
            }
        }

        writeln!(out, "    mad.wide.u32 %rd_addr, %r_row, %r_q_rstride, %rd_dq;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tx16;").unwrap();
        for c in 0..d_chunks {
            for u in 0..4u32 {
                let off = c * 256 + u * 4;
                if off == 0 {
                    writeln!(out, "    red.global.add.f32 [%rd_addr], %f_dq_{r}_{c}_{u};").unwrap();
                } else {
                    writeln!(out, "    red.global.add.f32 [%rd_addr+{off}], %f_dq_{r}_{c}_{u};").unwrap();
                }
            }
        }
        writeln!(out, "SKIP_DQ_{r}:").unwrap();
    }

    writeln!(out, "    add.u32 %r_i_blk, %r_i_blk, 1;").unwrap();
    writeln!(out, "    bra I_LOOP;").unwrap();
    writeln!(out, "I_LOOP_END:").unwrap();

    writeln!(out, "    add.u32 %r_hq, %r_hq, 1;").unwrap();
    writeln!(out, "    bra HQ_LOOP;").unwrap();
    writeln!(out, "HQ_LOOP_END:").unwrap();

    // Epilogue: inverse RoPE on dK_j (if apply_rope), then coalesced v4 store of dK_j and dV_j
    for m in 0..mc {
        writeln!(out, "    mad.lo.u32 %r_col, %r_ty, {mc}, %r_j_start;").unwrap();
        if m > 0 {
            writeln!(out, "    add.u32 %r_col, %r_col, {m};").unwrap();
        }
        writeln!(out, "    setp.lt.u32 %p_in, %r_col, %r_seq_len;").unwrap();
        writeln!(out, "    @!%p_in bra SKIP_DKV_{m};").unwrap();

        if config.apply_rope {
            writeln!(out, "    add.u32 %r_pos, %r_col, %r_pos_off;").unwrap();
            writeln!(out, "    cvt.rn.f32.u32 %f_pos, %r_pos;").unwrap();
            for c in 0..d_chunks {
                emit_rope_pair(
                    &mut out,
                    &format!("%f_dk_{m}_{c}_0"),
                    &format!("%f_dk_{m}_{c}_1"),
                    "%f_pos",
                    &format!("%f_freq_{c}_0"),
                    true,
                );
                emit_rope_pair(
                    &mut out,
                    &format!("%f_dk_{m}_{c}_2"),
                    &format!("%f_dk_{m}_{c}_3"),
                    "%f_pos",
                    &format!("%f_freq_{c}_1"),
                    true,
                );
            }
        }

        if config.layout == FlashAttnLayout::Bnhd {
            writeln!(out, "    ld.param.u32 %r_kv_rstride, [p_k_rstride_bytes];").unwrap();
        }
        writeln!(out, "    mad.wide.u32 %rd_addr, %r_col, %r_kv_rstride, %rd_dk;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tx16;").unwrap();
        for c in 0..d_chunks {
            let off = c * 256;
            if off == 0 {
                writeln!(
                    out,
                    "    st.global.v4.f32 [%rd_addr], {{%f_dk_{m}_{c}_0, %f_dk_{m}_{c}_1, %f_dk_{m}_{c}_2, %f_dk_{m}_{c}_3}};"
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "    st.global.v4.f32 [%rd_addr+{off}], {{%f_dk_{m}_{c}_0, %f_dk_{m}_{c}_1, %f_dk_{m}_{c}_2, %f_dk_{m}_{c}_3}};"
                )
                .unwrap();
            }
        }

        if config.layout == FlashAttnLayout::Bnhd {
            writeln!(out, "    ld.param.u32 %r_kv_rstride, [p_v_rstride_bytes];").unwrap();
        }
        writeln!(out, "    mad.wide.u32 %rd_addr, %r_col, %r_kv_rstride, %rd_dv;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tx16;").unwrap();
        for c in 0..d_chunks {
            let off = c * 256;
            if off == 0 {
                writeln!(
                    out,
                    "    st.global.v4.f32 [%rd_addr], {{%f_dv_{m}_{c}_0, %f_dv_{m}_{c}_1, %f_dv_{m}_{c}_2, %f_dv_{m}_{c}_3}};"
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "    st.global.v4.f32 [%rd_addr+{off}], {{%f_dv_{m}_{c}_0, %f_dv_{m}_{c}_1, %f_dv_{m}_{c}_2, %f_dv_{m}_{c}_3}};"
                )
                .unwrap();
            }
        }
        writeln!(out, "SKIP_DKV_{m}:").unwrap();
    }

    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    Ok(out)
}

/// Compiled FlashAttention-2 Backward kernel pair (`preprocess_d` + main `bwd`).
#[derive(Debug, Clone)]
pub struct FlashAttnBwdKernel {
    config: FlashAttnConfig,
    preprocess_ptx: String,
    bwd_ptx: String,
    preprocess_kernel: PtxKernel,
    bwd_kernel: PtxKernel,
    smem_bytes: u32,
}

impl FlashAttnBwdKernel {
    /// Generates PTX and JIT-compiles both `preprocess_d` and main `bwd` kernels.
    pub fn compile(ctx: &DeviceContext, config: FlashAttnConfig) -> Result<Self> {
        config.validate()?;
        let pre_name = config.bwd_preprocess_kernel_name();
        let bwd_name = config.bwd_kernel_name();
        let preprocess_ptx = emit_flash_attn_bwd_preprocess_ptx(config, &pre_name)?;
        let bwd_ptx = emit_flash_attn_bwd_ptx(config, &bwd_name)?;

        let pre_mod = PtxModule::load(ctx, &preprocess_ptx, None)?;
        let preprocess_kernel = pre_mod.kernel(&pre_name)?;
        let bwd_mod = PtxModule::load(ctx, &bwd_ptx, None)?;
        let bwd_kernel = bwd_mod.kernel(&bwd_name)?;
        let smem_bytes = bwd_kernel
            .jit_stats()
            .smem_bytes
            .unwrap_or_else(|| config.bwd_smem_bytes());

        Ok(Self {
            config,
            preprocess_ptx,
            bwd_ptx,
            preprocess_kernel,
            bwd_kernel,
            smem_bytes,
        })
    }

    #[inline]
    pub fn config(&self) -> FlashAttnConfig {
        self.config
    }

    #[inline]
    pub fn preprocess_ptx(&self) -> &str {
        &self.preprocess_ptx
    }

    #[inline]
    pub fn bwd_ptx(&self) -> &str {
        &self.bwd_ptx
    }

    /// JIT statistics for the main `bwd` kernel.
    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.bwd_kernel.jit_stats()
    }

    /// JIT statistics for the `preprocess_d` kernel.
    #[inline]
    pub fn preprocess_jit_stats(&self) -> &JitStats {
        self.preprocess_kernel.jit_stats()
    }

    #[inline]
    pub fn smem_bytes(&self) -> u32 {
        self.smem_bytes
    }

    /// Theoretical SM occupancy for the main `bwd` kernel.
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(
            self.config.arch,
            FLASH_ATTN_THREADS,
            self.jit_stats(),
            self.smem_bytes,
        )
    }

    /// Zeroes `args.dq`, computes `D_vec = sum(dO * O)`, and computes `(dQ, dK, dV)` asynchronously
    /// for contiguous `Bhnd` or `Bnhd` tensors.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &FlashAttnBwdLaunchArgs,
    ) -> Result<()> {
        self.launch_with_strides(arena, stream, args, None)
    }

    /// Zeroes `args.dq`, computes `D_vec = sum(dO * O)`, and computes `(dQ, dK, dV)` asynchronously
    /// with optional explicit per-token row strides for zero-copy strided [`FlashAttnLayout::Bnhd`]
    /// `Q/K/V` and `dQ/dK/dV` tensors (e.g., fused packed QKV `[B, N, D_q + 2*D_kv]`).
    ///
    /// Note: `args.dq` is zeroed via `memset_zero_async` before atomic `dQ` accumulation. When
    /// `dQ/dK/dV` are packed in a single `dqkv` buffer (`args.dq` = full `dqkv`), this zeroes the
    /// entire `dqkv` buffer once before `dQ` atomics and non-atomic `dK`/`dV` stores.
    pub fn launch_with_strides(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &FlashAttnBwdLaunchArgs,
        strides: Option<FlashAttnQkvStrides>,
    ) -> Result<()> {
        validate_common_launch(
            self.config,
            args.batch,
            args.num_q_heads,
            args.num_kv_heads,
            args.seq_len,
            args.rope_theta,
        )?;
        let (mut q_rstride_bytes, mut k_rstride_bytes, mut v_rstride_bytes, q_req, k_req, v_req) =
            resolve_qkv_strides_and_bytes(
                self.config,
                args.batch,
                args.num_q_heads,
                args.num_kv_heads,
                args.seq_len,
                strides,
            )?;
        let o_bytes = tensor_bytes(
            args.batch,
            args.num_q_heads,
            args.seq_len,
            self.config.head_dim,
        )?;
        let lse_bytes = flash_attn_lse_bytes(args.batch, args.num_q_heads, args.seq_len);

        check_slice_len("q", args.q, q_req)?;
        check_slice_len("k", args.k, k_req)?;
        check_slice_len("v", args.v, v_req)?;
        check_slice_len("o", args.o, o_bytes)?;
        check_slice_len("d_o", args.d_o, o_bytes)?;
        check_slice_len("lse", args.lse, lse_bytes)?;
        check_slice_len("d_vec", args.d_vec, lse_bytes)?;
        check_slice_len("dq", args.dq, q_req)?;
        check_slice_len("dk", args.dk, k_req)?;
        check_slice_len("dv", args.dv, v_req)?;

        let mut p_q = arena.device_ptr(args.q)?;
        let mut p_k = arena.device_ptr(args.k)?;
        let mut p_v = arena.device_ptr(args.v)?;
        let mut p_o = arena.device_ptr(args.o)?;
        let mut p_do = arena.device_ptr(args.d_o)?;
        let mut p_lse = arena.device_ptr(args.lse)?;
        let mut p_dvec = arena.device_ptr(args.d_vec)?;
        let mut p_dq = arena.device_ptr(args.dq)?;
        let mut p_dk = arena.device_ptr(args.dk)?;
        let mut p_dv = arena.device_ptr(args.dv)?;

        check_align16("q", p_q)?;
        check_align16("k", p_k)?;
        check_align16("v", p_v)?;
        check_align16("o", p_o)?;
        check_align16("d_o", p_do)?;
        check_align16("dq", p_dq)?;
        check_align16("dk", p_dk)?;
        check_align16("dv", p_dv)?;

        // 0. Zero dQ before atomic accumulation
        arena.memset_zero_async(args.dq, stream)?;

        // 1. Launch preprocess_d
        let mut num_q_heads = args.num_q_heads;
        let mut seq_len = args.seq_len;
        let pre_grid = [args.seq_len.div_ceil(16), args.num_q_heads, args.batch];
        let block = [FLASH_ATTN_THREADS, 1, 1];
        let mut pre_params: [*mut c_void; 5] = [
            (&mut p_o as *mut u64).cast(),
            (&mut p_do as *mut u64).cast(),
            (&mut p_dvec as *mut u64).cast(),
            (&mut num_q_heads as *mut u32).cast(),
            (&mut seq_len as *mut u32).cast(),
        ];
        unsafe {
            self.preprocess_kernel
                .launch(stream, pre_grid, block, 0, &mut pre_params)?;
        }

        // 2. Launch main bwd kernel
        let mut num_kv_heads = args.num_kv_heads;
        let mut gqa_ratio = args.num_q_heads / args.num_kv_heads;
        let mut scale = args.scale;
        let mut rope_step = compute_rope_step(self.config.head_dim, args.rope_theta);
        let mut pos_offset = args.pos_offset;
        let (_br, bc) = self.config.bwd_tile();
        let bwd_grid = [args.seq_len.div_ceil(bc), args.num_kv_heads, args.batch];

        let mut bwd_params: [*mut c_void; 19] = [
            (&mut p_q as *mut u64).cast(),
            (&mut p_k as *mut u64).cast(),
            (&mut p_v as *mut u64).cast(),
            (&mut p_do as *mut u64).cast(),
            (&mut p_lse as *mut u64).cast(),
            (&mut p_dvec as *mut u64).cast(),
            (&mut p_dq as *mut u64).cast(),
            (&mut p_dk as *mut u64).cast(),
            (&mut p_dv as *mut u64).cast(),
            (&mut num_q_heads as *mut u32).cast(),
            (&mut num_kv_heads as *mut u32).cast(),
            (&mut gqa_ratio as *mut u32).cast(),
            (&mut seq_len as *mut u32).cast(),
            (&mut scale as *mut f32).cast(),
            (&mut rope_step as *mut f32).cast(),
            (&mut pos_offset as *mut u32).cast(),
            (&mut q_rstride_bytes as *mut u32).cast(),
            (&mut k_rstride_bytes as *mut u32).cast(),
            (&mut v_rstride_bytes as *mut u32).cast(),
        ];
        unsafe {
            self.bwd_kernel
                .launch(stream, bwd_grid, block, 0, &mut bwd_params)?;
        }
        Ok(())
    }
}

// ============================================================================
// Validation & Math Helpers
// ============================================================================

fn validate_common_launch(
    config: FlashAttnConfig,
    batch: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    seq_len: u32,
    rope_theta: f32,
) -> Result<()> {
    if batch == 0 || num_q_heads == 0 || num_kv_heads == 0 || seq_len == 0 {
        return Err(CodegenError::InvalidLaunch(format!(
            "FlashAttention requires non-zero dims, got B={batch} H_q={num_q_heads} H_kv={num_kv_heads} N={seq_len}"
        )));
    }
    if !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(CodegenError::InvalidLaunch(format!(
            "FlashAttention requires num_q_heads ({num_q_heads}) divisible by num_kv_heads ({num_kv_heads})"
        )));
    }
    if config.apply_rope && !(rope_theta > 0.0 && rope_theta.is_finite()) {
        return Err(CodegenError::InvalidLaunch(format!(
            "FlashAttention RoPE requires finite rope_theta > 0, got {rope_theta}"
        )));
    }
    Ok(())
}

fn tensor_bytes(batch: u32, num_heads: u32, seq_len: u32, head_dim: u32) -> Result<usize> {
    (batch as usize)
        .checked_mul(num_heads as usize)
        .and_then(|v| v.checked_mul(seq_len as usize))
        .and_then(|v| v.checked_mul(head_dim as usize))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| CodegenError::InvalidLaunch("FlashAttention tensor size overflow".into()))
}

fn strided_bnhd_bytes(
    batch: u32,
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    row_stride_elems: u32,
) -> Result<usize> {
    let tokens = (batch as usize)
        .checked_mul(seq_len as usize)
        .ok_or_else(|| CodegenError::InvalidLaunch("FlashAttention token count overflow".into()))?;
    let row_elems = (num_heads as usize)
        .checked_mul(head_dim as usize)
        .ok_or_else(|| CodegenError::InvalidLaunch("FlashAttention head dim overflow".into()))?;
    (tokens - 1)
        .checked_mul(row_stride_elems as usize)
        .and_then(|v| v.checked_add(row_elems))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| {
            CodegenError::InvalidLaunch("FlashAttention strided tensor size overflow".into())
        })
}

fn resolve_qkv_strides_and_bytes(
    config: FlashAttnConfig,
    batch: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    seq_len: u32,
    strides: Option<FlashAttnQkvStrides>,
) -> Result<(u32, u32, u32, usize, usize, usize)> {
    let d = config.head_dim;
    let d_q = num_q_heads
        .checked_mul(d)
        .ok_or_else(|| CodegenError::InvalidLaunch("FlashAttention D_q overflow".into()))?;
    let d_kv = num_kv_heads
        .checked_mul(d)
        .ok_or_else(|| CodegenError::InvalidLaunch("FlashAttention D_kv overflow".into()))?;
    match strides {
        None => {
            let q_bytes = tensor_bytes(batch, num_q_heads, seq_len, d)?;
            let kv_bytes = tensor_bytes(batch, num_kv_heads, seq_len, d)?;
            let q_rs = d_q
                .checked_mul(4)
                .ok_or_else(|| CodegenError::InvalidLaunch("q_rstride overflow".into()))?;
            let kv_rs = d_kv
                .checked_mul(4)
                .ok_or_else(|| CodegenError::InvalidLaunch("kv_rstride overflow".into()))?;
            Ok((q_rs, kv_rs, kv_rs, q_bytes, kv_bytes, kv_bytes))
        }
        Some(st) => {
            if config.layout != FlashAttnLayout::Bnhd {
                return Err(CodegenError::InvalidLaunch(
                    "custom QKV row strides require FlashAttnLayout::Bnhd".into(),
                ));
            }
            for (name, stride, min_elems) in [
                ("q_row_stride_elems", st.q_row_stride_elems, d_q),
                ("k_row_stride_elems", st.k_row_stride_elems, d_kv),
                ("v_row_stride_elems", st.v_row_stride_elems, d_kv),
            ] {
                if stride < min_elems || !stride.is_multiple_of(4) {
                    return Err(CodegenError::InvalidLaunch(format!(
                        "FlashAttention {name} ({stride}) must be >= {min_elems} and a multiple of 4 for v4 alignment"
                    )));
                }
            }
            let q_rs = st
                .q_row_stride_elems
                .checked_mul(4)
                .ok_or_else(|| CodegenError::InvalidLaunch("q_rstride overflow".into()))?;
            let k_rs = st
                .k_row_stride_elems
                .checked_mul(4)
                .ok_or_else(|| CodegenError::InvalidLaunch("k_rstride overflow".into()))?;
            let v_rs = st
                .v_row_stride_elems
                .checked_mul(4)
                .ok_or_else(|| CodegenError::InvalidLaunch("v_rstride overflow".into()))?;
            let q_req = strided_bnhd_bytes(batch, seq_len, num_q_heads, d, st.q_row_stride_elems)?;
            let k_req = strided_bnhd_bytes(batch, seq_len, num_kv_heads, d, st.k_row_stride_elems)?;
            let v_req = strided_bnhd_bytes(batch, seq_len, num_kv_heads, d, st.v_row_stride_elems)?;
            Ok((q_rs, k_rs, v_rs, q_req, k_req, v_req))
        }
    }
}

fn check_slice_len(name: &str, slice: BufferSlice, required: usize) -> Result<()> {
    if slice.len < required {
        return Err(CodegenError::InvalidLaunch(format!(
            "FlashAttention buffer `{name}` too small: got {} bytes, need >= {required}",
            slice.len
        )));
    }
    Ok(())
}

fn check_align16(name: &str, ptr: u64) -> Result<()> {
    if !ptr.is_multiple_of(16) {
        return Err(CodegenError::InvalidLaunch(format!(
            "FlashAttention buffer `{name}` pointer 0x{ptr:x} must be 16-byte aligned for v4 loads"
        )));
    }
    Ok(())
}

#[inline]
fn compute_rope_step(head_dim: u32, rope_theta: f32) -> f32 {
    if rope_theta > 0.0 && rope_theta.is_finite() {
        (-(rope_theta as f64).log2() / ((head_dim / 2) as f64)) as f32
    } else {
        0.0
    }
}

// ============================================================================
// Exact FP64-Accumulated CPU Reference (Forward & Backward)
// ============================================================================

#[inline]
#[allow(clippy::too_many_arguments)]
fn layout_idx(
    layout: FlashAttnLayout,
    b: usize,
    h: usize,
    n: usize,
    d: usize,
    num_heads: usize,
    seq_len: usize,
    head_dim: usize,
) -> usize {
    match layout {
        FlashAttnLayout::Bhnd => (((b * num_heads) + h) * seq_len + n) * head_dim + d,
        FlashAttnLayout::Bnhd => (((b * seq_len) + n) * num_heads + h) * head_dim + d,
    }
}

fn apply_rope_vec_f64(
    src: &[f64],
    pos: usize,
    head_dim: usize,
    rope_theta: f64,
    inverse: bool,
) -> Vec<f64> {
    let mut dst = vec![0.0_f64; head_dim];
    for i in 0..(head_dim / 2) {
        let freq = rope_theta.powf(-2.0 * (i as f64) / (head_dim as f64));
        let angle = (pos as f64) * freq;
        let (s, c) = angle.sin_cos();
        let x0 = src[2 * i];
        let x1 = src[2 * i + 1];
        if !inverse {
            dst[2 * i] = x0 * c - x1 * s;
            dst[2 * i + 1] = x0 * s + x1 * c;
        } else {
            dst[2 * i] = x0 * c + x1 * s;
            dst[2 * i + 1] = -x0 * s + x1 * c;
        }
    }
    dst
}

/// Exact FP64-accumulated CPU reference for FlashAttention Forward (`O`, `L`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attn_fwd_cpu_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    seq_len: u32,
    head_dim: u32,
    scale: f32,
    causal: bool,
    apply_rope: bool,
    rope_theta: f32,
    pos_offset: u32,
    layout: FlashAttnLayout,
) -> (Vec<f32>, Vec<f32>) {
    let (bsz, hq_cnt, hkv_cnt, n, d) = (
        batch as usize,
        num_q_heads as usize,
        num_kv_heads as usize,
        seq_len as usize,
        head_dim as usize,
    );
    let gqa = hq_cnt / hkv_cnt;
    let scale_f64 = scale as f64;
    let theta_f64 = rope_theta as f64;
    let pos_off = pos_offset as usize;

    let mut out = vec![0.0_f32; bsz * hq_cnt * n * d];
    let mut lse = vec![0.0_f32; bsz * hq_cnt * n];

    for b in 0..bsz {
        for hq in 0..hq_cnt {
            let hkv = hq / gqa;
            // Pre-extract (and optionally RoPE-rotate) Q, K, V for this head
            let mut q_mat = vec![vec![0.0_f64; d]; n];
            let mut k_mat = vec![vec![0.0_f64; d]; n];
            let mut v_mat = vec![vec![0.0_f64; d]; n];
            for pos in 0..n {
                for dim in 0..d {
                    q_mat[pos][dim] = q[layout_idx(layout, b, hq, pos, dim, hq_cnt, n, d)] as f64;
                    k_mat[pos][dim] = k[layout_idx(layout, b, hkv, pos, dim, hkv_cnt, n, d)] as f64;
                    v_mat[pos][dim] = v[layout_idx(layout, b, hkv, pos, dim, hkv_cnt, n, d)] as f64;
                }
                if apply_rope {
                    q_mat[pos] = apply_rope_vec_f64(&q_mat[pos], pos_off + pos, d, theta_f64, false);
                    k_mat[pos] = apply_rope_vec_f64(&k_mat[pos], pos_off + pos, d, theta_f64, false);
                }
            }

            for i in 0..n {
                let k_limit = if causal { i + 1 } else { n };
                let mut scores = vec![f64::NEG_INFINITY; k_limit];
                let mut m = f64::NEG_INFINITY;
                for j in 0..k_limit {
                    let mut dot = 0.0_f64;
                    for dim in 0..d {
                        dot += q_mat[i][dim] * k_mat[j][dim];
                    }
                    let s = dot * scale_f64;
                    scores[j] = s;
                    if s > m {
                        m = s;
                    }
                }
                let mut l = 0.0_f64;
                let mut probs = vec![0.0_f64; k_limit];
                for j in 0..k_limit {
                    let p = (scores[j] - m).exp();
                    probs[j] = p;
                    l += p;
                }
                lse[(b * hq_cnt + hq) * n + i] = (m + l.ln()) as f32;
                for dim in 0..d {
                    let mut acc = 0.0_f64;
                    for j in 0..k_limit {
                        acc += probs[j] * v_mat[j][dim];
                    }
                    out[layout_idx(layout, b, hq, i, dim, hq_cnt, n, d)] = (acc / l) as f32;
                }
            }
        }
    }

    (out, lse)
}

/// Exact FP64-accumulated CPU reference for FlashAttention Backward (`dQ`, `dK`, `dV`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attn_bwd_cpu_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    o: &[f32],
    d_o: &[f32],
    lse: &[f32],
    batch: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    seq_len: u32,
    head_dim: u32,
    scale: f32,
    causal: bool,
    apply_rope: bool,
    rope_theta: f32,
    pos_offset: u32,
    layout: FlashAttnLayout,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (bsz, hq_cnt, hkv_cnt, n, d) = (
        batch as usize,
        num_q_heads as usize,
        num_kv_heads as usize,
        seq_len as usize,
        head_dim as usize,
    );
    let gqa = hq_cnt / hkv_cnt;
    let scale_f64 = scale as f64;
    let theta_f64 = rope_theta as f64;
    let pos_off = pos_offset as usize;

    let mut dq_f64 = vec![0.0_f64; bsz * hq_cnt * n * d];
    let mut dk_f64 = vec![0.0_f64; bsz * hkv_cnt * n * d];
    let mut dv_f64 = vec![0.0_f64; bsz * hkv_cnt * n * d];

    for b in 0..bsz {
        for hkv in 0..hkv_cnt {
            let mut k_mat = vec![vec![0.0_f64; d]; n];
            let mut v_mat = vec![vec![0.0_f64; d]; n];
            for j in 0..n {
                for dim in 0..d {
                    k_mat[j][dim] = k[layout_idx(layout, b, hkv, j, dim, hkv_cnt, n, d)] as f64;
                    v_mat[j][dim] = v[layout_idx(layout, b, hkv, j, dim, hkv_cnt, n, d)] as f64;
                }
                if apply_rope {
                    k_mat[j] = apply_rope_vec_f64(&k_mat[j], pos_off + j, d, theta_f64, false);
                }
            }

            let mut dk_rot = vec![vec![0.0_f64; d]; n];
            let mut dv_acc = vec![vec![0.0_f64; d]; n];

            for hq in (hkv * gqa)..((hkv + 1) * gqa) {
                let mut q_mat = vec![vec![0.0_f64; d]; n];
                let mut do_mat = vec![vec![0.0_f64; d]; n];
                let mut d_vec = vec![0.0_f64; n];
                for i in 0..n {
                    let mut di = 0.0_f64;
                    for dim in 0..d {
                        let idx = layout_idx(layout, b, hq, i, dim, hq_cnt, n, d);
                        q_mat[i][dim] = q[idx] as f64;
                        do_mat[i][dim] = d_o[idx] as f64;
                        di += (d_o[idx] as f64) * (o[idx] as f64);
                    }
                    d_vec[i] = di;
                    if apply_rope {
                        q_mat[i] = apply_rope_vec_f64(&q_mat[i], pos_off + i, d, theta_f64, false);
                    }
                }

                for i in 0..n {
                    let k_limit = if causal { i + 1 } else { n };
                    let l_i = lse[(b * hq_cnt + hq) * n + i] as f64;
                    let mut dq_row = vec![0.0_f64; d];

                    for j in 0..k_limit {
                        let mut s_ij = 0.0_f64;
                        let mut dp_ij = 0.0_f64;
                        for dim in 0..d {
                            s_ij += q_mat[i][dim] * k_mat[j][dim];
                            dp_ij += do_mat[i][dim] * v_mat[j][dim];
                        }
                        let p_ij = (s_ij * scale_f64 - l_i).exp();
                        let ds_ij = p_ij * (dp_ij - d_vec[i]) * scale_f64;

                        for dim in 0..d {
                            dv_acc[j][dim] += p_ij * do_mat[i][dim];
                            dk_rot[j][dim] += ds_ij * q_mat[i][dim];
                            dq_row[dim] += ds_ij * k_mat[j][dim];
                        }
                    }

                    if apply_rope {
                        dq_row = apply_rope_vec_f64(&dq_row, pos_off + i, d, theta_f64, true);
                    }
                    for dim in 0..d {
                        dq_f64[layout_idx(layout, b, hq, i, dim, hq_cnt, n, d)] = dq_row[dim];
                    }
                }
            }

            for j in 0..n {
                let dk_row = if apply_rope {
                    apply_rope_vec_f64(&dk_rot[j], pos_off + j, d, theta_f64, true)
                } else {
                    dk_rot[j].clone()
                };
                for dim in 0..d {
                    let idx = layout_idx(layout, b, hkv, j, dim, hkv_cnt, n, d);
                    dk_f64[idx] = dk_row[dim];
                    dv_f64[idx] = dv_acc[j][dim];
                }
            }
        }
    }

    (
        dq_f64.into_iter().map(|x| x as f32).collect(),
        dk_f64.into_iter().map(|x| x as f32).collect(),
        dv_f64.into_iter().map(|x| x as f32).collect(),
    )
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use xla_cpu_ref::{allclose_f32, compare_f32};

    fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i.wrapping_mul(41).wrapping_add(seed * 131 + 17)) % 1009) as f32;
                (x / 504.0 - 1.0) * scale
            })
            .collect()
    }

    fn f32_as_bytes(s: &[f32]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
    }

    fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    fn assert_zero_spills(label: &str, stats: &JitStats, max_smem: u32) {
        assert!(
            stats.registers.is_some(),
            "{label}: expected JitStats registers, log:\n{}",
            stats.raw_log
        );
        assert_eq!(
            stats.stack_frame_bytes.unwrap_or(0),
            0,
            "{label}: non-zero stack frame bytes: {stats:?}"
        );
        assert_eq!(
            stats.spill_stores_bytes.unwrap_or(0),
            0,
            "{label}: non-zero spill stores: {stats:?}"
        );
        assert_eq!(
            stats.spill_loads_bytes.unwrap_or(0),
            0,
            "{label}: non-zero spill loads: {stats:?}"
        );
        let smem = stats.smem_bytes.unwrap_or(0);
        assert!(
            smem <= max_smem,
            "{label}: smem {smem} > {max_smem}"
        );
    }

    #[test]
    fn flash_attn_config_validation() {
        let bad = FlashAttnConfig {
            head_dim: 96,
            causal: false,
            apply_rope: false,
            layout: FlashAttnLayout::Bhnd,
            arch: TargetArch::Sm61,
        };
        assert!(matches!(bad.validate(), Err(CodegenError::InvalidConfig(_))));
        assert!(matches!(
            emit_flash_attn_fwd_ptx(bad, "bad"),
            Err(CodegenError::InvalidConfig(_))
        ));
    }

    #[test]
    fn flash_attn_jit_sm61_and_sm52_zero_spills_and_smem_budget() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        for arch in [TargetArch::Sm61, TargetArch::Sm52] {
            for head_dim in [64u32, 128] {
                for causal in [false, true] {
                    for apply_rope in [false, true] {
                        for layout in [FlashAttnLayout::Bhnd, FlashAttnLayout::Bnhd] {
                            let cfg = FlashAttnConfig {
                                head_dim,
                                causal,
                                apply_rope,
                                layout,
                                arch,
                            };
                            let fwd = FlashAttnFwdKernel::compile(&ctx, cfg)
                                .unwrap_or_else(|e| panic!("fwd compile {cfg:?} failed: {e}"));
                            assert_zero_spills(
                                &cfg.fwd_kernel_name(),
                                fwd.jit_stats(),
                                49_152,
                            );
                            assert!(fwd.smem_bytes() <= 49_152);
                            let fwd_occ = fwd.occupancy().expect("fwd occ");
                            assert!(
                                fwd_occ.active_blocks_per_sm >= 2,
                                "fwd {cfg:?} occ too low: {fwd_occ:?} stats={:?}",
                                fwd.jit_stats()
                            );

                            let bwd = FlashAttnBwdKernel::compile(&ctx, cfg)
                                .unwrap_or_else(|e| panic!("bwd compile {cfg:?} failed: {e}"));
                            assert_zero_spills(
                                &cfg.bwd_preprocess_kernel_name(),
                                bwd.preprocess_jit_stats(),
                                49_152,
                            );
                            assert_zero_spills(
                                &cfg.bwd_kernel_name(),
                                bwd.jit_stats(),
                                49_152,
                            );
                            assert!(bwd.smem_bytes() <= 49_152);
                            let bwd_occ = bwd.occupancy().expect("bwd occ");
                            assert!(
                                bwd_occ.active_blocks_per_sm >= 2,
                                "bwd {cfg:?} occ too low: {bwd_occ:?} stats={:?}",
                                bwd.jit_stats()
                            );

                            if layout == FlashAttnLayout::Bnhd && causal && apply_rope {
                                eprintln!(
                                    "[JIT {} D={}] fwd: regs={:?} smem={} occ={:.0}% | bwd_pre: regs={:?} | bwd: regs={:?} smem={} occ={:.0}%",
                                    arch,
                                    head_dim,
                                    fwd.jit_stats().registers,
                                    fwd.smem_bytes(),
                                    fwd_occ.percent(),
                                    bwd.preprocess_jit_stats().registers,
                                    bwd.jit_stats().registers,
                                    bwd.smem_bytes(),
                                    bwd_occ.percent(),
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn flash_attn_fwd_and_bwd_exact_cpu_ref_matrix() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");

        // Cover D=64 & D=128, causal false/true, RoPE false/true (with pos_offset > 0),
        // MHA & GQA (H_q=6, H_kv=2), Bhnd & Bnhd, odd N (1, 17, 37, 65, 131) and medium N (256).
        struct Case {
            head_dim: u32,
            causal: bool,
            apply_rope: bool,
            layout: FlashAttnLayout,
            batch: u32,
            hq: u32,
            hkv: u32,
            seq_len: u32,
            pos_offset: u32,
        }

        let cases = [
            Case { head_dim: 64, causal: false, apply_rope: false, layout: FlashAttnLayout::Bhnd, batch: 2, hq: 4, hkv: 4, seq_len: 1, pos_offset: 0 },
            Case { head_dim: 64, causal: true, apply_rope: false, layout: FlashAttnLayout::Bhnd, batch: 2, hq: 4, hkv: 4, seq_len: 17, pos_offset: 0 },
            Case { head_dim: 64, causal: false, apply_rope: true, layout: FlashAttnLayout::Bnhd, batch: 2, hq: 6, hkv: 2, seq_len: 37, pos_offset: 13 },
            Case { head_dim: 64, causal: true, apply_rope: true, layout: FlashAttnLayout::Bnhd, batch: 2, hq: 6, hkv: 2, seq_len: 65, pos_offset: 29 },
            Case { head_dim: 64, causal: true, apply_rope: true, layout: FlashAttnLayout::Bhnd, batch: 1, hq: 4, hkv: 2, seq_len: 131, pos_offset: 7 },
            Case { head_dim: 64, causal: true, apply_rope: false, layout: FlashAttnLayout::Bnhd, batch: 1, hq: 4, hkv: 4, seq_len: 256, pos_offset: 0 },
            Case { head_dim: 128, causal: false, apply_rope: false, layout: FlashAttnLayout::Bhnd, batch: 2, hq: 4, hkv: 4, seq_len: 1, pos_offset: 0 },
            Case { head_dim: 128, causal: true, apply_rope: false, layout: FlashAttnLayout::Bnhd, batch: 2, hq: 4, hkv: 4, seq_len: 17, pos_offset: 0 },
            Case { head_dim: 128, causal: false, apply_rope: true, layout: FlashAttnLayout::Bhnd, batch: 2, hq: 6, hkv: 2, seq_len: 37, pos_offset: 19 },
            Case { head_dim: 128, causal: true, apply_rope: true, layout: FlashAttnLayout::Bnhd, batch: 2, hq: 6, hkv: 2, seq_len: 65, pos_offset: 41 },
            Case { head_dim: 128, causal: true, apply_rope: true, layout: FlashAttnLayout::Bnhd, batch: 1, hq: 6, hkv: 2, seq_len: 131, pos_offset: 5 },
            Case { head_dim: 128, causal: false, apply_rope: true, layout: FlashAttnLayout::Bhnd, batch: 1, hq: 4, hkv: 2, seq_len: 256, pos_offset: 11 },
        ];

        for (ci, tc) in cases.iter().enumerate() {
            let cfg = FlashAttnConfig {
                head_dim: tc.head_dim,
                causal: tc.causal,
                apply_rope: tc.apply_rope,
                layout: tc.layout,
                arch: TargetArch::Sm61,
            };
            let fwd = FlashAttnFwdKernel::compile(&ctx, cfg).expect("compile fwd");
            let bwd = FlashAttnBwdKernel::compile(&ctx, cfg).expect("compile bwd");

            let q_len = (tc.batch * tc.hq * tc.seq_len * tc.head_dim) as usize;
            let kv_len = (tc.batch * tc.hkv * tc.seq_len * tc.head_dim) as usize;
            let lse_len = (tc.batch * tc.hq * tc.seq_len) as usize;
            let scale = 1.0 / (tc.head_dim as f32).sqrt();
            let rope_theta = 10_000.0_f32;

            let q_host = det_f32(q_len, ci * 11 + 1, 0.8);
            let k_host = det_f32(kv_len, ci * 11 + 2, 0.8);
            let v_host = det_f32(kv_len, ci * 11 + 3, 0.8);
            let do_host = det_f32(q_len, ci * 11 + 4, 0.8);

            let (o_ref, lse_ref) = flash_attn_fwd_cpu_ref(
                &q_host,
                &k_host,
                &v_host,
                tc.batch,
                tc.hq,
                tc.hkv,
                tc.seq_len,
                tc.head_dim,
                scale,
                tc.causal,
                tc.apply_rope,
                rope_theta,
                tc.pos_offset,
                tc.layout,
            );
            let (dq_ref, dk_ref, dv_ref) = flash_attn_bwd_cpu_ref(
                &q_host,
                &k_host,
                &v_host,
                &o_ref,
                &do_host,
                &lse_ref,
                tc.batch,
                tc.hq,
                tc.hkv,
                tc.seq_len,
                tc.head_dim,
                scale,
                tc.causal,
                tc.apply_rope,
                rope_theta,
                tc.pos_offset,
                tc.layout,
            );

            arena.reset();
            let q_dev = arena.alloc_aligned(q_len * 4).unwrap();
            let k_dev = arena.alloc_aligned(kv_len * 4).unwrap();
            let v_dev = arena.alloc_aligned(kv_len * 4).unwrap();
            let o_dev = arena.alloc_aligned(q_len * 4).unwrap();
            let lse_dev = arena.alloc_aligned(lse_len * 4).unwrap();
            let do_dev = arena.alloc_aligned(q_len * 4).unwrap();
            let dvec_dev = arena.alloc_aligned(lse_len * 4).unwrap();
            let dq_dev = arena.alloc_aligned(q_len * 4).unwrap();
            let dk_dev = arena.alloc_aligned(kv_len * 4).unwrap();
            let dv_dev = arena.alloc_aligned(kv_len * 4).unwrap();

            // Pre-fill dq_dev with garbage to prove FlashAttnBwdKernel::launch zeroes it!
            arena.memset_u8_async(dq_dev, 0x5A, ctx.compute_stream()).unwrap();

            unsafe {
                arena.copy_htod_async(q_dev, f32_as_bytes(&q_host), ctx.compute_stream()).unwrap();
                arena.copy_htod_async(k_dev, f32_as_bytes(&k_host), ctx.compute_stream()).unwrap();
                arena.copy_htod_async(v_dev, f32_as_bytes(&v_host), ctx.compute_stream()).unwrap();
                arena.copy_htod_async(do_dev, f32_as_bytes(&do_host), ctx.compute_stream()).unwrap();
            }

            let fwd_args = FlashAttnFwdLaunchArgs {
                q: q_dev,
                k: k_dev,
                v: v_dev,
                o: o_dev,
                lse: lse_dev,
                batch: tc.batch,
                num_q_heads: tc.hq,
                num_kv_heads: tc.hkv,
                seq_len: tc.seq_len,
                scale,
                rope_theta,
                pos_offset: tc.pos_offset,
            };
            fwd.launch(&arena, ctx.compute_stream(), &fwd_args).unwrap();

            let bwd_args = FlashAttnBwdLaunchArgs {
                q: q_dev,
                k: k_dev,
                v: v_dev,
                o: o_dev,
                d_o: do_dev,
                lse: lse_dev,
                d_vec: dvec_dev,
                dq: dq_dev,
                dk: dk_dev,
                dv: dv_dev,
                batch: tc.batch,
                num_q_heads: tc.hq,
                num_kv_heads: tc.hkv,
                seq_len: tc.seq_len,
                scale,
                rope_theta,
                pos_offset: tc.pos_offset,
            };
            bwd.launch(&arena, ctx.compute_stream(), &bwd_args).unwrap();

            let mut o_bytes = vec![0u8; q_len * 4];
            let mut lse_bytes = vec![0u8; lse_len * 4];
            let mut dq_bytes = vec![0u8; q_len * 4];
            let mut dk_bytes = vec![0u8; kv_len * 4];
            let mut dv_bytes = vec![0u8; kv_len * 4];
            unsafe {
                arena.copy_dtoh_async(&mut o_bytes, o_dev, ctx.compute_stream()).unwrap();
                arena.copy_dtoh_async(&mut lse_bytes, lse_dev, ctx.compute_stream()).unwrap();
                arena.copy_dtoh_async(&mut dq_bytes, dq_dev, ctx.compute_stream()).unwrap();
                arena.copy_dtoh_async(&mut dk_bytes, dk_dev, ctx.compute_stream()).unwrap();
                arena.copy_dtoh_async(&mut dv_bytes, dv_dev, ctx.compute_stream()).unwrap();
            }
            ctx.compute_stream().synchronize().unwrap();

            let o_gpu = bytes_to_f32(&o_bytes);
            let lse_gpu = bytes_to_f32(&lse_bytes);
            let dq_gpu = bytes_to_f32(&dq_bytes);
            let dk_gpu = bytes_to_f32(&dk_bytes);
            let dv_gpu = bytes_to_f32(&dv_bytes);

            let o_st = compare_f32(&o_gpu, &o_ref);
            assert!(
                !o_st.has_nan_or_inf_mismatch && allclose_f32(&o_gpu, &o_ref, 2e-4, 2e-4),
                "case {ci} ({cfg:?} N={}) O mismatch: {o_st:?}",
                tc.seq_len
            );
            let lse_st = compare_f32(&lse_gpu, &lse_ref);
            assert!(
                !lse_st.has_nan_or_inf_mismatch && allclose_f32(&lse_gpu, &lse_ref, 2e-4, 2e-4),
                "case {ci} ({cfg:?} N={}) LSE mismatch: {lse_st:?}",
                tc.seq_len
            );
            let dq_st = compare_f32(&dq_gpu, &dq_ref);
            assert!(
                !dq_st.has_nan_or_inf_mismatch && allclose_f32(&dq_gpu, &dq_ref, 5e-4, 5e-4),
                "case {ci} ({cfg:?} N={}) dQ mismatch: {dq_st:?}",
                tc.seq_len
            );
            let dk_st = compare_f32(&dk_gpu, &dk_ref);
            assert!(
                !dk_st.has_nan_or_inf_mismatch && allclose_f32(&dk_gpu, &dk_ref, 5e-4, 5e-4),
                "case {ci} ({cfg:?} N={}) dK mismatch: {dk_st:?}",
                tc.seq_len
            );
            let dv_st = compare_f32(&dv_gpu, &dv_ref);
            assert!(
                !dv_st.has_nan_or_inf_mismatch && allclose_f32(&dv_gpu, &dv_ref, 5e-4, 5e-4),
                "case {ci} ({cfg:?} N={}) dV mismatch: {dv_st:?}",
                tc.seq_len
            );
        }
    }

    #[test]
    fn flash_attn_bwd_central_finite_difference_gradient_check() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");

        for &head_dim in &[64u32, 128] {
            let cfg = FlashAttnConfig {
                head_dim,
                causal: true,
                apply_rope: true,
                layout: FlashAttnLayout::Bnhd,
                arch: TargetArch::Sm61,
            };
            let fwd = FlashAttnFwdKernel::compile(&ctx, cfg).unwrap();
            let bwd = FlashAttnBwdKernel::compile(&ctx, cfg).unwrap();

            let (batch, hq, hkv, seq_len, pos_offset) = (1u32, 6u32, 2u32, 19u32, 7u32);
            let scale = 1.0 / (head_dim as f32).sqrt();
            let rope_theta = 10_000.0_f32;
            let q_len = (batch * hq * seq_len * head_dim) as usize;
            let kv_len = (batch * hkv * seq_len * head_dim) as usize;
            let lse_len = (batch * hq * seq_len) as usize;

            let q_host = det_f32(q_len, 71, 0.7);
            let k_host = det_f32(kv_len, 72, 0.7);
            let v_host = det_f32(kv_len, 73, 0.7);
            let do_host = det_f32(q_len, 74, 0.7);

            arena.reset();
            let q_dev = arena.alloc_aligned(q_len * 4).unwrap();
            let k_dev = arena.alloc_aligned(kv_len * 4).unwrap();
            let v_dev = arena.alloc_aligned(kv_len * 4).unwrap();
            let o_dev = arena.alloc_aligned(q_len * 4).unwrap();
            let lse_dev = arena.alloc_aligned(lse_len * 4).unwrap();
            let do_dev = arena.alloc_aligned(q_len * 4).unwrap();
            let dvec_dev = arena.alloc_aligned(lse_len * 4).unwrap();
            let dq_dev = arena.alloc_aligned(q_len * 4).unwrap();
            let dk_dev = arena.alloc_aligned(kv_len * 4).unwrap();
            let dv_dev = arena.alloc_aligned(kv_len * 4).unwrap();
            unsafe {
                arena.copy_htod_async(q_dev, f32_as_bytes(&q_host), ctx.compute_stream()).unwrap();
                arena.copy_htod_async(k_dev, f32_as_bytes(&k_host), ctx.compute_stream()).unwrap();
                arena.copy_htod_async(v_dev, f32_as_bytes(&v_host), ctx.compute_stream()).unwrap();
                arena.copy_htod_async(do_dev, f32_as_bytes(&do_host), ctx.compute_stream()).unwrap();
            }
            fwd.launch(
                &arena,
                ctx.compute_stream(),
                &FlashAttnFwdLaunchArgs {
                    q: q_dev,
                    k: k_dev,
                    v: v_dev,
                    o: o_dev,
                    lse: lse_dev,
                    batch,
                    num_q_heads: hq,
                    num_kv_heads: hkv,
                    seq_len,
                    scale,
                    rope_theta,
                    pos_offset,
                },
            )
            .unwrap();
            bwd.launch(
                &arena,
                ctx.compute_stream(),
                &FlashAttnBwdLaunchArgs {
                    q: q_dev,
                    k: k_dev,
                    v: v_dev,
                    o: o_dev,
                    d_o: do_dev,
                    lse: lse_dev,
                    d_vec: dvec_dev,
                    dq: dq_dev,
                    dk: dk_dev,
                    dv: dv_dev,
                    batch,
                    num_q_heads: hq,
                    num_kv_heads: hkv,
                    seq_len,
                    scale,
                    rope_theta,
                    pos_offset,
                },
            )
            .unwrap();

            let mut dq_bytes = vec![0u8; q_len * 4];
            let mut dk_bytes = vec![0u8; kv_len * 4];
            let mut dv_bytes = vec![0u8; kv_len * 4];
            unsafe {
                arena.copy_dtoh_async(&mut dq_bytes, dq_dev, ctx.compute_stream()).unwrap();
                arena.copy_dtoh_async(&mut dk_bytes, dk_dev, ctx.compute_stream()).unwrap();
                arena.copy_dtoh_async(&mut dv_bytes, dv_dev, ctx.compute_stream()).unwrap();
            }
            ctx.compute_stream().synchronize().unwrap();
            let dq_gpu = bytes_to_f32(&dq_bytes);
            let dk_gpu = bytes_to_f32(&dk_bytes);
            let dv_gpu = bytes_to_f32(&dv_bytes);

            let eval_loss = |q: &[f32], k: &[f32], v: &[f32]| -> f64 {
                let (o, _) = flash_attn_fwd_cpu_ref(
                    q,
                    k,
                    v,
                    batch,
                    hq,
                    hkv,
                    seq_len,
                    head_dim,
                    scale,
                    true,
                    true,
                    rope_theta,
                    pos_offset,
                    FlashAttnLayout::Bnhd,
                );
                o.iter()
                    .zip(do_host.iter())
                    .map(|(&oi, &doi)| (oi as f64) * (doi as f64))
                    .sum()
            };

            let eps = 1e-3_f32;
            // Sample coordinates across positions, heads, and even/odd RoPE pairs
            let sample_q_indices = [0, 1, 63, head_dim as usize + 2, q_len / 2, q_len - 2, q_len - 1];
            for &idx in &sample_q_indices {
                let mut qp = q_host.clone();
                let mut qm = q_host.clone();
                qp[idx] += eps;
                qm[idx] -= eps;
                let fd = (eval_loss(&qp, &k_host, &v_host) - eval_loss(&qm, &k_host, &v_host))
                    / (2.0 * eps as f64);
                let err = (dq_gpu[idx] as f64 - fd).abs();
                assert!(
                    err < 5e-3,
                    "D={head_dim} dQ[{idx}] fd={fd:.6} gpu={:.6} err={err:.6}",
                    dq_gpu[idx]
                );
            }
            let sample_kv_indices = [0, 1, 63, head_dim as usize + 3, kv_len / 2, kv_len - 2, kv_len - 1];
            for &idx in &sample_kv_indices {
                let mut kp = k_host.clone();
                let mut km = k_host.clone();
                kp[idx] += eps;
                km[idx] -= eps;
                let fd_k = (eval_loss(&q_host, &kp, &v_host) - eval_loss(&q_host, &km, &v_host))
                    / (2.0 * eps as f64);
                let err_k = (dk_gpu[idx] as f64 - fd_k).abs();
                assert!(
                    err_k < 5e-3,
                    "D={head_dim} dK[{idx}] fd={fd_k:.6} gpu={:.6} err={err_k:.6}",
                    dk_gpu[idx]
                );

                let mut vp = v_host.clone();
                let mut vm = v_host.clone();
                vp[idx] += eps;
                vm[idx] -= eps;
                let fd_v = (eval_loss(&q_host, &k_host, &vp) - eval_loss(&q_host, &k_host, &vm))
                    / (2.0 * eps as f64);
                let err_v = (dv_gpu[idx] as f64 - fd_v).abs();
                assert!(
                    err_v < 5e-3,
                    "D={head_dim} dV[{idx}] fd={fd_v:.6} gpu={:.6} err={err_v:.6}",
                    dv_gpu[idx]
                );
            }
        }
    }

    #[test]
    fn flash_attn_on_linear_vram_scaling_up_to_4096() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        // Tiny 64 MB arena: a naive O(N^2) attention matrix for B=1, H=8, N=4096 would require
        // 8 * 4096 * 4096 * 4 = 512 MB (8x larger than our entire arena!).
        let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");

        let cfg = FlashAttnConfig {
            head_dim: 64,
            causal: true,
            apply_rope: true,
            layout: FlashAttnLayout::Bnhd,
            arch: TargetArch::Sm61,
        };
        let fwd = FlashAttnFwdKernel::compile(&ctx, cfg).unwrap();
        let bwd = FlashAttnBwdKernel::compile(&ctx, cfg).unwrap();

        let (batch, hq, hkv, d) = (1u32, 8u32, 2u32, 64u32);
        let mut prev_ws = 0usize;
        for &n in &[512u32, 1024, 2048, 4096] {
            let lse_b = flash_attn_lse_bytes(batch, hq, n);
            let ws_b = flash_attn_workspace_bytes(batch, hq, n);
            assert_eq!(lse_b, (batch * hq * n * 4) as usize);
            assert_eq!(ws_b, (batch * hq * n * 4) as usize);
            if prev_ws > 0 {
                assert_eq!(lse_b + ws_b, prev_ws * 2, "must scale strictly linearly with N");
            }
            prev_ws = lse_b + ws_b;

            arena.reset();
            let q_bytes = (batch * hq * n * d * 4) as usize;
            let kv_bytes = (batch * hkv * n * d * 4) as usize;
            let q_dev = arena.alloc_aligned(q_bytes).unwrap();
            let k_dev = arena.alloc_aligned(kv_bytes).unwrap();
            let v_dev = arena.alloc_aligned(kv_bytes).unwrap();
            let o_dev = arena.alloc_aligned(q_bytes).unwrap();
            let lse_dev = arena.alloc_aligned(lse_b).unwrap();
            let do_dev = arena.alloc_aligned(q_bytes).unwrap();
            let dvec_dev = arena.alloc_aligned(ws_b).unwrap();
            let dq_dev = arena.alloc_aligned(q_bytes).unwrap();
            let dk_dev = arena.alloc_aligned(kv_bytes).unwrap();
            let dv_dev = arena.alloc_aligned(kv_bytes).unwrap();

            // Zero inputs and run forward + backward cleanly at N=4096 inside 64 MB arena
            arena.memset_zero_async(q_dev, ctx.compute_stream()).unwrap();
            arena.memset_zero_async(k_dev, ctx.compute_stream()).unwrap();
            arena.memset_zero_async(v_dev, ctx.compute_stream()).unwrap();
            arena.memset_zero_async(do_dev, ctx.compute_stream()).unwrap();

            let scale = 1.0 / (d as f32).sqrt();
            fwd.launch(
                &arena,
                ctx.compute_stream(),
                &FlashAttnFwdLaunchArgs {
                    q: q_dev,
                    k: k_dev,
                    v: v_dev,
                    o: o_dev,
                    lse: lse_dev,
                    batch,
                    num_q_heads: hq,
                    num_kv_heads: hkv,
                    seq_len: n,
                    scale,
                    rope_theta: 10_000.0,
                    pos_offset: 0,
                },
            )
            .unwrap();
            bwd.launch(
                &arena,
                ctx.compute_stream(),
                &FlashAttnBwdLaunchArgs {
                    q: q_dev,
                    k: k_dev,
                    v: v_dev,
                    o: o_dev,
                    d_o: do_dev,
                    lse: lse_dev,
                    d_vec: dvec_dev,
                    dq: dq_dev,
                    dk: dk_dev,
                    dv: dv_dev,
                    batch,
                    num_q_heads: hq,
                    num_kv_heads: hkv,
                    seq_len: n,
                    scale,
                    rope_theta: 10_000.0,
                    pos_offset: 0,
                },
            )
            .unwrap();
            ctx.compute_stream().synchronize().unwrap();
            // Verify LSE for zero inputs under causal attention: row i has i+1 keys -> L[i] = ln(i+1)
            let mut lse_bytes = vec![0u8; lse_b];
            unsafe {
                arena
                    .copy_dtoh_async(&mut lse_bytes, lse_dev, ctx.compute_stream())
                    .unwrap();
            }
            ctx.compute_stream().synchronize().unwrap();
            let lse_gpu = bytes_to_f32(&lse_bytes);
            let last_lse = lse_gpu[(n - 1) as usize];
            let expected_last = (n as f32).ln();
            assert!(
                (last_lse - expected_last).abs() < 1e-4,
                "N={n} causal zero-input LSE[N-1] expected {expected_last}, got {last_lse}"
            );
        }
    }

    #[test]
    fn flash_attn_oob_canary_guards_untouched() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");

        const CANARY: u8 = 0xA5;
        const GUARD: usize = 256; // 256-byte guard before & after (preserves 16B alignment)

        for &head_dim in &[64u32, 128] {
            let cfg = FlashAttnConfig {
                head_dim,
                causal: true,
                apply_rope: true,
                layout: FlashAttnLayout::Bnhd,
                arch: TargetArch::Sm61,
            };
            let fwd = FlashAttnFwdKernel::compile(&ctx, cfg).unwrap();
            let bwd = FlashAttnBwdKernel::compile(&ctx, cfg).unwrap();

            let (batch, hq, hkv, n) = (1u32, 4u32, 2u32, 37u32);
            let q_bytes = (batch * hq * n * head_dim * 4) as usize;
            let kv_bytes = (batch * hkv * n * head_dim * 4) as usize;
            let lse_bytes = flash_attn_lse_bytes(batch, hq, n);

            arena.reset();
            let q_dev = arena.alloc_aligned(q_bytes).unwrap();
            let k_dev = arena.alloc_aligned(kv_bytes).unwrap();
            let v_dev = arena.alloc_aligned(kv_bytes).unwrap();
            let do_dev = arena.alloc_aligned(q_bytes).unwrap();

            let alloc_guarded = |arena: &mut VramArena, payload: usize| -> (BufferSlice, BufferSlice) {
                let full = arena.alloc_aligned(GUARD + payload + GUARD).unwrap();
                let inner = full.subslice(GUARD, payload).unwrap();
                (full, inner)
            };
            let (o_full, o_dev) = alloc_guarded(&mut arena, q_bytes);
            let (lse_full, lse_dev) = alloc_guarded(&mut arena, lse_bytes);
            let (dvec_full, dvec_dev) = alloc_guarded(&mut arena, lse_bytes);
            let (dq_full, dq_dev) = alloc_guarded(&mut arena, q_bytes);
            let (dk_full, dk_dev) = alloc_guarded(&mut arena, kv_bytes);
            let (dv_full, dv_dev) = alloc_guarded(&mut arena, kv_bytes);

            for &full in &[o_full, lse_full, dvec_full, dq_full, dk_full, dv_full] {
                arena.memset_u8_async(full, CANARY, ctx.compute_stream()).unwrap();
            }

            let q_h = det_f32(q_bytes / 4, 1, 0.5);
            let k_h = det_f32(kv_bytes / 4, 2, 0.5);
            let v_h = det_f32(kv_bytes / 4, 3, 0.5);
            let do_h = det_f32(q_bytes / 4, 4, 0.5);
            unsafe {
                arena.copy_htod_async(q_dev, f32_as_bytes(&q_h), ctx.compute_stream()).unwrap();
                arena.copy_htod_async(k_dev, f32_as_bytes(&k_h), ctx.compute_stream()).unwrap();
                arena.copy_htod_async(v_dev, f32_as_bytes(&v_h), ctx.compute_stream()).unwrap();
                arena.copy_htod_async(do_dev, f32_as_bytes(&do_h), ctx.compute_stream()).unwrap();
            }

            let scale = 1.0 / (head_dim as f32).sqrt();
            fwd.launch(
                &arena,
                ctx.compute_stream(),
                &FlashAttnFwdLaunchArgs {
                    q: q_dev,
                    k: k_dev,
                    v: v_dev,
                    o: o_dev,
                    lse: lse_dev,
                    batch,
                    num_q_heads: hq,
                    num_kv_heads: hkv,
                    seq_len: n,
                    scale,
                    rope_theta: 10_000.0,
                    pos_offset: 3,
                },
            )
            .unwrap();
            bwd.launch(
                &arena,
                ctx.compute_stream(),
                &FlashAttnBwdLaunchArgs {
                    q: q_dev,
                    k: k_dev,
                    v: v_dev,
                    o: o_dev,
                    d_o: do_dev,
                    lse: lse_dev,
                    d_vec: dvec_dev,
                    dq: dq_dev,
                    dk: dk_dev,
                    dv: dv_dev,
                    batch,
                    num_q_heads: hq,
                    num_kv_heads: hkv,
                    seq_len: n,
                    scale,
                    rope_theta: 10_000.0,
                    pos_offset: 3,
                },
            )
            .unwrap();

            for (name, full, payload) in [
                ("O", o_full, q_bytes),
                ("LSE", lse_full, lse_bytes),
                ("D_vec", dvec_full, lse_bytes),
                ("dQ", dq_full, q_bytes),
                ("dK", dk_full, kv_bytes),
                ("dV", dv_full, kv_bytes),
            ] {
                let mut host = vec![0u8; full.len];
                unsafe {
                    arena.copy_dtoh_async(&mut host, full, ctx.compute_stream()).unwrap();
                }
                ctx.compute_stream().synchronize().unwrap();
                assert!(
                    host[..GUARD].iter().all(|&b| b == CANARY),
                    "D={head_dim} {name} leading canary corrupted!"
                );
                assert!(
                    host[GUARD + payload..].iter().all(|&b| b == CANARY),
                    "D={head_dim} {name} trailing canary corrupted!"
                );
            }
        }
    }

    #[test]
    fn flash_attn_packed_qkv_strided_matches_contiguous() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");

        const CANARY: u8 = 0x5C;
        const GUARD: usize = 256;

        // Cover D=64 & D=128, MHA & GQA, causal/RoPE on & off, odd seq_len & multi-batch.
        let cases = [
            (64u32, true, true, 2u32, 4u32, 4u32, 37u32, 11u32),
            (64u32, true, true, 2u32, 6u32, 2u32, 65u32, 23u32),
            (64u32, false, false, 1u32, 4u32, 4u32, 49u32, 0u32),
            (128u32, true, true, 2u32, 4u32, 4u32, 37u32, 7u32),
            (128u32, true, true, 1u32, 6u32, 2u32, 65u32, 19u32),
        ];

        for (ci, &(head_dim, causal, apply_rope, batch, hq, hkv, seq_len, pos_offset)) in
            cases.iter().enumerate()
        {
            let cfg = FlashAttnConfig {
                head_dim,
                causal,
                apply_rope,
                layout: FlashAttnLayout::Bnhd,
                arch: TargetArch::Sm61,
            };
            let fwd = FlashAttnFwdKernel::compile(&ctx, cfg).unwrap();
            let bwd = FlashAttnBwdKernel::compile(&ctx, cfg).unwrap();

            let tokens = (batch * seq_len) as usize;
            let dq_dim = (hq * head_dim) as usize;
            let dkv_dim = (hkv * head_dim) as usize;
            let qkv_dim = dq_dim + 2 * dkv_dim;

            let q_host = det_f32(tokens * dq_dim, ci * 13 + 1, 0.7);
            let k_host = det_f32(tokens * dkv_dim, ci * 13 + 2, 0.7);
            let v_host = det_f32(tokens * dkv_dim, ci * 13 + 3, 0.7);
            let do_host = det_f32(tokens * dq_dim, ci * 13 + 4, 0.7);

            // Pack [Q | K | V] row-by-row into [B*N, D_q + 2*D_kv]
            let mut qkv_host = vec![0.0f32; tokens * qkv_dim];
            for t in 0..tokens {
                let dst = &mut qkv_host[t * qkv_dim..(t + 1) * qkv_dim];
                dst[..dq_dim].copy_from_slice(&q_host[t * dq_dim..(t + 1) * dq_dim]);
                dst[dq_dim..dq_dim + dkv_dim]
                    .copy_from_slice(&k_host[t * dkv_dim..(t + 1) * dkv_dim]);
                dst[dq_dim + dkv_dim..]
                    .copy_from_slice(&v_host[t * dkv_dim..(t + 1) * dkv_dim]);
            }

            let q_bytes = tokens * dq_dim * 4;
            let kv_bytes = tokens * dkv_dim * 4;
            let qkv_bytes = tokens * qkv_dim * 4;
            let lse_bytes = flash_attn_lse_bytes(batch, hq, seq_len);
            let scale = 1.0 / (head_dim as f32).sqrt();
            let rope_theta = 10_000.0_f32;

            arena.reset();
            // Contiguous buffers
            let q_dev = arena.alloc_aligned(q_bytes).unwrap();
            let k_dev = arena.alloc_aligned(kv_bytes).unwrap();
            let v_dev = arena.alloc_aligned(kv_bytes).unwrap();
            let do_dev = arena.alloc_aligned(q_bytes).unwrap();
            let o_contig = arena.alloc_aligned(q_bytes).unwrap();
            let lse_contig = arena.alloc_aligned(lse_bytes).unwrap();
            let dvec_dev = arena.alloc_aligned(lse_bytes).unwrap();
            let dq_contig = arena.alloc_aligned(q_bytes).unwrap();
            let dk_contig = arena.alloc_aligned(kv_bytes).unwrap();
            let dv_contig = arena.alloc_aligned(kv_bytes).unwrap();

            // Packed QKV + guarded packed dQKV buffers
            let qkv_dev = arena.alloc_aligned(qkv_bytes).unwrap();
            let o_packed = arena.alloc_aligned(q_bytes).unwrap();
            let lse_packed = arena.alloc_aligned(lse_bytes).unwrap();
            let dqkv_full = arena.alloc_aligned(GUARD + qkv_bytes + GUARD).unwrap();
            let dqkv_dev = dqkv_full.subslice(GUARD, qkv_bytes).unwrap();
            arena
                .memset_u8_async(dqkv_full, CANARY, ctx.compute_stream())
                .unwrap();

            unsafe {
                arena
                    .copy_htod_async(q_dev, f32_as_bytes(&q_host), ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_htod_async(k_dev, f32_as_bytes(&k_host), ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_htod_async(v_dev, f32_as_bytes(&v_host), ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_htod_async(do_dev, f32_as_bytes(&do_host), ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_htod_async(qkv_dev, f32_as_bytes(&qkv_host), ctx.compute_stream())
                    .unwrap();
            }

            // 1. Run contiguous fwd + bwd
            fwd.launch(
                &arena,
                ctx.compute_stream(),
                &FlashAttnFwdLaunchArgs {
                    q: q_dev,
                    k: k_dev,
                    v: v_dev,
                    o: o_contig,
                    lse: lse_contig,
                    batch,
                    num_q_heads: hq,
                    num_kv_heads: hkv,
                    seq_len,
                    scale,
                    rope_theta,
                    pos_offset,
                },
            )
            .unwrap();
            bwd.launch(
                &arena,
                ctx.compute_stream(),
                &FlashAttnBwdLaunchArgs {
                    q: q_dev,
                    k: k_dev,
                    v: v_dev,
                    o: o_contig,
                    d_o: do_dev,
                    lse: lse_contig,
                    d_vec: dvec_dev,
                    dq: dq_contig,
                    dk: dk_contig,
                    dv: dv_contig,
                    batch,
                    num_q_heads: hq,
                    num_kv_heads: hkv,
                    seq_len,
                    scale,
                    rope_theta,
                    pos_offset,
                },
            )
            .unwrap();

            // 2. Run zero-copy strided packed-QKV fwd + bwd
            let (q_v, k_v, v_v, strides) =
                flash_attn_packed_qkv_views(qkv_dev, hq, hkv, head_dim).unwrap();
            let (dq_v, dk_v, dv_v, _) =
                flash_attn_packed_qkv_views(dqkv_dev, hq, hkv, head_dim).unwrap();
            fwd.launch_with_strides(
                &arena,
                ctx.compute_stream(),
                &FlashAttnFwdLaunchArgs {
                    q: q_v,
                    k: k_v,
                    v: v_v,
                    o: o_packed,
                    lse: lse_packed,
                    batch,
                    num_q_heads: hq,
                    num_kv_heads: hkv,
                    seq_len,
                    scale,
                    rope_theta,
                    pos_offset,
                },
                Some(strides),
            )
            .unwrap();
            bwd.launch_with_strides(
                &arena,
                ctx.compute_stream(),
                &FlashAttnBwdLaunchArgs {
                    q: q_v,
                    k: k_v,
                    v: v_v,
                    o: o_packed,
                    d_o: do_dev,
                    lse: lse_packed,
                    d_vec: dvec_dev,
                    dq: dq_v,
                    dk: dk_v,
                    dv: dv_v,
                    batch,
                    num_q_heads: hq,
                    num_kv_heads: hkv,
                    seq_len,
                    scale,
                    rope_theta,
                    pos_offset,
                },
                Some(strides),
            )
            .unwrap();

            let mut o_c_b = vec![0u8; q_bytes];
            let mut lse_c_b = vec![0u8; lse_bytes];
            let mut dq_c_b = vec![0u8; q_bytes];
            let mut dk_c_b = vec![0u8; kv_bytes];
            let mut dv_c_b = vec![0u8; kv_bytes];
            let mut o_p_b = vec![0u8; q_bytes];
            let mut lse_p_b = vec![0u8; lse_bytes];
            let mut dqkv_full_b = vec![0u8; dqkv_full.len];
            unsafe {
                arena
                    .copy_dtoh_async(&mut o_c_b, o_contig, ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_dtoh_async(&mut lse_c_b, lse_contig, ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_dtoh_async(&mut dq_c_b, dq_contig, ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_dtoh_async(&mut dk_c_b, dk_contig, ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_dtoh_async(&mut dv_c_b, dv_contig, ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_dtoh_async(&mut o_p_b, o_packed, ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_dtoh_async(&mut lse_p_b, lse_packed, ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_dtoh_async(&mut dqkv_full_b, dqkv_full, ctx.compute_stream())
                    .unwrap();
            }
            ctx.compute_stream().synchronize().unwrap();

            assert!(
                dqkv_full_b[..GUARD].iter().all(|&b| b == CANARY),
                "case {ci}: packed dQKV leading canary corrupted"
            );
            assert!(
                dqkv_full_b[GUARD + qkv_bytes..]
                    .iter()
                    .all(|&b| b == CANARY),
                "case {ci}: packed dQKV trailing canary corrupted"
            );

            let o_c = bytes_to_f32(&o_c_b);
            let lse_c = bytes_to_f32(&lse_c_b);
            let dq_c = bytes_to_f32(&dq_c_b);
            let dk_c = bytes_to_f32(&dk_c_b);
            let dv_c = bytes_to_f32(&dv_c_b);
            let o_p = bytes_to_f32(&o_p_b);
            let lse_p = bytes_to_f32(&lse_p_b);
            let dqkv_p = bytes_to_f32(&dqkv_full_b[GUARD..GUARD + qkv_bytes]);

            assert_eq!(o_c, o_p, "case {ci}: packed QKV O must match contiguous bit-for-bit");
            assert_eq!(
                lse_c, lse_p,
                "case {ci}: packed QKV LSE must match contiguous bit-for-bit"
            );

            // Unpack dQ, dK, dV from dqkv_p and compare against contiguous
            let mut dq_p = vec![0.0f32; tokens * dq_dim];
            let mut dk_p = vec![0.0f32; tokens * dkv_dim];
            let mut dv_p = vec![0.0f32; tokens * dkv_dim];
            for t in 0..tokens {
                let src = &dqkv_p[t * qkv_dim..(t + 1) * qkv_dim];
                dq_p[t * dq_dim..(t + 1) * dq_dim].copy_from_slice(&src[..dq_dim]);
                dk_p[t * dkv_dim..(t + 1) * dkv_dim]
                    .copy_from_slice(&src[dq_dim..dq_dim + dkv_dim]);
                dv_p[t * dkv_dim..(t + 1) * dkv_dim]
                    .copy_from_slice(&src[dq_dim + dkv_dim..]);
            }

            let dq_diff = dq_c
                .iter()
                .zip(dq_p.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                dq_diff <= 1e-6,
                "case {ci}: packed dQ max diff {dq_diff} > 1e-6"
            );
            assert_eq!(
                dk_c, dk_p,
                "case {ci}: packed dK must match contiguous bit-for-bit"
            );
            assert_eq!(
                dv_c, dv_p,
                "case {ci}: packed dV must match contiguous bit-for-bit"
            );
        }
    }
}
