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
            64 => (128, 64),
            _ => (64, 128),
        }
    }

    /// Backward tile `(Br, Bc)` for this `head_dim`.
    #[inline]
    pub const fn bwd_tile(&self) -> (u32, u32) {
        (64, 64)
    }

    /// Static shared memory bytes required by the forward kernel.
    #[inline]
    pub const fn fwd_smem_bytes(&self) -> u32 {
        // Exact 48 KB (49,152 B -> 2 CTAs/SM = 25% occ on sm_61 and sm_52):
        // - D=64  (Br=128, Bc=64,  8x4 outer-product):
        //     Q_T[64][128] (32 KB) + K_T[64][64] (16 KB) during S,
        //     reused as P_T[16][128] (8 KB) + double-buffered V_qtr_0/1[16][64] (4 KB + 4 KB) during PV.
        // - D=128 (Br=64,  Bc=128, 4x8 outer-product):
        //     Q_T[128][64] (32 KB) + K_T_chunk[32][128] (16 KB, 4 chunks) during S,
        //     reused as P_T[16][68] (4,352 B) + V_blk[16][128] (8,192 B) during PV.
        49_152
    }

    /// Static shared memory bytes required by the backward main kernel.
    #[inline]
    pub const fn bwd_smem_bytes(&self) -> u32 {
        // Exact 48 KB (49,152 B -> 2 CTAs/SM = 25% occ on sm_61 and sm_52):
        // Three 16 KB (64 x 64) XOR-swizzled slots reused across the 5 backward matmuls.
        49_152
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
// 1. Forward PTX Generator & Kernel (SIMT FlashAttention-2, D=64 128x64 & D=128 64x128)
// ============================================================================


/// Emits prefetching 1 `v4` per thread of a `[16 x 64]` V quarter-tile (for `D = 64, Br = 128`)
/// into destination registers `dst[0..4]`.
fn emit_d64_prefetch_vqtr(
    out: &mut String,
    q_idx: u32,
    dst: [&str; 4],
    label_prefix: &str,
) {
    writeln!(out, "    shl.b32 %r_tmp0, %r_k_blk, 6;").unwrap();
    if q_idx > 0 {
        writeln!(out, "    add.u32 %r_tmp0, %r_tmp0, {};", q_idx * 16).unwrap();
    }
    writeln!(out, "    add.u32 %r_gr, %r_tmp0, %r_ty;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_in, %r_gr, %r_seq_len;").unwrap();
    writeln!(out, "    @!%p_in bra {label_prefix}_Z;").unwrap();
    writeln!(
        out,
        "    mad.wide.u32 %rd_addr, %r_gr, %r_kv_rstride, %rd_v;"
    )
    .unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp0;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [%rd_addr];",
        dst[0], dst[1], dst[2], dst[3]
    )
    .unwrap();
    writeln!(out, "    bra {label_prefix}_DONE;").unwrap();
    writeln!(out, "{label_prefix}_Z:").unwrap();
    for dreg in dst {
        writeln!(out, "    mov.f32 {dreg}, 0f00000000;").unwrap();
    }
    writeln!(out, "{label_prefix}_DONE:").unwrap();
}

/// Emits `D = 64, Br = 128, Bc = 64` (`8 x 4` outer-product = `10.67` FMA/LDS, full `K_T[64][64]`,
/// zero-bank-conflict `(w, w_r)` K transpose, double-buffered prefetched `V_qtr`, software-pipelined
/// `S` & `PV` loops, `<= 128` regs = 25% occ) FlashAttention-2 Forward PTX kernel.
fn emit_flash_attn_fwd_d64_ptx(config: FlashAttnConfig, kernel_name: &str) -> Result<String> {
    let total_smem = config.fwd_smem_bytes();
    debug_assert_eq!(total_smem, 49_152);
    // Exact 49,152 B = 48 KB SMEM layout (2 CTAs/SM on sm_61 & sm_52):
    //   Q_T[64][128]:     0      .. 32,768  (row stride 512 B, 0 read conflicts, 0 swizzle)
    //   During S = Q @ K^T:
    //     K_T[64][64]:    32,768 .. 49,152  (full 64 dims in 1 load! permuted XOR swizzle, 0 read conflicts)
    //   During O += P @ V (reuses 32,768..49,152):
    //     P_T[16][128]:   32,768 .. 40,960  (XOR-swizzled, 0 read conflicts, warp-exclusive cols!)
    //     V_qtr_0[16][64]:40,960 .. 45,056  (linear, 0 conflicts)
    //     V_qtr_1[16][64]:45,056 .. 49,152  (linear, 0 conflicts)
    let off_k: u32 = 32_768;
    let off_p: u32 = 32_768;
    let off_v0: u32 = 40_960;
    let off_v1: u32 = 45_056;

    let log2e_hex = f32_hex(LOG2E_F32);
    let ln2_hex = f32_hex(LN2_F32);

    let mut out = String::with_capacity(32 * 1024);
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

    writeln!(
        out,
        "    .reg .pred %p_in, %p_loop, %p_full, %p_kpref, %p_m, %p_tmp, %p_tx0;"
    )
    .unwrap();
    writeln!(out, "    .reg .u32 %r_tid, %r_ty, %r_tx, %r_smem, %r_soff;").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_b, %r_hq, %r_hkv, %r_hq_cnt, %r_hkv_cnt, %r_gqa;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_seq_len, %r_q_blk, %r_k_blk, %r_num_k_blks, %r_num_full_k_blks;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_q_rstride, %r_kv_rstride, %r_hidx, %r_pos_off, %r_pos;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_gr, %r_row, %r_col0, %r_k, %r_shfl, %r_tmp0, %r_tmp1;"
    )
    .unwrap();
    writeln!(out, "    .reg .u32 %r_q_ptr, %r_k_row, %r_k_ptr, %r_p_ptr0, %r_p_ptr2, %r_v_ptr;").unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_q, %rd_k, %rd_v, %rd_o, %rd_lse, %rd_addr, %rd_tmp0, %rd_tmp1;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %f_scale, %f_scale_l2e, %f_rope_step, %f_pos, %f_tmp0, %f_tmp1;"
    )
    .unwrap();
    writeln!(out, "    .reg .f32 %f_ld0, %f_ld1, %f_ld2, %f_ld3;").unwrap();
    // 16 outer-product fragment regs: Q/P (8 regs) + double-buffered K/V (8 regs)
    writeln!(out, "    .reg .f32 %f_qa0, %f_qa1, %f_qa2, %f_qa3;").unwrap();
    writeln!(out, "    .reg .f32 %f_qb0, %f_qb1, %f_qb2, %f_qb3;").unwrap();
    writeln!(out, "    .reg .f32 %f_ka0, %f_ka1, %f_ka2, %f_ka3;").unwrap();
    writeln!(out, "    .reg .f32 %f_kb0, %f_kb1, %f_kb2, %f_kb3;").unwrap();
    writeln!(
        out,
        "    .reg .f32 %f_mij, %f_mnew, %f_alpha, %f_lij, %f_peer, %f_inv_l;"
    )
    .unwrap();
    if config.apply_rope {
        writeln!(
            out,
            "    .reg .f32 %f_ang, %f_t, %f_nt, %f_sin, %f_cos, %f_r0, %f_r1, %f_nsin;"
        )
        .unwrap();
        writeln!(out, "    .reg .f32 %f_freq_0_0, %f_freq_0_1;").unwrap();
    }
    for r in 0..8u32 {
        writeln!(out, "    .reg .f32 %f_m_{r}, %f_l_{r};").unwrap();
        writeln!(
            out,
            "    .reg .f32 %f_s_{r}_0, %f_s_{r}_1, %f_s_{r}_2, %f_s_{r}_3;"
        )
        .unwrap();
        writeln!(
            out,
            "    .reg .f32 %f_o_{r}_0_0, %f_o_{r}_0_1, %f_o_{r}_0_2, %f_o_{r}_0_3;"
        )
        .unwrap();
    }

    // Load parameters (defer O/LSE to epilogue)
    writeln!(out, "    ld.param.u64 %rd_q, [p_q];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_k, [p_k];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_v, [p_v];").unwrap();
    writeln!(out, "    ld.param.u32 %r_hq_cnt, [p_num_q_heads];").unwrap();
    writeln!(out, "    ld.param.u32 %r_hkv_cnt, [p_num_kv_heads];").unwrap();
    writeln!(out, "    ld.param.u32 %r_gqa, [p_gqa_ratio];").unwrap();
    writeln!(out, "    ld.param.u32 %r_seq_len, [p_seq_len];").unwrap();
    writeln!(out, "    ld.param.f32 %f_scale, [p_scale];").unwrap();
    writeln!(
        out,
        "    mul.rn.f32 %f_scale_l2e, %f_scale, {log2e_hex};"
    )
    .unwrap();
    if config.apply_rope {
        writeln!(out, "    ld.param.f32 %f_rope_step, [p_rope_step];").unwrap();
        writeln!(out, "    ld.param.u32 %r_pos_off, [p_pos_offset];").unwrap();
    }

    // Coordinates
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    shr.u32 %r_ty, %r_tid, 4;").unwrap();
    writeln!(out, "    and.b32 %r_tx, %r_tid, 15;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    if config.causal {
        writeln!(out, "    mov.u32 %r_tmp0, %nctaid.x;").unwrap();
        writeln!(out, "    sub.u32 %r_tmp0, %r_tmp0, 1;").unwrap();
        writeln!(out, "    mov.u32 %r_tmp1, %ctaid.x;").unwrap();
        writeln!(out, "    sub.u32 %r_q_blk, %r_tmp0, %r_tmp1;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_q_blk, %ctaid.x;").unwrap();
    }
    writeln!(out, "    mov.u32 %r_hq, %ctaid.y;").unwrap();
    writeln!(out, "    mov.u32 %r_b, %ctaid.z;").unwrap();
    writeln!(out, "    div.u32 %r_hkv, %r_hq, %r_gqa;").unwrap();

    // Advance Q, K, V pointers to (b, h)
    match config.layout {
        FlashAttnLayout::Bhnd => {
            emit_head_base_and_stride(
                &mut out,
                config.layout,
                64,
                "%r_b",
                "%r_hq",
                "%r_hq_cnt",
                "%r_seq_len",
                "%rd_tmp0",
                "%r_q_rstride",
            );
            writeln!(out, "    add.u64 %rd_q, %rd_q, %rd_tmp0;").unwrap();
            emit_head_base_and_stride(
                &mut out,
                config.layout,
                64,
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
                64,
                "%r_b",
                "%r_hq",
                "%r_seq_len",
                "%r_q_rstride",
                "%rd_tmp0",
            );
            writeln!(out, "    add.u64 %rd_q, %rd_q, %rd_tmp0;").unwrap();

            writeln!(out, "    ld.param.u32 %r_kv_rstride, [p_k_rstride_bytes];").unwrap();
            emit_bnhd_head_base_with_stride(
                &mut out,
                64,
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
                64,
                "%r_b",
                "%r_hkv",
                "%r_seq_len",
                "%r_kv_rstride",
                "%rd_tmp0",
            );
            writeln!(out, "    add.u64 %rd_v, %rd_v, %rd_tmp0;").unwrap();
        }
    }

    if config.apply_rope {
        // Shared by both LD_Q and LD_K (only 2 freq regs!)
        emit_precompute_rope_freqs(&mut out, 1);
    }

    // Load Q[128][64] transposed into Q_T[64][128] (row stride 512 B, 0 conflicts on read!)
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 11;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp1, %r_ty, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_tmp0;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_tmp1;").unwrap();

    for it in 0..8u32 {
        let row_add = it * 16;
        let col_byte_add = row_add * 4;
        writeln!(out, "    shl.b32 %r_tmp0, %r_q_blk, 7;").unwrap();
        writeln!(out, "    add.u32 %r_gr, %r_tmp0, %r_ty;").unwrap();
        if row_add > 0 {
            writeln!(out, "    add.u32 %r_gr, %r_gr, {row_add};").unwrap();
        }
        writeln!(out, "    setp.lt.u32 %p_in, %r_gr, %r_seq_len;").unwrap();
        writeln!(out, "    @!%p_in bra LD_QT_Z_{it};").unwrap();

        writeln!(
            out,
            "    mad.wide.u32 %rd_addr, %r_gr, %r_q_rstride, %rd_q;"
        )
        .unwrap();
        writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_tmp0;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp0;").unwrap();
        writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%f_ld0, %f_ld1, %f_ld2, %f_ld3}}, [%rd_addr];"
        )
        .unwrap();
        if config.apply_rope {
            writeln!(out, "    add.u32 %r_pos, %r_gr, %r_pos_off;").unwrap();
            writeln!(out, "    cvt.rn.f32.u32 %f_pos, %r_pos;").unwrap();
            emit_rope_pair(&mut out, "%f_ld0", "%f_ld1", "%f_pos", "%f_freq_0_0", false);
            emit_rope_pair(&mut out, "%f_ld2", "%f_ld3", "%f_pos", "%f_freq_0_1", false);
        }
        for u in 0..4u32 {
            writeln!(out, "    mul.rn.f32 %f_ld{u}, %f_ld{u}, %f_scale_l2e;").unwrap();
            let off = u * 512 + col_byte_add;
            if off == 0 {
                writeln!(out, "    st.shared.f32 [%r_soff], %f_ld{u};").unwrap();
            } else {
                writeln!(out, "    st.shared.f32 [%r_soff+{off}], %f_ld{u};").unwrap();
            }
        }
        writeln!(out, "    bra LD_QT_DONE_{it};").unwrap();
        writeln!(out, "LD_QT_Z_{it}:").unwrap();
        writeln!(out, "    mov.f32 %f_ld0, 0f00000000;").unwrap();
        for u in 0..4u32 {
            let off = u * 512 + col_byte_add;
            if off == 0 {
                writeln!(out, "    st.shared.f32 [%r_soff], %f_ld0;").unwrap();
            } else {
                writeln!(out, "    st.shared.f32 [%r_soff+{off}], %f_ld0;").unwrap();
            }
        }
        writeln!(out, "LD_QT_DONE_{it}:").unwrap();
    }

    // Initialize O[8][4], m[8], l[8]
    for r in 0..8u32 {
        writeln!(out, "    mov.f32 %f_m_{r}, 0fFF800000;").unwrap();
        writeln!(out, "    mov.f32 %f_l_{r}, 0f00000000;").unwrap();
        for j in 0..4u32 {
            writeln!(out, "    mov.f32 %f_o_{r}_0_{j}, 0f00000000;").unwrap();
        }
    }

    // KV block bounds (Br = 128, Bc = 64)
    writeln!(out, "    add.u32 %r_tmp0, %r_seq_len, 63;").unwrap();
    writeln!(out, "    shr.u32 %r_num_k_blks, %r_tmp0, 6;").unwrap();
    writeln!(out, "    shr.u32 %r_num_full_k_blks, %r_seq_len, 6;").unwrap();
    if config.causal {
        writeln!(out, "    shl.b32 %r_tmp0, %r_q_blk, 1;").unwrap();
        writeln!(out, "    add.u32 %r_tmp1, %r_tmp0, 2;").unwrap();
        writeln!(out, "    min.u32 %r_num_k_blks, %r_num_k_blks, %r_tmp1;").unwrap();
        writeln!(
            out,
            "    min.u32 %r_num_full_k_blks, %r_num_full_k_blks, %r_tmp0;"
        )
        .unwrap();
    }

    // Main KV block loop
    writeln!(out, "    mov.u32 %r_k_blk, 0;").unwrap();
    writeln!(out, "    setp.eq.u32 %p_kpref, %r_k_blk, 1;").unwrap(); // false initially
    writeln!(out, "K_LOOP:").unwrap();
    writeln!(out, "    setp.lt.u32 %p_loop, %r_k_blk, %r_num_k_blks;").unwrap();
    writeln!(out, "    @!%p_loop bra K_LOOP_END;").unwrap();
    writeln!(
        out,
        "    setp.lt.u32 %p_full, %r_k_blk, %r_num_full_k_blks;"
    )
    .unwrap();

    // Load FULL K[64][64] into K_T[64][64] at off_k = 32,768 (1 single load + 1 bar.sync!)
    // Zero-bank-conflict (w, w_r) K_T store mapping:
    //   w = tid >> 5 (0..7), w_r = (tid >> 3) & 3 (0..3), r_kcol = tid & 7 (0..7)
    //   row_base = (w_r << 4) + w; grp0: row_base, grp1: row_base + 8; lo: d=0..31, hi: d=32..63
    //   soff = smem + off_k + (r_kcol << 10) + ((w ^ r_kcol) << 4) + (w_r << 2)
    //   (it=0..3 offsets: +0, +128, +8192, +8320 -> ALL 32 BANKS on st.shared.f32, 0 conflicts!)
    if config.layout == FlashAttnLayout::Bnhd {
        writeln!(out, "    ld.param.u32 %r_kv_rstride, [p_k_rstride_bytes];").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_kv_rstride, 256;").unwrap();
    }
    if config.apply_rope {
        writeln!(out, "    ld.param.u32 %r_pos_off, [p_pos_offset];").unwrap();
        // Convergent warp shuffle to fetch RoPE freqs for r_kcol (d=0..31) & r_kcol+8 (d=32..63)
        // into dead %f_qa0..3 (0 extra regs, 0 ex2!)
        writeln!(out, "    and.b32 %r_tmp1, %r_tid, 7;").unwrap();
        writeln!(out, "    add.u32 %r_col0, %r_tmp1, 8;").unwrap();
        writeln!(out, "    mov.b32 %r_shfl, %f_freq_0_0;").unwrap();
        writeln!(
            out,
            "    shfl.sync.idx.b32 %r_row, %r_shfl, %r_tmp1, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_qa0, %r_row;").unwrap();
        writeln!(
            out,
            "    shfl.sync.idx.b32 %r_row, %r_shfl, %r_col0, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_qa2, %r_row;").unwrap();
        writeln!(out, "    mov.b32 %r_shfl, %f_freq_0_1;").unwrap();
        writeln!(
            out,
            "    shfl.sync.idx.b32 %r_row, %r_shfl, %r_tmp1, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_qa1, %r_row;").unwrap();
        writeln!(
            out,
            "    shfl.sync.idx.b32 %r_row, %r_shfl, %r_col0, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_qa3, %r_row;").unwrap();
    }
    // Compute zero-conflict SMEM base %r_soff & row_base -> %r_row, r_kcol -> %r_tmp1
    writeln!(out, "    shr.u32 %r_tmp0, %r_tid, 5;").unwrap(); // w (0..7)
    writeln!(out, "    and.b32 %r_tmp1, %r_tid, 7;").unwrap(); // r_kcol (0..7)
    writeln!(out, "    shr.u32 %r_col0, %r_tid, 3;").unwrap();
    writeln!(out, "    and.b32 %r_col0, %r_col0, 3;").unwrap(); // w_r (0..3)
    writeln!(out, "    xor.b32 %r_row, %r_tmp0, %r_tmp1;").unwrap(); // w ^ r_kcol
    writeln!(out, "    shl.b32 %r_row, %r_row, 4;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_col0, 2;").unwrap(); // w_r * 4
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_row;").unwrap();
    writeln!(out, "    shl.b32 %r_row, %r_tmp1, 10;").unwrap(); // r_kcol * 1024
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_row;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_smem;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, {off_k};").unwrap();
    writeln!(out, "    shl.b32 %r_col0, %r_col0, 4;").unwrap(); // w_r * 16
    writeln!(out, "    add.u32 %r_row, %r_col0, %r_tmp0;").unwrap(); // row_base = w_r*16 + w (0..63)

    // If K was already prefetched during previous iteration's PV_Q3, skip LDG and commit directly!
    writeln!(out, "    @%p_kpref bra LD_KFULL_COMMIT;").unwrap();
    writeln!(out, "    @%p_full bra LD_KFULL_FAST;").unwrap();
    for grp in 0..2u32 {
        let row_add = grp * 8;
        let smem_grp_add = grp * 128;
        writeln!(out, "    shl.b32 %r_tmp0, %r_k_blk, 6;").unwrap();
        writeln!(out, "    add.u32 %r_gr, %r_tmp0, %r_row;").unwrap();
        if row_add > 0 {
            writeln!(out, "    add.u32 %r_gr, %r_gr, {row_add};").unwrap();
        }
        writeln!(out, "    setp.lt.u32 %p_in, %r_gr, %r_seq_len;").unwrap();
        writeln!(out, "    @!%p_in bra LD_KF_Z_{grp};").unwrap();
        writeln!(
            out,
            "    mad.wide.u32 %rd_addr, %r_gr, %r_kv_rstride, %rd_k;"
        )
        .unwrap();
        writeln!(out, "    shl.b32 %r_tmp0, %r_tmp1, 4;").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_tmp0;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp0;").unwrap();
        if config.apply_rope {
            writeln!(out, "    add.u32 %r_pos, %r_gr, %r_pos_off;").unwrap();
            writeln!(out, "    cvt.rn.f32.u32 %f_pos, %r_pos;").unwrap();
        }
        for half in 0..2u32 {
            let g_off = half * 128;
            let smem_h_add = half * 8192 + smem_grp_add;
            if g_off == 0 {
                writeln!(
                    out,
                    "    ld.global.nc.v4.f32 {{%f_ld0, %f_ld1, %f_ld2, %f_ld3}}, [%rd_addr];"
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "    ld.global.nc.v4.f32 {{%f_ld0, %f_ld1, %f_ld2, %f_ld3}}, [%rd_addr+{g_off}];"
                )
                .unwrap();
            }
            if config.apply_rope {
                let (f0, f1) = if half == 0 {
                    ("%f_qa0", "%f_qa1")
                } else {
                    ("%f_qa2", "%f_qa3")
                };
                emit_rope_pair(&mut out, "%f_ld0", "%f_ld1", "%f_pos", f0, false);
                emit_rope_pair(&mut out, "%f_ld2", "%f_ld3", "%f_pos", f1, false);
            }
            for u in 0..4u32 {
                let off = u * 256 + smem_h_add;
                if off == 0 {
                    writeln!(out, "    st.shared.f32 [%r_soff], %f_ld{u};").unwrap();
                } else {
                    writeln!(out, "    st.shared.f32 [%r_soff+{off}], %f_ld{u};").unwrap();
                }
            }
        }
        writeln!(out, "    bra LD_KF_D_{grp};").unwrap();
        writeln!(out, "LD_KF_Z_{grp}:").unwrap();
        writeln!(out, "    mov.f32 %f_ld0, 0f00000000;").unwrap();
        for half in 0..2u32 {
            let smem_h_add = half * 8192 + smem_grp_add;
            for u in 0..4u32 {
                let off = u * 256 + smem_h_add;
                if off == 0 {
                    writeln!(out, "    st.shared.f32 [%r_soff], %f_ld0;").unwrap();
                } else {
                    writeln!(out, "    st.shared.f32 [%r_soff+{off}], %f_ld0;").unwrap();
                }
            }
        }
        writeln!(out, "LD_KF_D_{grp}:").unwrap();
    }
    writeln!(out, "    bra LD_KFULL_DONE;").unwrap();

    // Fast 4x-batched burst K load into dead %f_s_{0..3}_{0..3} (128B coalesced, 0 bank conflicts!)
    writeln!(out, "LD_KFULL_FAST:").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_k_blk, 6;").unwrap();
    writeln!(out, "    add.u32 %r_gr, %r_tmp0, %r_row;").unwrap();
    writeln!(
        out,
        "    mad.wide.u32 %rd_addr, %r_gr, %r_kv_rstride, %rd_k;"
    )
    .unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tmp1, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp0;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_kv_rstride, 3;").unwrap(); // +8 rows
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_addr, %rd_tmp0;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f_s_0_0, %f_s_0_1, %f_s_0_2, %f_s_0_3}}, [%rd_addr];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f_s_1_0, %f_s_1_1, %f_s_1_2, %f_s_1_3}}, [%rd_tmp0];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f_s_2_0, %f_s_2_1, %f_s_2_2, %f_s_2_3}}, [%rd_addr+128];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f_s_3_0, %f_s_3_1, %f_s_3_2, %f_s_3_3}}, [%rd_tmp0+128];"
    )
    .unwrap();

    writeln!(out, "LD_KFULL_COMMIT:").unwrap();
    if config.apply_rope {
        writeln!(out, "    shl.b32 %r_tmp0, %r_k_blk, 6;").unwrap();
        writeln!(out, "    add.u32 %r_gr, %r_tmp0, %r_row;").unwrap();
        writeln!(out, "    add.u32 %r_pos, %r_gr, %r_pos_off;").unwrap();
        writeln!(out, "    cvt.rn.f32.u32 %f_pos, %r_pos;").unwrap();
        // it=0 (row_base, lo) & it=2 (row_base, hi) share %f_pos!
        emit_rope_pair(&mut out, "%f_s_0_0", "%f_s_0_1", "%f_pos", "%f_qa0", false);
        emit_rope_pair(&mut out, "%f_s_0_2", "%f_s_0_3", "%f_pos", "%f_qa1", false);
        emit_rope_pair(&mut out, "%f_s_2_0", "%f_s_2_1", "%f_pos", "%f_qa2", false);
        emit_rope_pair(&mut out, "%f_s_2_2", "%f_s_2_3", "%f_pos", "%f_qa3", false);
        // it=1 (row_base+8, lo) & it=3 (row_base+8, hi) share %f_pos+8!
        writeln!(out, "    add.u32 %r_pos, %r_pos, 8;").unwrap();
        writeln!(out, "    cvt.rn.f32.u32 %f_pos, %r_pos;").unwrap();
        emit_rope_pair(&mut out, "%f_s_1_0", "%f_s_1_1", "%f_pos", "%f_qa0", false);
        emit_rope_pair(&mut out, "%f_s_1_2", "%f_s_1_3", "%f_pos", "%f_qa1", false);
        emit_rope_pair(&mut out, "%f_s_3_0", "%f_s_3_1", "%f_pos", "%f_qa2", false);
        emit_rope_pair(&mut out, "%f_s_3_2", "%f_s_3_3", "%f_pos", "%f_qa3", false);
    }
    let k_it_offs = [0u32, 128, 8192, 8320];
    for (it, &k_off) in k_it_offs.iter().enumerate() {
        for u in 0..4u32 {
            let off = u * 256 + k_off;
            if off == 0 {
                writeln!(out, "    st.shared.f32 [%r_soff], %f_s_{it}_{u};").unwrap();
            } else {
                writeln!(out, "    st.shared.f32 [%r_soff+{off}], %f_s_{it}_{u};").unwrap();
            }
        }
    }
    writeln!(out, "LD_KFULL_DONE:").unwrap();

    // Zero S[8][4] before bar.sync 0
    for r in 0..8u32 {
        for j in 0..4u32 {
            writeln!(out, "    mov.f32 %f_s_{r}_{j}, 0f00000000;").unwrap();
        }
    }
    writeln!(out, "    bar.sync 0;").unwrap();

    // 1. S[8][4] = Q_T[64][128]^T @ K_T[64][64] (SINGLE 16-iter loop x 4 steps = 2048 FMAs/thr!)
    // Fully software-pipelined: every ka/kb has 32 FMAs before use, every qa/qb has 16 FMAs before use!
    writeln!(out, "    shl.b32 %r_tmp0, %r_ty, 5;").unwrap(); // ty * 32 B
    writeln!(out, "    add.u32 %r_q_ptr, %r_smem, %r_tmp0;").unwrap();
    writeln!(out, "    mov.u32 %r_k, 0;").unwrap();
    writeln!(out, "    add.u32 %r_k_row, %r_smem, {off_k};").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
    writeln!(out, "    add.u32 %r_k_ptr, %r_k_row, %r_tmp0;").unwrap();
    // Pre-load d=0 (qa, qb, ka) and d=1 (kb)
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_q_ptr];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_q_ptr+16];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_ka0, %f_ka1, %f_ka2, %f_ka3}}, [%r_k_ptr];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_kb0, %f_kb1, %f_kb2, %f_kb3}}, [%r_k_ptr+256];"
    )
    .unwrap();

    writeln!(out, "S_OUTER_LOOP:").unwrap();
    for u in 0..4u32 {
        let kcur = if u % 2 == 0 { "%f_ka" } else { "%f_kb" };
        // Rows 0..3 using %f_qa
        for r in 0..4u32 {
            for j in 0..4u32 {
                writeln!(
                    out,
                    "    fma.rn.f32 %f_s_{r}_{j}, %f_qa{r}, {kcur}{j}, %f_s_{r}_{j};"
                )
                .unwrap();
            }
        }
        if u < 3 {
            let nq = (u + 1) * 512;
            writeln!(
                out,
                "    ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_q_ptr+{nq}];"
            )
            .unwrap();
        } else {
            // Advance q_ptr & prefetch next iter's qa(u=0) (16 FMAs before use!)
            writeln!(out, "    add.u32 %r_q_ptr, %r_q_ptr, 2048;").unwrap();
            writeln!(out, "    @%p_tmp ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_q_ptr];").unwrap();
        }

        // Rows 4..7 using %f_qb
        for r in 0..4u32 {
            let rr = r + 4;
            for j in 0..4u32 {
                writeln!(
                    out,
                    "    fma.rn.f32 %f_s_{rr}_{j}, %f_qb{r}, {kcur}{j}, %f_s_{rr}_{j};"
                )
                .unwrap();
            }
        }
        match u {
            0 => {
                writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_q_ptr+528];"
                )
                .unwrap();
                writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%f_ka0, %f_ka1, %f_ka2, %f_ka3}}, [%r_k_ptr+512];"
                )
                .unwrap();
            }
            1 => {
                writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_q_ptr+1040];"
                )
                .unwrap();
                writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%f_kb0, %f_kb1, %f_kb2, %f_kb3}}, [%r_k_ptr+768];"
                )
                .unwrap();
            }
            2 => {
                // ka is now dead! Advance k_row & prefetch NEXT iter's ka(u=0) (32 FMAs before use!)
                writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_q_ptr+1552];"
                )
                .unwrap();
                writeln!(out, "    add.u32 %r_k, %r_k, 1;").unwrap();
                writeln!(out, "    setp.lt.u32 %p_tmp, %r_k, 16;").unwrap();
                writeln!(out, "    add.u32 %r_k_row, %r_k_row, 1024;").unwrap();
                writeln!(out, "    and.b32 %r_tmp0, %r_k, 7;").unwrap();
                writeln!(out, "    xor.b32 %r_tmp0, %r_tx, %r_tmp0;").unwrap();
                writeln!(out, "    shl.b32 %r_tmp0, %r_tmp0, 4;").unwrap();
                writeln!(out, "    add.u32 %r_k_ptr, %r_k_row, %r_tmp0;").unwrap();
                writeln!(out, "    @%p_tmp ld.shared.v4.f32 {{%f_ka0, %f_ka1, %f_ka2, %f_ka3}}, [%r_k_ptr];").unwrap();
            }
            _ => {
                // Prefetch next iter's qb(u=0) (16 FMAs before use) and kb(u=1) (32 FMAs before use!)
                writeln!(out, "    @%p_tmp ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_q_ptr+16];").unwrap();
                writeln!(out, "    @%p_tmp ld.shared.v4.f32 {{%f_kb0, %f_kb1, %f_kb2, %f_kb3}}, [%r_k_ptr+256];").unwrap();
            }
        }
    }
    writeln!(out, "    @%p_tmp bra S_OUTER_LOOP;").unwrap();

    // 2. Online Softmax (in-register m[8], l[8], uniform fast vs masked path!)
    writeln!(out, "    @%p_full bra SM_FAST;").unwrap();
    emit_fwd_online_softmax_rows(&mut out, 8, 1, config.causal, true, 7);
    writeln!(out, "    bra SM_DONE;").unwrap();
    writeln!(out, "SM_FAST:").unwrap();
    emit_fwd_online_softmax_rows(&mut out, 8, 1, config.causal, false, 7);
    writeln!(out, "SM_DONE:").unwrap();

    // 3. Double-Buffered Pipelined O[8][4] += P_T[16][128]^T @ V_qtr[16][64]
    if config.layout == FlashAttnLayout::Bnhd {
        writeln!(out, "    ld.param.u32 %r_kv_rstride, [p_v_rstride_bytes];").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_kv_rstride, 256;").unwrap();
    }
    emit_d64_prefetch_vqtr(
        &mut out,
        0,
        ["%f_ld0", "%f_ld1", "%f_ld2", "%f_ld3"],
        "PRE_V0",
    );
    writeln!(out, "    bar.sync 0;").unwrap();

    // Store prefetched V_q0 -> V_qtr_0
    writeln!(out, "    shl.b32 %r_tmp0, %r_ty, 8;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp1, %r_tx, 4;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, {off_v0};").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_tmp0;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_tmp1;").unwrap();
    writeln!(
        out,
        "    st.shared.v4.f32 [%r_soff], {{%f_ld0, %f_ld1, %f_ld2, %f_ld3}};"
    )
    .unwrap();

    // Single L1-I-cache-friendly q = 0..3 loop (fits entire K_LOOP in 8 KB L1 I-cache!)
    // Reuse dead %r_k_row as q (0..3), %r_k_ptr as v_cur_base, %r_q_ptr as v_nxt_base.
    writeln!(out, "    mov.u32 %r_k_row, 0;").unwrap();
    writeln!(out, "    add.u32 %r_k_ptr, %r_smem, {off_v0};").unwrap();
    writeln!(out, "    add.u32 %r_q_ptr, %r_smem, {off_v1};").unwrap();
    writeln!(out, "PV_Q_HEAD:").unwrap();

    // Store P[0..7][q] -> P_T[tx][swiz(ty*8 + 0..7)] using TWO st.shared.v4.f32 (4x fewer SMEM stores!)
    writeln!(out, "    and.b32 %r_tmp0, %r_tx, 3;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tmp0, 4;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp1, %r_ty, 5;").unwrap();
    writeln!(out, "    xor.b32 %r_tmp0, %r_tmp1, %r_tmp0;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp1, %r_tx, 9;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, {off_p};").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_tmp1;").unwrap();
    writeln!(out, "    add.u32 %r_p_ptr0, %r_soff, %r_tmp0;").unwrap();
    writeln!(out, "    xor.b32 %r_tmp0, %r_tmp0, 16;").unwrap();
    writeln!(out, "    add.u32 %r_p_ptr2, %r_soff, %r_tmp0;").unwrap();

    for q in 0..3u32 {
        writeln!(out, "    setp.eq.u32 %p_tmp, %r_k_row, {q};").unwrap();
        writeln!(out, "    @%p_tmp bra ST_P_{q};").unwrap();
    }
    writeln!(
        out,
        "    st.shared.v4.f32 [%r_p_ptr0], {{%f_s_0_3, %f_s_1_3, %f_s_2_3, %f_s_3_3}};"
    )
    .unwrap();
    writeln!(
        out,
        "    st.shared.v4.f32 [%r_p_ptr2], {{%f_s_4_3, %f_s_5_3, %f_s_6_3, %f_s_7_3}};"
    )
    .unwrap();
    writeln!(out, "    bra ST_P_DONE;").unwrap();
    for q in 0..3u32 {
        writeln!(out, "ST_P_{q}:").unwrap();
        writeln!(
            out,
            "    st.shared.v4.f32 [%r_p_ptr0], {{%f_s_0_{q}, %f_s_1_{q}, %f_s_2_{q}, %f_s_3_{q}}};"
        )
        .unwrap();
        writeln!(
            out,
            "    st.shared.v4.f32 [%r_p_ptr2], {{%f_s_4_{q}, %f_s_5_{q}, %f_s_6_{q}, %f_s_7_{q}}};"
        )
        .unwrap();
        writeln!(out, "    bra ST_P_DONE;").unwrap();
    }
    writeln!(out, "ST_P_DONE:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    // If q < 3: prefetch V_{q+1} into dead %f_s_{0..3}_0 BEFORE 512 FMAs of PV_LOOP.
    // If q == 3: ALL %f_s regs are dead -> prefetch ALL 4 LDG.128 of K_{k_blk+1} into %f_s_{0..3}_{0..3}!
    writeln!(out, "    setp.lt.u32 %p_tmp, %r_k_row, 3;").unwrap();
    writeln!(out, "    @!%p_tmp bra DO_KPREF;").unwrap();
    writeln!(out, "    add.u32 %r_tmp0, %r_k_row, 1;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tmp0, 4;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp1, %r_k_blk, 6;").unwrap();
    writeln!(out, "    add.u32 %r_tmp0, %r_tmp0, %r_tmp1;").unwrap();
    writeln!(out, "    add.u32 %r_gr, %r_tmp0, %r_ty;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_in, %r_gr, %r_seq_len;").unwrap();
    writeln!(out, "    @!%p_in bra PRE_VNXT_Z;").unwrap();
    writeln!(
        out,
        "    mad.wide.u32 %rd_addr, %r_gr, %r_kv_rstride, %rd_v;"
    )
    .unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp0;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f_s_0_0, %f_s_1_0, %f_s_2_0, %f_s_3_0}}, [%rd_addr];"
    )
    .unwrap();
    writeln!(out, "    bra PRE_DONE;").unwrap();
    writeln!(out, "PRE_VNXT_Z:").unwrap();
    for r in 0..4u32 {
        writeln!(out, "    mov.f32 %f_s_{r}_0, 0f00000000;").unwrap();
    }
    writeln!(out, "    bra PRE_DONE;").unwrap();

    writeln!(out, "DO_KPREF:").unwrap();
    writeln!(out, "    add.u32 %r_tmp0, %r_k_blk, 1;").unwrap();
    writeln!(
        out,
        "    setp.lt.u32 %p_kpref, %r_tmp0, %r_num_full_k_blks;"
    )
    .unwrap();
    writeln!(out, "    @!%p_kpref bra PRE_DONE;").unwrap();
    if config.layout == FlashAttnLayout::Bnhd {
        writeln!(out, "    ld.param.u32 %r_kv_rstride, [p_k_rstride_bytes];").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_kv_rstride, 256;").unwrap();
    }
    writeln!(out, "    shr.u32 %r_tmp1, %r_tid, 5;").unwrap(); // w
    writeln!(out, "    shr.u32 %r_col0, %r_tid, 3;").unwrap();
    writeln!(out, "    and.b32 %r_col0, %r_col0, 3;").unwrap(); // w_r
    writeln!(out, "    shl.b32 %r_col0, %r_col0, 4;").unwrap();
    writeln!(out, "    add.u32 %r_tmp1, %r_col0, %r_tmp1;").unwrap(); // row_base
    writeln!(out, "    shl.b32 %r_tmp0, %r_tmp0, 6;").unwrap();
    writeln!(out, "    add.u32 %r_gr, %r_tmp0, %r_tmp1;").unwrap();
    writeln!(
        out,
        "    mad.wide.u32 %rd_addr, %r_gr, %r_kv_rstride, %rd_k;"
    )
    .unwrap();
    writeln!(out, "    and.b32 %r_tmp0, %r_tid, 7;").unwrap(); // r_kcol
    writeln!(out, "    shl.b32 %r_tmp0, %r_tmp0, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp0;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_kv_rstride, 3;").unwrap(); // +8 rows
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_addr, %rd_tmp0;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f_s_0_0, %f_s_0_1, %f_s_0_2, %f_s_0_3}}, [%rd_addr];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f_s_1_0, %f_s_1_1, %f_s_1_2, %f_s_1_3}}, [%rd_tmp0];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f_s_2_0, %f_s_2_1, %f_s_2_2, %f_s_2_3}}, [%rd_addr+128];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f_s_3_0, %f_s_3_1, %f_s_3_2, %f_s_3_3}}, [%rd_tmp0+128];"
    )
    .unwrap();
    writeln!(out, "PRE_DONE:").unwrap();

    // Single software-pipelined 8x4 Outer Product over k = 0..16 (zero loop-boundary stalls!)
    writeln!(out, "    shl.b32 %r_tmp0, %r_ty, 5;").unwrap();
    writeln!(out, "    add.u32 %r_p_ptr0, %r_smem, {off_p};").unwrap();
    writeln!(out, "    add.u32 %r_p_ptr0, %r_p_ptr0, %r_tmp0;").unwrap();
    writeln!(out, "    xor.b32 %r_tmp1, %r_tmp0, 32;").unwrap();
    writeln!(out, "    add.u32 %r_p_ptr2, %r_smem, {off_p};").unwrap();
    writeln!(out, "    add.u32 %r_p_ptr2, %r_p_ptr2, %r_tmp1;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
    writeln!(out, "    add.u32 %r_v_ptr, %r_k_ptr, %r_tmp0;").unwrap();
    writeln!(out, "    mov.u32 %r_k, 0;").unwrap();

    // Pre-load u=0 (qa, qb, ka) and u=1 (kb)
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_p_ptr0];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_p_ptr0+16];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_ka0, %f_ka1, %f_ka2, %f_ka3}}, [%r_v_ptr];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_kb0, %f_kb1, %f_kb2, %f_kb3}}, [%r_v_ptr+256];"
    )
    .unwrap();

    writeln!(out, "PV_LOOP:").unwrap();
    for u in 0..4u32 {
        let vcur = if u % 2 == 0 { "%f_ka" } else { "%f_kb" };
        for r in 0..4u32 {
            for j in 0..4u32 {
                writeln!(
                    out,
                    "    fma.rn.f32 %f_o_{r}_0_{j}, %f_qa{r}, {vcur}{j}, %f_o_{r}_0_{j};"
                )
                .unwrap();
            }
        }
        match u {
            0 => writeln!(
                out,
                "    ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_p_ptr0+528];"
            )
            .unwrap(),
            1 => writeln!(
                out,
                "    ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_p_ptr2+1024];"
            )
            .unwrap(),
            2 => writeln!(
                out,
                "    ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_p_ptr2+1552];"
            )
            .unwrap(),
            _ => {
                writeln!(out, "    add.u32 %r_p_ptr0, %r_p_ptr0, 2048;").unwrap();
                writeln!(out, "    add.u32 %r_p_ptr2, %r_p_ptr2, 2048;").unwrap();
                writeln!(out, "    @%p_tmp ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_p_ptr0];").unwrap();
            }
        }

        for r in 0..4u32 {
            let rr = r + 4;
            for j in 0..4u32 {
                writeln!(
                    out,
                    "    fma.rn.f32 %f_o_{rr}_0_{j}, %f_qb{r}, {vcur}{j}, %f_o_{rr}_0_{j};"
                )
                .unwrap();
            }
        }
        match u {
            0 => {
                writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_p_ptr0+512];"
                )
                .unwrap();
                writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%f_ka0, %f_ka1, %f_ka2, %f_ka3}}, [%r_v_ptr+512];"
                )
                .unwrap();
            }
            1 => {
                writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_p_ptr2+1040];"
                )
                .unwrap();
                writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%f_kb0, %f_kb1, %f_kb2, %f_kb3}}, [%r_v_ptr+768];"
                )
                .unwrap();
            }
            2 => {
                writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_p_ptr2+1536];"
                )
                .unwrap();
                writeln!(out, "    add.u32 %r_k, %r_k, 4;").unwrap();
                writeln!(out, "    setp.lt.u32 %p_tmp, %r_k, 16;").unwrap();
                writeln!(out, "    add.u32 %r_v_ptr, %r_v_ptr, 1024;").unwrap();
                writeln!(out, "    @%p_tmp ld.shared.v4.f32 {{%f_ka0, %f_ka1, %f_ka2, %f_ka3}}, [%r_v_ptr];").unwrap();
            }
            _ => {
                writeln!(out, "    @%p_tmp ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_p_ptr0+16];").unwrap();
                writeln!(out, "    @%p_tmp ld.shared.v4.f32 {{%f_kb0, %f_kb1, %f_kb2, %f_kb3}}, [%r_v_ptr+256];").unwrap();
            }
        }
    }
    writeln!(out, "    @%p_tmp bra PV_LOOP;").unwrap();

    // If q < 3: commit prefetched V_{q+1} -> v_nxt_base (%r_q_ptr), swap cur/nxt, loop!
    writeln!(out, "    setp.lt.u32 %p_tmp, %r_k_row, 3;").unwrap();
    writeln!(out, "    @!%p_tmp bra PV_Q_DONE;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_ty, 8;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp1, %r_tx, 4;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_q_ptr, %r_tmp0;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_tmp1;").unwrap();
    writeln!(
        out,
        "    st.shared.v4.f32 [%r_soff], {{%f_s_0_0, %f_s_1_0, %f_s_2_0, %f_s_3_0}};"
    )
    .unwrap();
    writeln!(out, "    mov.u32 %r_tmp0, %r_k_ptr;").unwrap();
    writeln!(out, "    mov.u32 %r_k_ptr, %r_q_ptr;").unwrap();
    writeln!(out, "    mov.u32 %r_q_ptr, %r_tmp0;").unwrap();
    writeln!(out, "    add.u32 %r_k_row, %r_k_row, 1;").unwrap();
    writeln!(out, "    bra PV_Q_HEAD;").unwrap();
    writeln!(out, "PV_Q_DONE:").unwrap();

    writeln!(out, "    bar.sync 0;").unwrap();
    writeln!(out, "    add.u32 %r_k_blk, %r_k_blk, 1;").unwrap();
    writeln!(out, "    bra K_LOOP;").unwrap();
    writeln!(out, "K_LOOP_END:").unwrap();

    // Epilogue: compute O & LSE pointers here
    writeln!(out, "    ld.param.u64 %rd_o, [p_o];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_lse, [p_lse];").unwrap();
    writeln!(out, "    ld.param.u32 %r_hq_cnt, [p_num_q_heads];").unwrap();
    writeln!(out, "    mov.u32 %r_hq, %ctaid.y;").unwrap();
    writeln!(out, "    mov.u32 %r_b, %ctaid.z;").unwrap();
    match config.layout {
        FlashAttnLayout::Bhnd => {
            emit_head_base_and_stride(
                &mut out,
                config.layout,
                64,
                "%r_b",
                "%r_hq",
                "%r_hq_cnt",
                "%r_seq_len",
                "%rd_tmp0",
                "%r_q_rstride",
            );
            writeln!(out, "    add.u64 %rd_o, %rd_o, %rd_tmp0;").unwrap();
        }
        FlashAttnLayout::Bnhd => {
            writeln!(out, "    shl.b32 %r_q_rstride, %r_hq_cnt, 8;").unwrap();
            emit_bnhd_head_base_with_stride(
                &mut out,
                64,
                "%r_b",
                "%r_hq",
                "%r_seq_len",
                "%r_q_rstride",
                "%rd_tmp0",
            );
            writeln!(out, "    add.u64 %rd_o, %rd_o, %rd_tmp0;").unwrap();
        }
    }
    writeln!(out, "    mad.lo.u32 %r_hidx, %r_b, %r_hq_cnt, %r_hq;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp0, %r_hidx, %r_seq_len;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp0, %rd_tmp0, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_lse, %rd_lse, %rd_tmp0;").unwrap();

    writeln!(out, "    setp.eq.u32 %p_tx0, %r_tx, 0;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_tmp0;").unwrap();
    for r in 0..8u32 {
        writeln!(out, "    shl.b32 %r_tmp0, %r_q_blk, 7;").unwrap();
        writeln!(out, "    shl.b32 %r_row, %r_ty, 3;").unwrap();
        writeln!(out, "    add.u32 %r_row, %r_row, %r_tmp0;").unwrap();
        if r > 0 {
            writeln!(out, "    add.u32 %r_row, %r_row, {r};").unwrap();
        }
        writeln!(out, "    setp.lt.u32 %p_in, %r_row, %r_seq_len;").unwrap();
        writeln!(out, "    @!%p_in bra SKIP_OUT_{r};").unwrap();

        writeln!(out, "    setp.eq.f32 %p_tmp, %f_l_{r}, 0f00000000;").unwrap();
        writeln!(out, "    div.rn.f32 %f_inv_l, 0f3F800000, %f_l_{r};").unwrap();
        writeln!(out, "    selp.f32 %f_inv_l, 0f00000000, %f_inv_l, %p_tmp;").unwrap();

        writeln!(
            out,
            "    mad.wide.u32 %rd_addr, %r_row, %r_q_rstride, %rd_o;"
        )
        .unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp1;").unwrap();
        for j in 0..4u32 {
            writeln!(
                out,
                "    mul.rn.f32 %f_o_{r}_0_{j}, %f_o_{r}_0_{j}, %f_inv_l;"
            )
            .unwrap();
        }
        writeln!(
            out,
            "    st.global.v4.f32 [%rd_addr], {{%f_o_{r}_0_0, %f_o_{r}_0_1, %f_o_{r}_0_2, %f_o_{r}_0_3}};"
        )
        .unwrap();

        writeln!(out, "    @!%p_tx0 bra SKIP_OUT_{r};").unwrap();
        writeln!(out, "    lg2.approx.f32 %f_tmp0, %f_l_{r};").unwrap();
        writeln!(out, "    add.rn.f32 %f_tmp0, %f_tmp0, %f_m_{r};").unwrap();
        writeln!(out, "    mul.rn.f32 %f_tmp1, %f_tmp0, {ln2_hex};").unwrap();
        writeln!(out, "    selp.f32 %f_tmp1, 0fFF800000, %f_tmp1, %p_tmp;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_addr, %r_row, 4, %rd_lse;").unwrap();
        writeln!(out, "    st.global.f32 [%rd_addr], %f_tmp1;").unwrap();
        writeln!(out, "SKIP_OUT_{r}:").unwrap();
    }

    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    Ok(out)
}

/// Emits online softmax for `mr` rows (`4` or `8`) x 4 cols/thread (`Bc = 64`, half-warp 16-lane butterfly).
fn emit_fwd_online_softmax_rows(
    out: &mut String,
    mr: u32,
    d_chunks: u32,
    causal: bool,
    masked: bool,
    q_blk_shift: u32,
) {
    let ty_shift = if mr == 8 { 3u32 } else { 2u32 };
    if masked {
        writeln!(out, "    shl.b32 %r_tmp0, %r_k_blk, 6;").unwrap();
        writeln!(out, "    add.u32 %r_col0, %r_tmp0, %r_tx;").unwrap();
    }
    for r in 0..mr {
        if masked {
            writeln!(out, "    shl.b32 %r_tmp0, %r_q_blk, {q_blk_shift};").unwrap();
            writeln!(out, "    shl.b32 %r_row, %r_ty, {ty_shift};").unwrap();
            writeln!(out, "    add.u32 %r_row, %r_row, %r_tmp0;").unwrap();
            if r > 0 {
                writeln!(out, "    add.u32 %r_row, %r_row, {r};").unwrap();
            }
            for j in 0..4u32 {
                if j == 0 {
                    writeln!(out, "    mov.u32 %r_tmp0, %r_col0;").unwrap();
                } else {
                    writeln!(out, "    add.u32 %r_tmp0, %r_col0, {};", j * 16).unwrap();
                }
                writeln!(out, "    setp.ge.u32 %p_m, %r_tmp0, %r_seq_len;").unwrap();
                if causal {
                    writeln!(out, "    setp.gt.u32 %p_tmp, %r_tmp0, %r_row;").unwrap();
                    writeln!(out, "    or.pred %p_m, %p_m, %p_tmp;").unwrap();
                }
                writeln!(
                    out,
                    "    selp.f32 %f_s_{r}_{j}, 0fFF800000, %f_s_{r}_{j}, %p_m;"
                )
                .unwrap();
            }
        }

        writeln!(out, "    max.f32 %f_tmp0, %f_s_{r}_0, %f_s_{r}_1;").unwrap();
        writeln!(out, "    max.f32 %f_tmp1, %f_s_{r}_2, %f_s_{r}_3;").unwrap();
        writeln!(out, "    max.f32 %f_mij, %f_tmp0, %f_tmp1;").unwrap();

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

        writeln!(out, "    sub.rn.f32 %f_tmp0, %f_m_{r}, %f_mnew;").unwrap();
        writeln!(out, "    setp.eq.f32 %p_tmp, %f_m_{r}, %f_mnew;").unwrap();
        writeln!(out, "    selp.f32 %f_tmp0, 0f00000000, %f_tmp0, %p_tmp;").unwrap();
        writeln!(out, "    ex2.approx.ftz.f32 %f_alpha, %f_tmp0;").unwrap();

        for j in 0..4u32 {
            writeln!(out, "    sub.rn.f32 %f_tmp0, %f_s_{r}_{j}, %f_mnew;").unwrap();
            writeln!(out, "    ex2.approx.ftz.f32 %f_tmp1, %f_tmp0;").unwrap();
            if masked {
                writeln!(out, "    setp.eq.f32 %p_tmp, %f_s_{r}_{j}, 0fFF800000;").unwrap();
                writeln!(
                    out,
                    "    selp.f32 %f_s_{r}_{j}, 0f00000000, %f_tmp1, %p_tmp;"
                )
                .unwrap();
            } else {
                writeln!(out, "    mov.f32 %f_s_{r}_{j}, %f_tmp1;").unwrap();
            }
        }

        writeln!(out, "    add.rn.f32 %f_tmp0, %f_s_{r}_0, %f_s_{r}_1;").unwrap();
        writeln!(out, "    add.rn.f32 %f_tmp1, %f_s_{r}_2, %f_s_{r}_3;").unwrap();
        writeln!(out, "    add.rn.f32 %f_lij, %f_tmp0, %f_tmp1;").unwrap();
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
        writeln!(
            out,
            "    fma.rn.f32 %f_l_{r}, %f_l_{r}, %f_alpha, %f_lij;"
        )
        .unwrap();
        writeln!(out, "    mov.f32 %f_m_{r}, %f_mnew;").unwrap();

        for c in 0..d_chunks {
            for j in 0..4u32 {
                writeln!(
                    out,
                    "    mul.rn.f32 %f_o_{r}_{c}_{j}, %f_o_{r}_{c}_{j}, %f_alpha;"
                )
                .unwrap();
            }
        }
    }
}

/// Emits prefetching 2 `v4`s (`8` floats) per thread of a `[16 x 128]` V block (for `D = 128`)
/// into destination register arrays `dst0[0..4]` and `dst1[0..4]` (2x MLP back-to-back `LDG.128`).
fn emit_d128_prefetch_vblk(
    out: &mut String,
    q_idx: u32,
    dst0: [&str; 4],
    dst1: [&str; 4],
    label_prefix: &str,
) {
    writeln!(out, "    shl.b32 %r_tmp0, %r_k_blk, 7;").unwrap();
    if q_idx > 0 {
        writeln!(out, "    add.u32 %r_tmp0, %r_tmp0, {};", q_idx * 16).unwrap();
    }
    writeln!(out, "    add.u32 %r_gr, %r_tmp0, %r_ty;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_in, %r_gr, %r_seq_len;").unwrap();
    writeln!(out, "    @!%p_in bra {label_prefix}_Z;").unwrap();
    writeln!(
        out,
        "    mad.wide.u32 %rd_addr, %r_gr, %r_kv_rstride, %rd_v;"
    )
    .unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp0;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [%rd_addr];",
        dst0[0], dst0[1], dst0[2], dst0[3]
    )
    .unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [%rd_addr+256];",
        dst1[0], dst1[1], dst1[2], dst1[3]
    )
    .unwrap();
    writeln!(out, "    bra {label_prefix}_DONE;").unwrap();
    writeln!(out, "{label_prefix}_Z:").unwrap();
    for dreg in dst0.iter().chain(dst1.iter()) {
        writeln!(out, "    mov.f32 {dreg}, 0f00000000;").unwrap();
    }
    writeln!(out, "{label_prefix}_DONE:").unwrap();
}

/// Emits online softmax for `D = 128, Br = 64, Bc = 128` (`4` rows x `8` cols/thread,
/// half-warp 16-lane butterfly). Overwrites `%f_s_{0..3}_{0..7}` with `P` and rescales `O[4][8]`.
fn emit_d128_online_softmax(out: &mut String, causal: bool, masked: bool) {
    if masked {
        writeln!(out, "    shl.b32 %r_tmp0, %r_k_blk, 7;").unwrap();
        writeln!(out, "    add.u32 %r_col0, %r_tmp0, %r_tx;").unwrap();
    }
    for r in 0..4u32 {
        if masked {
            writeln!(out, "    shl.b32 %r_tmp0, %r_q_blk, 6;").unwrap();
            writeln!(out, "    shl.b32 %r_row, %r_ty, 2;").unwrap();
            writeln!(out, "    add.u32 %r_row, %r_row, %r_tmp0;").unwrap();
            if r > 0 {
                writeln!(out, "    add.u32 %r_row, %r_row, {r};").unwrap();
            }
            for j in 0..8u32 {
                if j == 0 {
                    writeln!(out, "    mov.u32 %r_tmp0, %r_col0;").unwrap();
                } else {
                    writeln!(out, "    add.u32 %r_tmp0, %r_col0, {};", j * 16).unwrap();
                }
                writeln!(out, "    setp.ge.u32 %p_m, %r_tmp0, %r_seq_len;").unwrap();
                if causal {
                    writeln!(out, "    setp.gt.u32 %p_tmp, %r_tmp0, %r_row;").unwrap();
                    writeln!(out, "    or.pred %p_m, %p_m, %p_tmp;").unwrap();
                }
                writeln!(
                    out,
                    "    selp.f32 %f_s_{r}_{j}, 0fFF800000, %f_s_{r}_{j}, %p_m;"
                )
                .unwrap();
            }
        }

        // Local max across 8 columns
        writeln!(out, "    max.f32 %f_tmp0, %f_s_{r}_0, %f_s_{r}_1;").unwrap();
        writeln!(out, "    max.f32 %f_tmp1, %f_s_{r}_2, %f_s_{r}_3;").unwrap();
        writeln!(out, "    max.f32 %f_mij, %f_tmp0, %f_tmp1;").unwrap();
        writeln!(out, "    max.f32 %f_tmp0, %f_s_{r}_4, %f_s_{r}_5;").unwrap();
        writeln!(out, "    max.f32 %f_tmp1, %f_s_{r}_6, %f_s_{r}_7;").unwrap();
        writeln!(out, "    max.f32 %f_tmp0, %f_tmp0, %f_tmp1;").unwrap();
        writeln!(out, "    max.f32 %f_mij, %f_mij, %f_tmp0;").unwrap();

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

        // NaN-safe alpha = 2^(m_old - m_new)
        writeln!(out, "    sub.rn.f32 %f_tmp0, %f_m_{r}, %f_mnew;").unwrap();
        writeln!(out, "    setp.eq.f32 %p_tmp, %f_m_{r}, %f_mnew;").unwrap();
        writeln!(out, "    selp.f32 %f_tmp0, 0f00000000, %f_tmp0, %p_tmp;").unwrap();
        writeln!(out, "    ex2.approx.ftz.f32 %f_alpha, %f_tmp0;").unwrap();

        // P[r][0..7] = 2^(S[r][j] - m_new)
        for j in 0..8u32 {
            writeln!(out, "    sub.rn.f32 %f_tmp0, %f_s_{r}_{j}, %f_mnew;").unwrap();
            writeln!(out, "    ex2.approx.ftz.f32 %f_tmp1, %f_tmp0;").unwrap();
            if masked {
                writeln!(out, "    setp.eq.f32 %p_tmp, %f_s_{r}_{j}, 0fFF800000;").unwrap();
                writeln!(
                    out,
                    "    selp.f32 %f_s_{r}_{j}, 0f00000000, %f_tmp1, %p_tmp;"
                )
                .unwrap();
            } else {
                writeln!(out, "    mov.f32 %f_s_{r}_{j}, %f_tmp1;").unwrap();
            }
        }

        // Local sum across 8 columns + 16-lane butterfly
        writeln!(out, "    add.rn.f32 %f_tmp0, %f_s_{r}_0, %f_s_{r}_1;").unwrap();
        writeln!(out, "    add.rn.f32 %f_tmp1, %f_s_{r}_2, %f_s_{r}_3;").unwrap();
        writeln!(out, "    add.rn.f32 %f_lij, %f_tmp0, %f_tmp1;").unwrap();
        writeln!(out, "    add.rn.f32 %f_tmp0, %f_s_{r}_4, %f_s_{r}_5;").unwrap();
        writeln!(out, "    add.rn.f32 %f_tmp1, %f_s_{r}_6, %f_s_{r}_7;").unwrap();
        writeln!(out, "    add.rn.f32 %f_tmp0, %f_tmp0, %f_tmp1;").unwrap();
        writeln!(out, "    add.rn.f32 %f_lij, %f_lij, %f_tmp0;").unwrap();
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
        writeln!(
            out,
            "    fma.rn.f32 %f_l_{r}, %f_l_{r}, %f_alpha, %f_lij;"
        )
        .unwrap();
        writeln!(out, "    mov.f32 %f_m_{r}, %f_mnew;").unwrap();

        for c in 0..2u32 {
            for j in 0..4u32 {
                writeln!(
                    out,
                    "    mul.rn.f32 %f_o_{r}_{c}_{j}, %f_o_{r}_{c}_{j}, %f_alpha;"
                )
                .unwrap();
            }
        }
    }
}

/// Emits `D = 128, Br = 64, Bc = 128` (`4 x 8` outer-product on BOTH `S` and `O` = `10.67` FMA/LDS,
/// `<= 128` regs = 25% occ, 0 spills on `sm_61` & `sm_52`) FlashAttention-2 Forward PTX kernel.
fn emit_flash_attn_fwd_d128_ptx(config: FlashAttnConfig, kernel_name: &str) -> Result<String> {
    let total_smem = config.fwd_smem_bytes();
    debug_assert_eq!(total_smem, 49_152);
    // Exact 49,152 B = 48 KB SMEM layout (2 CTAs/SM on sm_61 & sm_52):
    //   Q_T[128][64]:        0      .. 32,768  (row stride 256 B, 0 read conflicts, 0 swizzle)
    //   Staging (16,384 B from 32,768..49,152):
    //     During S = Q @ K^T: K_T_chunk[32][128] at 32,768..49,152 (4 chunks of 32 dims, 0 R & W bank conflicts!)
    //     During O += P @ V:  P_T[16][68]        at 32,768..37,120 (4,352 B, row stride 272 B, 0 R & W bank conflicts!)
    //                         V_blk[16][128]     at 37,120..45,312 (8,192 B, linear, 0 conflicts)
    let off_k: u32 = 32_768;
    let off_p: u32 = 32_768;
    let off_v: u32 = 37_120;

    let log2e_hex = f32_hex(LOG2E_F32);
    let ln2_hex = f32_hex(LN2_F32);

    let mut out = String::with_capacity(32 * 1024);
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

    // Lean register set: 32(O) + 32(S) + 8(m,l) + 16(frags) = 88 FP32 regs -> <= 128 regs!
    writeln!(
        out,
        "    .reg .pred %p_in, %p_loop, %p_full, %p_kpref, %p_m, %p_tmp, %p_tx0;"
    )
    .unwrap();
    writeln!(out, "    .reg .u32 %r_tid, %r_ty, %r_tx, %r_smem, %r_soff;").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_b, %r_hq, %r_hkv, %r_hq_cnt, %r_hkv_cnt, %r_gqa;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_seq_len, %r_q_blk, %r_k_blk, %r_num_k_blks, %r_num_full_k_blks;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_q_rstride, %r_kv_rstride, %r_hidx, %r_pos_off, %r_pos;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_gr, %r_row, %r_col0, %r_k, %r_shfl, %r_tmp0, %r_tmp1, %r_tmp2;"
    )
    .unwrap();
    writeln!(out, "    .reg .u32 %r_q_ptr, %r_k_ptr, %r_v_ptr;").unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_q, %rd_k, %rd_v, %rd_o, %rd_lse, %rd_addr, %rd_tmp0, %rd_tmp1;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %f_scale, %f_scale_l2e, %f_rope_step, %f_pos, %f_tmp0, %f_tmp1;"
    )
    .unwrap();
    writeln!(out, "    .reg .f32 %f_ld0, %f_ld1, %f_ld2, %f_ld3;").unwrap();
    // 16 outer-product fragment regs: double-buffered Q/P (8 regs) + K/V lo&hi (8 regs)
    writeln!(out, "    .reg .f32 %f_qa0, %f_qa1, %f_qa2, %f_qa3;").unwrap();
    writeln!(out, "    .reg .f32 %f_qb0, %f_qb1, %f_qb2, %f_qb3;").unwrap();
    writeln!(out, "    .reg .f32 %f_ka0, %f_ka1, %f_ka2, %f_ka3;").unwrap();
    writeln!(out, "    .reg .f32 %f_kb0, %f_kb1, %f_kb2, %f_kb3;").unwrap();
    writeln!(
        out,
        "    .reg .f32 %f_mij, %f_mnew, %f_alpha, %f_lij, %f_peer, %f_inv_l;"
    )
    .unwrap();
    if config.apply_rope {
        writeln!(
            out,
            "    .reg .f32 %f_ang, %f_t, %f_nt, %f_sin, %f_cos, %f_r0, %f_r1, %f_nsin;"
        )
        .unwrap();
        writeln!(
            out,
            "    .reg .f32 %f_freq_0_0, %f_freq_0_1, %f_freq_1_0, %f_freq_1_1, %f_kf0, %f_kf1;"
        )
        .unwrap();
    }
    for r in 0..4u32 {
        writeln!(out, "    .reg .f32 %f_m_{r}, %f_l_{r};").unwrap();
        writeln!(
            out,
            "    .reg .f32 %f_s_{r}_0, %f_s_{r}_1, %f_s_{r}_2, %f_s_{r}_3, %f_s_{r}_4, %f_s_{r}_5, %f_s_{r}_6, %f_s_{r}_7;"
        )
        .unwrap();
        for c in 0..2u32 {
            writeln!(
                out,
                "    .reg .f32 %f_o_{r}_{c}_0, %f_o_{r}_{c}_1, %f_o_{r}_{c}_2, %f_o_{r}_{c}_3;"
            )
            .unwrap();
        }
    }

    // Load parameters (defer O/LSE to epilogue)
    writeln!(out, "    ld.param.u64 %rd_q, [p_q];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_k, [p_k];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_v, [p_v];").unwrap();
    writeln!(out, "    ld.param.u32 %r_hq_cnt, [p_num_q_heads];").unwrap();
    writeln!(out, "    ld.param.u32 %r_hkv_cnt, [p_num_kv_heads];").unwrap();
    writeln!(out, "    ld.param.u32 %r_gqa, [p_gqa_ratio];").unwrap();
    writeln!(out, "    ld.param.u32 %r_seq_len, [p_seq_len];").unwrap();
    writeln!(out, "    ld.param.f32 %f_scale, [p_scale];").unwrap();
    writeln!(
        out,
        "    mul.rn.f32 %f_scale_l2e, %f_scale, {log2e_hex};"
    )
    .unwrap();
    if config.apply_rope {
        writeln!(out, "    ld.param.f32 %f_rope_step, [p_rope_step];").unwrap();
        writeln!(out, "    ld.param.u32 %r_pos_off, [p_pos_offset];").unwrap();
    }

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    shr.u32 %r_ty, %r_tid, 4;").unwrap();
    writeln!(out, "    and.b32 %r_tx, %r_tid, 15;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    if config.causal {
        writeln!(out, "    mov.u32 %r_tmp0, %nctaid.x;").unwrap();
        writeln!(out, "    sub.u32 %r_tmp0, %r_tmp0, 1;").unwrap();
        writeln!(out, "    mov.u32 %r_tmp1, %ctaid.x;").unwrap();
        writeln!(out, "    sub.u32 %r_q_blk, %r_tmp0, %r_tmp1;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_q_blk, %ctaid.x;").unwrap();
    }
    writeln!(out, "    mov.u32 %r_hq, %ctaid.y;").unwrap();
    writeln!(out, "    mov.u32 %r_b, %ctaid.z;").unwrap();
    writeln!(out, "    div.u32 %r_hkv, %r_hq, %r_gqa;").unwrap();

    // Advance Q, K, V pointers to (b, h)
    match config.layout {
        FlashAttnLayout::Bhnd => {
            emit_head_base_and_stride(
                &mut out,
                config.layout,
                128,
                "%r_b",
                "%r_hq",
                "%r_hq_cnt",
                "%r_seq_len",
                "%rd_tmp0",
                "%r_q_rstride",
            );
            writeln!(out, "    add.u64 %rd_q, %rd_q, %rd_tmp0;").unwrap();
            emit_head_base_and_stride(
                &mut out,
                config.layout,
                128,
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
                128,
                "%r_b",
                "%r_hq",
                "%r_seq_len",
                "%r_q_rstride",
                "%rd_tmp0",
            );
            writeln!(out, "    add.u64 %rd_q, %rd_q, %rd_tmp0;").unwrap();

            writeln!(out, "    ld.param.u32 %r_kv_rstride, [p_k_rstride_bytes];").unwrap();
            emit_bnhd_head_base_with_stride(
                &mut out,
                128,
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
                128,
                "%r_b",
                "%r_hkv",
                "%r_seq_len",
                "%r_kv_rstride",
                "%rd_tmp0",
            );
            writeln!(out, "    add.u64 %rd_v, %rd_v, %rd_tmp0;").unwrap();
        }
    }

    if config.apply_rope {
        emit_precompute_rope_freqs(&mut out, 2);
    }

    // Load Q[64][128] transposed into Q_T[128][64] (row stride 256 B, 0 conflicts on read!)
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 10;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp1, %r_ty, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_tmp0;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_tmp1;").unwrap();

    for it in 0..4u32 {
        let row_add = it * 16;
        let col_byte_add = row_add * 4;
        writeln!(out, "    shl.b32 %r_tmp0, %r_q_blk, 6;").unwrap();
        writeln!(out, "    add.u32 %r_gr, %r_tmp0, %r_ty;").unwrap();
        if row_add > 0 {
            writeln!(out, "    add.u32 %r_gr, %r_gr, {row_add};").unwrap();
        }
        writeln!(out, "    setp.lt.u32 %p_in, %r_gr, %r_seq_len;").unwrap();
        writeln!(out, "    @!%p_in bra LD_Q128_Z_{it};").unwrap();

        writeln!(
            out,
            "    mad.wide.u32 %rd_addr, %r_gr, %r_q_rstride, %rd_q;"
        )
        .unwrap();
        writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_tmp0;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp0;").unwrap();
        if config.apply_rope {
            writeln!(out, "    add.u32 %r_pos, %r_gr, %r_pos_off;").unwrap();
            writeln!(out, "    cvt.rn.f32.u32 %f_pos, %r_pos;").unwrap();
        }
        for c in 0..2u32 {
            let g_off = c * 256;
            if g_off == 0 {
                writeln!(
                    out,
                    "    ld.global.nc.v4.f32 {{%f_ld0, %f_ld1, %f_ld2, %f_ld3}}, [%rd_addr];"
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "    ld.global.nc.v4.f32 {{%f_ld0, %f_ld1, %f_ld2, %f_ld3}}, [%rd_addr+{g_off}];"
                )
                .unwrap();
            }
            if config.apply_rope {
                emit_rope_pair(
                    &mut out,
                    "%f_ld0",
                    "%f_ld1",
                    "%f_pos",
                    &format!("%f_freq_{c}_0"),
                    false,
                );
                emit_rope_pair(
                    &mut out,
                    "%f_ld2",
                    "%f_ld3",
                    "%f_pos",
                    &format!("%f_freq_{c}_1"),
                    false,
                );
            }
            for u in 0..4u32 {
                writeln!(out, "    mul.rn.f32 %f_ld{u}, %f_ld{u}, %f_scale_l2e;").unwrap();
                let off = c * 16_384 + u * 256 + col_byte_add;
                if off == 0 {
                    writeln!(out, "    st.shared.f32 [%r_soff], %f_ld{u};").unwrap();
                } else {
                    writeln!(out, "    st.shared.f32 [%r_soff+{off}], %f_ld{u};").unwrap();
                }
            }
        }
        writeln!(out, "    bra LD_Q128_D_{it};").unwrap();
        writeln!(out, "LD_Q128_Z_{it}:").unwrap();
        writeln!(out, "    mov.f32 %f_ld0, 0f00000000;").unwrap();
        for c in 0..2u32 {
            for u in 0..4u32 {
                let off = c * 16_384 + u * 256 + col_byte_add;
                if off == 0 {
                    writeln!(out, "    st.shared.f32 [%r_soff], %f_ld0;").unwrap();
                } else {
                    writeln!(out, "    st.shared.f32 [%r_soff+{off}], %f_ld0;").unwrap();
                }
            }
        }
        writeln!(out, "LD_Q128_D_{it}:").unwrap();
    }

    // Initialize O[4][8], m[4], l[4]
    for r in 0..4u32 {
        writeln!(out, "    mov.f32 %f_m_{r}, 0fFF800000;").unwrap();
        writeln!(out, "    mov.f32 %f_l_{r}, 0f00000000;").unwrap();
        for c in 0..2u32 {
            for j in 0..4u32 {
                writeln!(out, "    mov.f32 %f_o_{r}_{c}_{j}, 0f00000000;").unwrap();
            }
        }
    }

    // KV block bounds (Br = 64, Bc = 128)
    writeln!(out, "    add.u32 %r_tmp0, %r_seq_len, 127;").unwrap();
    writeln!(out, "    shr.u32 %r_num_k_blks, %r_tmp0, 7;").unwrap();
    writeln!(out, "    shr.u32 %r_num_full_k_blks, %r_seq_len, 7;").unwrap();
    if config.causal {
        writeln!(out, "    shr.u32 %r_tmp0, %r_q_blk, 1;").unwrap();
        writeln!(out, "    add.u32 %r_tmp1, %r_tmp0, 1;").unwrap();
        writeln!(out, "    min.u32 %r_num_k_blks, %r_num_k_blks, %r_tmp1;").unwrap();
        writeln!(
            out,
            "    min.u32 %r_num_full_k_blks, %r_num_full_k_blks, %r_tmp0;"
        )
        .unwrap();
    }

    // Main KV block loop
    writeln!(out, "    mov.u32 %r_k_blk, 0;").unwrap();
    writeln!(out, "    setp.eq.u32 %p_kpref, %r_k_blk, 1;").unwrap(); // false initially
    writeln!(out, "K_LOOP:").unwrap();
    writeln!(out, "    setp.lt.u32 %p_loop, %r_k_blk, %r_num_k_blks;").unwrap();
    writeln!(out, "    @!%p_loop bra K_LOOP_END;").unwrap();
    writeln!(
        out,
        "    setp.lt.u32 %p_full, %r_k_blk, %r_num_full_k_blks;"
    )
    .unwrap();

    // 1. S[4][8] = Q_T[128][64]^T @ K[128][128]^T via SINGLE ch = 0..3 loop (4 chunks of 32 dims)
    //    Zero-bank-conflict (w, w_r) K_T store mapping:
    //      w = tid >> 5 (0..7), w_r = (tid >> 3) & 3 (0..3), r_kcol = tid & 7 (0..7)
    //      row_base = (w_r << 4) + w; it=0..3 rows: +0, +8, +64, +72
    //      soff = smem + off_k + (r_kcol << 11) + ((w ^ r_kcol) << 4) + (w_r << 2)
    //      it=0..3 byte offsets: +0, +128, +256, +384 -> ALL 32 BANKS on st.shared.f32 (0 conflicts!)
    if config.layout == FlashAttnLayout::Bnhd {
        writeln!(out, "    ld.param.u32 %r_kv_rstride, [p_k_rstride_bytes];").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_kv_rstride, 512;").unwrap();
    }
    if config.apply_rope {
        writeln!(out, "    ld.param.u32 %r_pos_off, [p_pos_offset];").unwrap();
        writeln!(out, "    ld.param.f32 %f_rope_step, [p_rope_step];").unwrap();
    }

    writeln!(out, "    mov.u32 %r_col0, 0;").unwrap(); // %r_col0 = ch (0..3)
    writeln!(out, "S_CH_LOOP:").unwrap();

    if config.apply_rope {
        writeln!(out, "    and.b32 %r_tmp1, %r_tid, 7;").unwrap();
        writeln!(out, "    shl.b32 %r_tmp0, %r_tmp1, 1;").unwrap();
        writeln!(out, "    shl.b32 %r_tmp2, %r_col0, 4;").unwrap(); // ch * 16 pairs
        writeln!(out, "    add.u32 %r_tmp0, %r_tmp0, %r_tmp2;").unwrap();
        writeln!(out, "    cvt.rn.f32.u32 %f_tmp0, %r_tmp0;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_tmp0, %f_tmp0, %f_rope_step;").unwrap();
        writeln!(out, "    ex2.approx.f32 %f_kf0, %f_tmp0;").unwrap();

        writeln!(out, "    add.u32 %r_tmp0, %r_tmp0, 1;").unwrap();
        writeln!(out, "    cvt.rn.f32.u32 %f_tmp0, %r_tmp0;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_tmp0, %f_tmp0, %f_rope_step;").unwrap();
        writeln!(out, "    ex2.approx.f32 %f_kf1, %f_tmp0;").unwrap();
    }

    // Compute w -> %r_tmp0, r_kcol -> %r_tmp1, w_r -> %r_tmp2, zero-conflict %r_soff, row_base -> %r_tmp0
    writeln!(out, "    shr.u32 %r_tmp0, %r_tid, 5;").unwrap(); // w (0..7)
    writeln!(out, "    and.b32 %r_tmp1, %r_tid, 7;").unwrap(); // r_kcol (0..7)
    writeln!(out, "    shr.u32 %r_tmp2, %r_tid, 3;").unwrap();
    writeln!(out, "    and.b32 %r_tmp2, %r_tmp2, 3;").unwrap(); // w_r (0..3)
    writeln!(out, "    xor.b32 %r_row, %r_tmp0, %r_tmp1;").unwrap(); // w ^ r_kcol
    writeln!(out, "    shl.b32 %r_row, %r_row, 4;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_tmp2, 2;").unwrap(); // w_r * 4
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_row;").unwrap();
    writeln!(out, "    shl.b32 %r_row, %r_tmp1, 11;").unwrap(); // r_kcol * 2048
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_row;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_smem;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, {off_k};").unwrap();
    writeln!(out, "    shl.b32 %r_tmp2, %r_tmp2, 4;").unwrap(); // w_r * 16
    writeln!(out, "    add.u32 %r_tmp0, %r_tmp2, %r_tmp0;").unwrap(); // row_base = w_r*16 + w (0..63)

    let it_row_adds = [0u32, 8, 64, 72];
    writeln!(out, "    @%p_kpref bra LD_KC_COMMIT_PREF;").unwrap();
    writeln!(out, "    @%p_full bra LD_KC_FAST;").unwrap();
    for (it, &row_add) in it_row_adds.iter().enumerate() {
        let q_add = (it as u32) * 128;
        writeln!(out, "    shl.b32 %r_tmp2, %r_k_blk, 7;").unwrap();
        writeln!(out, "    add.u32 %r_gr, %r_tmp2, %r_tmp0;").unwrap();
        if row_add > 0 {
            writeln!(out, "    add.u32 %r_gr, %r_gr, {row_add};").unwrap();
        }
        writeln!(out, "    setp.lt.u32 %p_in, %r_gr, %r_seq_len;").unwrap();
        writeln!(out, "    @!%p_in bra LD_KC_Z_{it};").unwrap();
        writeln!(
            out,
            "    mad.wide.u32 %rd_addr, %r_gr, %r_kv_rstride, %rd_k;"
        )
        .unwrap();
        writeln!(out, "    shl.b32 %r_tmp2, %r_col0, 7;").unwrap();
        writeln!(out, "    shl.b32 %r_row, %r_tmp1, 4;").unwrap();
        writeln!(out, "    add.u32 %r_tmp2, %r_tmp2, %r_row;").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_tmp2;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp0;").unwrap();
        writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%f_ld0, %f_ld1, %f_ld2, %f_ld3}}, [%rd_addr];"
        )
        .unwrap();
        if config.apply_rope {
            writeln!(out, "    add.u32 %r_pos, %r_gr, %r_pos_off;").unwrap();
            writeln!(out, "    cvt.rn.f32.u32 %f_pos, %r_pos;").unwrap();
            emit_rope_pair(&mut out, "%f_ld0", "%f_ld1", "%f_pos", "%f_kf0", false);
            emit_rope_pair(&mut out, "%f_ld2", "%f_ld3", "%f_pos", "%f_kf1", false);
        }
        for u in 0..4u32 {
            let off = u * 512 + q_add;
            if off == 0 {
                writeln!(out, "    st.shared.f32 [%r_soff], %f_ld{u};").unwrap();
            } else {
                writeln!(out, "    st.shared.f32 [%r_soff+{off}], %f_ld{u};").unwrap();
            }
        }
        writeln!(out, "    bra LD_KC_D_{it};").unwrap();
        writeln!(out, "LD_KC_Z_{it}:").unwrap();
        writeln!(out, "    mov.f32 %f_ld0, 0f00000000;").unwrap();
        for u in 0..4u32 {
            let off = u * 512 + q_add;
            if off == 0 {
                writeln!(out, "    st.shared.f32 [%r_soff], %f_ld0;").unwrap();
            } else {
                writeln!(out, "    st.shared.f32 [%r_soff+{off}], %f_ld0;").unwrap();
            }
        }
        writeln!(out, "LD_KC_D_{it}:").unwrap();
    }
    writeln!(out, "    bra LD_KC_END;").unwrap();

    // Commit prefetched K chunk 0 from %f_s_{0..3}_{0..3}
    writeln!(out, "LD_KC_COMMIT_PREF:").unwrap();
    writeln!(out, "    setp.eq.u32 %p_kpref, %r_col0, 1;").unwrap();
    if config.apply_rope {
        writeln!(out, "    shl.b32 %r_tmp2, %r_k_blk, 7;").unwrap();
        writeln!(out, "    add.u32 %r_gr, %r_tmp2, %r_tmp0;").unwrap();
    }
    let rope_deltas = [0u32, 8, 56, 8];
    for it in 0..4u32 {
        if config.apply_rope {
            if it == 0 {
                writeln!(out, "    add.u32 %r_pos, %r_gr, %r_pos_off;").unwrap();
            } else {
                writeln!(out, "    add.u32 %r_pos, %r_pos, {};", rope_deltas[it as usize]).unwrap();
            }
            writeln!(out, "    cvt.rn.f32.u32 %f_pos, %r_pos;").unwrap();
            emit_rope_pair(
                &mut out,
                &format!("%f_s_{it}_0"),
                &format!("%f_s_{it}_1"),
                "%f_pos",
                "%f_kf0",
                false,
            );
            emit_rope_pair(
                &mut out,
                &format!("%f_s_{it}_2"),
                &format!("%f_s_{it}_3"),
                "%f_pos",
                "%f_kf1",
                false,
            );
        }
        let q_add = it * 128;
        for u in 0..4u32 {
            let off = u * 512 + q_add;
            if off == 0 {
                writeln!(out, "    st.shared.f32 [%r_soff], %f_s_{it}_{u};").unwrap();
            } else {
                writeln!(out, "    st.shared.f32 [%r_soff+{off}], %f_s_{it}_{u};").unwrap();
            }
        }
    }
    writeln!(out, "    bra LD_KC_END;").unwrap();

    // Fast 4x-batched burst K load (128B full-cacheline coalesced, 0 bank conflicts on store!)
    writeln!(out, "LD_KC_FAST:").unwrap();
    writeln!(out, "    shl.b32 %r_tmp2, %r_k_blk, 7;").unwrap();
    writeln!(out, "    add.u32 %r_gr, %r_tmp2, %r_tmp0;").unwrap();
    writeln!(
        out,
        "    mad.wide.u32 %rd_addr, %r_gr, %r_kv_rstride, %rd_k;"
    )
    .unwrap();
    writeln!(out, "    shl.b32 %r_tmp2, %r_col0, 7;").unwrap();
    writeln!(out, "    shl.b32 %r_row, %r_tmp1, 4;").unwrap();
    writeln!(out, "    add.u32 %r_tmp2, %r_tmp2, %r_row;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_tmp2;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp0;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp2, %r_kv_rstride, 3;").unwrap(); // +8 rows
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_tmp2;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_addr, %rd_tmp0;").unwrap(); // addr + 8 rows
    writeln!(out, "    shl.b32 %r_tmp2, %r_kv_rstride, 6;").unwrap(); // +64 rows
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_tmp2;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%rd_addr];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%rd_tmp0];"
    )
    .unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp1;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f_ka0, %f_ka1, %f_ka2, %f_ka3}}, [%rd_addr];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f_kb0, %f_kb1, %f_kb2, %f_kb3}}, [%rd_tmp0];"
    )
    .unwrap();

    let burst_regs = ["%f_qa", "%f_qb", "%f_ka", "%f_kb"];
    for (it, breg) in burst_regs.iter().enumerate() {
        if config.apply_rope {
            if it == 0 {
                writeln!(out, "    add.u32 %r_pos, %r_gr, %r_pos_off;").unwrap();
            } else {
                writeln!(out, "    add.u32 %r_pos, %r_pos, {};", rope_deltas[it]).unwrap();
            }
            writeln!(out, "    cvt.rn.f32.u32 %f_pos, %r_pos;").unwrap();
            emit_rope_pair(
                &mut out,
                &format!("{breg}0"),
                &format!("{breg}1"),
                "%f_pos",
                "%f_kf0",
                false,
            );
            emit_rope_pair(
                &mut out,
                &format!("{breg}2"),
                &format!("{breg}3"),
                "%f_pos",
                "%f_kf1",
                false,
            );
        }
        let q_add = (it as u32) * 128;
        for u in 0..4u32 {
            let off = u * 512 + q_add;
            if off == 0 {
                writeln!(out, "    st.shared.f32 [%r_soff], {breg}{u};").unwrap();
            } else {
                writeln!(out, "    st.shared.f32 [%r_soff+{off}], {breg}{u};").unwrap();
            }
        }
    }
    writeln!(out, "LD_KC_END:").unwrap();

    // Zero S[4][8] on ch == 0 before bar.sync 0
    writeln!(out, "    setp.eq.u32 %p_tmp, %r_col0, 0;").unwrap();
    writeln!(out, "    @!%p_tmp bra SKIP_ZERO_S128;").unwrap();
    for r in 0..4u32 {
        for j in 0..8u32 {
            writeln!(out, "    mov.f32 %f_s_{r}_{j}, 0f00000000;").unwrap();
        }
    }
    writeln!(out, "SKIP_ZERO_S128:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    // Software-pipelined 4x8 Outer Product over d_vec = 0..8 (128 FMAs/iter, 10.67 FMA/LDS, 0 loop stalls!)
    writeln!(out, "    shl.b32 %r_tmp0, %r_ty, 4;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp1, %r_col0, 13;").unwrap(); // ch * 8192 B
    writeln!(out, "    add.u32 %r_q_ptr, %r_smem, %r_tmp0;").unwrap();
    writeln!(out, "    add.u32 %r_q_ptr, %r_q_ptr, %r_tmp1;").unwrap();
    writeln!(out, "    mov.u32 %r_k, 0;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
    writeln!(out, "    add.u32 %r_k_ptr, %r_smem, {off_k};").unwrap();
    writeln!(out, "    add.u32 %r_k_ptr, %r_k_ptr, %r_tmp0;").unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_q_ptr];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_ka0, %f_ka1, %f_ka2, %f_ka3}}, [%r_k_ptr];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_kb0, %f_kb1, %f_kb2, %f_kb3}}, [%r_k_ptr+256];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_q_ptr+256];"
    )
    .unwrap();

    writeln!(out, "S128_OUTER:").unwrap();
    for u in 0..4u32 {
        let qcur = if u % 2 == 0 { "%f_qa" } else { "%f_qb" };
        for r in 0..4u32 {
            for j in 0..4u32 {
                writeln!(
                    out,
                    "    fma.rn.f32 %f_s_{r}_{j}, {qcur}{r}, %f_ka{j}, %f_s_{r}_{j};"
                )
                .unwrap();
            }
        }
        if u < 3 {
            let nk = (u + 1) * 512;
            writeln!(
                out,
                "    ld.shared.v4.f32 {{%f_ka0, %f_ka1, %f_ka2, %f_ka3}}, [%r_k_ptr+{nk}];"
            )
            .unwrap();
        } else {
            writeln!(
                out,
                "    @%p_tmp ld.shared.v4.f32 {{%f_ka0, %f_ka1, %f_ka2, %f_ka3}}, [%r_k_ptr];"
            )
            .unwrap();
        }
        for r in 0..4u32 {
            for j in 0..4u32 {
                let jj = j + 4;
                writeln!(
                    out,
                    "    fma.rn.f32 %f_s_{r}_{jj}, {qcur}{r}, %f_kb{j}, %f_s_{r}_{jj};"
                )
                .unwrap();
            }
        }
        if u < 3 {
            let nk = (u + 1) * 512 + 256;
            writeln!(
                out,
                "    ld.shared.v4.f32 {{%f_kb0, %f_kb1, %f_kb2, %f_kb3}}, [%r_k_ptr+{nk}];"
            )
            .unwrap();
        } else {
            writeln!(
                out,
                "    @%p_tmp ld.shared.v4.f32 {{%f_kb0, %f_kb1, %f_kb2, %f_kb3}}, [%r_k_ptr+256];"
            )
            .unwrap();
        }
        match u {
            0 => writeln!(
                out,
                "    ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_q_ptr+512];"
            )
            .unwrap(),
            1 => writeln!(
                out,
                "    ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_q_ptr+768];"
            )
            .unwrap(),
            2 => {
                writeln!(out, "    add.u32 %r_q_ptr, %r_q_ptr, 1024;").unwrap();
                writeln!(out, "    add.u32 %r_k, %r_k, 1;").unwrap();
                writeln!(out, "    setp.lt.u32 %p_tmp, %r_k, 8;").unwrap();
                writeln!(out, "    xor.b32 %r_tmp0, %r_tx, %r_k;").unwrap();
                writeln!(out, "    shl.b32 %r_tmp0, %r_tmp0, 4;").unwrap();
                writeln!(out, "    shl.b32 %r_tmp1, %r_k, 11;").unwrap();
                writeln!(out, "    add.u32 %r_k_ptr, %r_smem, {off_k};").unwrap();
                writeln!(out, "    add.u32 %r_k_ptr, %r_k_ptr, %r_tmp1;").unwrap();
                writeln!(out, "    add.u32 %r_k_ptr, %r_k_ptr, %r_tmp0;").unwrap();
                writeln!(
                    out,
                    "    @%p_tmp ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_q_ptr];"
                )
                .unwrap();
            }
            _ => writeln!(
                out,
                "    @%p_tmp ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_q_ptr+256];"
            )
            .unwrap(),
        }
    }
    writeln!(out, "    @%p_tmp bra S128_OUTER;").unwrap();

    writeln!(out, "    add.u32 %r_col0, %r_col0, 1;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_tmp, %r_col0, 4;").unwrap();
    writeln!(out, "    @!%p_tmp bra S_CH_DONE;").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();
    writeln!(out, "    bra S_CH_LOOP;").unwrap();
    writeln!(out, "S_CH_DONE:").unwrap();

    // 2. Online Softmax across ALL 128 keys (once per 128 keys!)
    writeln!(out, "    @%p_full bra SM_FAST;").unwrap();
    emit_d128_online_softmax(&mut out, config.causal, true);
    writeln!(out, "    bra SM_DONE;").unwrap();
    writeln!(out, "SM_FAST:").unwrap();
    emit_d128_online_softmax(&mut out, config.causal, false);
    writeln!(out, "SM_DONE:").unwrap();

    // 3. Single L1-I-cache-friendly q = 0..7 loop for O[4][8] += P_T[16][68]^T @ V_blk[16][128]
    if config.layout == FlashAttnLayout::Bnhd {
        writeln!(out, "    ld.param.u32 %r_kv_rstride, [p_v_rstride_bytes];").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_kv_rstride, 512;").unwrap();
    }
    emit_d128_prefetch_vblk(
        &mut out,
        0,
        ["%f_ka0", "%f_ka1", "%f_ka2", "%f_ka3"],
        ["%f_kb0", "%f_kb1", "%f_kb2", "%f_kb3"],
        "PRE128_V0",
    );
    writeln!(out, "    bar.sync 0;").unwrap();

    writeln!(out, "    mov.u32 %r_col0, 0;").unwrap(); // %r_col0 = q (0..7)
    writeln!(out, "PV128_Q_HEAD:").unwrap();

    // Store V_q -> V_blk[16][128] (q==0 from ka/kb, q>0 from %f_s_{0..3}_0 & %f_ld0..3)
    writeln!(out, "    shl.b32 %r_tmp0, %r_ty, 9;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp1, %r_tx, 4;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, {off_v};").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_tmp0;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_tmp1;").unwrap();
    writeln!(out, "    setp.eq.u32 %p_tmp, %r_col0, 0;").unwrap();
    writeln!(out, "    @%p_tmp bra ST128_V_Q0;").unwrap();
    writeln!(
        out,
        "    st.shared.v4.f32 [%r_soff], {{%f_s_0_0, %f_s_1_0, %f_s_2_0, %f_s_3_0}};"
    )
    .unwrap();
    writeln!(
        out,
        "    st.shared.v4.f32 [%r_soff+256], {{%f_ld0, %f_ld1, %f_ld2, %f_ld3}};"
    )
    .unwrap();
    writeln!(out, "    bra ST128_V_DONE;").unwrap();
    writeln!(out, "ST128_V_Q0:").unwrap();
    writeln!(
        out,
        "    st.shared.v4.f32 [%r_soff], {{%f_ka0, %f_ka1, %f_ka2, %f_ka3}};"
    )
    .unwrap();
    writeln!(
        out,
        "    st.shared.v4.f32 [%r_soff+256], {{%f_kb0, %f_kb1, %f_kb2, %f_kb3}};"
    )
    .unwrap();
    writeln!(out, "ST128_V_DONE:").unwrap();

    // Store P[0..3][q] -> P_T[tx][ty*4 + 0..3] with ONE bank-conflict-free st.shared.v4.f32!
    writeln!(out, "    mul.lo.u32 %r_tmp0, %r_tx, 272;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp1, %r_ty, 4;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, {off_p};").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_tmp0;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_tmp1;").unwrap();
    for q in 0..7u32 {
        writeln!(out, "    setp.eq.u32 %p_tmp, %r_col0, {q};").unwrap();
        writeln!(out, "    @%p_tmp bra ST128_P_{q};").unwrap();
    }
    writeln!(
        out,
        "    st.shared.v4.f32 [%r_soff], {{%f_s_0_7, %f_s_1_7, %f_s_2_7, %f_s_3_7}};"
    )
    .unwrap();
    writeln!(out, "    bra ST128_P_DONE;").unwrap();
    for q in 0..7u32 {
        writeln!(out, "ST128_P_{q}:").unwrap();
        writeln!(
            out,
            "    st.shared.v4.f32 [%r_soff], {{%f_s_0_{q}, %f_s_1_{q}, %f_s_2_{q}, %f_s_3_{q}}};"
        )
        .unwrap();
        writeln!(out, "    bra ST128_P_DONE;").unwrap();
    }
    writeln!(out, "ST128_P_DONE:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    // If q < 7: prefetch V_{q+1} into dead %f_s_{0..3}_0 & %f_ld0..3.
    // If q == 7: prefetch K_{k_blk+1} chunk 0 into dead %f_s_{0..3}_{0..3}!
    writeln!(out, "    setp.lt.u32 %p_tmp, %r_col0, 7;").unwrap();
    writeln!(out, "    @!%p_tmp bra DO128_KPREF;").unwrap();
    writeln!(out, "    add.u32 %r_tmp0, %r_col0, 1;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tmp0, 4;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp1, %r_k_blk, 7;").unwrap();
    writeln!(out, "    add.u32 %r_tmp0, %r_tmp0, %r_tmp1;").unwrap();
    writeln!(out, "    add.u32 %r_gr, %r_tmp0, %r_ty;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_in, %r_gr, %r_seq_len;").unwrap();
    writeln!(out, "    @!%p_in bra PRE128_VNXT_Z;").unwrap();
    writeln!(
        out,
        "    mad.wide.u32 %rd_addr, %r_gr, %r_kv_rstride, %rd_v;"
    )
    .unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp0;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f_s_0_0, %f_s_1_0, %f_s_2_0, %f_s_3_0}}, [%rd_addr];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f_ld0, %f_ld1, %f_ld2, %f_ld3}}, [%rd_addr+256];"
    )
    .unwrap();
    writeln!(out, "    bra PRE128_DONE;").unwrap();
    writeln!(out, "PRE128_VNXT_Z:").unwrap();
    for r in 0..4u32 {
        writeln!(out, "    mov.f32 %f_s_{r}_0, 0f00000000;").unwrap();
        writeln!(out, "    mov.f32 %f_ld{r}, 0f00000000;").unwrap();
    }
    writeln!(out, "    bra PRE128_DONE;").unwrap();

    writeln!(out, "DO128_KPREF:").unwrap();
    writeln!(out, "    add.u32 %r_tmp0, %r_k_blk, 1;").unwrap();
    writeln!(
        out,
        "    setp.lt.u32 %p_kpref, %r_tmp0, %r_num_full_k_blks;"
    )
    .unwrap();
    writeln!(out, "    @!%p_kpref bra PRE128_DONE;").unwrap();
    if config.layout == FlashAttnLayout::Bnhd {
        writeln!(out, "    ld.param.u32 %r_kv_rstride, [p_k_rstride_bytes];").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_kv_rstride, 512;").unwrap();
    }
    writeln!(out, "    shr.u32 %r_tmp1, %r_tid, 5;").unwrap(); // w (0..7)
    writeln!(out, "    shr.u32 %r_tmp2, %r_tid, 3;").unwrap();
    writeln!(out, "    and.b32 %r_tmp2, %r_tmp2, 3;").unwrap(); // w_r (0..3)
    writeln!(out, "    shl.b32 %r_tmp2, %r_tmp2, 4;").unwrap();
    writeln!(out, "    add.u32 %r_tmp1, %r_tmp1, %r_tmp2;").unwrap(); // row_base = w_r*16 + w
    writeln!(out, "    shl.b32 %r_tmp0, %r_tmp0, 7;").unwrap();
    writeln!(out, "    add.u32 %r_gr, %r_tmp0, %r_tmp1;").unwrap();
    writeln!(
        out,
        "    mad.wide.u32 %rd_addr, %r_gr, %r_kv_rstride, %rd_k;"
    )
    .unwrap();
    writeln!(out, "    and.b32 %r_tmp1, %r_tid, 7;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp1, %r_tmp1, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_tmp1;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp0;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp1, %r_kv_rstride, 3;").unwrap(); // +8 rows
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_tmp1;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_addr, %rd_tmp0;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp1, %r_kv_rstride, 6;").unwrap(); // +64 rows
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_tmp1;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f_s_0_0, %f_s_0_1, %f_s_0_2, %f_s_0_3}}, [%rd_addr];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f_s_1_0, %f_s_1_1, %f_s_1_2, %f_s_1_3}}, [%rd_tmp0];"
    )
    .unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp1;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f_s_2_0, %f_s_2_1, %f_s_2_2, %f_s_2_3}}, [%rd_addr];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f_s_3_0, %f_s_3_1, %f_s_3_2, %f_s_3_3}}, [%rd_tmp0];"
    )
    .unwrap();
    writeln!(out, "PRE128_DONE:").unwrap();

    // Software-pipelined 4-step 4x8 Outer Product over k = 0..16 (128 FMAs/iter, 0 loop stalls!)
    writeln!(out, "    shl.b32 %r_tmp0, %r_ty, 4;").unwrap();
    writeln!(out, "    add.u32 %r_q_ptr, %r_smem, {off_p};").unwrap();
    writeln!(out, "    add.u32 %r_q_ptr, %r_q_ptr, %r_tmp0;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
    writeln!(out, "    add.u32 %r_v_ptr, %r_smem, {off_v};").unwrap();
    writeln!(out, "    add.u32 %r_v_ptr, %r_v_ptr, %r_tmp0;").unwrap();
    writeln!(out, "    mov.u32 %r_k, 0;").unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_q_ptr];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_ka0, %f_ka1, %f_ka2, %f_ka3}}, [%r_v_ptr];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_kb0, %f_kb1, %f_kb2, %f_kb3}}, [%r_v_ptr+256];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_q_ptr+272];"
    )
    .unwrap();

    writeln!(out, "PV128_LOOP:").unwrap();
    for u in 0..4u32 {
        let pcur = if u % 2 == 0 { "%f_qa" } else { "%f_qb" };
        for r in 0..4u32 {
            for j in 0..4u32 {
                writeln!(
                    out,
                    "    fma.rn.f32 %f_o_{r}_0_{j}, {pcur}{r}, %f_ka{j}, %f_o_{r}_0_{j};"
                )
                .unwrap();
            }
        }
        if u < 3 {
            let nv = (u + 1) * 512;
            writeln!(
                out,
                "    ld.shared.v4.f32 {{%f_ka0, %f_ka1, %f_ka2, %f_ka3}}, [%r_v_ptr+{nv}];"
            )
            .unwrap();
        } else {
            writeln!(
                out,
                "    @%p_tmp ld.shared.v4.f32 {{%f_ka0, %f_ka1, %f_ka2, %f_ka3}}, [%r_v_ptr];"
            )
            .unwrap();
        }
        for r in 0..4u32 {
            for j in 0..4u32 {
                writeln!(
                    out,
                    "    fma.rn.f32 %f_o_{r}_1_{j}, {pcur}{r}, %f_kb{j}, %f_o_{r}_1_{j};"
                )
                .unwrap();
            }
        }
        if u < 3 {
            let nv = (u + 1) * 512 + 256;
            writeln!(
                out,
                "    ld.shared.v4.f32 {{%f_kb0, %f_kb1, %f_kb2, %f_kb3}}, [%r_v_ptr+{nv}];"
            )
            .unwrap();
        } else {
            writeln!(
                out,
                "    @%p_tmp ld.shared.v4.f32 {{%f_kb0, %f_kb1, %f_kb2, %f_kb3}}, [%r_v_ptr+256];"
            )
            .unwrap();
        }
        match u {
            0 => writeln!(
                out,
                "    ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_q_ptr+544];"
            )
            .unwrap(),
            1 => writeln!(
                out,
                "    ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_q_ptr+816];"
            )
            .unwrap(),
            2 => {
                writeln!(out, "    add.u32 %r_q_ptr, %r_q_ptr, 1088;").unwrap();
                writeln!(out, "    add.u32 %r_v_ptr, %r_v_ptr, 2048;").unwrap();
                writeln!(out, "    add.u32 %r_k, %r_k, 4;").unwrap();
                writeln!(out, "    setp.lt.u32 %p_tmp, %r_k, 16;").unwrap();
                writeln!(
                    out,
                    "    @%p_tmp ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_q_ptr];"
                )
                .unwrap();
            }
            _ => writeln!(
                out,
                "    @%p_tmp ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_q_ptr+272];"
            )
            .unwrap(),
        }
    }
    writeln!(out, "    @%p_tmp bra PV128_LOOP;").unwrap();

    writeln!(out, "    bar.sync 0;").unwrap();
    writeln!(out, "    add.u32 %r_col0, %r_col0, 1;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_tmp, %r_col0, 8;").unwrap();
    writeln!(out, "    @%p_tmp bra PV128_Q_HEAD;").unwrap();

    writeln!(out, "    add.u32 %r_k_blk, %r_k_blk, 1;").unwrap();
    writeln!(out, "    bra K_LOOP;").unwrap();
    writeln!(out, "K_LOOP_END:").unwrap();

    // Epilogue: compute O & LSE base pointers here
    writeln!(out, "    ld.param.u64 %rd_o, [p_o];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_lse, [p_lse];").unwrap();
    writeln!(out, "    ld.param.u32 %r_hq_cnt, [p_num_q_heads];").unwrap();
    writeln!(out, "    mov.u32 %r_hq, %ctaid.y;").unwrap();
    writeln!(out, "    mov.u32 %r_b, %ctaid.z;").unwrap();
    match config.layout {
        FlashAttnLayout::Bhnd => {
            emit_head_base_and_stride(
                &mut out,
                config.layout,
                128,
                "%r_b",
                "%r_hq",
                "%r_hq_cnt",
                "%r_seq_len",
                "%rd_tmp0",
                "%r_q_rstride",
            );
            writeln!(out, "    add.u64 %rd_o, %rd_o, %rd_tmp0;").unwrap();
        }
        FlashAttnLayout::Bnhd => {
            writeln!(out, "    shl.b32 %r_q_rstride, %r_hq_cnt, 9;").unwrap();
            emit_bnhd_head_base_with_stride(
                &mut out,
                128,
                "%r_b",
                "%r_hq",
                "%r_seq_len",
                "%r_q_rstride",
                "%rd_tmp0",
            );
            writeln!(out, "    add.u64 %rd_o, %rd_o, %rd_tmp0;").unwrap();
        }
    }
    writeln!(out, "    mad.lo.u32 %r_hidx, %r_b, %r_hq_cnt, %r_hq;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp0, %r_hidx, %r_seq_len;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp0, %rd_tmp0, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_lse, %rd_lse, %rd_tmp0;").unwrap();

    writeln!(out, "    setp.eq.u32 %p_tx0, %r_tx, 0;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_tmp0;").unwrap();
    for r in 0..4u32 {
        writeln!(out, "    shl.b32 %r_tmp0, %r_q_blk, 6;").unwrap();
        writeln!(out, "    shl.b32 %r_row, %r_ty, 2;").unwrap();
        writeln!(out, "    add.u32 %r_row, %r_row, %r_tmp0;").unwrap();
        if r > 0 {
            writeln!(out, "    add.u32 %r_row, %r_row, {r};").unwrap();
        }
        writeln!(out, "    setp.lt.u32 %p_in, %r_row, %r_seq_len;").unwrap();
        writeln!(out, "    @!%p_in bra SKIP_OUT_{r};").unwrap();

        writeln!(out, "    setp.eq.f32 %p_tmp, %f_l_{r}, 0f00000000;").unwrap();
        writeln!(out, "    div.rn.f32 %f_inv_l, 0f3F800000, %f_l_{r};").unwrap();
        writeln!(out, "    selp.f32 %f_inv_l, 0f00000000, %f_inv_l, %p_tmp;").unwrap();

        writeln!(
            out,
            "    mad.wide.u32 %rd_addr, %r_row, %r_q_rstride, %rd_o;"
        )
        .unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp1;").unwrap();
        for c in 0..2u32 {
            for j in 0..4u32 {
                writeln!(
                    out,
                    "    mul.rn.f32 %f_o_{r}_{c}_{j}, %f_o_{r}_{c}_{j}, %f_inv_l;"
                )
                .unwrap();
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

        writeln!(out, "    @!%p_tx0 bra SKIP_OUT_{r};").unwrap();
        writeln!(out, "    lg2.approx.f32 %f_tmp0, %f_l_{r};").unwrap();
        writeln!(out, "    add.rn.f32 %f_tmp0, %f_tmp0, %f_m_{r};").unwrap();
        writeln!(out, "    mul.rn.f32 %f_tmp1, %f_tmp0, {ln2_hex};").unwrap();
        writeln!(out, "    selp.f32 %f_tmp1, 0fFF800000, %f_tmp1, %p_tmp;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_addr, %r_row, 4, %rd_lse;").unwrap();
        writeln!(out, "    st.global.f32 [%rd_addr], %f_tmp1;").unwrap();
        writeln!(out, "SKIP_OUT_{r}:").unwrap();
    }

    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    Ok(out)
}

/// Emits PTX `.version 7.8` source for the FlashAttention-2 Forward kernel.
pub fn emit_flash_attn_fwd_ptx(config: FlashAttnConfig, kernel_name: &str) -> Result<String> {
    config.validate()?;
    if config.head_dim == 64 {
        emit_flash_attn_fwd_d64_ptx(config, kernel_name)
    } else {
        emit_flash_attn_fwd_d128_ptx(config, kernel_name)
    }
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
// 3. Backward Pass 2 (`bwd`): High-FMA-Density SIMT FlashAttention-2 (D=64 & D=128)
//    - Br = 64, Bc = 64, 48 KB SMEM (3 x 16 KB XOR-swizzled 64x64 slots, 2 CTAs/SM = 25% occ)
//    - 100% ld.shared.v4.f32 / st.shared.v4.f32 with swiz_c4 = c4 ^ (r >> 2) (0 bank conflicts)
//    - ILP=8 u-outer software-pipelined 4x4 inner-product (S, dP, 0 RAW stalls) & 4-step outer-product
//      (dV, dK, dQ) at 8.0 FMA/LDS, compact I-cache (<= 8 KB), 100% global-load prefetch hiding in D=64
//    - Pre-scaled K (scale * LOG2E) -> single-op ex2.approx.ftz.f32(S - L*LOG2E), dK scaled once in epilogue
//    - Head-first grid [H_kv, B, num_j_blks] (longest j_blk=0 first, shortest tail last, ~0 dQ contention)
//    - <= 128 regs, 49,152 B SMEM, 25% occ, 0 spills, 0 stack on BOTH sm_61 and sm_52
// ============================================================================

const BWD_SLOT0: u32 = 0;
const BWD_SLOT1: u32 = 16_384;
const BWD_SLOT2: u32 = 32_768;

/// Emits computing `(base_rd, stride_r)` for a tensor (`Q/dQ`, `dO`, `K/dK`, or `V/dV`)
/// from `.param` + `%ctaid.{x,y}` (`hkv = %ctaid.y`, `b = %ctaid.z`, `j_blk = %ctaid.x`).
#[allow(clippy::too_many_arguments)]
fn emit_bwd_tensor_ptr(
    out: &mut String,
    layout: FlashAttnLayout,
    head_dim: u32,
    ptr_param: &str,
    stride_param: Option<&str>,
    head_reg: &str,
    num_heads_param: &str,
    out_ptr_rd: &str,
    out_stride_r: &str,
) {
    let d_shift = if head_dim == 64 { 8u32 } else { 9u32 };
    writeln!(out, "    ld.param.u64 {out_ptr_rd}, [{ptr_param}];").unwrap();
    writeln!(out, "    mov.u32 %r_tmp0, %ctaid.z;").unwrap();
    writeln!(out, "    ld.param.u32 %r_tmp1, [p_seq_len];").unwrap();
    match layout {
        FlashAttnLayout::Bhnd => {
            writeln!(out, "    ld.param.u32 %r_a_base, [{num_heads_param}];").unwrap();
            writeln!(out, "    mov.u32 %r_b_base, {head_reg};").unwrap();
            writeln!(
                out,
                "    mad.lo.u32 %r_a_base, %r_tmp0, %r_a_base, %r_b_base;"
            )
            .unwrap();
            writeln!(out, "    mul.wide.u32 %rd_tmp0, %r_a_base, %r_tmp1;").unwrap();
            writeln!(out, "    shl.b64 %rd_tmp0, %rd_tmp0, {d_shift};").unwrap();
            writeln!(out, "    add.u64 {out_ptr_rd}, {out_ptr_rd}, %rd_tmp0;").unwrap();
            writeln!(out, "    mov.u32 {out_stride_r}, {};", head_dim * 4).unwrap();
        }
        FlashAttnLayout::Bnhd => {
            if let Some(sp) = stride_param {
                writeln!(out, "    ld.param.u32 {out_stride_r}, [{sp}];").unwrap();
            } else {
                writeln!(out, "    ld.param.u32 %r_a_base, [{num_heads_param}];").unwrap();
                writeln!(out, "    shl.b32 {out_stride_r}, %r_a_base, {d_shift};").unwrap();
            }
            writeln!(out, "    mul.wide.u32 %rd_tmp0, %r_tmp0, %r_tmp1;").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_tmp1, {out_stride_r};").unwrap();
            writeln!(out, "    mul.lo.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
            writeln!(out, "    mov.u32 %r_b_base, {head_reg};").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_b_base;").unwrap();
            writeln!(out, "    shl.b64 %rd_tmp1, %rd_tmp1, {d_shift};").unwrap();
            writeln!(out, "    add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
            writeln!(out, "    add.u64 {out_ptr_rd}, {out_ptr_rd}, %rd_tmp0;").unwrap();
        }
    }
}

/// Emits computing `(base_rd)` for `p_lse` or `p_dvec` for `(b = %ctaid.z, hq = %r_hq)`.
fn emit_bwd_vec_ptr(out: &mut String, ptr_param: &str, out_ptr_rd: &str) {
    writeln!(out, "    ld.param.u64 {out_ptr_rd}, [{ptr_param}];").unwrap();
    writeln!(out, "    mov.u32 %r_tmp0, %ctaid.z;").unwrap();
    writeln!(out, "    ld.param.u32 %r_tmp1, [p_num_q_heads];").unwrap();
    writeln!(out, "    mad.lo.u32 %r_tmp0, %r_tmp0, %r_tmp1, %r_hq;").unwrap();
    writeln!(out, "    ld.param.u32 %r_tmp1, [p_seq_len];").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp0, %r_tmp0, %r_tmp1;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp0, %rd_tmp0, 2;").unwrap();
    writeln!(out, "    add.u64 {out_ptr_rd}, {out_ptr_rd}, %rd_tmp0;").unwrap();
}

/// Emits loading a `[64 x 64]` tile from a hoisted `(base_rd, stride_r)` (already offset by `tx*16`)
/// into 16 registers `{dst}_{0..3}_{0..3}`, with fast 4x burst and compact tail path.
#[allow(clippy::too_many_arguments)]
fn emit_bwd_load_64x64_from_ptr(
    out: &mut String,
    base_rd: &str,
    stride_r: &str,
    blk_reg: &str,
    dst_prefix: &str,
    label: &str,
) {
    writeln!(out, "    mov.u32 %r_tmp0, {blk_reg};").unwrap();
    writeln!(out, "    shl.b32 %r_gr, %r_tmp0, 6;").unwrap();
    writeln!(out, "    ld.param.u32 %r_tmp1, [p_seq_len];").unwrap();
    writeln!(out, "    add.u32 %r_tmp0, %r_gr, 64;").unwrap();
    writeln!(out, "    setp.le.u32 %p_in, %r_tmp0, %r_tmp1;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_ty, 2;").unwrap();
    writeln!(out, "    add.u32 %r_gr, %r_gr, %r_tmp0;").unwrap();
    writeln!(out, "    @!%p_in bra {label}_TAIL;").unwrap();

    writeln!(out, "    mad.wide.u32 %rd_addr, %r_gr, {stride_r}, {base_rd};").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, {stride_r};").unwrap();
    for it in 0..4u32 {
        if it > 0 {
            writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp0;").unwrap();
        }
        writeln!(
            out,
            "    ld.global.nc.v4.f32 {{{dst_prefix}_{it}_0, {dst_prefix}_{it}_1, {dst_prefix}_{it}_2, {dst_prefix}_{it}_3}}, [%rd_addr];"
        )
        .unwrap();
    }
    writeln!(out, "    bra {label}_DONE;").unwrap();

    writeln!(out, "{label}_TAIL:").unwrap();
    for it in 0..4u32 {
        if it > 0 {
            writeln!(out, "    add.u32 %r_gr, %r_gr, 1;").unwrap();
        }
        writeln!(out, "    setp.lt.u32 %p_in, %r_gr, %r_tmp1;").unwrap();
        writeln!(out, "    @!%p_in bra {label}_Z_{it};").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_addr, %r_gr, {stride_r}, {base_rd};").unwrap();
        writeln!(
            out,
            "    ld.global.nc.v4.f32 {{{dst_prefix}_{it}_0, {dst_prefix}_{it}_1, {dst_prefix}_{it}_2, {dst_prefix}_{it}_3}}, [%rd_addr];"
        )
        .unwrap();
        writeln!(out, "    bra {label}_N_{it};").unwrap();
        writeln!(out, "{label}_Z_{it}:").unwrap();
        for u in 0..4u32 {
            writeln!(out, "    mov.f32 {dst_prefix}_{it}_{u}, 0f00000000;").unwrap();
        }
        writeln!(out, "{label}_N_{it}:").unwrap();
    }
    writeln!(out, "{label}_DONE:").unwrap();
}

/// Emits loading a `[64 x 64]` tile from global memory into 16 registers `{dst}_{0..3}_{0..3}`,
/// computing base ptr on-the-fly (for register-tight `D = 128`).
#[allow(clippy::too_many_arguments)]
fn emit_bwd_load_64x64_to_regs(
    out: &mut String,
    layout: FlashAttnLayout,
    head_dim: u32,
    ptr_param: &str,
    stride_param: Option<&str>,
    head_reg: &str,
    num_heads_param: &str,
    blk_reg: &str,
    d_half_reg: Option<&str>,
    dst_prefix: &str,
    label: &str,
) {
    emit_bwd_tensor_ptr(
        out,
        layout,
        head_dim,
        ptr_param,
        stride_param,
        head_reg,
        num_heads_param,
        "%rd_base",
        "%r_stride",
    );
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
    if let Some(hreg) = d_half_reg {
        writeln!(out, "    shl.b32 %r_a_base, {hreg}, 8;").unwrap();
        writeln!(out, "    add.u32 %r_tmp0, %r_tmp0, %r_a_base;").unwrap();
    }
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_base, %rd_base, %rd_tmp1;").unwrap();
    emit_bwd_load_64x64_from_ptr(out, "%rd_base", "%r_stride", blk_reg, dst_prefix, label);
}

/// Emits on-the-fly RoPE frequency calculation for `tx` into `%f_freq_0`, `%f_freq_1`.
fn emit_bwd_rope_freqs(out: &mut String, half_reg: Option<&str>) {
    writeln!(out, "    ld.param.f32 %f_tmp1, [p_rope_step];").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 1;").unwrap();
    if let Some(hreg) = half_reg {
        writeln!(out, "    shl.b32 %r_tmp1, {hreg}, 5;").unwrap();
        writeln!(out, "    add.u32 %r_tmp0, %r_tmp0, %r_tmp1;").unwrap();
    }
    writeln!(out, "    cvt.rn.f32.u32 %f_tmp0, %r_tmp0;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_tmp0, %f_tmp0, %f_tmp1;").unwrap();
    writeln!(out, "    ex2.approx.f32 %f_freq_0, %f_tmp0;").unwrap();

    writeln!(out, "    add.u32 %r_tmp0, %r_tmp0, 1;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %f_tmp0, %r_tmp0;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_tmp0, %f_tmp0, %f_tmp1;").unwrap();
    writeln!(out, "    ex2.approx.f32 %f_freq_1, %f_tmp0;").unwrap();
}

/// Applies optional forward RoPE and optional `* scale * LOG2E` in-place on 16 registers
/// `{src}_{0..3}_{0..3}`, then stores row-major into XOR-swizzled SMEM `slot_off`.
#[allow(clippy::too_many_arguments)]
fn emit_bwd_store_64x64_from_regs(
    out: &mut String,
    src_prefix: &str,
    slot_off: u32,
    apply_rope: bool,
    recompute_freqs: bool,
    blk_reg: &str,
    half_reg: Option<&str>,
    prescale_k: bool,
) {
    if apply_rope {
        if recompute_freqs {
            emit_bwd_rope_freqs(out, half_reg);
        }
        writeln!(out, "    mov.u32 %r_tmp0, {blk_reg};").unwrap();
        writeln!(out, "    shl.b32 %r_pos, %r_tmp0, 6;").unwrap();
        writeln!(out, "    shl.b32 %r_tmp0, %r_ty, 2;").unwrap();
        writeln!(out, "    add.u32 %r_pos, %r_pos, %r_tmp0;").unwrap();
        writeln!(out, "    ld.param.u32 %r_tmp0, [p_pos_offset];").unwrap();
        writeln!(out, "    add.u32 %r_pos, %r_pos, %r_tmp0;").unwrap();
    }
    if prescale_k {
        let log2e_hex = f32_hex(LOG2E_F32);
        writeln!(out, "    ld.param.f32 %f_tmp1, [p_scale];").unwrap();
        writeln!(out, "    mul.rn.f32 %f_tmp1, %f_tmp1, {log2e_hex};").unwrap();
    }
    writeln!(out, "    xor.b32 %r_tmp0, %r_tx, %r_ty;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tmp0, 4;").unwrap();
    writeln!(out, "    shl.b32 %r_aptr, %r_ty, 10;").unwrap();
    writeln!(out, "    add.u32 %r_aptr, %r_aptr, %r_tmp0;").unwrap();
    writeln!(out, "    add.u32 %r_aptr, %r_aptr, %r_smem;").unwrap();
    for it in 0..4u32 {
        if apply_rope {
            if it > 0 {
                writeln!(out, "    add.u32 %r_pos, %r_pos, 1;").unwrap();
            }
            writeln!(out, "    cvt.rn.f32.u32 %f_pos, %r_pos;").unwrap();
            emit_rope_pair(
                out,
                &format!("{src_prefix}_{it}_0"),
                &format!("{src_prefix}_{it}_1"),
                "%f_pos",
                "%f_freq_0",
                false,
            );
            emit_rope_pair(
                out,
                &format!("{src_prefix}_{it}_2"),
                &format!("{src_prefix}_{it}_3"),
                "%f_pos",
                "%f_freq_1",
                false,
            );
        }
        if prescale_k {
            for u in 0..4u32 {
                writeln!(
                    out,
                    "    mul.rn.f32 {src_prefix}_{it}_{u}, {src_prefix}_{it}_{u}, %f_tmp1;"
                )
                .unwrap();
            }
        }
        let off = slot_off + it * 256;
        if off == 0 {
            writeln!(
                out,
                "    st.shared.v4.f32 [%r_aptr], {{{src_prefix}_{it}_0, {src_prefix}_{it}_1, {src_prefix}_{it}_2, {src_prefix}_{it}_3}};"
            )
            .unwrap();
        } else {
            writeln!(
                out,
                "    st.shared.v4.f32 [%r_aptr+{off}], {{{src_prefix}_{it}_0, {src_prefix}_{it}_1, {src_prefix}_{it}_2, {src_prefix}_{it}_3}};"
            )
            .unwrap();
        }
    }
}

/// Stores 16 registers `{src}_{0..3}_{0..3}` transposed as `M_T[tx*4+v][ty*4+0..3]` into
/// XOR-swizzled SMEM `slot_off`.
fn emit_bwd_store_64x64_transposed_from_regs(out: &mut String, src_prefix: &str, slot_off: u32) {
    writeln!(out, "    xor.b32 %r_tmp0, %r_tx, %r_ty;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tmp0, 4;").unwrap();
    writeln!(out, "    shl.b32 %r_aptr, %r_tx, 10;").unwrap();
    writeln!(out, "    add.u32 %r_aptr, %r_aptr, %r_tmp0;").unwrap();
    writeln!(out, "    add.u32 %r_aptr, %r_aptr, %r_smem;").unwrap();
    for v in 0..4u32 {
        let off = slot_off + v * 256;
        if off == 0 {
            writeln!(
                out,
                "    st.shared.v4.f32 [%r_aptr], {{{src_prefix}_0_{v}, {src_prefix}_1_{v}, {src_prefix}_2_{v}, {src_prefix}_3_{v}}};"
            )
            .unwrap();
        } else {
            writeln!(
                out,
                "    st.shared.v4.f32 [%r_aptr+{off}], {{{src_prefix}_0_{v}, {src_prefix}_1_{v}, {src_prefix}_2_{v}, {src_prefix}_3_{v}}};"
            )
            .unwrap();
        }
    }
}

/// Emits an ILP=8 `u`-outer software-pipelined `4 x 4` inner-product matmul (`8.0 FMA/LDS`,
/// 0 bank conflicts, 0 FMA RAW stalls!):
///   `acc[0..4][0..4] += A[64][64] @ B[64][64]^T`
fn emit_bwd_inner_4x4(
    out: &mut String,
    slot_a: u32,
    slot_b: u32,
    acc_prefix: &str,
    label: &str,
) {
    writeln!(out, "    shl.b32 %r_a_base, %r_ty, 10;").unwrap();
    writeln!(out, "    add.u32 %r_a_base, %r_a_base, %r_smem;").unwrap();
    if slot_a > 0 {
        writeln!(out, "    add.u32 %r_a_base, %r_a_base, {slot_a};").unwrap();
    }
    writeln!(out, "    shl.b32 %r_b_base, %r_tx, 10;").unwrap();
    writeln!(out, "    add.u32 %r_b_base, %r_b_base, %r_smem;").unwrap();
    if slot_b > 0 {
        writeln!(out, "    add.u32 %r_b_base, %r_b_base, {slot_b};").unwrap();
    }

    writeln!(out, "    shl.b32 %r_tmp0, %r_ty, 4;").unwrap();
    writeln!(out, "    add.u32 %r_aptr, %r_a_base, %r_tmp0;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
    writeln!(out, "    add.u32 %r_bptr, %r_b_base, %r_tmp0;").unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_b_0_0, %f_b_0_1, %f_b_0_2, %f_b_0_3}}, [%r_bptr];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_b_1_0, %f_b_1_1, %f_b_1_2, %f_b_1_3}}, [%r_bptr+256];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_b_2_0, %f_b_2_1, %f_b_2_2, %f_b_2_3}}, [%r_bptr+512];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_b_3_0, %f_b_3_1, %f_b_3_2, %f_b_3_3}}, [%r_bptr+768];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_aptr];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_aptr+256];"
    )
    .unwrap();
    writeln!(out, "    mov.u32 %r_k, 0;").unwrap();

    writeln!(out, "{label}:").unwrap();
    // r = 0 (u-outer -> 4 independent accumulators, hides r=2 qa load behind r=1!)
    for u in 0..4u32 {
        for c in 0..4u32 {
            writeln!(
                out,
                "    fma.rn.f32 {acc_prefix}_0_{c}, %f_qa{u}, %f_b_{c}_{u}, {acc_prefix}_0_{c};"
            )
            .unwrap();
        }
    }
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_aptr+512];"
    )
    .unwrap();

    // r = 1 (hides r=3 qb load behind r=2!)
    for u in 0..4u32 {
        for c in 0..4u32 {
            writeln!(
                out,
                "    fma.rn.f32 {acc_prefix}_1_{c}, %f_qb{u}, %f_b_{c}_{u}, {acc_prefix}_1_{c};"
            )
            .unwrap();
        }
    }
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_aptr+768];"
    )
    .unwrap();

    // Advance k4 and compute next swizzled pointers
    writeln!(out, "    add.u32 %r_k, %r_k, 1;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_tmp, %r_k, 16;").unwrap();
    writeln!(out, "    xor.b32 %r_tmp0, %r_k, %r_ty;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tmp0, 4;").unwrap();
    writeln!(out, "    add.u32 %r_aptr, %r_a_base, %r_tmp0;").unwrap();
    writeln!(out, "    xor.b32 %r_tmp0, %r_k, %r_tx;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tmp0, 4;").unwrap();
    writeln!(out, "    add.u32 %r_bptr, %r_b_base, %r_tmp0;").unwrap();

    // r = 2 (hides next r=0 qa load behind r=3!)
    for u in 0..4u32 {
        for c in 0..4u32 {
            writeln!(
                out,
                "    fma.rn.f32 {acc_prefix}_2_{c}, %f_qa{u}, %f_b_{c}_{u}, {acc_prefix}_2_{c};"
            )
            .unwrap();
        }
    }
    writeln!(
        out,
        "    @%p_tmp ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_aptr];"
    )
    .unwrap();

    // r = 3 (u=0..2 all 4 cols, u=3 interleaves next B[c] load right after b_{c}_3 finishes!)
    for u in 0..3u32 {
        for c in 0..4u32 {
            writeln!(
                out,
                "    fma.rn.f32 {acc_prefix}_3_{c}, %f_qb{u}, %f_b_{c}_{u}, {acc_prefix}_3_{c};"
            )
            .unwrap();
        }
    }
    for c in 0..4u32 {
        writeln!(
            out,
            "    fma.rn.f32 {acc_prefix}_3_{c}, %f_qb3, %f_b_{c}_3, {acc_prefix}_3_{c};"
        )
        .unwrap();
        let off = c * 256;
        if off == 0 {
            writeln!(
                out,
                "    @%p_tmp ld.shared.v4.f32 {{%f_b_{c}_0, %f_b_{c}_1, %f_b_{c}_2, %f_b_{c}_3}}, [%r_bptr];"
            )
            .unwrap();
        } else {
            writeln!(
                out,
                "    @%p_tmp ld.shared.v4.f32 {{%f_b_{c}_0, %f_b_{c}_1, %f_b_{c}_2, %f_b_{c}_3}}, [%r_bptr+{off}];"
            )
            .unwrap();
        }
    }
    writeln!(
        out,
        "    @%p_tmp ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_aptr+256];"
    )
    .unwrap();
    writeln!(out, "    @%p_tmp bra {label};").unwrap();
}

/// Emits a 4-step software-pipelined `4 x 4` outer-product matmul (`8.0 FMA/LDS`, 0 bank conflicts):
///   `acc[0..4][0..4] += A[64][64]^T @ B[64][64]`
fn emit_bwd_outer_4x4(
    out: &mut String,
    slot_a: u32,
    slot_b: u32,
    acc_prefix: &str,
    label: &str,
) {
    writeln!(out, "    shl.b32 %r_tmp0, %r_ty, 4;").unwrap();
    writeln!(out, "    add.u32 %r_aptr, %r_smem, %r_tmp0;").unwrap();
    if slot_a > 0 {
        writeln!(out, "    add.u32 %r_aptr, %r_aptr, {slot_a};").unwrap();
    }
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
    writeln!(out, "    add.u32 %r_bptr, %r_smem, %r_tmp0;").unwrap();
    if slot_b > 0 {
        writeln!(out, "    add.u32 %r_bptr, %r_bptr, {slot_b};").unwrap();
    }

    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_aptr];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_b_0_0, %f_b_0_1, %f_b_0_2, %f_b_0_3}}, [%r_bptr];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_aptr+256];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_b_1_0, %f_b_1_1, %f_b_1_2, %f_b_1_3}}, [%r_bptr+256];"
    )
    .unwrap();
    writeln!(out, "    mov.u32 %r_k, 0;").unwrap();

    writeln!(out, "{label}:").unwrap();
    for r in 0..4u32 {
        for c in 0..4u32 {
            writeln!(
                out,
                "    fma.rn.f32 {acc_prefix}_{r}_{c}, %f_qa{r}, %f_b_0_{c}, {acc_prefix}_{r}_{c};"
            )
            .unwrap();
        }
    }
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_aptr+512];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_b_0_0, %f_b_0_1, %f_b_0_2, %f_b_0_3}}, [%r_bptr+512];"
    )
    .unwrap();

    for r in 0..4u32 {
        for c in 0..4u32 {
            writeln!(
                out,
                "    fma.rn.f32 {acc_prefix}_{r}_{c}, %f_qb{r}, %f_b_1_{c}, {acc_prefix}_{r}_{c};"
            )
            .unwrap();
        }
    }
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_aptr+768];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%f_b_1_0, %f_b_1_1, %f_b_1_2, %f_b_1_3}}, [%r_bptr+768];"
    )
    .unwrap();

    writeln!(out, "    add.u32 %r_k, %r_k, 1;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_tmp, %r_k, 16;").unwrap();
    writeln!(out, "    shl.b32 %r_a_base, %r_k, 10;").unwrap();
    writeln!(out, "    add.u32 %r_a_base, %r_a_base, %r_smem;").unwrap();
    writeln!(out, "    xor.b32 %r_tmp0, %r_k, %r_ty;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tmp0, 4;").unwrap();
    writeln!(out, "    add.u32 %r_aptr, %r_a_base, %r_tmp0;").unwrap();
    if slot_a > 0 {
        writeln!(out, "    add.u32 %r_aptr, %r_aptr, {slot_a};").unwrap();
    }
    writeln!(out, "    xor.b32 %r_tmp0, %r_k, %r_tx;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tmp0, 4;").unwrap();
    writeln!(out, "    add.u32 %r_bptr, %r_a_base, %r_tmp0;").unwrap();
    if slot_b > 0 {
        writeln!(out, "    add.u32 %r_bptr, %r_bptr, {slot_b};").unwrap();
    }

    for r in 0..4u32 {
        for c in 0..4u32 {
            writeln!(
                out,
                "    fma.rn.f32 {acc_prefix}_{r}_{c}, %f_qa{r}, %f_b_0_{c}, {acc_prefix}_{r}_{c};"
            )
            .unwrap();
        }
    }
    writeln!(
        out,
        "    @%p_tmp ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_aptr];"
    )
    .unwrap();
    writeln!(
        out,
        "    @%p_tmp ld.shared.v4.f32 {{%f_b_0_0, %f_b_0_1, %f_b_0_2, %f_b_0_3}}, [%r_bptr];"
    )
    .unwrap();

    for r in 0..4u32 {
        for c in 0..4u32 {
            writeln!(
                out,
                "    fma.rn.f32 {acc_prefix}_{r}_{c}, %f_qb{r}, %f_b_1_{c}, {acc_prefix}_{r}_{c};"
            )
            .unwrap();
        }
    }
    writeln!(
        out,
        "    @%p_tmp ld.shared.v4.f32 {{%f_qb0, %f_qb1, %f_qb2, %f_qb3}}, [%r_aptr+256];"
    )
    .unwrap();
    writeln!(
        out,
        "    @%p_tmp ld.shared.v4.f32 {{%f_b_1_0, %f_b_1_1, %f_b_1_2, %f_b_1_3}}, [%r_bptr+256];"
    )
    .unwrap();
    writeln!(out, "    @%p_tmp bra {label};").unwrap();
}

/// Emits converting `S_log2[4][4]` in `{p_prefix}_{0..3}_{0..3}` to `P[4][4] = ex2(S_log2 - L*LOG2E)`
/// with a branch-free unmasked fast path on full interior blocks and exact masking on boundaries.
fn emit_bwd_s_to_p(
    out: &mut String,
    p_prefix: &str,
    hoisted_ld_off: Option<&str>,
    causal: bool,
    label: &str,
) {
    let log2e_hex = f32_hex(LOG2E_F32);
    if let Some(ld_off) = hoisted_ld_off {
        writeln!(out, "    ld.param.u64 %rd_base, [p_lse];").unwrap();
        writeln!(out, "    add.u64 %rd_base, %rd_base, {ld_off};").unwrap();
    } else {
        emit_bwd_vec_ptr(out, "p_lse", "%rd_base");
    }
    writeln!(out, "    ld.param.u32 %r_tmp1, [p_seq_len];").unwrap();
    writeln!(out, "    shl.b32 %r_a_base, %r_i_blk, 6;").unwrap();
    writeln!(out, "    mov.u32 %r_b_base, %ctaid.x;").unwrap();
    writeln!(out, "    add.u32 %r_tmp0, %r_a_base, 64;").unwrap();
    writeln!(out, "    setp.le.u32 %p_in, %r_tmp0, %r_tmp1;").unwrap();
    if causal {
        writeln!(out, "    setp.gt.u32 %p_tmp, %r_i_blk, %r_b_base;").unwrap();
    } else {
        writeln!(out, "    shl.b32 %r_tmp0, %r_b_base, 6;").unwrap();
        writeln!(out, "    add.u32 %r_tmp0, %r_tmp0, 64;").unwrap();
        writeln!(out, "    setp.le.u32 %p_tmp, %r_tmp0, %r_tmp1;").unwrap();
    }
    writeln!(out, "    and.pred %p_tmp, %p_in, %p_tmp;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_ty, 2;").unwrap();
    writeln!(out, "    add.u32 %r_row, %r_a_base, %r_tmp0;").unwrap();
    writeln!(out, "    @!%p_tmp bra {label}_MASK;").unwrap();

    writeln!(out, "    mad.wide.u32 %rd_addr, %r_row, 4, %rd_base;").unwrap();
    for r in 0..4u32 {
        let off = r * 4;
        if off == 0 {
            writeln!(out, "    ld.global.nc.f32 %f_qa{r}, [%rd_addr];").unwrap();
        } else {
            writeln!(out, "    ld.global.nc.f32 %f_qa{r}, [%rd_addr+{off}];").unwrap();
        }
    }
    for r in 0..4u32 {
        writeln!(out, "    mul.rn.f32 %f_qa{r}, %f_qa{r}, {log2e_hex};").unwrap();
        for c in 0..4u32 {
            writeln!(
                out,
                "    sub.rn.f32 %f_tmp0, {p_prefix}_{r}_{c}, %f_qa{r};"
            )
            .unwrap();
            writeln!(out, "    ex2.approx.ftz.f32 {p_prefix}_{r}_{c}, %f_tmp0;").unwrap();
        }
    }
    writeln!(out, "    bra {label}_DONE;").unwrap();

    writeln!(out, "{label}_MASK:").unwrap();
    writeln!(out, "    shl.b32 %r_col, %r_b_base, 6;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 2;").unwrap();
    writeln!(out, "    add.u32 %r_col, %r_col, %r_tmp0;").unwrap();
    for r in 0..4u32 {
        if r > 0 {
            writeln!(out, "    add.u32 %r_row, %r_row, 1;").unwrap();
        }
        writeln!(out, "    setp.lt.u32 %p_in, %r_row, %r_tmp1;").unwrap();
        writeln!(out, "    mov.f32 %f_qa0, 0f00000000;").unwrap();
        writeln!(out, "    @!%p_in bra {label}_ML_{r};").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_addr, %r_row, 4, %rd_base;").unwrap();
        writeln!(out, "    ld.global.nc.f32 %f_qa0, [%rd_addr];").unwrap();
        writeln!(out, "    mul.rn.f32 %f_qa0, %f_qa0, {log2e_hex};").unwrap();
        writeln!(out, "{label}_ML_{r}:").unwrap();
        for c in 0..4u32 {
            if c == 0 {
                writeln!(out, "    mov.u32 %r_tmp0, %r_col;").unwrap();
            } else {
                writeln!(out, "    add.u32 %r_tmp0, %r_col, {c};").unwrap();
            }
            writeln!(out, "    setp.ge.u32 %p_mask, %r_row, %r_tmp1;").unwrap();
            writeln!(out, "    setp.ge.u32 %p_tmp, %r_tmp0, %r_tmp1;").unwrap();
            writeln!(out, "    or.pred %p_mask, %p_mask, %p_tmp;").unwrap();
            if causal {
                writeln!(out, "    setp.gt.u32 %p_tmp, %r_tmp0, %r_row;").unwrap();
                writeln!(out, "    or.pred %p_mask, %p_mask, %p_tmp;").unwrap();
            }
            writeln!(
                out,
                "    sub.rn.f32 %f_tmp0, {p_prefix}_{r}_{c}, %f_qa0;"
            )
            .unwrap();
            writeln!(out, "    ex2.approx.ftz.f32 %f_tmp0, %f_tmp0;").unwrap();
            writeln!(
                out,
                "    selp.f32 {p_prefix}_{r}_{c}, 0f00000000, %f_tmp0, %p_mask;"
            )
            .unwrap();
        }
    }
    writeln!(out, "{label}_DONE:").unwrap();
}

/// Emits loading `D_i[ty*4 + 0..3]` into `{dst_vec}0..3`.
fn emit_bwd_load_d_vec(
    out: &mut String,
    hoisted_ld_off: Option<&str>,
    dst_vec: &str,
    label: &str,
) {
    if let Some(ld_off) = hoisted_ld_off {
        writeln!(out, "    ld.param.u64 %rd_base, [p_dvec];").unwrap();
        writeln!(out, "    add.u64 %rd_base, %rd_base, {ld_off};").unwrap();
    } else {
        emit_bwd_vec_ptr(out, "p_dvec", "%rd_base");
    }
    writeln!(out, "    ld.param.u32 %r_tmp1, [p_seq_len];").unwrap();
    writeln!(out, "    shl.b32 %r_row, %r_i_blk, 6;").unwrap();
    writeln!(out, "    add.u32 %r_tmp0, %r_row, 64;").unwrap();
    writeln!(out, "    setp.le.u32 %p_in, %r_tmp0, %r_tmp1;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_ty, 2;").unwrap();
    writeln!(out, "    add.u32 %r_row, %r_row, %r_tmp0;").unwrap();
    writeln!(out, "    @!%p_in bra {label}_TAIL;").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_addr, %r_row, 4, %rd_base;").unwrap();
    for r in 0..4u32 {
        let off = r * 4;
        if off == 0 {
            writeln!(out, "    ld.global.nc.f32 {dst_vec}{r}, [%rd_addr];").unwrap();
        } else {
            writeln!(out, "    ld.global.nc.f32 {dst_vec}{r}, [%rd_addr+{off}];").unwrap();
        }
    }
    writeln!(out, "    bra {label}_DONE;").unwrap();
    writeln!(out, "{label}_TAIL:").unwrap();
    for r in 0..4u32 {
        if r > 0 {
            writeln!(out, "    add.u32 %r_row, %r_row, 1;").unwrap();
        }
        writeln!(out, "    mov.f32 {dst_vec}{r}, 0f00000000;").unwrap();
        writeln!(out, "    setp.lt.u32 %p_in, %r_row, %r_tmp1;").unwrap();
        writeln!(out, "    @!%p_in bra {label}_Z_{r};").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_addr, %r_row, 4, %rd_base;").unwrap();
        writeln!(out, "    ld.global.nc.f32 {dst_vec}{r}, [%rd_addr];").unwrap();
        writeln!(out, "{label}_Z_{r}:").unwrap();
    }
    writeln!(out, "{label}_DONE:").unwrap();
}

/// Emits scaling `dQ_part[4][4]` by `LN2`, applying optional inverse RoPE, and coalesced
/// `red.global.add.f32` accumulation into global `dQ` (bounds-checked per row).
#[allow(clippy::too_many_arguments)]
fn emit_bwd_flush_dq_4x4(
    out: &mut String,
    hoisted_dq: Option<(&str, &str)>,
    layout: FlashAttnLayout,
    head_dim: u32,
    dq_prefix: &str,
    d_half_reg: Option<&str>,
    apply_rope: bool,
    recompute_freqs: bool,
    label: &str,
) {
    let ln2_hex = f32_hex(LN2_F32);
    let (base_rd, stride_r) = if let Some((b, s)) = hoisted_dq {
        (b, s)
    } else {
        emit_bwd_tensor_ptr(
            out,
            layout,
            head_dim,
            "p_dq",
            Some("p_q_rstride_bytes"),
            "%r_hq",
            "p_num_q_heads",
            "%rd_base",
            "%r_stride",
        );
        writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
        if let Some(hreg) = d_half_reg {
            writeln!(out, "    shl.b32 %r_a_base, {hreg}, 8;").unwrap();
            writeln!(out, "    add.u32 %r_tmp0, %r_tmp0, %r_a_base;").unwrap();
        }
        writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_tmp0;").unwrap();
        writeln!(out, "    add.u64 %rd_base, %rd_base, %rd_tmp1;").unwrap();
        ("%rd_base", "%r_stride")
    };
    if apply_rope {
        if recompute_freqs {
            emit_bwd_rope_freqs(out, d_half_reg);
        }
        writeln!(out, "    ld.param.u32 %r_b_base, [p_pos_offset];").unwrap();
    }
    writeln!(out, "    ld.param.u32 %r_tmp1, [p_seq_len];").unwrap();
    writeln!(out, "    shl.b32 %r_row, %r_i_blk, 6;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_ty, 2;").unwrap();
    writeln!(out, "    add.u32 %r_row, %r_row, %r_tmp0;").unwrap();
    for r in 0..4u32 {
        if r > 0 {
            writeln!(out, "    add.u32 %r_row, %r_row, 1;").unwrap();
        }
        writeln!(out, "    setp.lt.u32 %p_in, %r_row, %r_tmp1;").unwrap();
        writeln!(out, "    @!%p_in bra {label}_S_{r};").unwrap();
        for u in 0..4u32 {
            writeln!(
                out,
                "    mul.rn.f32 {dq_prefix}_{r}_{u}, {dq_prefix}_{r}_{u}, {ln2_hex};"
            )
            .unwrap();
        }
        if apply_rope {
            writeln!(out, "    add.u32 %r_pos, %r_row, %r_b_base;").unwrap();
            writeln!(out, "    cvt.rn.f32.u32 %f_pos, %r_pos;").unwrap();
            emit_rope_pair(
                out,
                &format!("{dq_prefix}_{r}_0"),
                &format!("{dq_prefix}_{r}_1"),
                "%f_pos",
                "%f_freq_0",
                true,
            );
            emit_rope_pair(
                out,
                &format!("{dq_prefix}_{r}_2"),
                &format!("{dq_prefix}_{r}_3"),
                "%f_pos",
                "%f_freq_1",
                true,
            );
        }
        writeln!(
            out,
            "    mad.wide.u32 %rd_addr, %r_row, {stride_r}, {base_rd};"
        )
        .unwrap();
        for u in 0..4u32 {
            let off = u * 4;
            if off == 0 {
                writeln!(
                    out,
                    "    red.global.add.f32 [%rd_addr], {dq_prefix}_{r}_{u};"
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "    red.global.add.f32 [%rd_addr+{off}], {dq_prefix}_{r}_{u};"
                )
                .unwrap();
            }
        }
        writeln!(out, "{label}_S_{r}:").unwrap();
    }
}

/// Emits the high-FMA-density `D = 64, Br = 64, Bc = 64` FlashAttention-2 Backward PTX kernel
/// with hoisted head pointers, precomputed RoPE freqs, ILP=8 zero-RAW-stall `inner_4x4`,
/// 4-step `outer_4x4`, and 100% latency-hidden global loads (`Q`, `dO` #1, `dO` #2, `V` all prefetched!).
fn emit_flash_attn_bwd_d64_ptx(config: FlashAttnConfig, kernel_name: &str) -> Result<String> {
    let total_smem = config.bwd_smem_bytes();
    debug_assert_eq!(total_smem, 49_152);

    let mut out = String::with_capacity(32 * 1024);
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

    writeln!(out, "    .reg .pred %p_in, %p_loop, %p_hq_loop, %p_tmp, %p_mask;").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_ty, %r_tx, %r_smem, %r_hq, %r_i_blk, %r_i_nxt, %r_step, %r_num_i;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_q_str, %r_o_str, %r_v_str, %r_stride;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_gr, %r_row, %r_col, %r_pos, %r_k, %r_a_base, %r_b_base, %r_aptr, %r_bptr, %r_tmp0, %r_tmp1;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_q, %rd_v, %rd_do, %rd_dq, %rd_ld_off, %rd_base, %rd_addr, %rd_tmp0, %rd_tmp1;"
    )
    .unwrap();
    writeln!(out, "    .reg .f32 %f_pos, %f_tmp0, %f_tmp1;").unwrap();
    writeln!(out, "    .reg .f32 %f_qa0, %f_qa1, %f_qa2, %f_qa3;").unwrap();
    writeln!(out, "    .reg .f32 %f_qb0, %f_qb1, %f_qb2, %f_qb3;").unwrap();
    for c in 0..4u32 {
        writeln!(
            out,
            "    .reg .f32 %f_b_{c}_0, %f_b_{c}_1, %f_b_{c}_2, %f_b_{c}_3;"
        )
        .unwrap();
    }
    if config.apply_rope {
        writeln!(
            out,
            "    .reg .f32 %f_ang, %f_t, %f_nt, %f_sin, %f_cos, %f_r0, %f_r1, %f_nsin, %f_freq_0, %f_freq_1;"
        )
        .unwrap();
    }
    for r in 0..4u32 {
        writeln!(out, "    .reg .f32 %f_dk_{r}_0, %f_dk_{r}_1, %f_dk_{r}_2, %f_dk_{r}_3;").unwrap();
        writeln!(out, "    .reg .f32 %f_dv_{r}_0, %f_dv_{r}_1, %f_dv_{r}_2, %f_dv_{r}_3;").unwrap();
        writeln!(out, "    .reg .f32 %f_p_{r}_0, %f_p_{r}_1, %f_p_{r}_2, %f_p_{r}_3;").unwrap();
        writeln!(out, "    .reg .f32 %f_ds_{r}_0, %f_ds_{r}_1, %f_ds_{r}_2, %f_ds_{r}_3;").unwrap();
    }

    writeln!(out, "    mov.u32 %r_tmp0, %tid.x;").unwrap();
    writeln!(out, "    shr.u32 %r_ty, %r_tmp0, 4;").unwrap();
    writeln!(out, "    and.b32 %r_tx, %r_tmp0, 15;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();
    writeln!(out, "    ld.param.u32 %r_tmp0, [p_seq_len];").unwrap();
    writeln!(out, "    add.u32 %r_tmp0, %r_tmp0, 63;").unwrap();
    writeln!(out, "    shr.u32 %r_num_i, %r_tmp0, 6;").unwrap();

    if config.apply_rope {
        emit_bwd_rope_freqs(&mut out, None);
    }

    // Load K_j (with RoPE + pre-scale by scale*LOG2E) ONCE into Slot0 (0..16KB)
    emit_bwd_load_64x64_to_regs(
        &mut out,
        config.layout,
        64,
        "p_k",
        Some("p_k_rstride_bytes"),
        "%ctaid.y",
        "p_num_kv_heads",
        "%ctaid.x",
        None,
        "%f_b",
        "LD_KJ",
    );
    emit_bwd_store_64x64_from_regs(
        &mut out,
        "%f_b",
        BWD_SLOT0,
        config.apply_rope,
        false,
        "%ctaid.x",
        None,
        true,
    );

    // Hoist %rd_v (already + tx*16) and %r_v_str; prefetch V_j into %f_p[4][4]
    emit_bwd_tensor_ptr(
        &mut out,
        config.layout,
        64,
        "p_v",
        Some("p_v_rstride_bytes"),
        "%ctaid.y",
        "p_num_kv_heads",
        "%rd_v",
        "%r_v_str",
    );
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_v, %rd_v, %rd_tmp1;").unwrap();
    emit_bwd_load_64x64_from_ptr(&mut out, "%rd_v", "%r_v_str", "%ctaid.x", "%f_p", "PREF_VJ0");

    for r in 0..4u32 {
        for c in 0..4u32 {
            writeln!(out, "    mov.f32 %f_dk_{r}_{c}, 0f00000000;").unwrap();
            writeln!(out, "    mov.f32 %f_dv_{r}_{c}, 0f00000000;").unwrap();
        }
    }

    writeln!(out, "    mov.u32 %r_tmp0, %ctaid.y;").unwrap();
    writeln!(out, "    ld.param.u32 %r_tmp1, [p_gqa_ratio];").unwrap();
    writeln!(out, "    mul.lo.u32 %r_hq, %r_tmp0, %r_tmp1;").unwrap();
    writeln!(out, "HQ_LOOP:").unwrap();
    writeln!(out, "    mov.u32 %r_tmp0, %ctaid.y;").unwrap();
    writeln!(out, "    add.u32 %r_tmp0, %r_tmp0, 1;").unwrap();
    writeln!(out, "    ld.param.u32 %r_tmp1, [p_gqa_ratio];").unwrap();
    writeln!(out, "    mul.lo.u32 %r_tmp0, %r_tmp0, %r_tmp1;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_hq_loop, %r_hq, %r_tmp0;").unwrap();
    writeln!(out, "    @!%p_hq_loop bra HQ_LOOP_END;").unwrap();

    // Hoist per-hq pointers (%rd_q, %rd_do, %rd_dq already + tx*16) and %rd_ld_off
    emit_bwd_tensor_ptr(
        &mut out,
        config.layout,
        64,
        "p_q",
        Some("p_q_rstride_bytes"),
        "%r_hq",
        "p_num_q_heads",
        "%rd_q",
        "%r_q_str",
    );
    emit_bwd_tensor_ptr(
        &mut out,
        config.layout,
        64,
        "p_do",
        None,
        "%r_hq",
        "p_num_q_heads",
        "%rd_do",
        "%r_o_str",
    );
    emit_bwd_tensor_ptr(
        &mut out,
        config.layout,
        64,
        "p_dq",
        Some("p_q_rstride_bytes"),
        "%r_hq",
        "p_num_q_heads",
        "%rd_dq",
        "%r_stride",
    );
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_q, %rd_q, %rd_tmp1;").unwrap();
    writeln!(out, "    add.u64 %rd_do, %rd_do, %rd_tmp1;").unwrap();
    writeln!(out, "    add.u64 %rd_dq, %rd_dq, %rd_tmp1;").unwrap();
    writeln!(out, "    mov.u32 %r_tmp0, %ctaid.z;").unwrap();
    writeln!(out, "    ld.param.u32 %r_tmp1, [p_num_q_heads];").unwrap();
    writeln!(out, "    mad.lo.u32 %r_tmp0, %r_tmp0, %r_tmp1, %r_hq;").unwrap();
    writeln!(out, "    ld.param.u32 %r_tmp1, [p_seq_len];").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_ld_off, %r_tmp0, %r_tmp1;").unwrap();
    writeln!(out, "    shl.b64 %rd_ld_off, %rd_ld_off, 2;").unwrap();

    // Prefetch first dO_{j_blk} into %f_ds before entering I_LOOP!
    writeln!(out, "    mov.u32 %r_i_blk, %ctaid.x;").unwrap();
    emit_bwd_load_64x64_from_ptr(&mut out, "%rd_do", "%r_o_str", "%r_i_blk", "%f_ds", "PREF_DO0");
    if !config.causal {
        writeln!(out, "    mov.u32 %r_step, 0;").unwrap();
    }
    writeln!(out, "I_LOOP:").unwrap();
    if config.causal {
        writeln!(out, "    setp.lt.u32 %p_loop, %r_i_blk, %r_num_i;").unwrap();
    } else {
        writeln!(out, "    setp.lt.u32 %p_loop, %r_step, %r_num_i;").unwrap();
    }
    writeln!(out, "    @!%p_loop bra I_LOOP_END;").unwrap();

    // Step 1: Commit prefetched V_j (%f_p) -> Slot1 AND prefetched dO_i (%f_ds) -> Slot2 (0 global loads!)
    emit_bwd_store_64x64_from_regs(&mut out, "%f_p", BWD_SLOT1, false, false, "%ctaid.x", None, false);
    emit_bwd_store_64x64_from_regs(&mut out, "%f_ds", BWD_SLOT2, false, false, "%r_i_blk", None, false);
    writeln!(out, "    bar.sync 0;").unwrap();

    // Step 2: Prefetch Q_i into dead %f_p overlapped behind M2: dP = dO_i @ V_j^T
    emit_bwd_load_64x64_from_ptr(&mut out, "%rd_q", "%r_q_str", "%r_i_blk", "%f_p", "PREF_QI");
    for r in 0..4u32 {
        for c in 0..4u32 {
            writeln!(out, "    mov.f32 %f_ds_{r}_{c}, 0f00000000;").unwrap();
        }
    }
    emit_bwd_inner_4x4(&mut out, BWD_SLOT2, BWD_SLOT1, "%f_ds", "BWD64_M2");
    writeln!(out, "    bar.sync 0;").unwrap();

    // Step 3: Commit prefetched Q_i (%f_p, with RoPE) -> Slot1
    emit_bwd_store_64x64_from_regs(
        &mut out,
        "%f_p",
        BWD_SLOT1,
        config.apply_rope,
        false,
        "%r_i_blk",
        None,
        false,
    );
    writeln!(out, "    bar.sync 0;").unwrap();

    // Step 4: M1: S_log2 = Q_i @ K_scaled^T -> %f_p[4][4]
    for r in 0..4u32 {
        for c in 0..4u32 {
            writeln!(out, "    mov.f32 %f_p_{r}_{c}, 0f00000000;").unwrap();
        }
    }
    emit_bwd_inner_4x4(&mut out, BWD_SLOT1, BWD_SLOT0, "%f_p", "BWD64_M1");

    // Step 5: P = ex2(S_log2 - L*LOG2E), dS_raw = P * (dP - D)
    emit_bwd_s_to_p(&mut out, "%f_p", Some("%rd_ld_off"), config.causal, "BWD64_P");
    emit_bwd_load_d_vec(&mut out, Some("%rd_ld_off"), "%f_qa", "BWD64_D");
    for r in 0..4u32 {
        for c in 0..4u32 {
            writeln!(out, "    sub.rn.f32 %f_tmp0, %f_ds_{r}_{c}, %f_qa{r};").unwrap();
            writeln!(out, "    mul.rn.f32 %f_ds_{r}_{c}, %f_p_{r}_{c}, %f_tmp0;").unwrap();
        }
    }

    // Step 6: Store dS_raw -> Slot2 and run M4: dK_raw += dS_raw^T @ Q_i
    emit_bwd_store_64x64_from_regs(&mut out, "%f_ds", BWD_SLOT2, false, false, "%r_i_blk", None, false);
    writeln!(out, "    bar.sync 0;").unwrap();
    emit_bwd_outer_4x4(&mut out, BWD_SLOT2, BWD_SLOT1, "%f_dk", "BWD64_M4");
    writeln!(out, "    bar.sync 0;").unwrap();

    // Step 7: Store dS_T -> Slot1 and P -> Slot2
    emit_bwd_store_64x64_transposed_from_regs(&mut out, "%f_ds", BWD_SLOT1);
    emit_bwd_store_64x64_from_regs(&mut out, "%f_p", BWD_SLOT2, false, false, "%r_i_blk", None, false);
    writeln!(out, "    bar.sync 0;").unwrap();

    // Step 8: Prefetch dO_i into dead %f_ds overlapped behind M5: dQ_scaled = dS_T^T @ K_scaled
    emit_bwd_load_64x64_from_ptr(&mut out, "%rd_do", "%r_o_str", "%r_i_blk", "%f_ds", "PREF_DOI2");
    for r in 0..4u32 {
        for c in 0..4u32 {
            writeln!(out, "    mov.f32 %f_p_{r}_{c}, 0f00000000;").unwrap();
        }
    }
    emit_bwd_outer_4x4(&mut out, BWD_SLOT1, BWD_SLOT0, "%f_p", "BWD64_M5");
    emit_bwd_flush_dq_4x4(
        &mut out,
        Some(("%rd_dq", "%r_q_str")),
        config.layout,
        64,
        "%f_p",
        None,
        config.apply_rope,
        false,
        "BWD64_DQ",
    );
    writeln!(out, "    bar.sync 0;").unwrap();

    // Step 9: Commit prefetched dO_i (%f_ds) -> Slot1
    emit_bwd_store_64x64_from_regs(&mut out, "%f_ds", BWD_SLOT1, false, false, "%r_i_blk", None, false);
    writeln!(out, "    bar.sync 0;").unwrap();

    // Step 10: Prefetch BOTH V_j (%f_p) AND next dO_{i_nxt} (%f_ds) overlapped behind M3!
    emit_bwd_load_64x64_from_ptr(&mut out, "%rd_v", "%r_v_str", "%ctaid.x", "%f_p", "PREF_VJ_NXT");
    writeln!(out, "    add.u32 %r_i_nxt, %r_i_blk, 1;").unwrap();
    if config.causal {
        writeln!(out, "    setp.lt.u32 %p_tmp, %r_i_nxt, %r_num_i;").unwrap();
    } else {
        writeln!(out, "    setp.ge.u32 %p_tmp, %r_i_nxt, %r_num_i;").unwrap();
        writeln!(out, "    selp.u32 %r_i_nxt, 0, %r_i_nxt, %p_tmp;").unwrap();
        writeln!(out, "    add.u32 %r_tmp0, %r_step, 1;").unwrap();
        writeln!(out, "    setp.lt.u32 %p_tmp, %r_tmp0, %r_num_i;").unwrap();
    }
    writeln!(out, "    @!%p_tmp bra SKIP_PREF_DO_NXT;").unwrap();
    emit_bwd_load_64x64_from_ptr(&mut out, "%rd_do", "%r_o_str", "%r_i_nxt", "%f_ds", "PREF_DO_NXT");
    writeln!(out, "SKIP_PREF_DO_NXT:").unwrap();

    emit_bwd_outer_4x4(&mut out, BWD_SLOT2, BWD_SLOT1, "%f_dv", "BWD64_M3");
    writeln!(out, "    bar.sync 0;").unwrap();

    writeln!(out, "    mov.u32 %r_i_blk, %r_i_nxt;").unwrap();
    if !config.causal {
        writeln!(out, "    add.u32 %r_step, %r_step, 1;").unwrap();
    }
    writeln!(out, "    bra I_LOOP;").unwrap();
    writeln!(out, "I_LOOP_END:").unwrap();

    writeln!(out, "    add.u32 %r_hq, %r_hq, 1;").unwrap();
    writeln!(out, "    bra HQ_LOOP;").unwrap();
    writeln!(out, "HQ_LOOP_END:").unwrap();

    // Epilogue
    emit_bwd_tensor_ptr(
        &mut out,
        config.layout,
        64,
        "p_dk",
        Some("p_k_rstride_bytes"),
        "%ctaid.y",
        "p_num_kv_heads",
        "%rd_base",
        "%r_stride",
    );
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_base, %rd_base, %rd_tmp1;").unwrap();
    writeln!(out, "    ld.param.f32 %f_tmp1, [p_scale];").unwrap();
    writeln!(out, "    ld.param.u32 %r_tmp1, [p_seq_len];").unwrap();
    if config.apply_rope {
        writeln!(out, "    ld.param.u32 %r_b_base, [p_pos_offset];").unwrap();
    }
    writeln!(out, "    mov.u32 %r_col, %ctaid.x;").unwrap();
    writeln!(out, "    shl.b32 %r_col, %r_col, 6;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_ty, 2;").unwrap();
    writeln!(out, "    add.u32 %r_col, %r_col, %r_tmp0;").unwrap();
    for m in 0..4u32 {
        if m > 0 {
            writeln!(out, "    add.u32 %r_col, %r_col, 1;").unwrap();
        }
        writeln!(out, "    setp.lt.u32 %p_in, %r_col, %r_tmp1;").unwrap();
        writeln!(out, "    @!%p_in bra SKIP_DK64_{m};").unwrap();
        for u in 0..4u32 {
            writeln!(out, "    mul.rn.f32 %f_dk_{m}_{u}, %f_dk_{m}_{u}, %f_tmp1;").unwrap();
        }
        if config.apply_rope {
            writeln!(out, "    add.u32 %r_pos, %r_col, %r_b_base;").unwrap();
            writeln!(out, "    cvt.rn.f32.u32 %f_pos, %r_pos;").unwrap();
            emit_rope_pair(
                &mut out,
                &format!("%f_dk_{m}_0"),
                &format!("%f_dk_{m}_1"),
                "%f_pos",
                "%f_freq_0",
                true,
            );
            emit_rope_pair(
                &mut out,
                &format!("%f_dk_{m}_2"),
                &format!("%f_dk_{m}_3"),
                "%f_pos",
                "%f_freq_1",
                true,
            );
        }
        writeln!(out, "    mad.wide.u32 %rd_addr, %r_col, %r_stride, %rd_base;").unwrap();
        writeln!(
            out,
            "    st.global.v4.f32 [%rd_addr], {{%f_dk_{m}_0, %f_dk_{m}_1, %f_dk_{m}_2, %f_dk_{m}_3}};"
        )
        .unwrap();
        writeln!(out, "SKIP_DK64_{m}:").unwrap();
    }

    emit_bwd_tensor_ptr(
        &mut out,
        config.layout,
        64,
        "p_dv",
        Some("p_v_rstride_bytes"),
        "%ctaid.y",
        "p_num_kv_heads",
        "%rd_base",
        "%r_stride",
    );
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_base, %rd_base, %rd_tmp1;").unwrap();
    writeln!(out, "    ld.param.u32 %r_tmp1, [p_seq_len];").unwrap();
    writeln!(out, "    mov.u32 %r_col, %ctaid.x;").unwrap();
    writeln!(out, "    shl.b32 %r_col, %r_col, 6;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_ty, 2;").unwrap();
    writeln!(out, "    add.u32 %r_col, %r_col, %r_tmp0;").unwrap();
    for m in 0..4u32 {
        if m > 0 {
            writeln!(out, "    add.u32 %r_col, %r_col, 1;").unwrap();
        }
        writeln!(out, "    setp.lt.u32 %p_in, %r_col, %r_tmp1;").unwrap();
        writeln!(out, "    @!%p_in bra SKIP_DV64_{m};").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_addr, %r_col, %r_stride, %rd_base;").unwrap();
        writeln!(
            out,
            "    st.global.v4.f32 [%rd_addr], {{%f_dv_{m}_0, %f_dv_{m}_1, %f_dv_{m}_2, %f_dv_{m}_3}};"
        )
        .unwrap();
        writeln!(out, "SKIP_DV64_{m}:").unwrap();
    }

    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    Ok(out)
}

/// Emits the high-FMA-density `D = 128, Br = 64, Bc = 64` FlashAttention-2 Backward PTX kernel
/// with ILP=8 zero-RAW-stall `inner_4x4`, 4-step `outer_4x4`, rolled `h=0,1` loaders (`<= 127` regs).
fn emit_flash_attn_bwd_d128_ptx(config: FlashAttnConfig, kernel_name: &str) -> Result<String> {
    let total_smem = config.bwd_smem_bytes();
    debug_assert_eq!(total_smem, 49_152);

    let mut out = String::with_capacity(32 * 1024);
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

    writeln!(
        out,
        "    .reg .pred %p_in, %p_loop, %p_hq_loop, %p_tmp, %p_mask, %p_h0;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_ty, %r_tx, %r_smem, %r_hq, %r_i_blk, %r_step, %r_h;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_gr, %r_row, %r_col, %r_pos, %r_stride, %r_k, %r_a_base, %r_b_base, %r_aptr, %r_bptr, %r_tmp0, %r_tmp1;"
    )
    .unwrap();
    writeln!(out, "    .reg .u64 %rd_base, %rd_addr, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(out, "    .reg .f32 %f_pos, %f_tmp0, %f_tmp1;").unwrap();
    writeln!(out, "    .reg .f32 %f_qa0, %f_qa1, %f_qa2, %f_qa3;").unwrap();
    writeln!(out, "    .reg .f32 %f_qb0, %f_qb1, %f_qb2, %f_qb3;").unwrap();
    for c in 0..4u32 {
        writeln!(
            out,
            "    .reg .f32 %f_b_{c}_0, %f_b_{c}_1, %f_b_{c}_2, %f_b_{c}_3;"
        )
        .unwrap();
    }
    if config.apply_rope {
        writeln!(
            out,
            "    .reg .f32 %f_ang, %f_t, %f_nt, %f_sin, %f_cos, %f_r0, %f_r1, %f_nsin, %f_freq_0, %f_freq_1;"
        )
        .unwrap();
    }
    for r in 0..4u32 {
        writeln!(out, "    .reg .f32 %f_dk0_{r}_0, %f_dk0_{r}_1, %f_dk0_{r}_2, %f_dk0_{r}_3;").unwrap();
        writeln!(out, "    .reg .f32 %f_dk1_{r}_0, %f_dk1_{r}_1, %f_dk1_{r}_2, %f_dk1_{r}_3;").unwrap();
        writeln!(out, "    .reg .f32 %f_dv0_{r}_0, %f_dv0_{r}_1, %f_dv0_{r}_2, %f_dv0_{r}_3;").unwrap();
        writeln!(out, "    .reg .f32 %f_dv1_{r}_0, %f_dv1_{r}_1, %f_dv1_{r}_2, %f_dv1_{r}_3;").unwrap();
        writeln!(out, "    .reg .f32 %f_t_{r}_0, %f_t_{r}_1, %f_t_{r}_2, %f_t_{r}_3;").unwrap();
    }

    writeln!(out, "    mov.u32 %r_tmp0, %tid.x;").unwrap();
    writeln!(out, "    shr.u32 %r_ty, %r_tmp0, 4;").unwrap();
    writeln!(out, "    and.b32 %r_tx, %r_tmp0, 15;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    for r in 0..4u32 {
        for c in 0..4u32 {
            writeln!(out, "    mov.f32 %f_dk0_{r}_{c}, 0f00000000;").unwrap();
            writeln!(out, "    mov.f32 %f_dk1_{r}_{c}, 0f00000000;").unwrap();
            writeln!(out, "    mov.f32 %f_dv0_{r}_{c}, 0f00000000;").unwrap();
            writeln!(out, "    mov.f32 %f_dv1_{r}_{c}, 0f00000000;").unwrap();
        }
    }

    writeln!(out, "    mov.u32 %r_tmp0, %ctaid.y;").unwrap();
    writeln!(out, "    ld.param.u32 %r_tmp1, [p_gqa_ratio];").unwrap();
    writeln!(out, "    mul.lo.u32 %r_hq, %r_tmp0, %r_tmp1;").unwrap();
    writeln!(out, "HQ128_LOOP:").unwrap();
    writeln!(out, "    mov.u32 %r_tmp0, %ctaid.y;").unwrap();
    writeln!(out, "    add.u32 %r_tmp0, %r_tmp0, 1;").unwrap();
    writeln!(out, "    ld.param.u32 %r_tmp1, [p_gqa_ratio];").unwrap();
    writeln!(out, "    mul.lo.u32 %r_tmp0, %r_tmp0, %r_tmp1;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_hq_loop, %r_hq, %r_tmp0;").unwrap();
    writeln!(out, "    @!%p_hq_loop bra HQ128_LOOP_END;").unwrap();

    writeln!(out, "    mov.u32 %r_i_blk, %ctaid.x;").unwrap();
    if !config.causal {
        writeln!(out, "    mov.u32 %r_step, 0;").unwrap();
    }
    writeln!(out, "I128_LOOP:").unwrap();
    writeln!(out, "    ld.param.u32 %r_tmp0, [p_seq_len];").unwrap();
    writeln!(out, "    add.u32 %r_tmp0, %r_tmp0, 63;").unwrap();
    writeln!(out, "    shr.u32 %r_tmp0, %r_tmp0, 6;").unwrap();
    if config.causal {
        writeln!(out, "    setp.lt.u32 %p_loop, %r_i_blk, %r_tmp0;").unwrap();
    } else {
        writeln!(out, "    setp.lt.u32 %p_loop, %r_step, %r_tmp0;").unwrap();
    }
    writeln!(out, "    @!%p_loop bra I128_LOOP_END;").unwrap();

    // Stage 1: Rolled M1 (S_log2 = Q_i @ K_scaled^T) -> P -> Slot2
    for r in 0..4u32 {
        for c in 0..4u32 {
            writeln!(out, "    mov.f32 %f_t_{r}_{c}, 0f00000000;").unwrap();
        }
    }
    writeln!(out, "    mov.u32 %r_h, 0;").unwrap();
    writeln!(out, "BWD128_M1_H:").unwrap();
    emit_bwd_load_64x64_to_regs(
        &mut out,
        config.layout,
        128,
        "p_q",
        Some("p_q_rstride_bytes"),
        "%r_hq",
        "p_num_q_heads",
        "%r_i_blk",
        Some("%r_h"),
        "%f_b",
        "LD128_QH",
    );
    emit_bwd_store_64x64_from_regs(
        &mut out,
        "%f_b",
        BWD_SLOT0,
        config.apply_rope,
        true,
        "%r_i_blk",
        Some("%r_h"),
        false,
    );
    emit_bwd_load_64x64_to_regs(
        &mut out,
        config.layout,
        128,
        "p_k",
        Some("p_k_rstride_bytes"),
        "%ctaid.y",
        "p_num_kv_heads",
        "%ctaid.x",
        Some("%r_h"),
        "%f_b",
        "LD128_KH",
    );
    emit_bwd_store_64x64_from_regs(
        &mut out,
        "%f_b",
        BWD_SLOT1,
        config.apply_rope,
        false, // freqs already computed above for same %r_h!
        "%ctaid.x",
        Some("%r_h"),
        true,
    );
    writeln!(out, "    bar.sync 0;").unwrap();
    emit_bwd_inner_4x4(&mut out, BWD_SLOT0, BWD_SLOT1, "%f_t", "BWD128_M1");
    writeln!(out, "    bar.sync 0;").unwrap();
    writeln!(out, "    add.u32 %r_h, %r_h, 1;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_tmp, %r_h, 2;").unwrap();
    writeln!(out, "    @%p_tmp bra BWD128_M1_H;").unwrap();

    emit_bwd_s_to_p(&mut out, "%f_t", None, config.causal, "BWD128_P");
    emit_bwd_store_64x64_from_regs(&mut out, "%f_t", BWD_SLOT2, false, false, "%r_i_blk", None, false);
    writeln!(out, "    bar.sync 0;").unwrap();

    // Stage 2: Rolled M2 (dP = dO @ V^T) + M3 (dV += P^T @ dO), zero dO reload!
    for r in 0..4u32 {
        for c in 0..4u32 {
            writeln!(out, "    mov.f32 %f_t_{r}_{c}, 0f00000000;").unwrap();
        }
    }
    writeln!(out, "    mov.u32 %r_h, 0;").unwrap();
    writeln!(out, "BWD128_M23_H:").unwrap();
    emit_bwd_load_64x64_to_regs(
        &mut out,
        config.layout,
        128,
        "p_do",
        None,
        "%r_hq",
        "p_num_q_heads",
        "%r_i_blk",
        Some("%r_h"),
        "%f_b",
        "LD128_DOH",
    );
    emit_bwd_store_64x64_from_regs(&mut out, "%f_b", BWD_SLOT0, false, false, "%r_i_blk", None, false);
    emit_bwd_load_64x64_to_regs(
        &mut out,
        config.layout,
        128,
        "p_v",
        Some("p_v_rstride_bytes"),
        "%ctaid.y",
        "p_num_kv_heads",
        "%ctaid.x",
        Some("%r_h"),
        "%f_b",
        "LD128_VH",
    );
    emit_bwd_store_64x64_from_regs(&mut out, "%f_b", BWD_SLOT1, false, false, "%ctaid.x", None, false);
    writeln!(out, "    bar.sync 0;").unwrap();

    emit_bwd_inner_4x4(&mut out, BWD_SLOT0, BWD_SLOT1, "%f_t", "BWD128_M2");

    writeln!(out, "    setp.eq.u32 %p_h0, %r_h, 0;").unwrap();
    writeln!(out, "    @!%p_h0 bra BWD128_M3_H1;").unwrap();
    emit_bwd_outer_4x4(&mut out, BWD_SLOT2, BWD_SLOT0, "%f_dv0", "BWD128_M3_0");
    writeln!(out, "    bra BWD128_M3_DONE;").unwrap();
    writeln!(out, "BWD128_M3_H1:").unwrap();
    emit_bwd_outer_4x4(&mut out, BWD_SLOT2, BWD_SLOT0, "%f_dv1", "BWD128_M3_1");
    writeln!(out, "BWD128_M3_DONE:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    writeln!(out, "    add.u32 %r_h, %r_h, 1;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_tmp, %r_h, 2;").unwrap();
    writeln!(out, "    @%p_tmp bra BWD128_M23_H;").unwrap();

    // Stage 3: dS_raw = P * (dP - D) -> store dS_raw -> Slot1 AND dS_T -> Slot2
    emit_bwd_load_d_vec(&mut out, None, "%f_qb", "BWD128_D");
    writeln!(out, "    xor.b32 %r_tmp0, %r_tx, %r_ty;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_tmp0, 4;").unwrap();
    writeln!(out, "    shl.b32 %r_aptr, %r_ty, 10;").unwrap();
    writeln!(out, "    add.u32 %r_aptr, %r_aptr, %r_tmp0;").unwrap();
    writeln!(out, "    add.u32 %r_aptr, %r_aptr, %r_smem;").unwrap();
    for r in 0..4u32 {
        let off = BWD_SLOT2 + r * 256;
        writeln!(
            out,
            "    ld.shared.v4.f32 {{%f_qa0, %f_qa1, %f_qa2, %f_qa3}}, [%r_aptr+{off}];"
        )
        .unwrap();
        for c in 0..4u32 {
            writeln!(out, "    sub.rn.f32 %f_tmp0, %f_t_{r}_{c}, %f_qb{r};").unwrap();
            writeln!(out, "    mul.rn.f32 %f_t_{r}_{c}, %f_qa{c}, %f_tmp0;").unwrap();
        }
    }
    writeln!(out, "    bar.sync 0;").unwrap();
    emit_bwd_store_64x64_from_regs(&mut out, "%f_t", BWD_SLOT1, false, false, "%r_i_blk", None, false);
    emit_bwd_store_64x64_transposed_from_regs(&mut out, "%f_t", BWD_SLOT2);
    writeln!(out, "    bar.sync 0;").unwrap();

    // Stage 4: Rolled M4 (dK_h += dS^T @ Q_h) + M5 (dQ_h = dS_T^T @ K_h), prefetching K_h behind M4!
    writeln!(out, "    mov.u32 %r_h, 0;").unwrap();
    writeln!(out, "BWD128_M45_H:").unwrap();
    emit_bwd_load_64x64_to_regs(
        &mut out,
        config.layout,
        128,
        "p_q",
        Some("p_q_rstride_bytes"),
        "%r_hq",
        "p_num_q_heads",
        "%r_i_blk",
        Some("%r_h"),
        "%f_b",
        "LD128_QH2",
    );
    emit_bwd_store_64x64_from_regs(
        &mut out,
        "%f_b",
        BWD_SLOT0,
        config.apply_rope,
        true,
        "%r_i_blk",
        Some("%r_h"),
        false,
    );
    writeln!(out, "    bar.sync 0;").unwrap();

    emit_bwd_load_64x64_to_regs(
        &mut out,
        config.layout,
        128,
        "p_k",
        Some("p_k_rstride_bytes"),
        "%ctaid.y",
        "p_num_kv_heads",
        "%ctaid.x",
        Some("%r_h"),
        "%f_t",
        "PREF128_KH2",
    );

    writeln!(out, "    setp.eq.u32 %p_h0, %r_h, 0;").unwrap();
    writeln!(out, "    @!%p_h0 bra BWD128_M4_H1;").unwrap();
    emit_bwd_outer_4x4(&mut out, BWD_SLOT1, BWD_SLOT0, "%f_dk0", "BWD128_M4_0");
    writeln!(out, "    bra BWD128_M4_DONE;").unwrap();
    writeln!(out, "BWD128_M4_H1:").unwrap();
    emit_bwd_outer_4x4(&mut out, BWD_SLOT1, BWD_SLOT0, "%f_dk1", "BWD128_M4_1");
    writeln!(out, "BWD128_M4_DONE:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    emit_bwd_store_64x64_from_regs(
        &mut out,
        "%f_t",
        BWD_SLOT0,
        config.apply_rope,
        true,
        "%ctaid.x",
        Some("%r_h"),
        true,
    );
    writeln!(out, "    bar.sync 0;").unwrap();

    for r in 0..4u32 {
        for c in 0..4u32 {
            writeln!(out, "    mov.f32 %f_t_{r}_{c}, 0f00000000;").unwrap();
        }
    }
    emit_bwd_outer_4x4(&mut out, BWD_SLOT2, BWD_SLOT0, "%f_t", "BWD128_M5");
    emit_bwd_flush_dq_4x4(
        &mut out,
        None,
        config.layout,
        128,
        "%f_t",
        Some("%r_h"),
        config.apply_rope,
        true,
        "BWD128_DQ",
    );
    writeln!(out, "    bar.sync 0;").unwrap();

    writeln!(out, "    add.u32 %r_h, %r_h, 1;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_tmp, %r_h, 2;").unwrap();
    writeln!(out, "    @%p_tmp bra BWD128_M45_H;").unwrap();

    writeln!(out, "    add.u32 %r_i_blk, %r_i_blk, 1;").unwrap();
    if !config.causal {
        writeln!(out, "    ld.param.u32 %r_tmp0, [p_seq_len];").unwrap();
        writeln!(out, "    add.u32 %r_tmp0, %r_tmp0, 63;").unwrap();
        writeln!(out, "    shr.u32 %r_tmp0, %r_tmp0, 6;").unwrap();
        writeln!(out, "    setp.ge.u32 %p_tmp, %r_i_blk, %r_tmp0;").unwrap();
        writeln!(out, "    selp.u32 %r_i_blk, 0, %r_i_blk, %p_tmp;").unwrap();
        writeln!(out, "    add.u32 %r_step, %r_step, 1;").unwrap();
    }
    writeln!(out, "    bra I128_LOOP;").unwrap();
    writeln!(out, "I128_LOOP_END:").unwrap();

    writeln!(out, "    add.u32 %r_hq, %r_hq, 1;").unwrap();
    writeln!(out, "    bra HQ128_LOOP;").unwrap();
    writeln!(out, "HQ128_LOOP_END:").unwrap();

    // Epilogue
    emit_bwd_tensor_ptr(
        &mut out,
        config.layout,
        128,
        "p_dk",
        Some("p_k_rstride_bytes"),
        "%ctaid.y",
        "p_num_kv_heads",
        "%rd_base",
        "%r_stride",
    );
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_base, %rd_base, %rd_tmp1;").unwrap();
    for (h_idx, dk_pref, byte_off) in [(0u32, "%f_dk0", 0u32), (1u32, "%f_dk1", 256u32)] {
        if config.apply_rope {
            writeln!(out, "    mov.u32 %r_h, {h_idx};").unwrap();
            emit_bwd_rope_freqs(&mut out, Some("%r_h"));
            writeln!(out, "    ld.param.u32 %r_b_base, [p_pos_offset];").unwrap();
        }
        writeln!(out, "    ld.param.f32 %f_tmp1, [p_scale];").unwrap();
        writeln!(out, "    ld.param.u32 %r_tmp1, [p_seq_len];").unwrap();
        writeln!(out, "    mov.u32 %r_col, %ctaid.x;").unwrap();
        writeln!(out, "    shl.b32 %r_col, %r_col, 6;").unwrap();
        writeln!(out, "    shl.b32 %r_tmp0, %r_ty, 2;").unwrap();
        writeln!(out, "    add.u32 %r_col, %r_col, %r_tmp0;").unwrap();
        for m in 0..4u32 {
            if m > 0 {
                writeln!(out, "    add.u32 %r_col, %r_col, 1;").unwrap();
            }
            writeln!(out, "    setp.lt.u32 %p_in, %r_col, %r_tmp1;").unwrap();
            writeln!(out, "    @!%p_in bra SKIP_DK128_{h_idx}_{m};").unwrap();
            for u in 0..4u32 {
                writeln!(
                    out,
                    "    mul.rn.f32 {dk_pref}_{m}_{u}, {dk_pref}_{m}_{u}, %f_tmp1;"
                )
                .unwrap();
            }
            if config.apply_rope {
                writeln!(out, "    add.u32 %r_pos, %r_col, %r_b_base;").unwrap();
                writeln!(out, "    cvt.rn.f32.u32 %f_pos, %r_pos;").unwrap();
                emit_rope_pair(
                    &mut out,
                    &format!("{dk_pref}_{m}_0"),
                    &format!("{dk_pref}_{m}_1"),
                    "%f_pos",
                    "%f_freq_0",
                    true,
                );
                emit_rope_pair(
                    &mut out,
                    &format!("{dk_pref}_{m}_2"),
                    &format!("{dk_pref}_{m}_3"),
                    "%f_pos",
                    "%f_freq_1",
                    true,
                );
            }
            writeln!(out, "    mad.wide.u32 %rd_addr, %r_col, %r_stride, %rd_base;").unwrap();
            if byte_off == 0 {
                writeln!(
                    out,
                    "    st.global.v4.f32 [%rd_addr], {{{dk_pref}_{m}_0, {dk_pref}_{m}_1, {dk_pref}_{m}_2, {dk_pref}_{m}_3}};"
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "    st.global.v4.f32 [%rd_addr+{byte_off}], {{{dk_pref}_{m}_0, {dk_pref}_{m}_1, {dk_pref}_{m}_2, {dk_pref}_{m}_3}};"
                )
                .unwrap();
            }
            writeln!(out, "SKIP_DK128_{h_idx}_{m}:").unwrap();
        }
    }

    emit_bwd_tensor_ptr(
        &mut out,
        config.layout,
        128,
        "p_dv",
        Some("p_v_rstride_bytes"),
        "%ctaid.y",
        "p_num_kv_heads",
        "%rd_base",
        "%r_stride",
    );
    writeln!(out, "    shl.b32 %r_tmp0, %r_tx, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_base, %rd_base, %rd_tmp1;").unwrap();
    writeln!(out, "    ld.param.u32 %r_tmp1, [p_seq_len];").unwrap();
    writeln!(out, "    mov.u32 %r_col, %ctaid.x;").unwrap();
    writeln!(out, "    shl.b32 %r_col, %r_col, 6;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_ty, 2;").unwrap();
    writeln!(out, "    add.u32 %r_col, %r_col, %r_tmp0;").unwrap();
    for m in 0..4u32 {
        if m > 0 {
            writeln!(out, "    add.u32 %r_col, %r_col, 1;").unwrap();
        }
        writeln!(out, "    setp.lt.u32 %p_in, %r_col, %r_tmp1;").unwrap();
        writeln!(out, "    @!%p_in bra SKIP_DV128_{m};").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_addr, %r_col, %r_stride, %rd_base;").unwrap();
        writeln!(
            out,
            "    st.global.v4.f32 [%rd_addr], {{%f_dv0_{m}_0, %f_dv0_{m}_1, %f_dv0_{m}_2, %f_dv0_{m}_3}};"
        )
        .unwrap();
        writeln!(
            out,
            "    st.global.v4.f32 [%rd_addr+256], {{%f_dv1_{m}_0, %f_dv1_{m}_1, %f_dv1_{m}_2, %f_dv1_{m}_3}};"
        )
        .unwrap();
        writeln!(out, "SKIP_DV128_{m}:").unwrap();
    }

    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    Ok(out)
}

/// Emits PTX `.version 7.8` source for the FlashAttention-2 Backward main kernel.
pub fn emit_flash_attn_bwd_ptx(config: FlashAttnConfig, kernel_name: &str) -> Result<String> {
    config.validate()?;
    if config.head_dim == 64 {
        emit_flash_attn_bwd_d64_ptx(config, kernel_name)
    } else {
        emit_flash_attn_bwd_d128_ptx(config, kernel_name)
    }
}

/// Canonical zero-strided-dQ helper kernel entry name.
const ZERO_STRIDED_DQ_NAME: &str = "flash_attn_zero_strided_dq";

/// Emits PTX `.version 7.8` source for [`ZeroStridedDqKernel`]: zeroes ONLY the `[0..row_elems)`
/// `u32`/`f32` columns of each token row in a strided `dQ` buffer (e.g., packed `[dQ | dK | dV]`),
/// leaving interleaved `dK`/`dV` and any padding columns completely untouched.
///
/// Uses coalesced `st.global.v4.u32` (16 B/thread) when aligned and `row_elems % 4 == 0`, with
/// exact scalar `st.global.u32` fallback otherwise. Targets `<= 16` regs, `0 B` SMEM, `100%` occ,
/// `0` spills / `0` stack on both `sm_61` and `sm_52`.
pub fn emit_zero_strided_dq_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(1536);
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {ZERO_STRIDED_DQ_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_dq,").unwrap();
    writeln!(out, "    .param .u32 p_row_elems,").unwrap();
    writeln!(out, "    .param .u32 p_row_stride_bytes,").unwrap();
    writeln!(out, "    .param .u32 p_use_v4").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_c, %r_lim, %r_row, %r_stride, %r_v4, %r_z;"
    )
    .unwrap();
    writeln!(out, "    .reg .u64 %rd_ptr, %rd_off;").unwrap();
    writeln!(out, "    .reg .pred %p0;").unwrap();

    writeln!(out, "    mov.u32 %r_c, %ctaid.y;").unwrap();
    writeln!(out, "    mov.u32 %r_lim, %tid.x;").unwrap();
    writeln!(
        out,
        "    mad.lo.u32 %r_c, %r_c, {FLASH_ATTN_THREADS}, %r_lim;"
    )
    .unwrap();
    writeln!(out, "    ld.param.u32 %r_lim, [p_row_elems];").unwrap();
    writeln!(out, "    ld.param.u32 %r_v4, [p_use_v4];").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_v4, 0;").unwrap();
    writeln!(out, "    @%p0 bra SCALAR_PATH;").unwrap();

    writeln!(out, "    shr.u32 %r_lim, %r_lim, 2;").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_lim;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mov.u32 %r_row, %ctaid.x;").unwrap();
    writeln!(out, "    ld.param.u32 %r_stride, [p_row_stride_bytes];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_ptr, [p_dq];").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_ptr, %r_row, %r_stride, %rd_ptr;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_ptr, %rd_ptr, %rd_off;").unwrap();
    writeln!(out, "    mov.u32 %r_z, 0;").unwrap();
    writeln!(
        out,
        "    st.global.v4.u32 [%rd_ptr], {{%r_z, %r_z, %r_z, %r_z}};"
    )
    .unwrap();
    writeln!(out, "    bra DONE;").unwrap();

    writeln!(out, "SCALAR_PATH:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_lim;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mov.u32 %r_row, %ctaid.x;").unwrap();
    writeln!(out, "    ld.param.u32 %r_stride, [p_row_stride_bytes];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_ptr, [p_dq];").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_ptr, %r_row, %r_stride, %rd_ptr;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_ptr, %rd_ptr, %rd_off;").unwrap();
    writeln!(out, "    st.global.u32 [%rd_ptr], 0;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled strided `dQ`-only zeroing helper kernel (`<= 16` regs, `0 B` SMEM, `100%` occ).
#[derive(Debug, Clone)]
pub struct ZeroStridedDqKernel {
    target: TargetArch,
    ptx: String,
    kernel: PtxKernel,
}

impl ZeroStridedDqKernel {
    /// Generates PTX and JIT-compiles [`ZeroStridedDqKernel`] for `target`.
    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_zero_strided_dq_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(ZERO_STRIDED_DQ_NAME)?;
        Ok(Self {
            target,
            ptx,
            kernel,
        })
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
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, FLASH_ATTN_THREADS, self.jit_stats(), 0)
    }

    /// Zeroes `row_elems` 4-byte elements per row across `num_tokens` rows spaced by
    /// `row_stride_bytes` asynchronously on `stream`.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        dq: BufferSlice,
        num_tokens: u32,
        row_elems: u32,
        row_stride_bytes: u32,
    ) -> Result<()> {
        if num_tokens == 0 || row_elems == 0 {
            return Ok(());
        }
        let row_bytes = (row_elems as usize)
            .checked_mul(4)
            .ok_or_else(|| CodegenError::InvalidLaunch("zero_strided_dq row_bytes overflow".into()))?;
        if (row_stride_bytes as usize) < row_bytes {
            return Err(CodegenError::InvalidLaunch(format!(
                "zero_strided_dq row_stride_bytes ({row_stride_bytes}) < row_bytes ({row_bytes})"
            )));
        }
        let req_bytes = ((num_tokens - 1) as usize)
            .checked_mul(row_stride_bytes as usize)
            .and_then(|v| v.checked_add(row_bytes))
            .ok_or_else(|| CodegenError::InvalidLaunch("zero_strided_dq size overflow".into()))?;
        check_slice_len("dq", dq, req_bytes)?;

        let mut p_dq = arena.device_ptr(dq)?;
        let mut row_elems_val = row_elems;
        let mut stride_val = row_stride_bytes;
        let mut use_v4: u32 = u32::from(
            row_elems.is_multiple_of(4)
                && row_stride_bytes.is_multiple_of(16)
                && p_dq.is_multiple_of(16),
        );
        let work_per_row = if use_v4 != 0 {
            row_elems / 4
        } else {
            row_elems
        };
        let tiles_y = work_per_row.div_ceil(FLASH_ATTN_THREADS).max(1);

        let mut params: [*mut c_void; 4] = [
            (&mut p_dq as *mut u64).cast(),
            (&mut row_elems_val as *mut u32).cast(),
            (&mut stride_val as *mut u32).cast(),
            (&mut use_v4 as *mut u32).cast(),
        ];
        unsafe {
            self.kernel.launch(
                stream,
                [num_tokens, tiles_y, 1],
                [FLASH_ATTN_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

/// Compiled FlashAttention-2 Backward kernel suite (`zero_strided_dq` + `preprocess_d` + main `bwd`).
#[derive(Debug, Clone)]
pub struct FlashAttnBwdKernel {
    config: FlashAttnConfig,
    preprocess_ptx: String,
    bwd_ptx: String,
    zero_dq_kernel: ZeroStridedDqKernel,
    preprocess_kernel: PtxKernel,
    bwd_kernel: PtxKernel,
    smem_bytes: u32,
}

impl FlashAttnBwdKernel {
    /// Generates PTX and JIT-compiles `zero_strided_dq`, `preprocess_d`, and main `bwd` kernels.
    pub fn compile(ctx: &DeviceContext, config: FlashAttnConfig) -> Result<Self> {
        config.validate()?;
        let pre_name = config.bwd_preprocess_kernel_name();
        let bwd_name = config.bwd_kernel_name();
        let preprocess_ptx = emit_flash_attn_bwd_preprocess_ptx(config, &pre_name)?;
        let bwd_ptx = emit_flash_attn_bwd_ptx(config, &bwd_name)?;

        let zero_dq_kernel = ZeroStridedDqKernel::compile(ctx, config.arch)?;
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
            zero_dq_kernel,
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

    /// JIT statistics for the strided `zero_dq` helper kernel.
    #[inline]
    pub fn zero_dq_jit_stats(&self) -> &JitStats {
        self.zero_dq_kernel.jit_stats()
    }

    /// Theoretical SM occupancy for the strided `zero_dq` helper kernel.
    #[inline]
    pub fn zero_dq_occupancy(&self) -> Option<OccupancyInfo> {
        self.zero_dq_kernel.occupancy()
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

        // 0. Zero dQ before atomic accumulation.
        // When dQ is strided inside a wider buffer (e.g., packed [dQ | dK | dV]), zero ONLY the
        // dQ columns per token row so dK/dV (overwritten non-atomically) and any gap bytes are
        // never needlessly written.
        let d_q_elems = args
            .num_q_heads
            .checked_mul(self.config.head_dim)
            .ok_or_else(|| CodegenError::InvalidLaunch("FlashAttention D_q overflow".into()))?;
        let d_q_bytes = d_q_elems
            .checked_mul(4)
            .ok_or_else(|| CodegenError::InvalidLaunch("FlashAttention D_q bytes overflow".into()))?;
        if q_rstride_bytes > d_q_bytes {
            let num_tokens = args.batch.checked_mul(args.seq_len).ok_or_else(|| {
                CodegenError::InvalidLaunch("FlashAttention num_tokens overflow".into())
            })?;
            self.zero_dq_kernel.launch(
                arena,
                stream,
                args.dq,
                num_tokens,
                d_q_elems,
                q_rstride_bytes,
            )?;
        } else {
            arena.memset_zero_async(args.dq, stream)?;
        }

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
                                ZERO_STRIDED_DQ_NAME,
                                bwd.zero_dq_jit_stats(),
                                0,
                            );
                            let zdq_regs = bwd.zero_dq_jit_stats().registers.expect("zero_dq regs");
                            let zdq_occ = bwd.zero_dq_occupancy().expect("zero_dq occ");
                            assert!(
                                zdq_regs <= 16,
                                "zero_dq ({arch}) exceeded 16 regs: {zdq_regs}"
                            );
                            assert!(
                                zdq_occ.percent() >= 99.9,
                                "zero_dq ({arch}) occ below 100%: {:.1}%",
                                zdq_occ.percent()
                            );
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

    #[test]
    fn zero_strided_dq_preserves_canaries_and_jit_budget() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");

        // 1. Verify JIT budget on both sm_61 and sm_52: <= 16 regs, 0 SMEM, 0 spills, 0 stack, 100% occ
        for arch in [TargetArch::Sm61, TargetArch::Sm52] {
            let zdq = ZeroStridedDqKernel::compile(&ctx, arch).expect("compile zero_strided_dq");
            assert_zero_spills("zero_strided_dq", zdq.jit_stats(), 0);
            let regs = zdq.jit_stats().registers.expect("regs");
            let occ = zdq.occupancy().expect("occ");
            eprintln!(
                "[JIT {arch}] zero_dq: regs={regs}, smem={} B, stack={}, spills={}/{}, occ={:.1}%",
                zdq.jit_stats().smem_bytes.unwrap_or(0),
                zdq.jit_stats().stack_frame_bytes.unwrap_or(0),
                zdq.jit_stats().spill_stores_bytes.unwrap_or(0),
                zdq.jit_stats().spill_loads_bytes.unwrap_or(0),
                occ.percent()
            );
            assert!(regs <= 16, "zero_dq ({arch}) regs={regs} > 16");
            assert!(
                occ.percent() >= 99.9,
                "zero_dq ({arch}) occ={:.1}% < 100%",
                occ.percent()
            );
        }

        // 2. Direct canary preservation test for BOTH v4-aligned and odd scalar fallback shapes
        const CANARY: u8 = 0xA5;
        const GUARD: usize = 256;
        let zdq = ZeroStridedDqKernel::compile(&ctx, TargetArch::Sm61).unwrap();
        let stream = ctx.compute_stream();

        for &(num_tokens, row_elems, stride_elems) in &[
            (17u32, 768u32, 2304u32), // exact 134M packed QKV (v4 path, 192 v4s)
            (11u32, 1040u32, 2048u32), // multi-tile v4 path (260 v4s > 256)
            (9u32, 131u32, 301u32),   // odd non-multiple-of-4 scalar fallback
        ] {
            let stride_bytes = stride_elems * 4;
            let payload_bytes = (num_tokens as usize) * (stride_bytes as usize);
            arena.reset();
            let full = arena.alloc_aligned(GUARD + payload_bytes + GUARD).unwrap();
            let inner = full.subslice(GUARD, payload_bytes).unwrap();
            arena.memset_u8_async(full, CANARY, stream).unwrap();

            zdq.launch(&arena, stream, inner, num_tokens, row_elems, stride_bytes)
                .unwrap();

            let mut host = vec![0u8; full.len];
            unsafe {
                arena.copy_dtoh_async(&mut host, full, stream).unwrap();
            }
            stream.synchronize().unwrap();

            assert!(host[..GUARD].iter().all(|&b| b == CANARY), "leading guard corrupted");
            assert!(
                host[GUARD + payload_bytes..].iter().all(|&b| b == CANARY),
                "trailing guard corrupted"
            );
            let row_bytes = (row_elems as usize) * 4;
            let payload = &host[GUARD..GUARD + payload_bytes];
            for r in 0..(num_tokens as usize) {
                let r_off = r * (stride_bytes as usize);
                assert!(
                    payload[r_off..r_off + row_bytes].iter().all(|&b| b == 0),
                    "row {r}: dQ region not zeroed (row_elems={row_elems}, stride={stride_elems})"
                );
                assert!(
                    payload[r_off + row_bytes..r_off + stride_bytes as usize]
                        .iter()
                        .all(|&b| b == CANARY),
                    "row {r}: dK/dV canary region corrupted (row_elems={row_elems}, stride={stride_elems})"
                );
            }
        }

        // 3. End-to-end FlashAttnBwdKernel::launch_with_strides preserves an explicit gap canary
        //    between dQ and dK (proving memset_zero_async was NOT called on the whole strided buffer)
        let cfg = FlashAttnConfig {
            head_dim: 64,
            causal: true,
            apply_rope: true,
            layout: FlashAttnLayout::Bnhd,
            arch: TargetArch::Sm61,
        };
        let fwd = FlashAttnFwdKernel::compile(&ctx, cfg).unwrap();
        let bwd = FlashAttnBwdKernel::compile(&ctx, cfg).unwrap();
        let (batch, hq, hkv, seq_len) = (2u32, 4u32, 2u32, 37u32);
        let tokens = (batch * seq_len) as usize;
        let dq_dim = (hq * 64) as usize;
        let dkv_dim = (hkv * 64) as usize;
        let gap_dim = 64usize; // 256B canary gap between dQ and dK in every token row
        let row_dim = dq_dim + gap_dim + 2 * dkv_dim;
        let row_bytes = row_dim * 4;

        let q_h = det_f32(tokens * dq_dim, 91, 0.7);
        let k_h = det_f32(tokens * dkv_dim, 92, 0.7);
        let v_h = det_f32(tokens * dkv_dim, 93, 0.7);
        let do_h = det_f32(tokens * dq_dim, 94, 0.7);
        let mut qkv_h = vec![0.0f32; tokens * row_dim];
        for t in 0..tokens {
            let dst = &mut qkv_h[t * row_dim..(t + 1) * row_dim];
            dst[..dq_dim].copy_from_slice(&q_h[t * dq_dim..(t + 1) * dq_dim]);
            dst[dq_dim + gap_dim..dq_dim + gap_dim + dkv_dim]
                .copy_from_slice(&k_h[t * dkv_dim..(t + 1) * dkv_dim]);
            dst[dq_dim + gap_dim + dkv_dim..]
                .copy_from_slice(&v_h[t * dkv_dim..(t + 1) * dkv_dim]);
        }

        arena.reset();
        let qkv_dev = arena.alloc_aligned(tokens * row_bytes).unwrap();
        let dqkv_dev = arena.alloc_aligned(tokens * row_bytes).unwrap();
        let do_dev = arena.alloc_aligned(tokens * dq_dim * 4).unwrap();
        let o_dev = arena.alloc_aligned(tokens * dq_dim * 4).unwrap();
        let lse_bytes = flash_attn_lse_bytes(batch, hq, seq_len);
        let lse_dev = arena.alloc_aligned(lse_bytes).unwrap();
        let dvec_dev = arena.alloc_aligned(lse_bytes).unwrap();

        arena.memset_u8_async(dqkv_dev, CANARY, stream).unwrap();
        unsafe {
            arena.copy_htod_async(qkv_dev, f32_as_bytes(&qkv_h), stream).unwrap();
            arena.copy_htod_async(do_dev, f32_as_bytes(&do_h), stream).unwrap();
        }
        let strides = FlashAttnQkvStrides {
            q_row_stride_elems: row_dim as u32,
            k_row_stride_elems: row_dim as u32,
            v_row_stride_elems: row_dim as u32,
        };
        let k_off = (dq_dim + gap_dim) * 4;
        let v_off = (dq_dim + gap_dim + dkv_dim) * 4;
        let q_v = qkv_dev;
        let k_v = qkv_dev.subslice(k_off, qkv_dev.len - k_off).unwrap();
        let v_v = qkv_dev.subslice(v_off, qkv_dev.len - v_off).unwrap();
        let dq_v = dqkv_dev;
        let dk_v = dqkv_dev.subslice(k_off, dqkv_dev.len - k_off).unwrap();
        let dv_v = dqkv_dev.subslice(v_off, dqkv_dev.len - v_off).unwrap();
        let scale = 1.0 / (64.0f32).sqrt();

        fwd.launch_with_strides(
            &arena,
            stream,
            &FlashAttnFwdLaunchArgs {
                q: q_v,
                k: k_v,
                v: v_v,
                o: o_dev,
                lse: lse_dev,
                batch,
                num_q_heads: hq,
                num_kv_heads: hkv,
                seq_len,
                scale,
                rope_theta: 10_000.0,
                pos_offset: 5,
            },
            Some(strides),
        )
        .unwrap();
        bwd.launch_with_strides(
            &arena,
            stream,
            &FlashAttnBwdLaunchArgs {
                q: q_v,
                k: k_v,
                v: v_v,
                o: o_dev,
                d_o: do_dev,
                lse: lse_dev,
                d_vec: dvec_dev,
                dq: dq_v,
                dk: dk_v,
                dv: dv_v,
                batch,
                num_q_heads: hq,
                num_kv_heads: hkv,
                seq_len,
                scale,
                rope_theta: 10_000.0,
                pos_offset: 5,
            },
            Some(strides),
        )
        .unwrap();

        let mut dqkv_out = vec![0u8; dqkv_dev.len];
        unsafe {
            arena.copy_dtoh_async(&mut dqkv_out, dqkv_dev, stream).unwrap();
        }
        stream.synchronize().unwrap();
        for t in 0..tokens {
            let gap_start = t * row_bytes + dq_dim * 4;
            let gap_end = gap_start + gap_dim * 4;
            assert!(
                dqkv_out[gap_start..gap_end].iter().all(|&b| b == CANARY),
                "token {t}: canary gap between dQ and dK was overwritten (dQ zeroing leaked!)"
            );
        }
    }
}
