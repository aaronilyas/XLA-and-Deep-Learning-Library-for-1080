//! Zero-VRAM-overhead host FP16 multi-microbatch gradient accumulation and exact FP64 global L2
//! norm clipping engine targeting NVIDIA Pascal (`sm_61`, GTX 1080) and Maxwell (`sm_52`).
//!
//! # Architecture
//! - **Zero persistent `R1_grad` VRAM**: Gradients are never stored persistently on the GPU across
//!   microbatches. As each layer/parameter finishes backward in Region 2/3 FP32 scratch, it is
//!   downcast to IEEE-754 binary16 on GPU via [`F32ToF16Kernel`], streamed D2H through a single
//!   reusable page-locked [`PinnedBuffer`] (capped at [`GRAD_ACCUM_MAX_STAGING_BYTES`] = 64 MiB),
//!   and accumulated into host DDR4 `Vec<u16>` storage in FP32 with finite clamping to
//!   `[-65504.0, 65504.0]` so FP16 never overflows to `±Inf`.
//! - **Exact FP64 global L2 norm**: After all microbatches complete, [`HostFp16GradAccum::global_l2_norm`]
//!   computes `sqrt(sum_all_params (f16_to_f32(g) as f64)^2)` in blocked FP64 across every parameter.
//! - **Scaled FP32 upload for optimizer step**: [`HostFp16GradAccum::upload_scaled_to_gpu_f32`]
//!   streams accumulated FP16 gradients H2D in chunks through the same [`PinnedBuffer`] and upcasts
//!   with fused scaling (`1 / microbatches` and/or global norm clip factor) via
//!   [`F16ToF32ScaleKernel`].
//! - **Direct `.version 7.8` PTX helpers**: Both [`F32ToF16Kernel`] and [`F16ToF32ScaleKernel`]
//!   use `0 B` shared memory, `<= 24` registers (typically `10–16`), `0` spills, `0 B` stack,
//!   and `100%` theoretical occupancy on both `sm_61` and `sm_52`.

use std::ffi::c_void;
use std::fmt::Write;

use xla_runtime::{
    BufferSlice, DeviceContext, GpuEvent, GpuStream, JitStats, PinnedBuffer, PtxKernel, PtxModule,
    VramArena,
};

use crate::arch::{occupancy_from_jit_stats, OccupancyInfo, TargetArch};
use crate::error::{CodegenError, Result};

/// Threads per block for [`F32ToF16Kernel`] and [`F16ToF32ScaleKernel`] (`8` warps = `256`).
pub const GRAD_ACCUM_THREADS: u32 = 256;

/// Maximum reusable page-locked host staging buffer size (`64 MiB` = `33,554,432` FP16 elements).
pub const GRAD_ACCUM_MAX_STAGING_BYTES: usize = 64 * 1024 * 1024;

/// Maximum finite IEEE-754 binary16 magnitude (`(2 - 2^-10) * 2^15 = 65504.0`, bits `0x7BFF`).
pub const F16_MAX_FINITE: f32 = 65_504.0;

const F32_TO_F16_KERNEL_NAME: &str = "grad_accum_f32_to_f16";
const F16_TO_F32_SCALE_KERNEL_NAME: &str = "grad_accum_f16_to_f32_scale";

// ============================================================================
// Pure-CPU IEEE-754 Binary16 & Host-Budget Helpers
// ============================================================================

/// Converts IEEE-754 binary16 bits (`u16`) to `f32` (exact and lossless for all values).
///
/// Handles normal numbers, subnormals, signed zeros, signed infinities, and quiet NaNs,
/// matching `xla_cpu_ref::f16_to_f32` bit-for-bit across all 65,536 `u16` encodings.
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16 -> normalized f32 (mant is in 1..=1023, leading_zeros in 22..=31).
        let shift = mant.leading_zeros() - 21; // in 1..=10
        let norm_mant = (mant << shift) & 0x03FF;
        let f_exp = (113 - shift) << 23; // (127 - 14 - shift) << 23
        return f32::from_bits(sign | f_exp | (norm_mant << 13));
    }

    if exp == 0x1F {
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        // Quiet NaN preserving 10-bit payload.
        return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
    }

    let f_exp = (exp + 112) << 23; // (exp - 15 + 127) << 23
    f32::from_bits(sign | f_exp | (mant << 13))
}

/// Converts an `f32` to IEEE-754 binary16 bits (`u16`) using round-to-nearest-ties-to-even.
#[inline]
fn f32_to_f16_ieee(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    // Inf or NaN
    if exp == 0xFF {
        if frac == 0 {
            return sign | 0x7C00;
        }
        let payload = (frac >> 13) as u16;
        return sign | 0x7E00 | payload;
    }

    let unbiased = exp - 127;

    // Overflow to signed Inf
    if unbiased > 15 {
        return sign | 0x7C00;
    }

    // Normal in f16 (exponent in -14..=15)
    if unbiased >= -14 {
        let mut h_exp = (unbiased + 15) as u32;
        let mant = frac >> 13;
        let rem = frac & 0x1FFF;
        let round_up = rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0);
        let mut h_mant = mant + u32::from(round_up);
        if h_mant == 0x400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7C00;
            }
        }
        return sign | ((h_exp as u16) << 10) | (h_mant as u16);
    }

    // Subnormal in f16 (unbiased in -25..=-15)
    if unbiased >= -25 {
        let sig = frac | 0x0080_0000;
        let shift = (-1 - unbiased) as u32; // in 14..=24
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let mant = sig >> shift;
        let rem = sig & mask;
        let round_up = rem > half || (rem == half && (mant & 1) != 0);
        let h_mant = mant + u32::from(round_up);
        // Overflow from 0x3FF -> 0x400 sets exponent bit to 1 (smallest normal, 2^-14).
        return sign | (h_mant as u16);
    }

    // Underflow to signed zero
    sign
}

/// Converts an `f32` to IEEE-754 binary16 bits (`u16`), clamping all non-NaN inputs to the
/// representable finite FP16 range `[-65504.0, 65504.0]` so accumulation never overflows to `±Inf`.
///
/// `NaN` inputs are preserved as quiet FP16 `NaN` so numerical divergence remains detectable.
#[inline]
pub fn f32_to_f16_bits_clamped(x: f32) -> u16 {
    if x.is_nan() {
        return f32_to_f16_ieee(x);
    }
    let clamped = x.clamp(-F16_MAX_FINITE, F16_MAX_FINITE);
    f32_to_f16_ieee(clamped)
}

/// Returns the reusable pinned host DMA staging buffer size in bytes for a model whose largest
/// parameter has `max_param_numel` elements: `min(max_param_numel * 2, 64 MiB)`.
#[inline]
pub fn grad_accum_staging_bytes(max_param_numel: usize) -> usize {
    max_param_numel
        .saturating_mul(2)
        .min(GRAD_ACCUM_MAX_STAGING_BYTES)
}

/// Returns the exact total host memory footprint in bytes (`sum(numel) * 2 + staging_bytes`)
/// allocated by [`HostFp16GradAccum`] for `param_numels`.
pub fn grad_accum_host_bytes(param_numels: &[usize]) -> usize {
    let mut params_bytes = 0usize;
    let mut max_numel = 0usize;
    for &numel in param_numels {
        params_bytes = params_bytes.saturating_add(numel.saturating_mul(2));
        if numel > max_numel {
            max_numel = numel;
        }
    }
    params_bytes.saturating_add(grad_accum_staging_bytes(max_numel))
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2", enable = "f16c")]
unsafe fn accumulate_f16_u16_avx2_f16c(dst: &mut [u16], incoming: &[u16]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(dst.len(), incoming.len());
    let len = dst.len();
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = incoming.as_ptr();
    let v_pos_max = _mm256_set1_ps(F16_MAX_FINITE);
    let v_neg_max = _mm256_set1_ps(-F16_MAX_FINITE);

    let mut i = 0usize;
    while i + 8 <= len {
        unsafe {
            let a_h = _mm_loadu_si128(d_ptr.add(i) as *const __m128i);
            let b_h = _mm_loadu_si128(s_ptr.add(i) as *const __m128i);
            let a_f = _mm256_cvtph_ps(a_h);
            let b_f = _mm256_cvtph_ps(b_h);
            let sum = _mm256_add_ps(a_f, b_f);
            let clamped = _mm256_min_ps(_mm256_max_ps(sum, v_neg_max), v_pos_max);
            // Preserve NaN lanes identically to scalar `f32_to_f16_bits_clamped`.
            let is_ord = _mm256_cmp_ps::<_CMP_ORD_Q>(sum, sum);
            let fin_or_nan = _mm256_blendv_ps(sum, clamped, is_ord);
            let out_h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(fin_or_nan);
            _mm_storeu_si128(d_ptr.add(i) as *mut __m128i, out_h);
        }
        i += 8;
    }
    while i < len {
        let sum = f16_bits_to_f32(dst[i]) + f16_bits_to_f32(incoming[i]);
        dst[i] = f32_to_f16_bits_clamped(sum);
        i += 1;
    }
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2", enable = "f16c")]
unsafe fn accumulate_f16_bytes_avx2_f16c(dst: &mut [u16], incoming_le_bytes: &[u8]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(dst.len() * 2, incoming_le_bytes.len());
    let len = dst.len();
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = incoming_le_bytes.as_ptr();
    let v_pos_max = _mm256_set1_ps(F16_MAX_FINITE);
    let v_neg_max = _mm256_set1_ps(-F16_MAX_FINITE);

    let mut i = 0usize;
    while i + 8 <= len {
        unsafe {
            let a_h = _mm_loadu_si128(d_ptr.add(i) as *const __m128i);
            let b_h = _mm_loadu_si128(s_ptr.add(i * 2) as *const __m128i);
            let a_f = _mm256_cvtph_ps(a_h);
            let b_f = _mm256_cvtph_ps(b_h);
            let sum = _mm256_add_ps(a_f, b_f);
            let clamped = _mm256_min_ps(_mm256_max_ps(sum, v_neg_max), v_pos_max);
            let is_ord = _mm256_cmp_ps::<_CMP_ORD_Q>(sum, sum);
            let fin_or_nan = _mm256_blendv_ps(sum, clamped, is_ord);
            let out_h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(fin_or_nan);
            _mm_storeu_si128(d_ptr.add(i) as *mut __m128i, out_h);
        }
        i += 8;
    }
    while i < len {
        let inc = u16::from_le_bytes([incoming_le_bytes[i * 2], incoming_le_bytes[i * 2 + 1]]);
        let sum = f16_bits_to_f32(dst[i]) + f16_bits_to_f32(inc);
        dst[i] = f32_to_f16_bits_clamped(sum);
        i += 1;
    }
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2", enable = "f16c")]
unsafe fn sum_sq_f16_avx2_f16c_f64(slice: &[u16]) -> f64 {
    use std::arch::x86_64::*;
    let len = slice.len();
    let ptr = slice.as_ptr();
    let mut acc_lo = _mm256_setzero_pd();
    let mut acc_hi = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 8 <= len {
        unsafe {
            let h = _mm_loadu_si128(ptr.add(i) as *const __m128i);
            let f = _mm256_cvtph_ps(h);
            let d_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(f));
            let d_hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(f));
            acc_lo = _mm256_add_pd(acc_lo, _mm256_mul_pd(d_lo, d_lo));
            acc_hi = _mm256_add_pd(acc_hi, _mm256_mul_pd(d_hi, d_hi));
        }
        i += 8;
    }
    let acc = _mm256_add_pd(acc_lo, acc_hi);
    let mut tmp = [0.0f64; 4];
    unsafe {
        _mm256_storeu_pd(tmp.as_mut_ptr(), acc);
    }
    let mut sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    while i < len {
        let v = f64::from(f16_bits_to_f32(slice[i]));
        sum += v * v;
        i += 1;
    }
    sum
}

#[inline]
fn host_accum_threads(numel: usize) -> usize {
    if numel < 131_072 {
        return 1;
    }
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(8)
        .min(numel / 65_536)
        .max(1)
}

fn sum_sq_f16_slice(slice: &[u16]) -> f64 {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
        // SAFETY: runtime AVX2 + F16C check succeeded above.
        return unsafe { sum_sq_f16_avx2_f16c_f64(slice) };
    }
    const BLOCK_ELEMS: usize = 4096;
    let mut param_sq_sum = 0.0_f64;
    for block in slice.chunks(BLOCK_ELEMS) {
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let (chunks4, rem) = block.as_chunks::<4>();
        for &c in chunks4 {
            let v0 = f64::from(f16_bits_to_f32(c[0]));
            let v1 = f64::from(f16_bits_to_f32(c[1]));
            let v2 = f64::from(f16_bits_to_f32(c[2]));
            let v3 = f64::from(f16_bits_to_f32(c[3]));
            s0 += v0 * v0;
            s1 += v1 * v1;
            s2 += v2 * v2;
            s3 += v3 * v3;
        }
        for &h in rem {
            let v = f64::from(f16_bits_to_f32(h));
            s0 += v * v;
        }
        param_sq_sum += (s0 + s1) + (s2 + s3);
    }
    param_sq_sum
}

/// Pure-CPU FP16-in-FP32 gradient accumulation helper:
/// `dst[i] = f32_to_f16_bits_clamped(f16_bits_to_f32(dst[i]) + f16_bits_to_f32(incoming[i]))`.
pub fn accumulate_f16_bits_slice(dst: &mut [u16], incoming: &[u16]) -> Result<()> {
    if dst.len() != incoming.len() {
        return Err(CodegenError::InvalidLaunch(format!(
            "accumulate_f16_bits_slice length mismatch: dst={}, incoming={}",
            dst.len(),
            incoming.len()
        )));
    }
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
        let n_threads = host_accum_threads(dst.len());
        if n_threads <= 1 {
            // SAFETY: runtime AVX2 + F16C check succeeded above.
            unsafe { accumulate_f16_u16_avx2_f16c(dst, incoming) };
            return Ok(());
        }
        let chunk = dst.len().div_ceil(n_threads).div_ceil(8) * 8;
        std::thread::scope(|s| {
            for (d_ch, i_ch) in dst.chunks_mut(chunk).zip(incoming.chunks(chunk)) {
                s.spawn(move || {
                    // SAFETY: runtime AVX2 + F16C check succeeded above.
                    unsafe { accumulate_f16_u16_avx2_f16c(d_ch, i_ch) };
                });
            }
        });
        return Ok(());
    }
    for (slot, &inc) in dst.iter_mut().zip(incoming.iter()) {
        let sum = f16_bits_to_f32(*slot) + f16_bits_to_f32(inc);
        *slot = f32_to_f16_bits_clamped(sum);
    }
    Ok(())
}

#[inline]
fn accumulate_f16_le_bytes_into(dst: &mut [u16], incoming_le_bytes: &[u8]) {
    debug_assert_eq!(dst.len() * 2, incoming_le_bytes.len());
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
        let n_threads = host_accum_threads(dst.len());
        if n_threads <= 1 {
            // SAFETY: runtime AVX2 + F16C check succeeded above.
            unsafe { accumulate_f16_bytes_avx2_f16c(dst, incoming_le_bytes) };
            return;
        }
        let chunk = dst.len().div_ceil(n_threads).div_ceil(8) * 8;
        std::thread::scope(|s| {
            for (d_ch, b_ch) in dst
                .chunks_mut(chunk)
                .zip(incoming_le_bytes.chunks(chunk * 2))
            {
                s.spawn(move || {
                    // SAFETY: runtime AVX2 + F16C check succeeded above.
                    unsafe { accumulate_f16_bytes_avx2_f16c(d_ch, b_ch) };
                });
            }
        });
        return;
    }
    let (pairs, rem) = incoming_le_bytes.as_chunks::<2>();
    debug_assert!(rem.is_empty());
    for (slot, &pair) in dst.iter_mut().zip(pairs.iter()) {
        let inc = u16::from_le_bytes(pair);
        let sum = f16_bits_to_f32(*slot) + f16_bits_to_f32(inc);
        *slot = f32_to_f16_bits_clamped(sum);
    }
}

/// Computes exact blocked FP64 global L2 norm `sqrt(sum_all_params (f16_bits_to_f32(g) as f64)^2)`
/// across a collection of host FP16 gradient buffers.
pub fn global_l2_norm_f16_params(params: &[Vec<u16>]) -> f64 {
    let total_elems: usize = params.iter().map(Vec::len).sum();
    let n_threads = host_accum_threads(total_elems);
    if n_threads <= 1 {
        let mut total_sq_sum = 0.0_f64;
        for param in params {
            total_sq_sum += sum_sq_f16_slice(param);
        }
        return total_sq_sum.sqrt();
    }

    // Partition all parameter slices into work chunks so even a single huge tensor (e.g. w_lm)
    // saturates all CPU cores deterministically.
    let target_chunk = total_elems.div_ceil(n_threads * 2).max(65_536);
    let mut slices: Vec<&[u16]> = Vec::new();
    for p in params {
        if p.is_empty() {
            continue;
        }
        for ch in p.chunks(target_chunk) {
            slices.push(ch);
        }
    }
    let mut partials = vec![0.0_f64; slices.len()];
    let per_worker = slices.len().div_ceil(n_threads);
    std::thread::scope(|s| {
        for (sl_group, out_group) in slices
            .chunks(per_worker)
            .zip(partials.chunks_mut(per_worker))
        {
            s.spawn(move || {
                for (&sl, out) in sl_group.iter().zip(out_group.iter_mut()) {
                    *out = sum_sq_f16_slice(sl);
                }
            });
        }
    });
    let total_sq_sum: f64 = partials.into_iter().sum();
    total_sq_sum.sqrt()
}

// ============================================================================
// Direct `.version 7.8` PTX Helper Kernels (<= 24 regs, 0 spills, 0 B stack)
// ============================================================================

/// Emits PTX `.version 7.8` for [`F32ToF16Kernel`] (`dst_f16[i] = cvt.rn.f16.f32(src_f32[i])`)
/// targeting `TargetArch::Sm61` or `TargetArch::Sm52`.
///
/// - Entry name: `grad_accum_f32_to_f16`
/// - Parameters: `(p_src: u64, p_dst: u64, p_numel: u32)`
/// - Uses overflow-safe grid-stride loop, `0 B` SMEM, `<= 24` regs, `0` spills, `0 B` stack,
///   and `100%` theoretical occupancy on both `sm_61` and `sm_52`.
pub fn emit_f32_to_f16_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(1280);
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {F32_TO_F16_KERNEL_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_src,").unwrap();
    writeln!(out, "    .param .u64 p_dst,").unwrap();
    writeln!(out, "    .param .u32 p_numel").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_nt, %r_nb, %r_idx, %r_stride, %r_n, %r_rem;"
    )
    .unwrap();
    writeln!(out, "    .reg .u64 %rd_src, %rd_dst, %rd_off, %rd_addr;").unwrap();
    writeln!(out, "    .reg .f32 %f0;").unwrap();
    writeln!(out, "    .reg .b16 %h0;").unwrap();
    writeln!(out, "    .reg .pred %p0;").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_nt, %ntid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_nb, %nctaid.x;").unwrap();
    writeln!(out, "    mad.lo.u32 %r_idx, %r_bid, %r_nt, %r_tid;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_stride, %r_nb, %r_nt;").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "    ld.param.u64 %rd_src, [p_src];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_dst, [p_dst];").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [p_numel];").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_idx, %r_n;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "LOOP:").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_src, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f0, [%rd_addr];").unwrap();
    writeln!(out, "    cvt.rn.f16.f32 %h0, %f0;").unwrap();
    writeln!(out, "    shr.u64 %rd_off, %rd_off, 1;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_dst, %rd_off;").unwrap();
    writeln!(out, "    st.global.b16 [%rd_addr], %h0;").unwrap();
    writeln!(out, "    sub.u32 %r_rem, %r_n, %r_idx;").unwrap();
    writeln!(out, "    setp.le.u32 %p0, %r_rem, %r_stride;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    add.u32 %r_idx, %r_idx, %r_stride;").unwrap();
    writeln!(out, "    bra LOOP;").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled `F32ToF16Kernel` (`dst_f16[i] = cvt.rn.f16.f32(src_f32[i])`).
#[derive(Debug, Clone)]
pub struct F32ToF16Kernel {
    kernel: PtxKernel,
    target: TargetArch,
    sm_count: u32,
}

impl F32ToF16Kernel {
    /// Compiles and loads the `grad_accum_f32_to_f16` PTX kernel for `target`.
    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_f32_to_f16_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(F32_TO_F16_KERNEL_NAME)?;
        let sm_count = ctx.props().sm_count.max(1) as u32;
        Ok(Self {
            kernel,
            target,
            sm_count,
        })
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, GRAD_ACCUM_THREADS, self.jit_stats(), 0)
    }

    #[inline]
    pub fn target(&self) -> TargetArch {
        self.target
    }

    /// Launches `dst_f16[i] = f16(src_f32[i])` for `i in 0..numel` asynchronously on `stream`.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        src_f32: BufferSlice,
        dst_f16: BufferSlice,
        numel: u32,
    ) -> Result<()> {
        let numel_usize = numel as usize;
        let need_src = numel_usize
            .checked_mul(4)
            .ok_or_else(|| CodegenError::InvalidLaunch("F32ToF16Kernel src byte overflow".into()))?;
        let need_dst = numel_usize
            .checked_mul(2)
            .ok_or_else(|| CodegenError::InvalidLaunch("F32ToF16Kernel dst byte overflow".into()))?;

        if src_f32.len < need_src {
            return Err(CodegenError::InvalidLaunch(format!(
                "F32ToF16Kernel src_f32 too small for numel={numel}: need {need_src} bytes, got {}",
                src_f32.len
            )));
        }
        if dst_f16.len < need_dst {
            return Err(CodegenError::InvalidLaunch(format!(
                "F32ToF16Kernel dst_f16 too small for numel={numel}: need {need_dst} bytes, got {}",
                dst_f16.len
            )));
        }
        if numel == 0 {
            return Ok(());
        }

        let mut p_src = arena.device_ptr(src_f32)?;
        let mut p_dst = arena.device_ptr(dst_f16)?;
        if (p_src & 3) != 0 {
            return Err(CodegenError::InvalidLaunch(format!(
                "F32ToF16Kernel src_f32 device pointer 0x{p_src:x} is not 4-byte aligned"
            )));
        }
        if (p_dst & 1) != 0 {
            return Err(CodegenError::InvalidLaunch(format!(
                "F32ToF16Kernel dst_f16 device pointer 0x{p_dst:x} is not 2-byte aligned"
            )));
        }

        let mut n = numel;
        let mut params: [*mut c_void; 3] = [
            &mut p_src as *mut u64 as *mut c_void,
            &mut p_dst as *mut u64 as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
        ];
        let max_grid = self.sm_count.saturating_mul(32).clamp(1, 65_535);
        let grid_x = numel.div_ceil(GRAD_ACCUM_THREADS).clamp(1, max_grid);
        unsafe {
            self.kernel.launch(
                stream,
                [grid_x, 1, 1],
                [GRAD_ACCUM_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

/// Emits PTX `.version 7.8` for [`F16ToF32ScaleKernel`]
/// (`dst_f32[i] = mul.rn.f32(cvt.f32.f16(src_f16[i]), scale)`) targeting `TargetArch::Sm61` or
/// `TargetArch::Sm52`.
///
/// - Entry name: `grad_accum_f16_to_f32_scale`
/// - Parameters: `(p_src: u64, p_dst: u64, p_numel: u32, p_scale: f32)`
/// - Uses overflow-safe grid-stride loop, `0 B` SMEM, `<= 24` regs, `0` spills, `0 B` stack,
///   and `100%` theoretical occupancy on both `sm_61` and `sm_52`.
pub fn emit_f16_to_f32_scale_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(1408);
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {F16_TO_F32_SCALE_KERNEL_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_src,").unwrap();
    writeln!(out, "    .param .u64 p_dst,").unwrap();
    writeln!(out, "    .param .u32 p_numel,").unwrap();
    writeln!(out, "    .param .f32 p_scale").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_nt, %r_nb, %r_idx, %r_stride, %r_n, %r_rem;"
    )
    .unwrap();
    writeln!(out, "    .reg .u64 %rd_src, %rd_dst, %rd_off, %rd_addr;").unwrap();
    writeln!(out, "    .reg .b16 %h0;").unwrap();
    writeln!(out, "    .reg .f32 %f0, %f_scale;").unwrap();
    writeln!(out, "    .reg .pred %p0;").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_nt, %ntid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_nb, %nctaid.x;").unwrap();
    writeln!(out, "    mad.lo.u32 %r_idx, %r_bid, %r_nt, %r_tid;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_stride, %r_nb, %r_nt;").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "    ld.param.u64 %rd_src, [p_src];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_dst, [p_dst];").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [p_numel];").unwrap();
    writeln!(out, "    ld.param.f32 %f_scale, [p_scale];").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_idx, %r_n;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "LOOP:").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_src, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.b16 %h0, [%rd_addr];").unwrap();
    writeln!(out, "    cvt.f32.f16 %f0, %h0;").unwrap();
    writeln!(out, "    mul.rn.f32 %f0, %f0, %f_scale;").unwrap();
    writeln!(out, "    shl.b64 %rd_off, %rd_off, 1;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_dst, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_addr], %f0;").unwrap();
    writeln!(out, "    sub.u32 %r_rem, %r_n, %r_idx;").unwrap();
    writeln!(out, "    setp.le.u32 %p0, %r_rem, %r_stride;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    add.u32 %r_idx, %r_idx, %r_stride;").unwrap();
    writeln!(out, "    bra LOOP;").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled `F16ToF32ScaleKernel` (`dst_f32[i] = f32(src_f16[i]) * scale`).
#[derive(Debug, Clone)]
pub struct F16ToF32ScaleKernel {
    kernel: PtxKernel,
    target: TargetArch,
    sm_count: u32,
}

impl F16ToF32ScaleKernel {
    /// Compiles and loads the `grad_accum_f16_to_f32_scale` PTX kernel for `target`.
    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_f16_to_f32_scale_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(F16_TO_F32_SCALE_KERNEL_NAME)?;
        let sm_count = ctx.props().sm_count.max(1) as u32;
        Ok(Self {
            kernel,
            target,
            sm_count,
        })
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, GRAD_ACCUM_THREADS, self.jit_stats(), 0)
    }

    #[inline]
    pub fn target(&self) -> TargetArch {
        self.target
    }

    /// Launches `dst_f32[i] = f32(src_f16[i]) * scale` for `i in 0..numel` asynchronously on
    /// `stream`.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        src_f16: BufferSlice,
        dst_f32: BufferSlice,
        numel: u32,
        scale: f32,
    ) -> Result<()> {
        let numel_usize = numel as usize;
        let need_src = numel_usize.checked_mul(2).ok_or_else(|| {
            CodegenError::InvalidLaunch("F16ToF32ScaleKernel src byte overflow".into())
        })?;
        let need_dst = numel_usize.checked_mul(4).ok_or_else(|| {
            CodegenError::InvalidLaunch("F16ToF32ScaleKernel dst byte overflow".into())
        })?;

        if src_f16.len < need_src {
            return Err(CodegenError::InvalidLaunch(format!(
                "F16ToF32ScaleKernel src_f16 too small for numel={numel}: need {need_src} bytes, got {}",
                src_f16.len
            )));
        }
        if dst_f32.len < need_dst {
            return Err(CodegenError::InvalidLaunch(format!(
                "F16ToF32ScaleKernel dst_f32 too small for numel={numel}: need {need_dst} bytes, got {}",
                dst_f32.len
            )));
        }
        if numel == 0 {
            return Ok(());
        }

        let mut p_src = arena.device_ptr(src_f16)?;
        let mut p_dst = arena.device_ptr(dst_f32)?;
        if (p_src & 1) != 0 {
            return Err(CodegenError::InvalidLaunch(format!(
                "F16ToF32ScaleKernel src_f16 device pointer 0x{p_src:x} is not 2-byte aligned"
            )));
        }
        if (p_dst & 3) != 0 {
            return Err(CodegenError::InvalidLaunch(format!(
                "F16ToF32ScaleKernel dst_f32 device pointer 0x{p_dst:x} is not 4-byte aligned"
            )));
        }

        let mut n = numel;
        let mut s = scale;
        let mut params: [*mut c_void; 4] = [
            &mut p_src as *mut u64 as *mut c_void,
            &mut p_dst as *mut u64 as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
            &mut s as *mut f32 as *mut c_void,
        ];
        let max_grid = self.sm_count.saturating_mul(32).clamp(1, 65_535);
        let grid_x = numel.div_ceil(GRAD_ACCUM_THREADS).clamp(1, max_grid);
        unsafe {
            self.kernel.launch(
                stream,
                [grid_x, 1, 1],
                [GRAD_ACCUM_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// Host FP16 Full-Parameter Gradient Accumulator
// ============================================================================

/// Host-resident IEEE-754 FP16 gradient accumulator with exact FP64 global L2 norm and
/// chunked pinned-DMA GPU staging (`0 B` persistent `R1_grad` VRAM).
#[derive(Debug)]
pub struct HostFp16GradAccum {
    params: Vec<Vec<u16>>,
    total_host_bytes: usize,
    staging_bytes: usize,
    microbatch_count: usize,
    pinned: PinnedBuffer,
    pinned_ready: GpuEvent,
    pinned_in_flight: bool,
    f32_to_f16_kernel: F32ToF16Kernel,
    f16_to_f32_scale_kernel: F16ToF32ScaleKernel,
}

impl HostFp16GradAccum {
    /// Creates a zero-initialized [`HostFp16GradAccum`] for `param_numels`.
    ///
    /// Computes exact host bytes (`sum(numel) * 2 + staging_bytes`) up front and fails fast
    /// with [`CodegenError::InvalidConfig`] if it exceeds `max_host_bytes`, before allocating
    /// any host buffers or pinned staging memory.
    pub fn new(
        ctx: &DeviceContext,
        target: TargetArch,
        param_numels: &[usize],
        max_host_bytes: Option<usize>,
    ) -> Result<Self> {
        let mut params_bytes = 0usize;
        let mut max_param_numel = 0usize;
        for (pid, &numel) in param_numels.iter().enumerate() {
            let p_bytes = numel.checked_mul(2).ok_or_else(|| {
                CodegenError::InvalidConfig(format!(
                    "HostFp16GradAccum param {pid} byte size overflow (numel={numel})"
                ))
            })?;
            params_bytes = params_bytes.checked_add(p_bytes).ok_or_else(|| {
                CodegenError::InvalidConfig("HostFp16GradAccum total params_bytes overflow".into())
            })?;
            if numel > max_param_numel {
                max_param_numel = numel;
            }
        }

        let staging_bytes = grad_accum_staging_bytes(max_param_numel);
        let total_host_bytes = params_bytes.checked_add(staging_bytes).ok_or_else(|| {
            CodegenError::InvalidConfig("HostFp16GradAccum total_host_bytes overflow".into())
        })?;

        if let Some(cap) = max_host_bytes {
            if total_host_bytes > cap {
                return Err(CodegenError::InvalidConfig(format!(
                    "HostFp16GradAccum host RAM requirement ({total_host_bytes} bytes = {params_bytes} grads + {staging_bytes} staging) exceeds max_host_bytes cap ({cap} bytes)"
                )));
            }
        }

        let f32_to_f16_kernel = F32ToF16Kernel::compile(ctx, target)?;
        let f16_to_f32_scale_kernel = F16ToF32ScaleKernel::compile(ctx, target)?;
        let pinned_ready = ctx.create_event()?;
        let pinned = PinnedBuffer::new(ctx, staging_bytes)?;

        let mut params = Vec::with_capacity(param_numels.len());
        for &numel in param_numels {
            params.push(vec![0u16; numel]);
        }

        Ok(Self {
            params,
            total_host_bytes,
            staging_bytes,
            microbatch_count: 0,
            pinned,
            pinned_ready,
            pinned_in_flight: false,
            f32_to_f16_kernel,
            f16_to_f32_scale_kernel,
        })
    }

    /// Exact total host bytes owned by this accumulator (`sum(param_numel) * 2 + staging_bytes`).
    #[inline]
    pub fn total_host_bytes(&self) -> usize {
        self.total_host_bytes
    }

    /// Reusable pinned host DMA staging buffer size in bytes.
    #[inline]
    pub fn staging_bytes(&self) -> usize {
        self.staging_bytes
    }

    /// Number of parameter gradient buffers managed by this accumulator.
    #[inline]
    pub fn num_params(&self) -> usize {
        self.params.len()
    }

    /// Element count of `param_id`, or `None` if out of bounds.
    #[inline]
    pub fn param_numel(&self, param_id: usize) -> Option<usize> {
        self.params.get(param_id).map(Vec::len)
    }

    /// Read-only view of the raw IEEE-754 FP16 bits accumulated for `param_id`.
    #[inline]
    pub fn param_f16_bits(&self, param_id: usize) -> Option<&[u16]> {
        self.params.get(param_id).map(Vec::as_slice)
    }

    /// Number of microbatches accumulated since construction or the last [`Self::zero_grads`].
    #[inline]
    pub fn microbatch_count(&self) -> usize {
        self.microbatch_count
    }

    /// Increments the accumulated microbatch counter by `1`.
    #[inline]
    pub fn increment_microbatches(&mut self) {
        self.microbatch_count += 1;
    }

    /// Zeroes all host FP16 gradient buffers in-place without reallocating and resets
    /// `microbatch_count` to `0`.
    pub fn zero_grads(&mut self) {
        for p in &mut self.params {
            p.fill(0);
        }
        self.microbatch_count = 0;
    }

    /// Returns the compiled [`F32ToF16Kernel`].
    #[inline]
    pub fn f32_to_f16_kernel(&self) -> &F32ToF16Kernel {
        &self.f32_to_f16_kernel
    }

    /// Returns the compiled [`F16ToF32ScaleKernel`].
    #[inline]
    pub fn f16_to_f32_scale_kernel(&self) -> &F16ToF32ScaleKernel {
        &self.f16_to_f32_scale_kernel
    }

    /// Returns `(kernel_name, jit_stats, occupancy, smem_bytes)` for both compiled helper kernels.
    pub fn kernel_jit_stats(&self) -> [(&'static str, &JitStats, Option<OccupancyInfo>, u32); 2] {
        [
            (
                F32_TO_F16_KERNEL_NAME,
                self.f32_to_f16_kernel.jit_stats(),
                self.f32_to_f16_kernel.occupancy(),
                0,
            ),
            (
                F16_TO_F32_SCALE_KERNEL_NAME,
                self.f16_to_f32_scale_kernel.jit_stats(),
                self.f16_to_f32_scale_kernel.occupancy(),
                0,
            ),
        ]
    }

    #[inline]
    fn sync_pinned_if_in_flight(&mut self) -> Result<()> {
        if self.pinned_in_flight {
            self.pinned_ready.synchronize()?;
            self.pinned_in_flight = false;
        }
        Ok(())
    }

    fn validate_slice_range(
        &self,
        op_name: &str,
        param_id: usize,
        elem_offset: usize,
        count: usize,
    ) -> Result<()> {
        let param = self.params.get(param_id).ok_or_else(|| {
            CodegenError::InvalidLaunch(format!(
                "{op_name}: param_id {param_id} out of bounds (num_params={})",
                self.params.len()
            ))
        })?;
        let end = elem_offset.checked_add(count).ok_or_else(|| {
            CodegenError::InvalidLaunch(format!(
                "{op_name}: elem_offset ({elem_offset}) + count ({count}) overflow"
            ))
        })?;
        if end > param.len() {
            return Err(CodegenError::InvalidLaunch(format!(
                "{op_name}: slice [{elem_offset}..{end}) exceeds param {param_id} len ({})",
                param.len()
            )));
        }
        Ok(())
    }

    /// Downcasts `grad_f32[0..count]` to FP16 in `f16_scratch`, streams it D2H in chunks via
    /// the reusable pinned staging buffer, and accumulates into
    /// `self.params[param_id][elem_offset .. elem_offset + count]` in FP32 with finite clamping
    /// to `[-65504.0, 65504.0]`.
    #[allow(clippy::too_many_arguments)]
    pub fn accumulate_gpu_f32_slice(
        &mut self,
        arena: &VramArena,
        stream: &GpuStream,
        param_id: usize,
        elem_offset: usize,
        count: usize,
        grad_f32: BufferSlice,
        f16_scratch: BufferSlice,
    ) -> Result<()> {
        self.validate_slice_range("accumulate_gpu_f32_slice", param_id, elem_offset, count)?;

        let need_grad_bytes = count.checked_mul(4).ok_or_else(|| {
            CodegenError::InvalidLaunch("accumulate_gpu_f32_slice grad_f32 byte overflow".into())
        })?;
        if grad_f32.len < need_grad_bytes {
            return Err(CodegenError::InvalidLaunch(format!(
                "accumulate_gpu_f32_slice grad_f32 too small for count={count}: need {need_grad_bytes} bytes, got {}",
                grad_f32.len
            )));
        }
        if count == 0 {
            return Ok(());
        }

        let staging_cap_u16 = self.pinned.capacity() / 2;
        let scratch_cap_u16 = f16_scratch.len / 2;
        let chunk_elems = staging_cap_u16.min(scratch_cap_u16).min(u32::MAX as usize);
        if chunk_elems == 0 {
            return Err(CodegenError::InvalidLaunch(format!(
                "accumulate_gpu_f32_slice requires >= 2 bytes of pinned staging ({}) and f16_scratch ({})",
                self.pinned.capacity(),
                f16_scratch.len
            )));
        }

        // Validate arena bounds and alignment before issuing any GPU work.
        let grad_ptr = arena.device_ptr(grad_f32)?;
        let scratch_ptr = arena.device_ptr(f16_scratch)?;
        if (grad_ptr & 3) != 0 {
            return Err(CodegenError::InvalidLaunch(format!(
                "accumulate_gpu_f32_slice grad_f32 device pointer 0x{grad_ptr:x} is not 4-byte aligned"
            )));
        }
        if (scratch_ptr & 1) != 0 {
            return Err(CodegenError::InvalidLaunch(format!(
                "accumulate_gpu_f32_slice f16_scratch device pointer 0x{scratch_ptr:x} is not 2-byte aligned"
            )));
        }

        // Ensure any prior async H2D from `self.pinned` has finished before overwriting it.
        self.sync_pinned_if_in_flight()?;

        let mut off = 0usize;
        while off < count {
            let n = (count - off).min(chunk_elems);
            let f16_bytes = n * 2;
            let src_chunk = grad_f32.subslice(off * 4, n * 4)?;
            let f16_chunk = f16_scratch.subslice(0, f16_bytes)?;

            // 1. GPU downcast FP32 -> FP16 into scratch.
            self.f32_to_f16_kernel
                .launch(arena, stream, src_chunk, f16_chunk, n as u32)?;

            // 2. D2H into reusable pinned host buffer and synchronize stream before CPU read.
            self.pinned.set_len(f16_bytes)?;
            // SAFETY: `self.pinned` remains exclusively owned by `self` and is not read until
            // `stream.synchronize()` completes immediately below.
            unsafe {
                arena.copy_dtoh_pinned_async(&mut self.pinned, f16_chunk, stream)?;
            }
            stream.synchronize()?;

            // 3. Accumulate into host FP16 state in FP32 with finite [-65504, 65504] clamping.
            let dst = &mut self.params[param_id][elem_offset + off..elem_offset + off + n];
            accumulate_f16_le_bytes_into(dst, self.pinned.as_slice());

            off += n;
        }

        Ok(())
    }

    /// Computes the exact FP64 global L2 norm `sqrt(sum_all_params (f16_to_f32(g) as f64)^2)`
    /// across all accumulated parameter gradients.
    pub fn global_l2_norm(&self) -> f64 {
        global_l2_norm_f16_params(&self.params)
    }

    /// Streams `self.params[param_id][elem_offset .. elem_offset + count]` in chunks through
    /// `self.pinned` -> H2D `f16_scratch` -> [`F16ToF32ScaleKernel`] (`* scale`) -> `dst_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_scaled_to_gpu_f32(
        &mut self,
        arena: &VramArena,
        stream: &GpuStream,
        param_id: usize,
        elem_offset: usize,
        count: usize,
        scale: f32,
        dst_f32: BufferSlice,
        f16_scratch: BufferSlice,
    ) -> Result<()> {
        self.validate_slice_range("upload_scaled_to_gpu_f32", param_id, elem_offset, count)?;

        let need_dst_bytes = count.checked_mul(4).ok_or_else(|| {
            CodegenError::InvalidLaunch("upload_scaled_to_gpu_f32 dst_f32 byte overflow".into())
        })?;
        if dst_f32.len < need_dst_bytes {
            return Err(CodegenError::InvalidLaunch(format!(
                "upload_scaled_to_gpu_f32 dst_f32 too small for count={count}: need {need_dst_bytes} bytes, got {}",
                dst_f32.len
            )));
        }
        if count == 0 {
            return Ok(());
        }

        let staging_cap_u16 = self.pinned.capacity() / 2;
        let scratch_cap_u16 = f16_scratch.len / 2;
        let chunk_elems = staging_cap_u16.min(scratch_cap_u16).min(u32::MAX as usize);
        if chunk_elems == 0 {
            return Err(CodegenError::InvalidLaunch(format!(
                "upload_scaled_to_gpu_f32 requires >= 2 bytes of pinned staging ({}) and f16_scratch ({})",
                self.pinned.capacity(),
                f16_scratch.len
            )));
        }

        // Validate arena bounds and alignment before issuing any GPU work.
        let dst_ptr = arena.device_ptr(dst_f32)?;
        let scratch_ptr = arena.device_ptr(f16_scratch)?;
        if (dst_ptr & 3) != 0 {
            return Err(CodegenError::InvalidLaunch(format!(
                "upload_scaled_to_gpu_f32 dst_f32 device pointer 0x{dst_ptr:x} is not 4-byte aligned"
            )));
        }
        if (scratch_ptr & 1) != 0 {
            return Err(CodegenError::InvalidLaunch(format!(
                "upload_scaled_to_gpu_f32 f16_scratch device pointer 0x{scratch_ptr:x} is not 2-byte aligned"
            )));
        }

        let mut off = 0usize;
        while off < count {
            let n = (count - off).min(chunk_elems);
            let f16_bytes = n * 2;
            let f16_chunk = f16_scratch.subslice(0, f16_bytes)?;
            let dst_chunk = dst_f32.subslice(off * 4, n * 4)?;

            // Wait for any previous H2D reading `self.pinned` before refilling it.
            self.sync_pinned_if_in_flight()?;

            self.pinned.set_len(f16_bytes)?;
            {
                let src_u16 = &self.params[param_id][elem_offset + off..elem_offset + off + n];
                #[cfg(target_endian = "little")]
                {
                    // SAFETY: `u16` has no padding and on little-endian hosts matches LE bytes.
                    let src_bytes =
                        unsafe { std::slice::from_raw_parts(src_u16.as_ptr() as *const u8, f16_bytes) };
                    self.pinned.as_mut_slice().copy_from_slice(src_bytes);
                }
                #[cfg(not(target_endian = "little"))]
                {
                    let (pairs, rem) = self.pinned.as_mut_slice().as_chunks_mut::<2>();
                    debug_assert!(rem.is_empty());
                    for (pair, &bits) in pairs.iter_mut().zip(src_u16.iter()) {
                        *pair = bits.to_le_bytes();
                    }
                }
            }

            // SAFETY: `self.pinned` is not mutated or dropped until `self.pinned_ready` (recorded
            // immediately after this H2D transfer) is synchronized in the next iteration, next
            // accumulation call, or `Drop`.
            unsafe {
                arena.copy_htod_pinned_async(f16_chunk, &self.pinned, stream)?;
            }
            if let Err(err) = self.pinned_ready.record(stream) {
                let _ = stream.synchronize();
                return Err(err.into());
            }
            self.pinned_in_flight = true;

            self.f16_to_f32_scale_kernel
                .launch(arena, stream, f16_chunk, dst_chunk, n as u32, scale)?;

            off += n;
        }

        Ok(())
    }
}

impl Drop for HostFp16GradAccum {
    fn drop(&mut self) {
        if self.pinned_in_flight {
            let _ = self.pinned_ready.synchronize();
            self.pinned_in_flight = false;
        }
    }
}

// ============================================================================
// Pure-CPU Unit Tests (No CUDA Calls)
// ============================================================================

#[cfg(test)]
pub mod cpu_tests {
    use super::*;

    #[test]
    fn f16_exhaustive_decode_parity_and_clamped_roundtrip() {
        // 1. Exhaustive bit-for-bit parity against `xla_cpu_ref::f16_to_f32` for all 65,536 u16s.
        for bits in 0u16..=u16::MAX {
            let ours = f16_bits_to_f32(bits);
            let reference = xla_cpu_ref::f16_to_f32(bits);
            assert_eq!(
                ours.to_bits(),
                reference.to_bits(),
                "f16_bits_to_f32 mismatch at 0x{bits:04X}: ours={ours} (0x{:08X}) ref={reference} (0x{:08X})",
                ours.to_bits(),
                reference.to_bits()
            );

            // 2. Every finite binary16 value round-trips losslessly through `f32_to_f16_bits_clamped`.
            let exp = (bits >> 10) & 0x1F;
            if exp < 0x1F {
                assert_eq!(
                    f32_to_f16_bits_clamped(ours),
                    bits,
                    "finite roundtrip mismatch at 0x{bits:04X} (f32={ours})"
                );
            }
        }

        // 3. Finite clamping at and beyond ±65504.0 (never overflows to ±Inf).
        assert_eq!(f32_to_f16_bits_clamped(65_504.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits_clamped(65_519.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits_clamped(65_520.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits_clamped(100_000.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits_clamped(f32::MAX), 0x7BFF);
        assert_eq!(f32_to_f16_bits_clamped(f32::INFINITY), 0x7BFF);

        assert_eq!(f32_to_f16_bits_clamped(-65_504.0), 0xFBFF);
        assert_eq!(f32_to_f16_bits_clamped(-65_519.0), 0xFBFF);
        assert_eq!(f32_to_f16_bits_clamped(-65_520.0), 0xFBFF);
        assert_eq!(f32_to_f16_bits_clamped(-100_000.0), 0xFBFF);
        assert_eq!(f32_to_f16_bits_clamped(f32::MIN), 0xFBFF);
        assert_eq!(f32_to_f16_bits_clamped(f32::NEG_INFINITY), 0xFBFF);

        // 4. Ties-to-even, signed zeros, subnormals, and NaN preservation.
        let ulp = 2.0_f32.powi(-10);
        assert_eq!(f32_to_f16_bits_clamped(1.0 + 0.5 * ulp), 0x3C00);
        assert_eq!(f32_to_f16_bits_clamped(1.0 + 1.5 * ulp), 0x3C02);
        assert_eq!(f32_to_f16_bits_clamped(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits_clamped(-0.0), 0x8000);
        assert!(f16_bits_to_f32(0x8000).is_sign_negative());
        assert_eq!(f32_to_f16_bits_clamped(2.0_f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_f16_bits_clamped(2.0_f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16_bits_clamped(2.0_f32.powi(-25) * 1.001), 0x0001);
        assert_eq!(
            f32_to_f16_bits_clamped(2.0_f32.powi(-14) - 2.0_f32.powi(-26)),
            0x0400
        );
        assert!(f16_bits_to_f32(f32_to_f16_bits_clamped(f32::NAN)).is_nan());
    }

    #[test]
    fn host_byte_budget_and_staging_helpers() {
        assert_eq!(grad_accum_staging_bytes(0), 0);
        assert_eq!(grad_accum_staging_bytes(1), 2);
        assert_eq!(grad_accum_staging_bytes(1024), 2048);
        assert_eq!(
            grad_accum_staging_bytes(GRAD_ACCUM_MAX_STAGING_BYTES / 2),
            GRAD_ACCUM_MAX_STAGING_BYTES
        );
        assert_eq!(
            grad_accum_staging_bytes(GRAD_ACCUM_MAX_STAGING_BYTES),
            GRAD_ACCUM_MAX_STAGING_BYTES
        );

        assert_eq!(grad_accum_host_bytes(&[]), 0);
        assert_eq!(grad_accum_host_bytes(&[0, 0]), 0);
        assert_eq!(grad_accum_host_bytes(&[100, 250]), (100 + 250) * 2 + 250 * 2);

        // 3B-parameter model (~3.0e9 elems, largest param 500M elems):
        // 6,000,000,000 B params + 64 MiB staging (capped).
        let numels_3b = [500_000_000usize, 1_500_000_000, 1_000_000_000];
        assert_eq!(
            grad_accum_host_bytes(&numels_3b),
            3_000_000_000usize * 2 + GRAD_ACCUM_MAX_STAGING_BYTES
        );
    }

    #[test]
    fn cpu_multi_step_accumulation_clamping_and_exact_l2_norm() {
        // Multi-parameter, odd lengths including > BLOCK_ELEMS (4096) to exercise blocked L2 norm.
        let mut params = vec![vec![0u16; 5], vec![0u16; 4103], vec![0u16; 0]];

        // Step 1..=4 deterministic microbatch accumulation into param 0 (exact dyadic floats).
        let step_vals = [
            [0.5_f32, -1.25, 0.25, 30_000.0, -40_000.0],
            [0.5_f32, -0.75, 0.75, 30_000.0, -40_000.0],
            [1.0_f32, 0.5, -0.5, 30_000.0, -40_000.0],
            [1.0_f32, -0.5, 0.5, 10_000.0, -10_000.0],
        ];
        for step in &step_vals {
            let incoming: Vec<u16> = step.iter().map(|&x| f32_to_f16_bits_clamped(x)).collect();
            let incoming_bytes: Vec<u8> = incoming
                .iter()
                .flat_map(|bits| bits.to_le_bytes())
                .collect();
            accumulate_f16_le_bytes_into(&mut params[0], &incoming_bytes);
        }

        // Exact results for non-saturating lanes and clamped finite saturation for large lanes.
        assert_eq!(f16_bits_to_f32(params[0][0]), 3.0);
        assert_eq!(f16_bits_to_f32(params[0][1]), -2.0);
        assert_eq!(f16_bits_to_f32(params[0][2]), 1.0);
        assert_eq!(params[0][3], 0x7BFF); // Clamped to +65504.0, NOT +Inf
        assert_eq!(params[0][4], 0xFBFF); // Clamped to -65504.0, NOT -Inf

        // Also test incoming +Inf (e.g., overflowing GPU f32->f16) is clamped cleanly to finite.
        let mut inf_test = vec![f32_to_f16_bits_clamped(1.0), f32_to_f16_bits_clamped(-1.0)];
        accumulate_f16_bits_slice(&mut inf_test, &[0x7C00, 0xFC00]).unwrap();
        assert_eq!(inf_test, vec![0x7BFF, 0xFBFF]);
        assert!(accumulate_f16_bits_slice(&mut inf_test, &[0x0000]).is_err());

        // Populate param 1 across 3 microbatches with a mix of positive, negative, zero, subnormal.
        for mb in 0..3usize {
            let inc: Vec<u16> = (0..params[1].len())
                .map(|i| {
                    if i % 7 == 0 {
                        0x0000
                    } else if i % 11 == 0 {
                        0x0001 // smallest positive subnormal 2^-24
                    } else {
                        let v = (((i * 31 + mb * 17) % 65) as f32 - 32.0) * 0.0625;
                        f32_to_f16_bits_clamped(v)
                    }
                })
                .collect();
            accumulate_f16_bits_slice(&mut params[1], &inc).unwrap();
        }

        // Independent exact FP64 reference L2 norm.
        let mut ref_sq = 0.0_f64;
        for p in &params {
            for &h in p {
                let v = f64::from(f16_bits_to_f32(h));
                ref_sq += v * v;
            }
        }
        let ref_norm = ref_sq.sqrt();
        let got_norm = global_l2_norm_f16_params(&params);
        let rel_err = (got_norm - ref_norm).abs() / ref_norm.max(1e-30);
        assert!(
            rel_err < 1e-14,
            "global L2 norm mismatch: got={got_norm}, ref={ref_norm}, rel_err={rel_err}"
        );

        // Edge cases: empty / all-zero norm == 0.0, NaN propagates as NaN.
        assert_eq!(global_l2_norm_f16_params(&[]), 0.0);
        assert_eq!(global_l2_norm_f16_params(&[vec![0u16; 128]]), 0.0);
        assert!(global_l2_norm_f16_params(&[vec![0x3C00, 0x7E00]]).is_nan());
    }

    #[test]
    fn ptx_emission_sm61_and_sm52_structure() {
        for target in [TargetArch::Sm61, TargetArch::Sm52] {
            let ptx_down = emit_f32_to_f16_ptx(target);
            assert!(ptx_down.contains(".version 7.8"));
            assert!(ptx_down.contains(&format!(".target {}", target.ptx_target())));
            assert!(ptx_down.contains(".address_size 64"));
            assert!(ptx_down.contains(&format!(".visible .entry {F32_TO_F16_KERNEL_NAME}(")));
            assert!(ptx_down.contains(".param .u64 p_src,"));
            assert!(ptx_down.contains(".param .u64 p_dst,"));
            assert!(ptx_down.contains(".param .u32 p_numel"));
            assert!(ptx_down.contains("ld.global.nc.f32 %f0, [%rd_addr];"));
            assert!(ptx_down.contains("cvt.rn.f16.f32 %h0, %f0;"));
            assert!(ptx_down.contains("st.global.b16 [%rd_addr], %h0;"));
            assert_eq!(
                ptx_down.matches('{').count(),
                ptx_down.matches('}').count(),
                "unbalanced braces in f32_to_f16 PTX for {target}"
            );

            let ptx_up = emit_f16_to_f32_scale_ptx(target);
            assert!(ptx_up.contains(".version 7.8"));
            assert!(ptx_up.contains(&format!(".target {}", target.ptx_target())));
            assert!(ptx_up.contains(".address_size 64"));
            assert!(ptx_up.contains(&format!(".visible .entry {F16_TO_F32_SCALE_KERNEL_NAME}(")));
            assert!(ptx_up.contains(".param .u64 p_src,"));
            assert!(ptx_up.contains(".param .u64 p_dst,"));
            assert!(ptx_up.contains(".param .u32 p_numel,"));
            assert!(ptx_up.contains(".param .f32 p_scale"));
            assert!(ptx_up.contains("ld.global.nc.b16 %h0, [%rd_addr];"));
            assert!(ptx_up.contains("cvt.f32.f16 %f0, %h0;"));
            assert!(ptx_up.contains("mul.rn.f32 %f0, %f0, %f_scale;"));
            assert!(ptx_up.contains("st.global.f32 [%rd_addr], %f0;"));
            assert_eq!(
                ptx_up.matches('{').count(),
                ptx_up.matches('}').count(),
                "unbalanced braces in f16_to_f32_scale PTX for {target}"
            );
        }
    }
}
