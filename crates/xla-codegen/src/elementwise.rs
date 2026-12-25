//! Fused elementwise PTX kernel generator (`ElementwiseKernel`) plus planar `Q4Block`
//! quantization (`Q4QuantizeKernel`) and dequantization (`Q4DequantizeKernel`) kernels.
//!
//! Features:
//! - Grid-stride loops (`256` threads/block), targeting `<= 48` registers, `0` local spills,
//!   `0` stack, `0` SMEM (`75-100%` occupancy on `sm_61` / `sm_52`).
//! - Vectorized `v4` fast path (`ld.global.v4.f32`, `ld.global.v2.u32` F16, `ld.global.s32` I8,
//!   `st.global.v4.f32`, packed `v2.u32` F16 & `u32` I8 stores) with hoisted scalar broadcasts,
//!   last-dim aligned broadcasts, and branch-free scalar tail for `numel % 4 != 0`.
//! - General strided/permuted/sliced/broadcast path handling arbitrary ranks & views.
//! - Bit-exact `Q4Block` quantization/dequantization matching `xla_ir::q4_layout` and
//!   `xla_cpu_ref::q4`.

use std::ffi::c_void;
use std::fmt::Write;

use xla_ir::{q4_layout, DType, TensorMeta};
use xla_runtime::{BufferSlice, DeviceContext, GpuStream, JitStats, PtxKernel, PtxModule, VramArena};

use crate::arch::{occupancy_from_jit_stats, OccupancyInfo, TargetArch};
use crate::error::{CodegenError, Result};
use crate::fusion::{
    ExternalInput, FusedElementwiseStage, OutputEpilogue, Q4DequantizeStage, Q4QuantizeStage,
    ScalarOp,
};

/// Threads per block for elementwise and Q4 kernels.
pub const ELEMENTWISE_THREADS: u32 = 256;

// ============================================================================
// Shared PTX emission helpers (reused by reduction.rs)
// ============================================================================

/// Exact IEEE-754 hex float literal for PTX (`0fXXXXXXXX`).
#[inline]
pub(crate) fn f32_hex(v: f32) -> String {
    format!("0f{:08X}", v.to_bits())
}

/// Byte width of fixed-size dtypes (`F32`=4, `F16`=2, `I8`=1).
#[inline]
pub(crate) fn fixed_elem_bytes(dt: DType) -> usize {
    match dt {
        DType::F32 => 4,
        DType::F16 => 2,
        DType::I8 => 1,
        DType::Q4Block { .. } => unreachable!("Q4Block has no fixed scalar element size"),
    }
}

/// Returns `true` if `meta` addresses a single scalar repeated everywhere (all strides 0 for
/// dims > 1).
pub(crate) fn is_scalar_broadcast(meta: &TensorMeta) -> bool {
    meta.shape
        .iter()
        .zip(meta.strides.iter())
        .all(|(&d, &s)| d <= 1 || s == 0)
}

/// Emit `dst_addr = base_ptr + elem_idx * elem_bytes` using 64-bit byte addressing.
pub(crate) fn emit_byte_addr_from_u32(
    out: &mut String,
    base_ptr: &str,
    elem_idx_u32: &str,
    elem_bytes: usize,
    dst_u64: &str,
) {
    match elem_bytes {
        1 => {
            writeln!(out, "    cvt.u64.u32 {dst_u64}, {elem_idx_u32};").unwrap();
            writeln!(out, "    add.u64 {dst_u64}, {base_ptr}, {dst_u64};").unwrap();
        }
        2 => {
            writeln!(out, "    mul.wide.u32 {dst_u64}, {elem_idx_u32}, 2;").unwrap();
            writeln!(out, "    add.u64 {dst_u64}, {base_ptr}, {dst_u64};").unwrap();
        }
        4 => {
            writeln!(out, "    mul.wide.u32 {dst_u64}, {elem_idx_u32}, 4;").unwrap();
            writeln!(out, "    add.u64 {dst_u64}, {base_ptr}, {dst_u64};").unwrap();
        }
        _ => unreachable!(),
    }
}

/// Emit a single scalar load of `dtype` from `[addr_reg]` into FP32 `dst_f32`.
pub(crate) fn emit_load_scalar_f32(
    out: &mut String,
    dtype: DType,
    addr_reg: &str,
    dst_f32: &str,
    tmp_h: &str,
    tmp_s: &str,
) {
    match dtype {
        DType::F32 => {
            writeln!(out, "    ld.global.f32 {dst_f32}, [{addr_reg}];").unwrap();
        }
        DType::F16 => {
            writeln!(out, "    ld.global.b16 {tmp_h}, [{addr_reg}];").unwrap();
            writeln!(out, "    cvt.f32.f16 {dst_f32}, {tmp_h};").unwrap();
        }
        DType::I8 => {
            writeln!(out, "    ld.global.s8 {tmp_s}, [{addr_reg}];").unwrap();
            writeln!(out, "    cvt.rn.f32.s32 {dst_f32}, {tmp_s};").unwrap();
        }
        DType::Q4Block { .. } => unreachable!(),
    }
}

/// Emit a 4-wide vectorized load of `dtype` from 16B/8B/4B-aligned `[addr_reg]` into 4 FP32 regs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_load_v4_f32(
    out: &mut String,
    dtype: DType,
    addr_reg: &str,
    dsts: [&str; 4],
    tmp_u0: &str,
    tmp_u1: &str,
    tmp_h0: &str,
    tmp_h1: &str,
    tmp_s0: &str,
    tmp_s1: &str,
) {
    match dtype {
        DType::F32 => {
            writeln!(
                out,
                "    ld.global.v4.f32 {{{}, {}, {}, {}}}, [{addr_reg}];",
                dsts[0], dsts[1], dsts[2], dsts[3]
            )
            .unwrap();
        }
        DType::F16 => {
            writeln!(out, "    ld.global.v2.u32 {{{tmp_u0}, {tmp_u1}}}, [{addr_reg}];").unwrap();
            writeln!(out, "    mov.b32 {{{tmp_h0}, {tmp_h1}}}, {tmp_u0};").unwrap();
            writeln!(out, "    cvt.f32.f16 {}, {tmp_h0};", dsts[0]).unwrap();
            writeln!(out, "    cvt.f32.f16 {}, {tmp_h1};", dsts[1]).unwrap();
            writeln!(out, "    mov.b32 {{{tmp_h0}, {tmp_h1}}}, {tmp_u1};").unwrap();
            writeln!(out, "    cvt.f32.f16 {}, {tmp_h0};", dsts[2]).unwrap();
            writeln!(out, "    cvt.f32.f16 {}, {tmp_h1};", dsts[3]).unwrap();
        }
        DType::I8 => {
            writeln!(out, "    ld.global.s32 {tmp_s0}, [{addr_reg}];").unwrap();
            writeln!(out, "    bfe.s32 {tmp_s1}, {tmp_s0}, 0, 8;").unwrap();
            writeln!(out, "    cvt.rn.f32.s32 {}, {tmp_s1};", dsts[0]).unwrap();
            writeln!(out, "    bfe.s32 {tmp_s1}, {tmp_s0}, 8, 8;").unwrap();
            writeln!(out, "    cvt.rn.f32.s32 {}, {tmp_s1};", dsts[1]).unwrap();
            writeln!(out, "    bfe.s32 {tmp_s1}, {tmp_s0}, 16, 8;").unwrap();
            writeln!(out, "    cvt.rn.f32.s32 {}, {tmp_s1};", dsts[2]).unwrap();
            writeln!(out, "    bfe.s32 {tmp_s1}, {tmp_s0}, 24, 8;").unwrap();
            writeln!(out, "    cvt.rn.f32.s32 {}, {tmp_s1};", dsts[3]).unwrap();
        }
        DType::Q4Block { .. } => unreachable!(),
    }
}

/// Emit round-half-away-from-zero `(val / scale).round().clamp(-128.0, 127.0) as s32` matching
/// `xla_cpu_ref::eval` bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_round_i8_s32(
    out: &mut String,
    val_f32: &str,
    scale: f32,
    dst_s32: &str,
    f0: &str,
    f1: &str,
    f2: &str,
    p0: &str,
) {
    if scale != 1.0 {
        writeln!(out, "    div.rn.f32 {f2}, {val_f32}, {};", f32_hex(scale)).unwrap();
    } else {
        writeln!(out, "    mov.f32 {f2}, {val_f32};").unwrap();
    }
    writeln!(out, "    cvt.rzi.f32.f32 {f0}, {f2};").unwrap();
    writeln!(out, "    sub.rn.f32 {f1}, {f2}, {f0};").unwrap();
    writeln!(out, "    abs.f32 {f1}, {f1};").unwrap();
    writeln!(out, "    setp.ge.f32 {p0}, {f1}, 0f3F000000;").unwrap();
    writeln!(out, "    copysign.f32 {f1}, {f2}, 0f3F800000;").unwrap();
    writeln!(out, "    selp.f32 {f1}, {f1}, 0f00000000, {p0};").unwrap();
    writeln!(out, "    add.rn.f32 {f0}, {f0}, {f1};").unwrap();
    writeln!(out, "    min.f32 {f0}, {f0}, 0f42FE0000;").unwrap();
    writeln!(out, "    max.f32 {f0}, {f0}, 0fC3000000;").unwrap();
    writeln!(out, "    cvt.rni.s32.f32 {dst_s32}, {f0};").unwrap();
}

/// Emit scalar store applying [`OutputEpilogue`] to `val_f32` at `[addr_reg]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_store_epilogue_scalar(
    out: &mut String,
    epilogue: OutputEpilogue,
    val_f32: &str,
    addr_reg: &str,
    f0: &str,
    f1: &str,
    f2: &str,
    h0: &str,
    s0: &str,
    p0: &str,
) {
    match epilogue.output_dtype() {
        DType::F32 => {
            writeln!(out, "    st.global.f32 [{addr_reg}], {val_f32};").unwrap();
        }
        DType::F16 => {
            writeln!(out, "    cvt.rn.f16.f32 {h0}, {val_f32};").unwrap();
            writeln!(out, "    st.global.b16 [{addr_reg}], {h0};").unwrap();
        }
        DType::I8 => {
            let scale = epilogue.i8_scale().unwrap_or(1.0);
            emit_round_i8_s32(out, val_f32, scale, s0, f0, f1, f2, p0);
            writeln!(out, "    st.global.s8 [{addr_reg}], {s0};").unwrap();
        }
        DType::Q4Block { .. } => unreachable!(),
    }
}

/// Emit packed 4-element store applying [`OutputEpilogue`] to `vals[0..4]` at aligned `[addr_reg]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_store_epilogue_v4(
    out: &mut String,
    epilogue: OutputEpilogue,
    vals: [&str; 4],
    addr_reg: &str,
    f0: &str,
    f1: &str,
    f2: &str,
    h0: &str,
    h1: &str,
    u0: &str,
    u1: &str,
    s0: &str,
    p0: &str,
) {
    match epilogue.output_dtype() {
        DType::F32 => {
            writeln!(
                out,
                "    st.global.v4.f32 [{addr_reg}], {{{}, {}, {}, {}}};",
                vals[0], vals[1], vals[2], vals[3]
            )
            .unwrap();
        }
        DType::F16 => {
            writeln!(out, "    cvt.rn.f16.f32 {h0}, {};", vals[0]).unwrap();
            writeln!(out, "    cvt.rn.f16.f32 {h1}, {};", vals[1]).unwrap();
            writeln!(out, "    mov.b32 {u0}, {{{h0}, {h1}}};").unwrap();
            writeln!(out, "    cvt.rn.f16.f32 {h0}, {};", vals[2]).unwrap();
            writeln!(out, "    cvt.rn.f16.f32 {h1}, {};", vals[3]).unwrap();
            writeln!(out, "    mov.b32 {u1}, {{{h0}, {h1}}};").unwrap();
            writeln!(out, "    st.global.v2.u32 [{addr_reg}], {{{u0}, {u1}}};").unwrap();
        }
        DType::I8 => {
            let scale = epilogue.i8_scale().unwrap_or(1.0);
            emit_round_i8_s32(out, vals[0], scale, s0, f0, f1, f2, p0);
            writeln!(out, "    and.b32 {u0}, {s0}, 255;").unwrap();
            emit_round_i8_s32(out, vals[1], scale, s0, f0, f1, f2, p0);
            writeln!(out, "    and.b32 {u1}, {s0}, 255;").unwrap();
            writeln!(out, "    shl.b32 {u1}, {u1}, 8;").unwrap();
            writeln!(out, "    or.b32 {u0}, {u0}, {u1};").unwrap();
            emit_round_i8_s32(out, vals[2], scale, s0, f0, f1, f2, p0);
            writeln!(out, "    and.b32 {u1}, {s0}, 255;").unwrap();
            writeln!(out, "    shl.b32 {u1}, {u1}, 16;").unwrap();
            writeln!(out, "    or.b32 {u0}, {u0}, {u1};").unwrap();
            emit_round_i8_s32(out, vals[3], scale, s0, f0, f1, f2, p0);
            writeln!(out, "    shl.b32 {u1}, {s0}, 24;").unwrap();
            writeln!(out, "    or.b32 {u0}, {u0}, {u1};").unwrap();
            writeln!(out, "    st.global.u32 [{addr_reg}], {u0};").unwrap();
        }
        DType::Q4Block { .. } => unreachable!(),
    }
}

/// Emit a single [`ScalarOp`] into `dst` (`.f32`), referencing prior SSA ops via `ssa_reg(i)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_scalar_op<F, G>(
    out: &mut String,
    op: &ScalarOp,
    dst: &str,
    ssa_reg: F,
    load_reg: G,
    reduce_reg: Option<&str>,
    f0: &str,
    f1: &str,
    f2: &str,
    h0: &str,
    s0: &str,
    p0: &str,
) where
    F: Fn(usize) -> String,
    G: Fn(usize) -> String,
{
    match *op {
        ScalarOp::Load { input_idx } => {
            let src = load_reg(input_idx);
            if src != dst {
                writeln!(out, "    mov.f32 {dst}, {src};").unwrap();
            }
        }
        ScalarOp::ReduceVal => {
            let src = reduce_reg.expect("ReduceVal requires reduce_reg");
            if src != dst {
                writeln!(out, "    mov.f32 {dst}, {src};").unwrap();
            }
        }
        ScalarOp::Const(v) => {
            writeln!(out, "    mov.f32 {dst}, {};", f32_hex(v)).unwrap();
        }
        ScalarOp::Add(a, b) => {
            writeln!(out, "    add.rn.f32 {dst}, {}, {};", ssa_reg(a), ssa_reg(b)).unwrap();
        }
        ScalarOp::Mul(a, b) => {
            writeln!(out, "    mul.rn.f32 {dst}, {}, {};", ssa_reg(a), ssa_reg(b)).unwrap();
        }
        ScalarOp::Max(a, b) => {
            let sa = ssa_reg(a);
            let sb = ssa_reg(b);
            writeln!(out, "    max.f32 {dst}, {sa}, {sb};").unwrap();
            writeln!(out, "    setp.nan.f32 {p0}, {sa}, {sb};").unwrap();
            writeln!(out, "    selp.f32 {dst}, 0f7FC00000, {dst}, {p0};").unwrap();
        }
        ScalarOp::Neg(x) => {
            writeln!(out, "    neg.f32 {dst}, {};", ssa_reg(x)).unwrap();
        }
        ScalarOp::Recip(x) => {
            writeln!(out, "    rcp.rn.f32 {dst}, {};", ssa_reg(x)).unwrap();
        }
        ScalarOp::Exp(x) => {
            // exp(x) = 2^(x * log2(e)); log2(e) = 0x3FB8AA3B
            writeln!(out, "    mul.rn.f32 {f0}, {}, 0f3FB8AA3B;", ssa_reg(x)).unwrap();
            writeln!(out, "    ex2.approx.f32 {dst}, {f0};").unwrap();
        }
        ScalarOp::Log(x) => {
            // ln(x) = log2(x) * ln(2); ln(2) = 0x3F317218
            writeln!(out, "    lg2.approx.f32 {f0}, {};", ssa_reg(x)).unwrap();
            writeln!(out, "    mul.rn.f32 {dst}, {f0}, 0f3F317218;").unwrap();
        }
        ScalarOp::Rsqrt(x) => {
            writeln!(out, "    rsqrt.approx.f32 {dst}, {};", ssa_reg(x)).unwrap();
        }
        ScalarOp::Where {
            cond,
            on_true,
            on_false,
        } => {
            writeln!(out, "    setp.neu.f32 {p0}, {}, 0f00000000;", ssa_reg(cond)).unwrap();
            writeln!(
                out,
                "    selp.f32 {dst}, {}, {}, {p0};",
                ssa_reg(on_true),
                ssa_reg(on_false)
            )
            .unwrap();
        }
        ScalarOp::Cast { src, to } => {
            let sx = ssa_reg(src);
            match to {
                DType::F32 => {
                    if sx != dst {
                        writeln!(out, "    mov.f32 {dst}, {sx};").unwrap();
                    }
                }
                DType::F16 => {
                    writeln!(out, "    cvt.rn.f16.f32 {h0}, {sx};").unwrap();
                    writeln!(out, "    cvt.f32.f16 {dst}, {h0};").unwrap();
                }
                DType::I8 => {
                    emit_round_i8_s32(out, &sx, 1.0, s0, f0, f1, f2, p0);
                    writeln!(out, "    cvt.rn.f32.s32 {dst}, {s0};").unwrap();
                }
                DType::Q4Block { .. } => unreachable!(),
            }
        }
        ScalarOp::BoundaryExport {
            src,
            compress_to,
            scale,
        } => {
            let sx = ssa_reg(src);
            match compress_to {
                DType::F32 => {
                    if sx != dst {
                        writeln!(out, "    mov.f32 {dst}, {sx};").unwrap();
                    }
                }
                DType::F16 => {
                    writeln!(out, "    cvt.rn.f16.f32 {h0}, {sx};").unwrap();
                    writeln!(out, "    cvt.f32.f16 {dst}, {h0};").unwrap();
                }
                DType::I8 => {
                    emit_round_i8_s32(out, &sx, scale, s0, f0, f1, f2, p0);
                    writeln!(out, "    cvt.rn.f32.s32 {dst}, {s0};").unwrap();
                }
                DType::Q4Block { .. } => unreachable!(),
            }
        }
        ScalarOp::BoundaryImport {
            src,
            decompress_from,
            output_dtype,
            scale,
        } => {
            let sx = ssa_reg(src);
            match decompress_from {
                DType::I8 if scale != 1.0 => {
                    writeln!(out, "    mul.rn.f32 {dst}, {sx}, {};", f32_hex(scale)).unwrap();
                }
                _ => {
                    if sx != dst {
                        writeln!(out, "    mov.f32 {dst}, {sx};").unwrap();
                    }
                }
            }
            if output_dtype == DType::F16 {
                writeln!(out, "    cvt.rn.f16.f32 {h0}, {dst};").unwrap();
                writeln!(out, "    cvt.f32.f16 {dst}, {h0};").unwrap();
            }
        }
    }
}

/// Decompose flat index `flat_reg` (`.u32`) into logical coordinates `{coord_prefix}{d}` (`.u32`)
/// for every dimension `d` in `0..shape.len()`.
pub(crate) fn emit_coord_decomp(
    out: &mut String,
    shape: &[usize],
    flat_reg: &str,
    coord_prefix: &str,
    rem_reg: &str,
) {
    let rank = shape.len();
    if rank == 0 {
        return;
    }
    writeln!(out, "    mov.u32 {rem_reg}, {flat_reg};").unwrap();
    for d in (1..rank).rev() {
        let dim = shape[d] as u32;
        if dim <= 1 {
            writeln!(out, "    mov.u32 {coord_prefix}{d}, 0;").unwrap();
        } else if dim.is_power_of_two() {
            let shift = dim.trailing_zeros();
            writeln!(out, "    and.b32 {coord_prefix}{d}, {rem_reg}, {};", dim - 1).unwrap();
            writeln!(out, "    shr.u32 {rem_reg}, {rem_reg}, {shift};").unwrap();
        } else {
            writeln!(out, "    rem.u32 {coord_prefix}{d}, {rem_reg}, {dim};").unwrap();
            writeln!(out, "    div.u32 {rem_reg}, {rem_reg}, {dim};").unwrap();
        }
    }
    if shape[0] <= 1 {
        writeln!(out, "    mov.u32 {coord_prefix}0, 0;").unwrap();
    } else {
        writeln!(out, "    mov.u32 {coord_prefix}0, {rem_reg};").unwrap();
    }
}

/// Emit exact element offset `offset + sum_d(coord[d] * stride[d])` into `dst_u32`.
pub(crate) fn emit_strided_elem_offset(
    out: &mut String,
    meta: &TensorMeta,
    coord_prefix: &str,
    dst_u32: &str,
) {
    writeln!(out, "    mov.u32 {dst_u32}, {};", meta.offset as u32).unwrap();
    for (d, (&dim, &stride)) in meta.shape.iter().zip(meta.strides.iter()).enumerate() {
        if dim <= 1 || stride == 0 {
            continue;
        }
        let s = stride as u32;
        if s == 1 {
            writeln!(out, "    add.u32 {dst_u32}, {dst_u32}, {coord_prefix}{d};").unwrap();
        } else {
            writeln!(
                out,
                "    mad.lo.u32 {dst_u32}, {coord_prefix}{d}, {s}, {dst_u32};"
            )
            .unwrap();
        }
    }
}

// ============================================================================
// ElementwiseKernel
// ============================================================================

/// Vectorization classification for each external input in the `v4` fast path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VecInputKind {
    /// Contiguous across the entire logical shape, 4-element aligned offset -> `v4` load at `base_idx`.
    Contiguous,
    /// Scalar broadcast (`strides` all 0) -> single hoisted load before loop!
    Scalar,
    /// Last dimension is contiguous (`stride[last] == 1`, `shape[last] % 4 == 0`, `offset % 4 == 0`),
    /// outer dims strided/broadcast -> compute lane-0 offset, then `v4` load!
    AlignedLastDim,
    /// Last dimension is broadcast (`stride[last] == 0`, `shape[last] % 4 == 0`) -> 1 scalar load
    /// per 4-wide iteration reused across all 4 lanes!
    BroadcastLastDim,
}

fn classify_v4_input(inp: &ExternalInput, shape: &[usize]) -> Option<VecInputKind> {
    if inp.pad.is_some() {
        return None;
    }
    let m = &inp.meta;
    if is_scalar_broadcast(m) {
        return Some(VecInputKind::Scalar);
    }
    if m.is_contiguous() && m.offset.is_multiple_of(4) {
        return Some(VecInputKind::Contiguous);
    }
    let rank = shape.len();
    if rank >= 1 && shape[rank - 1].is_multiple_of(4) {
        let last_stride = m.strides[rank - 1];
        if last_stride == 0 {
            return Some(VecInputKind::BroadcastLastDim);
        }
        if last_stride == 1
            && m.offset.is_multiple_of(4)
            && m.strides[..rank - 1]
                .iter()
                .zip(shape[..rank - 1].iter())
                .all(|(&s, &d)| d <= 1 || s.is_multiple_of(4))
        {
            return Some(VecInputKind::AlignedLastDim);
        }
    }
    None
}

/// Generate PTX `.version 7.8` for a [`FusedElementwiseStage`].
pub fn emit_elementwise_ptx(
    stage: &FusedElementwiseStage,
    kernel_name: &str,
    target: TargetArch,
) -> (String, bool) {
    let numel: usize = stage.shape.iter().product();
    let v4_kinds: Option<Vec<VecInputKind>> = if numel >= 4 {
        stage
            .inputs
            .iter()
            .map(|inp| classify_v4_input(inp, &stage.shape))
            .collect()
    } else {
        None
    };

    if let Some(kinds) = v4_kinds {
        (emit_elementwise_v4_ptx(stage, &kinds, kernel_name, target), true)
    } else {
        (emit_elementwise_strided_ptx(stage, kernel_name, target), false)
    }
}

fn emit_elementwise_v4_ptx(
    stage: &FusedElementwiseStage,
    kinds: &[VecInputKind],
    kernel_name: &str,
    target: TargetArch,
) -> String {
    let mut out = String::with_capacity(4096);
    let num_in = stage.inputs.len();
    let num_out = stage.outputs.len();
    let num_ops = stage.ops.len();
    let rank = stage.shape.len();
    let needs_coords = kinds
        .iter()
        .any(|k| matches!(k, VecInputKind::AlignedLastDim | VecInputKind::BroadcastLastDim));

    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    for i in 0..num_in {
        writeln!(out, "    .param .u64 p_in{i},").unwrap();
    }
    for o in 0..num_out {
        writeln!(out, "    .param .u64 p_out{o},").unwrap();
    }
    writeln!(out, "    .param .u32 p_numel").unwrap();
    writeln!(out, ") {{").unwrap();

    // Register declarations
    writeln!(out, "    .reg .pred %p<4>;").unwrap();
    writeln!(out, "    .reg .u32 %r_tid, %r_bid, %r_gdim, %r_gid, %r_stride, %r_numel;").unwrap();
    writeln!(out, "    .reg .u32 %r_vlen, %r_vidx, %r_base, %r_rem, %r_off, %r_u0, %r_u1;").unwrap();
    writeln!(out, "    .reg .s32 %s0, %s1;").unwrap();
    writeln!(out, "    .reg .b16 %h0, %h1;").unwrap();
    writeln!(out, "    .reg .f32 %ft0, %ft1, %ft2;").unwrap();
    writeln!(out, "    .reg .u64 %rd_addr;").unwrap();
    for (i, &kind) in kinds.iter().enumerate() {
        writeln!(out, "    .reg .u64 %rd_in{i};").unwrap();
        match kind {
            VecInputKind::Scalar | VecInputKind::BroadcastLastDim => {
                writeln!(out, "    .reg .f32 %fin{i}_0;").unwrap();
            }
            VecInputKind::Contiguous | VecInputKind::AlignedLastDim => {
                writeln!(out, "    .reg .f32 %fin{i}_0, %fin{i}_1, %fin{i}_2, %fin{i}_3;").unwrap();
            }
        }
    }
    for o in 0..num_out {
        writeln!(out, "    .reg .u64 %rd_out{o};").unwrap();
        writeln!(out, "    .reg .f32 %fout{o}_0, %fout{o}_1, %fout{o}_2, %fout{o}_3;").unwrap();
    }
    if num_ops > 0 {
        writeln!(out, "    .reg .f32 %fssa<{num_ops}>;").unwrap();
    }
    if needs_coords && rank > 0 {
        for d in 0..rank {
            writeln!(out, "    .reg .u32 %rc{d};").unwrap();
        }
    }

    // Load kernel params
    for i in 0..num_in {
        writeln!(out, "    ld.param.u64 %rd_in{i}, [p_in{i}];").unwrap();
    }
    for o in 0..num_out {
        writeln!(out, "    ld.param.u64 %rd_out{o}, [p_out{o}];").unwrap();
    }
    writeln!(out, "    ld.param.u32 %r_numel, [p_numel];").unwrap();

    // Thread & grid-stride setup
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_gdim, %nctaid.x;").unwrap();
    writeln!(out, "    mad.lo.u32 %r_gid, %r_bid, {ELEMENTWISE_THREADS}, %r_tid;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_stride, %r_gdim, {ELEMENTWISE_THREADS};").unwrap();

    // Hoist scalar broadcast inputs ONCE before the loop
    for (i, inp) in stage.inputs.iter().enumerate() {
        if kinds[i] == VecInputKind::Scalar {
            let elem_bytes = fixed_elem_bytes(inp.meta.dtype);
            let off_bytes = (inp.meta.offset * elem_bytes) as u64;
            if off_bytes == 0 {
                writeln!(out, "    mov.u64 %rd_addr, %rd_in{i};").unwrap();
            } else {
                writeln!(out, "    add.u64 %rd_addr, %rd_in{i}, {off_bytes};").unwrap();
            }
            emit_load_scalar_f32(&mut out, inp.meta.dtype, "%rd_addr", &format!("%fin{i}_0"), "%h0", "%s0");
        }
    }

    // Vectorized v4 loop: r_vlen = r_numel >> 2
    writeln!(out, "    shr.u32 %r_vlen, %r_numel, 2;").unwrap();
    writeln!(out, "    mov.u32 %r_vidx, %r_gid;").unwrap();
    writeln!(out, "V4_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_vidx, %r_vlen;").unwrap();
    writeln!(out, "    @%p0 bra V4_TAIL;").unwrap();
    writeln!(out, "    shl.b32 %r_base, %r_vidx, 2;").unwrap();

    if needs_coords {
        emit_coord_decomp(&mut out, &stage.shape, "%r_base", "%rc", "%r_rem");
    }

    // 1. Issue all v4 / broadcast loads (maximum MLP)
    for (i, inp) in stage.inputs.iter().enumerate() {
        let eb = fixed_elem_bytes(inp.meta.dtype);
        match kinds[i] {
            VecInputKind::Scalar => {}
            VecInputKind::Contiguous => {
                if inp.meta.offset == 0 {
                    emit_byte_addr_from_u32(&mut out, &format!("%rd_in{i}"), "%r_base", eb, "%rd_addr");
                } else {
                    writeln!(out, "    add.u32 %r_off, %r_base, {};", inp.meta.offset as u32).unwrap();
                    emit_byte_addr_from_u32(&mut out, &format!("%rd_in{i}"), "%r_off", eb, "%rd_addr");
                }
                let d = [
                    format!("%fin{i}_0"),
                    format!("%fin{i}_1"),
                    format!("%fin{i}_2"),
                    format!("%fin{i}_3"),
                ];
                emit_load_v4_f32(
                    &mut out,
                    inp.meta.dtype,
                    "%rd_addr",
                    [&d[0], &d[1], &d[2], &d[3]],
                    "%r_u0",
                    "%r_u1",
                    "%h0",
                    "%h1",
                    "%s0",
                    "%s1",
                );
            }
            VecInputKind::AlignedLastDim => {
                emit_strided_elem_offset(&mut out, &inp.meta, "%rc", "%r_off");
                emit_byte_addr_from_u32(&mut out, &format!("%rd_in{i}"), "%r_off", eb, "%rd_addr");
                let d = [
                    format!("%fin{i}_0"),
                    format!("%fin{i}_1"),
                    format!("%fin{i}_2"),
                    format!("%fin{i}_3"),
                ];
                emit_load_v4_f32(
                    &mut out,
                    inp.meta.dtype,
                    "%rd_addr",
                    [&d[0], &d[1], &d[2], &d[3]],
                    "%r_u0",
                    "%r_u1",
                    "%h0",
                    "%h1",
                    "%s0",
                    "%s1",
                );
            }
            VecInputKind::BroadcastLastDim => {
                emit_strided_elem_offset(&mut out, &inp.meta, "%rc", "%r_off");
                emit_byte_addr_from_u32(&mut out, &format!("%rd_in{i}"), "%r_off", eb, "%rd_addr");
                emit_load_scalar_f32(&mut out, inp.meta.dtype, "%rd_addr", &format!("%fin{i}_0"), "%h0", "%s0");
            }
        }
    }

    // 2. Evaluate ScalarDag sequentially for lanes 0..4, reusing `%fssa<N>` to keep regs <= 48!
    for lane in 0..4 {
        for (op_idx, op) in stage.ops.iter().enumerate() {
            let dst = format!("%fssa{op_idx}");
            emit_scalar_op(
                &mut out,
                op,
                &dst,
                |k| format!("%fssa{k}"),
                |inp_idx| match kinds[inp_idx] {
                    VecInputKind::Scalar | VecInputKind::BroadcastLastDim => {
                        format!("%fin{inp_idx}_0")
                    }
                    VecInputKind::Contiguous | VecInputKind::AlignedLastDim => {
                        format!("%fin{inp_idx}_{lane}")
                    }
                },
                None,
                "%ft0",
                "%ft1",
                "%ft2",
                "%h0",
                "%s0",
                "%p1",
            );
        }
        for (o, eo) in stage.outputs.iter().enumerate() {
            writeln!(out, "    mov.f32 %fout{o}_{lane}, %fssa{};", eo.src_ssa).unwrap();
        }
    }

    // 3. Emit packed v4 / v2.u32 / u32 stores
    for (o, eo) in stage.outputs.iter().enumerate() {
        let eb = eo.epilogue.output_elem_bytes();
        emit_byte_addr_from_u32(&mut out, &format!("%rd_out{o}"), "%r_base", eb, "%rd_addr");
        let v = [
            format!("%fout{o}_0"),
            format!("%fout{o}_1"),
            format!("%fout{o}_2"),
            format!("%fout{o}_3"),
        ];
        emit_store_epilogue_v4(
            &mut out,
            eo.epilogue,
            [&v[0], &v[1], &v[2], &v[3]],
            "%rd_addr",
            "%ft0",
            "%ft1",
            "%ft2",
            "%h0",
            "%h1",
            "%r_u0",
            "%r_u1",
            "%s0",
            "%p1",
        );
    }

    writeln!(out, "    add.u32 %r_vidx, %r_vidx, %r_stride;").unwrap();
    writeln!(out, "    bra V4_LOOP;").unwrap();

    // Scalar tail for `numel % 4 != 0` (at most 3 elements, handled by threads gid = 0..3)
    writeln!(out, "V4_TAIL:").unwrap();
    writeln!(out, "    shl.b32 %r_base, %r_vlen, 2;").unwrap();
    writeln!(out, "    add.u32 %r_base, %r_base, %r_gid;").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_base, %r_numel;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();

    if needs_coords {
        emit_coord_decomp(&mut out, &stage.shape, "%r_base", "%rc", "%r_rem");
    }
    for (i, inp) in stage.inputs.iter().enumerate() {
        let eb = fixed_elem_bytes(inp.meta.dtype);
        match kinds[i] {
            VecInputKind::Scalar => {}
            VecInputKind::Contiguous => {
                if inp.meta.offset == 0 {
                    emit_byte_addr_from_u32(&mut out, &format!("%rd_in{i}"), "%r_base", eb, "%rd_addr");
                } else {
                    writeln!(out, "    add.u32 %r_off, %r_base, {};", inp.meta.offset as u32).unwrap();
                    emit_byte_addr_from_u32(&mut out, &format!("%rd_in{i}"), "%r_off", eb, "%rd_addr");
                }
                emit_load_scalar_f32(&mut out, inp.meta.dtype, "%rd_addr", &format!("%fin{i}_0"), "%h0", "%s0");
            }
            VecInputKind::AlignedLastDim | VecInputKind::BroadcastLastDim => {
                emit_strided_elem_offset(&mut out, &inp.meta, "%rc", "%r_off");
                emit_byte_addr_from_u32(&mut out, &format!("%rd_in{i}"), "%r_off", eb, "%rd_addr");
                emit_load_scalar_f32(&mut out, inp.meta.dtype, "%rd_addr", &format!("%fin{i}_0"), "%h0", "%s0");
            }
        }
    }
    for (op_idx, op) in stage.ops.iter().enumerate() {
        let dst = format!("%fssa{op_idx}");
        emit_scalar_op(
            &mut out,
            op,
            &dst,
            |k| format!("%fssa{k}"),
            |inp_idx| format!("%fin{inp_idx}_0"),
            None,
            "%ft0",
            "%ft1",
            "%ft2",
            "%h0",
            "%s0",
            "%p1",
        );
    }
    for (o, eo) in stage.outputs.iter().enumerate() {
        let eb = eo.epilogue.output_elem_bytes();
        emit_byte_addr_from_u32(&mut out, &format!("%rd_out{o}"), "%r_base", eb, "%rd_addr");
        emit_store_epilogue_scalar(
            &mut out,
            eo.epilogue,
            &format!("%fssa{}", eo.src_ssa),
            "%rd_addr",
            "%ft0",
            "%ft1",
            "%ft2",
            "%h0",
            "%s0",
            "%p1",
        );
    }

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

fn emit_elementwise_strided_ptx(
    stage: &FusedElementwiseStage,
    kernel_name: &str,
    target: TargetArch,
) -> String {
    let mut out = String::with_capacity(4096);
    let num_in = stage.inputs.len();
    let num_out = stage.outputs.len();
    let num_ops = stage.ops.len();
    let rank = stage.shape.len();

    let is_scalar: Vec<bool> = stage
        .inputs
        .iter()
        .map(|i| i.pad.is_none() && is_scalar_broadcast(&i.meta))
        .collect();
    let is_contig: Vec<bool> = stage
        .inputs
        .iter()
        .map(|i| i.pad.is_none() && i.meta.is_contiguous())
        .collect();
    let needs_coords = rank > 0
        && stage
            .inputs
            .iter()
            .enumerate()
            .any(|(i, inp)| inp.pad.is_some() || (!is_scalar[i] && !is_contig[i]));

    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    for i in 0..num_in {
        writeln!(out, "    .param .u64 p_in{i},").unwrap();
    }
    for o in 0..num_out {
        writeln!(out, "    .param .u64 p_out{o},").unwrap();
    }
    writeln!(out, "    .param .u32 p_numel").unwrap();
    writeln!(out, ") {{").unwrap();

    writeln!(out, "    .reg .pred %p<4>;").unwrap();
    writeln!(out, "    .reg .u32 %r_tid, %r_bid, %r_gdim, %r_idx, %r_stride, %r_numel, %r_rem, %r_off;").unwrap();
    writeln!(out, "    .reg .s32 %s0;").unwrap();
    writeln!(out, "    .reg .b16 %h0;").unwrap();
    writeln!(out, "    .reg .f32 %ft0, %ft1, %ft2;").unwrap();
    writeln!(out, "    .reg .u64 %rd_addr;").unwrap();
    for i in 0..num_in {
        writeln!(out, "    .reg .u64 %rd_in{i};").unwrap();
        writeln!(out, "    .reg .f32 %fin{i};").unwrap();
    }
    for o in 0..num_out {
        writeln!(out, "    .reg .u64 %rd_out{o};").unwrap();
    }
    if num_ops > 0 {
        writeln!(out, "    .reg .f32 %fssa<{num_ops}>;").unwrap();
    }
    if needs_coords && rank > 0 {
        for d in 0..rank {
            writeln!(out, "    .reg .u32 %rc{d};").unwrap();
        }
    }

    for i in 0..num_in {
        writeln!(out, "    ld.param.u64 %rd_in{i}, [p_in{i}];").unwrap();
    }
    for o in 0..num_out {
        writeln!(out, "    ld.param.u64 %rd_out{o}, [p_out{o}];").unwrap();
    }
    writeln!(out, "    ld.param.u32 %r_numel, [p_numel];").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_gdim, %nctaid.x;").unwrap();
    writeln!(out, "    mad.lo.u32 %r_idx, %r_bid, {ELEMENTWISE_THREADS}, %r_tid;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_stride, %r_gdim, {ELEMENTWISE_THREADS};").unwrap();

    // Hoist scalar broadcast inputs
    for (i, inp) in stage.inputs.iter().enumerate() {
        if is_scalar[i] {
            let eb = fixed_elem_bytes(inp.meta.dtype);
            let off_bytes = (inp.meta.offset * eb) as u64;
            if off_bytes == 0 {
                writeln!(out, "    mov.u64 %rd_addr, %rd_in{i};").unwrap();
            } else {
                writeln!(out, "    add.u64 %rd_addr, %rd_in{i}, {off_bytes};").unwrap();
            }
            emit_load_scalar_f32(&mut out, inp.meta.dtype, "%rd_addr", &format!("%fin{i}"), "%h0", "%s0");
        }
    }

    writeln!(out, "LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_idx, %r_numel;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();

    if needs_coords {
        emit_coord_decomp(&mut out, &stage.shape, "%r_idx", "%rc", "%r_rem");
    }

    for (i, inp) in stage.inputs.iter().enumerate() {
        if is_scalar[i] {
            continue;
        }
        let eb = fixed_elem_bytes(inp.meta.dtype);
        if let Some(pad) = &inp.pad {
            // Predicated bounds check: for every axis d, before <= c_d < before + in_dim.
            writeln!(out, "    setp.eq.u32 %p2, %r_idx, %r_idx;").unwrap();
            for (d, (&(before, after), &in_dim)) in
                pad.padding.iter().zip(pad.in_shape.iter()).enumerate()
            {
                if before > 0 {
                    writeln!(out, "    setp.ge.u32 %p3, %rc{d}, {};", before as u32).unwrap();
                    writeln!(out, "    and.pred %p2, %p2, %p3;").unwrap();
                }
                if after > 0 || in_dim == 0 {
                    let upper = (before + in_dim) as u32;
                    writeln!(out, "    setp.lt.u32 %p3, %rc{d}, {upper};").unwrap();
                    writeln!(out, "    and.pred %p2, %p2, %p3;").unwrap();
                }
            }
            writeln!(out, "    @!%p2 bra PAD_MISS_{i};").unwrap();
            writeln!(out, "    mov.u32 %r_off, {};", inp.meta.offset as u32).unwrap();
            for (d, ((&(before, _), &in_dim), &stride)) in pad
                .padding
                .iter()
                .zip(pad.in_shape.iter())
                .zip(inp.meta.strides.iter())
                .enumerate()
            {
                if in_dim <= 1 || stride == 0 {
                    continue;
                }
                let s = stride as u32;
                let coord_reg = if before == 0 {
                    format!("%rc{d}")
                } else {
                    writeln!(out, "    sub.u32 %r_rem, %rc{d}, {};", before as u32).unwrap();
                    "%r_rem".to_string()
                };
                if s == 1 {
                    writeln!(out, "    add.u32 %r_off, %r_off, {coord_reg};").unwrap();
                } else {
                    writeln!(out, "    mad.lo.u32 %r_off, {coord_reg}, {s}, %r_off;").unwrap();
                }
            }
            emit_byte_addr_from_u32(&mut out, &format!("%rd_in{i}"), "%r_off", eb, "%rd_addr");
            emit_load_scalar_f32(&mut out, inp.meta.dtype, "%rd_addr", &format!("%fin{i}"), "%h0", "%s0");
            writeln!(out, "    bra PAD_DONE_{i};").unwrap();
            writeln!(out, "PAD_MISS_{i}:").unwrap();
            writeln!(out, "    mov.f32 %fin{i}, {};", f32_hex(pad.value)).unwrap();
            writeln!(out, "PAD_DONE_{i}:").unwrap();
            continue;
        }
        if is_contig[i] {
            if inp.meta.offset == 0 {
                emit_byte_addr_from_u32(&mut out, &format!("%rd_in{i}"), "%r_idx", eb, "%rd_addr");
            } else {
                writeln!(out, "    add.u32 %r_off, %r_idx, {};", inp.meta.offset as u32).unwrap();
                emit_byte_addr_from_u32(&mut out, &format!("%rd_in{i}"), "%r_off", eb, "%rd_addr");
            }
        } else {
            emit_strided_elem_offset(&mut out, &inp.meta, "%rc", "%r_off");
            emit_byte_addr_from_u32(&mut out, &format!("%rd_in{i}"), "%r_off", eb, "%rd_addr");
        }
        emit_load_scalar_f32(&mut out, inp.meta.dtype, "%rd_addr", &format!("%fin{i}"), "%h0", "%s0");
    }

    for (op_idx, op) in stage.ops.iter().enumerate() {
        let dst = format!("%fssa{op_idx}");
        emit_scalar_op(
            &mut out,
            op,
            &dst,
            |k| format!("%fssa{k}"),
            |inp_idx| format!("%fin{inp_idx}"),
            None,
            "%ft0",
            "%ft1",
            "%ft2",
            "%h0",
            "%s0",
            "%p1",
        );
    }

    for (o, eo) in stage.outputs.iter().enumerate() {
        let eb = eo.epilogue.output_elem_bytes();
        emit_byte_addr_from_u32(&mut out, &format!("%rd_out{o}"), "%r_idx", eb, "%rd_addr");
        emit_store_epilogue_scalar(
            &mut out,
            eo.epilogue,
            &format!("%fssa{}", eo.src_ssa),
            "%rd_addr",
            "%ft0",
            "%ft1",
            "%ft2",
            "%h0",
            "%s0",
            "%p1",
        );
    }

    writeln!(out, "    add.u32 %r_idx, %r_idx, %r_stride;").unwrap();
    writeln!(out, "    bra LOOP;").unwrap();
    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled fused elementwise PTX kernel ready for zero-allocation GPU execution.
#[derive(Debug, Clone)]
pub struct ElementwiseKernel {
    kernel: PtxKernel,
    name: String,
    target: TargetArch,
    numel: u32,
    num_inputs: usize,
    num_outputs: usize,
    vectorized_v4: bool,
    sm_count: u32,
}

impl ElementwiseKernel {
    /// Emit PTX and JIT-compile `stage` for `target`.
    pub fn compile(
        ctx: &DeviceContext,
        stage: &FusedElementwiseStage,
        name: &str,
        target: TargetArch,
    ) -> Result<Self> {
        let numel_usize: usize = stage.shape.iter().product();
        let numel = u32::try_from(numel_usize).map_err(|_| {
            CodegenError::InvalidConfig(format!("elementwise numel {numel_usize} exceeds u32"))
        })?;
        let (ptx, vectorized_v4) = emit_elementwise_ptx(stage, name, target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(name)?;
        let sm_count = ctx.props().sm_count.max(1) as u32;
        Ok(Self {
            kernel,
            name: name.to_string(),
            target,
            numel,
            num_inputs: stage.inputs.len(),
            num_outputs: stage.outputs.len(),
            vectorized_v4,
            sm_count,
        })
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[inline]
    pub fn is_vectorized_v4(&self) -> bool {
        self.vectorized_v4
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, ELEMENTWISE_THREADS, self.jit_stats(), 0)
    }

    /// Launch this elementwise kernel with `inputs` and `outputs` slices from `arena`.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        inputs: &[BufferSlice],
        outputs: &[BufferSlice],
    ) -> Result<()> {
        if inputs.len() != self.num_inputs || outputs.len() != self.num_outputs {
            return Err(CodegenError::InvalidLaunch(format!(
                "{}: expected {} inputs / {} outputs, got {} / {}",
                self.name,
                self.num_inputs,
                self.num_outputs,
                inputs.len(),
                outputs.len()
            )));
        }
        if self.numel == 0 {
            return Ok(());
        }

        let mut in_ptrs: Vec<u64> = Vec::with_capacity(self.num_inputs);
        for &s in inputs {
            in_ptrs.push(arena.device_ptr(s)?);
        }
        let mut out_ptrs: Vec<u64> = Vec::with_capacity(self.num_outputs);
        for &s in outputs {
            out_ptrs.push(arena.device_ptr(s)?);
        }
        let mut numel = self.numel;

        let mut params: Vec<*mut c_void> =
            Vec::with_capacity(self.num_inputs + self.num_outputs + 1);
        for p in &mut in_ptrs {
            params.push(p as *mut u64 as *mut c_void);
        }
        for p in &mut out_ptrs {
            params.push(p as *mut u64 as *mut c_void);
        }
        params.push(&mut numel as *mut u32 as *mut c_void);

        let work_items = if self.vectorized_v4 {
            (self.numel / 4).max(self.numel % 4).max(1)
        } else {
            self.numel
        };
        let grid_x = work_items
            .div_ceil(ELEMENTWISE_THREADS)
            .min(self.sm_count * 16)
            .max(1);

        unsafe {
            self.kernel
                .launch(stream, [grid_x, 1, 1], [ELEMENTWISE_THREADS, 1, 1], 0, &mut params)?;
        }
        Ok(())
    }
}

// ============================================================================
// Q4QuantizeKernel
// ============================================================================

/// Emit PTX for planar `Q4Block` quantization matching `xla_ir::q4_layout` & `xla_cpu_ref::q4`.
pub fn emit_q4_quantize_ptx(
    group_size: usize,
    input_dtype: DType,
    kernel_name: &str,
    target: TargetArch,
) -> String {
    let mut out = String::with_capacity(4096);
    let gs = group_size as u32;
    let in_eb = fixed_elem_bytes(input_dtype);
    let use_warp = group_size >= 32;

    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    writeln!(out, "    .param .u64 p_in,").unwrap();
    writeln!(out, "    .param .u64 p_out,").unwrap();
    writeln!(out, "    .param .u32 p_numel,").unwrap();
    writeln!(out, "    .param .u32 p_scales_off,").unwrap();
    writeln!(out, "    .param .u32 p_num_blocks").unwrap();
    writeln!(out, ") {{").unwrap();

    writeln!(out, "    .reg .pred %p<6>;").unwrap();
    writeln!(out, "    .reg .u32 %r_tid, %r_bid, %r_gdim, %r_numel, %r_soff, %r_nblk;").unwrap();
    writeln!(out, "    .reg .u32 %r_b, %r_bstride, %r_start, %r_end, %r_idx, %r_len, %r_npairs;").unwrap();
    writeln!(out, "    .reg .u32 %r_p, %r_i0, %r_i1, %r_q0, %r_q1, %r_byte, %r_boff;").unwrap();
    if use_warp {
        writeln!(out, "    .reg .u32 %r_lane, %r_warp, %r_shfl;").unwrap();
    }
    writeln!(out, "    .reg .s32 %s0;").unwrap();
    writeln!(out, "    .reg .b16 %h0;").unwrap();
    writeln!(out, "    .reg .f32 %f_max, %f_val, %f_scale, %f_peer, %ft0, %ft1, %ft2;").unwrap();
    writeln!(out, "    .reg .u64 %rd_in, %rd_out, %rd_addr;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_in, [p_in];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_out, [p_out];").unwrap();
    writeln!(out, "    ld.param.u32 %r_numel, [p_numel];").unwrap();
    writeln!(out, "    ld.param.u32 %r_soff, [p_scales_off];").unwrap();
    writeln!(out, "    ld.param.u32 %r_nblk, [p_num_blocks];").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_gdim, %nctaid.x;").unwrap();

    if use_warp {
        let warps_per_cta = ELEMENTWISE_THREADS / 32;
        writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
        writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
        writeln!(out, "    mad.lo.u32 %r_b, %r_bid, {warps_per_cta}, %r_warp;").unwrap();
        writeln!(out, "    mul.lo.u32 %r_bstride, %r_gdim, {warps_per_cta};").unwrap();
    } else {
        writeln!(out, "    mad.lo.u32 %r_b, %r_bid, {ELEMENTWISE_THREADS}, %r_tid;").unwrap();
        writeln!(out, "    mul.lo.u32 %r_bstride, %r_gdim, {ELEMENTWISE_THREADS};").unwrap();
    }

    writeln!(out, "BLK_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_b, %r_nblk;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();

    writeln!(out, "    mul.lo.u32 %r_start, %r_b, {gs};").unwrap();
    writeln!(out, "    add.u32 %r_end, %r_start, {gs};").unwrap();
    writeln!(out, "    min.u32 %r_end, %r_end, %r_numel;").unwrap();

    // Pass 1: find max_abs over [start, end)
    writeln!(out, "    mov.f32 %f_max, 0f00000000;").unwrap();
    if use_warp {
        writeln!(out, "    add.u32 %r_idx, %r_start, %r_lane;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_idx, %r_start;").unwrap();
    }
    writeln!(out, "MAX_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p1, %r_idx, %r_end;").unwrap();
    writeln!(out, "    @%p1 bra MAX_DONE;").unwrap();
    emit_byte_addr_from_u32(&mut out, "%rd_in", "%r_idx", in_eb, "%rd_addr");
    emit_load_scalar_f32(&mut out, input_dtype, "%rd_addr", "%f_val", "%h0", "%s0");
    writeln!(out, "    abs.f32 %f_val, %f_val;").unwrap();
    writeln!(out, "    max.f32 %f_max, %f_max, %f_val;").unwrap();
    if use_warp {
        writeln!(out, "    add.u32 %r_idx, %r_idx, 32;").unwrap();
    } else {
        writeln!(out, "    add.u32 %r_idx, %r_idx, 1;").unwrap();
    }
    writeln!(out, "    bra MAX_LOOP;").unwrap();
    writeln!(out, "MAX_DONE:").unwrap();

    if use_warp {
        for delta in [16u32, 8, 4, 2, 1] {
            writeln!(out, "    mov.b32 %r_shfl, %f_max;").unwrap();
            writeln!(out, "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;").unwrap();
            writeln!(out, "    mov.b32 %f_peer, %r_shfl;").unwrap();
            writeln!(out, "    max.f32 %f_max, %f_max, %f_peer;").unwrap();
        }
        writeln!(out, "    mov.b32 %r_shfl, %f_max;").unwrap();
        writeln!(out, "    shfl.sync.idx.b32 %r_shfl, %r_shfl, 0, 31, 0xffffffff;").unwrap();
        writeln!(out, "    mov.b32 %f_max, %r_shfl;").unwrap();
    }

    // scale = (max_abs == 0.0) ? 0.0 : (max_abs / 7.0)
    writeln!(out, "    setp.eq.f32 %p2, %f_max, 0f00000000;").unwrap();
    writeln!(out, "    div.rn.f32 %f_scale, %f_max, 0f40E00000;").unwrap();
    writeln!(out, "    selp.f32 %f_scale, 0f00000000, %f_scale, %p2;").unwrap();

    // Store per-block f32 scale at scales_off + b * 4
    if use_warp {
        writeln!(out, "    setp.ne.u32 %p3, %r_lane, 0;").unwrap();
        writeln!(out, "    @%p3 bra SKIP_SCALE_ST;").unwrap();
    }
    writeln!(out, "    mad.lo.u32 %r_boff, %r_b, 4, %r_soff;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_addr, %r_boff;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_out, %rd_addr;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_addr], %f_scale;").unwrap();
    if use_warp {
        writeln!(out, "SKIP_SCALE_ST:").unwrap();
    }

    // Pass 2: quantize element pairs into packed nibble bytes
    writeln!(out, "    sub.u32 %r_len, %r_end, %r_start;").unwrap();
    writeln!(out, "    add.u32 %r_npairs, %r_len, 1;").unwrap();
    writeln!(out, "    shr.u32 %r_npairs, %r_npairs, 1;").unwrap();
    if use_warp {
        writeln!(out, "    mov.u32 %r_p, %r_lane;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_p, 0;").unwrap();
    }
    writeln!(out, "PAIR_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p1, %r_p, %r_npairs;").unwrap();
    writeln!(out, "    @%p1 bra PAIR_DONE;").unwrap();

    writeln!(out, "    shl.b32 %r_i0, %r_p, 1;").unwrap();
    writeln!(out, "    add.u32 %r_i0, %r_start, %r_i0;").unwrap();
    writeln!(out, "    add.u32 %r_i1, %r_i0, 1;").unwrap();

    // Even element q0
    writeln!(out, "    @%p2 mov.u32 %r_q0, 8;").unwrap();
    writeln!(out, "    @%p2 bra Q0_DONE;").unwrap();
    emit_byte_addr_from_u32(&mut out, "%rd_in", "%r_i0", in_eb, "%rd_addr");
    emit_load_scalar_f32(&mut out, input_dtype, "%rd_addr", "%f_val", "%h0", "%s0");
    emit_quant_q4_nibble(&mut out, "%f_val", "%f_scale", "%r_q0", "%ft0", "%ft1", "%ft2", "%s0", "%p4");
    writeln!(out, "Q0_DONE:").unwrap();

    // Odd element q1 (0 if i1 >= end)
    writeln!(out, "    setp.ge.u32 %p3, %r_i1, %r_end;").unwrap();
    writeln!(out, "    @%p3 mov.u32 %r_q1, 0;").unwrap();
    writeln!(out, "    @%p3 bra Q1_DONE;").unwrap();
    writeln!(out, "    @%p2 mov.u32 %r_q1, 8;").unwrap();
    writeln!(out, "    @%p2 bra Q1_DONE;").unwrap();
    emit_byte_addr_from_u32(&mut out, "%rd_in", "%r_i1", in_eb, "%rd_addr");
    emit_load_scalar_f32(&mut out, input_dtype, "%rd_addr", "%f_val", "%h0", "%s0");
    emit_quant_q4_nibble(&mut out, "%f_val", "%f_scale", "%r_q1", "%ft0", "%ft1", "%ft2", "%s0", "%p4");
    writeln!(out, "Q1_DONE:").unwrap();

    // Pack byte = (q0 & 0xF) | ((q1 & 0xF) << 4)
    writeln!(out, "    and.b32 %r_q0, %r_q0, 15;").unwrap();
    writeln!(out, "    and.b32 %r_q1, %r_q1, 15;").unwrap();
    writeln!(out, "    shl.b32 %r_q1, %r_q1, 4;").unwrap();
    writeln!(out, "    or.b32 %r_byte, %r_q0, %r_q1;").unwrap();

    writeln!(out, "    shr.u32 %r_boff, %r_start, 1;").unwrap();
    writeln!(out, "    add.u32 %r_boff, %r_boff, %r_p;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_addr, %r_boff;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_out, %rd_addr;").unwrap();
    writeln!(out, "    st.global.u8 [%rd_addr], %r_byte;").unwrap();

    if use_warp {
        writeln!(out, "    add.u32 %r_p, %r_p, 32;").unwrap();
    } else {
        writeln!(out, "    add.u32 %r_p, %r_p, 1;").unwrap();
    }
    writeln!(out, "    bra PAIR_LOOP;").unwrap();
    writeln!(out, "PAIR_DONE:").unwrap();

    writeln!(out, "    add.u32 %r_b, %r_b, %r_bstride;").unwrap();
    writeln!(out, "    bra BLK_LOOP;").unwrap();
    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Emit `q = ((val / scale).round().clamp(-8.0, 7.0) as i32 + 8) as u32` (round-half-away-from-zero).
#[allow(clippy::too_many_arguments)]
fn emit_quant_q4_nibble(
    out: &mut String,
    val_f32: &str,
    scale_f32: &str,
    dst_u32: &str,
    f0: &str,
    f1: &str,
    f2: &str,
    s0: &str,
    p0: &str,
) {
    writeln!(out, "    div.rn.f32 {f2}, {val_f32}, {scale_f32};").unwrap();
    writeln!(out, "    cvt.rzi.f32.f32 {f0}, {f2};").unwrap();
    writeln!(out, "    sub.rn.f32 {f1}, {f2}, {f0};").unwrap();
    writeln!(out, "    abs.f32 {f1}, {f1};").unwrap();
    writeln!(out, "    setp.ge.f32 {p0}, {f1}, 0f3F000000;").unwrap();
    writeln!(out, "    copysign.f32 {f1}, {f2}, 0f3F800000;").unwrap();
    writeln!(out, "    selp.f32 {f1}, {f1}, 0f00000000, {p0};").unwrap();
    writeln!(out, "    add.rn.f32 {f0}, {f0}, {f1};").unwrap();
    // clamp(-8.0 = 0fC1000000, 7.0 = 0f40E00000)
    writeln!(out, "    min.f32 {f0}, {f0}, 0f40E00000;").unwrap();
    writeln!(out, "    max.f32 {f0}, {f0}, 0fC1000000;").unwrap();
    writeln!(out, "    cvt.rni.s32.f32 {s0}, {f0};").unwrap();
    writeln!(out, "    add.s32 {s0}, {s0}, 8;").unwrap();
    writeln!(out, "    mov.b32 {dst_u32}, {s0};").unwrap();
}

/// Compiled planar `Q4Block` quantization kernel.
#[derive(Debug, Clone)]
pub struct Q4QuantizeKernel {
    kernel: PtxKernel,
    name: String,
    target: TargetArch,
    group_size: usize,
    numel: usize,
    sm_count: u32,
}

impl Q4QuantizeKernel {
    pub fn compile(
        ctx: &DeviceContext,
        stage: &Q4QuantizeStage,
        name: &str,
        target: TargetArch,
    ) -> Result<Self> {
        let numel: usize = stage.shape.iter().product();
        let _ = q4_layout(numel, stage.group_size)?;
        let ptx = emit_q4_quantize_ptx(stage.group_size, stage.input_dtype, name, target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(name)?;
        let sm_count = ctx.props().sm_count.max(1) as u32;
        Ok(Self {
            kernel,
            name: name.to_string(),
            target,
            group_size: stage.group_size,
            numel,
            sm_count,
        })
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, ELEMENTWISE_THREADS, self.jit_stats(), 0)
    }

    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        input: BufferSlice,
        output: BufferSlice,
    ) -> Result<()> {
        if self.numel == 0 {
            return Ok(());
        }
        let layout = q4_layout(self.numel, self.group_size)?;
        let mut in_ptr = arena.device_ptr(input)?;
        let mut out_ptr = arena.device_ptr(output)?;
        let mut numel = self.numel as u32;
        let mut scales_off = layout.scales_offset as u32;
        let mut num_blocks = layout.num_blocks as u32;

        let mut params = [
            &mut in_ptr as *mut u64 as *mut c_void,
            &mut out_ptr as *mut u64 as *mut c_void,
            &mut numel as *mut u32 as *mut c_void,
            &mut scales_off as *mut u32 as *mut c_void,
            &mut num_blocks as *mut u32 as *mut c_void,
        ];

        let grid_x = if self.group_size >= 32 {
            let warps_per_cta = ELEMENTWISE_THREADS / 32;
            num_blocks
                .div_ceil(warps_per_cta)
                .min(self.sm_count * 16)
                .max(1)
        } else {
            num_blocks
                .div_ceil(ELEMENTWISE_THREADS)
                .min(self.sm_count * 16)
                .max(1)
        };

        unsafe {
            self.kernel
                .launch(stream, [grid_x, 1, 1], [ELEMENTWISE_THREADS, 1, 1], 0, &mut params)?;
        }
        Ok(())
    }
}

// ============================================================================
// Q4DequantizeKernel
// ============================================================================

/// Emit PTX for planar `Q4Block` dequantization (`val = (q - 8) * scale`) to `F32`/`F16`/`I8`.
pub fn emit_q4_dequantize_ptx(
    group_size: usize,
    output_dtype: DType,
    kernel_name: &str,
    target: TargetArch,
) -> String {
    let mut out = String::with_capacity(2048);
    let gs = group_size as u32;
    let out_ep = match output_dtype {
        DType::F32 => OutputEpilogue::None,
        dt => OutputEpilogue::Cast { to: dt },
    };
    let out_eb = out_ep.output_elem_bytes();

    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    writeln!(out, "    .param .u64 p_in,").unwrap();
    writeln!(out, "    .param .u64 p_out,").unwrap();
    writeln!(out, "    .param .u32 p_numel,").unwrap();
    writeln!(out, "    .param .u32 p_nibble_bytes,").unwrap();
    writeln!(out, "    .param .u32 p_scales_off").unwrap();
    writeln!(out, ") {{").unwrap();

    writeln!(out, "    .reg .pred %p<4>;").unwrap();
    writeln!(out, "    .reg .u32 %r_tid, %r_bid, %r_gdim, %r_idx, %r_stride;").unwrap();
    writeln!(out, "    .reg .u32 %r_numel, %r_nbytes, %r_soff, %r_i0, %r_i1, %r_blk, %r_byte, %r_q0, %r_q1, %r_boff;").unwrap();
    writeln!(out, "    .reg .s32 %s0;").unwrap();
    writeln!(out, "    .reg .b16 %h0;").unwrap();
    writeln!(out, "    .reg .f32 %f_scale, %f_v0, %f_v1, %ft0, %ft1, %ft2;").unwrap();
    writeln!(out, "    .reg .u64 %rd_in, %rd_out, %rd_addr;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_in, [p_in];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_out, [p_out];").unwrap();
    writeln!(out, "    ld.param.u32 %r_numel, [p_numel];").unwrap();
    writeln!(out, "    ld.param.u32 %r_nbytes, [p_nibble_bytes];").unwrap();
    writeln!(out, "    ld.param.u32 %r_soff, [p_scales_off];").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_gdim, %nctaid.x;").unwrap();
    writeln!(out, "    mad.lo.u32 %r_idx, %r_bid, {ELEMENTWISE_THREADS}, %r_tid;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_stride, %r_gdim, {ELEMENTWISE_THREADS};").unwrap();

    writeln!(out, "LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_idx, %r_nbytes;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();

    // Load packed nibble byte
    writeln!(out, "    cvt.u64.u32 %rd_addr, %r_idx;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_in, %rd_addr;").unwrap();
    writeln!(out, "    ld.global.u8 %r_byte, [%rd_addr];").unwrap();

    // Compute element indices i0 = 2 * idx, i1 = i0 + 1; since group_size is even, both share block!
    writeln!(out, "    shl.b32 %r_i0, %r_idx, 1;").unwrap();
    writeln!(out, "    add.u32 %r_i1, %r_i0, 1;").unwrap();
    if gs.is_power_of_two() {
        writeln!(out, "    shr.u32 %r_blk, %r_i0, {};", gs.trailing_zeros()).unwrap();
    } else {
        writeln!(out, "    div.u32 %r_blk, %r_i0, {gs};").unwrap();
    }

    // Load per-block scale via read-only texture cache
    writeln!(out, "    mad.lo.u32 %r_boff, %r_blk, 4, %r_soff;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_addr, %r_boff;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_in, %rd_addr;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f_scale, [%rd_addr];").unwrap();

    // Unpack low and high nibbles: (q - 8.0) * scale
    writeln!(out, "    and.b32 %r_q0, %r_byte, 15;").unwrap();
    writeln!(out, "    shr.u32 %r_q1, %r_byte, 4;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %f_v0, %r_q0;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %f_v1, %r_q1;").unwrap();
    writeln!(out, "    sub.rn.f32 %f_v0, %f_v0, 0f41000000;").unwrap();
    writeln!(out, "    sub.rn.f32 %f_v1, %f_v1, 0f41000000;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_v0, %f_v0, %f_scale;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_v1, %f_v1, %f_scale;").unwrap();

    // Store pair (use v2.f32 fast path when output is F32 and i1 < numel)
    if output_dtype == DType::F32 {
        writeln!(out, "    setp.lt.u32 %p1, %r_i1, %r_numel;").unwrap();
        emit_byte_addr_from_u32(&mut out, "%rd_out", "%r_i0", 4, "%rd_addr");
        writeln!(out, "    @%p1 st.global.v2.f32 [%rd_addr], {{%f_v0, %f_v1}};").unwrap();
        writeln!(out, "    @!%p1 st.global.f32 [%rd_addr], %f_v0;").unwrap();
    } else {
        emit_byte_addr_from_u32(&mut out, "%rd_out", "%r_i0", out_eb, "%rd_addr");
        emit_store_epilogue_scalar(
            &mut out,
            out_ep,
            "%f_v0",
            "%rd_addr",
            "%ft0",
            "%ft1",
            "%ft2",
            "%h0",
            "%s0",
            "%p2",
        );
        writeln!(out, "    setp.ge.u32 %p1, %r_i1, %r_numel;").unwrap();
        writeln!(out, "    @%p1 bra NEXT_ITER;").unwrap();
        emit_byte_addr_from_u32(&mut out, "%rd_out", "%r_i1", out_eb, "%rd_addr");
        emit_store_epilogue_scalar(
            &mut out,
            out_ep,
            "%f_v1",
            "%rd_addr",
            "%ft0",
            "%ft1",
            "%ft2",
            "%h0",
            "%s0",
            "%p2",
        );
        writeln!(out, "NEXT_ITER:").unwrap();
    }

    writeln!(out, "    add.u32 %r_idx, %r_idx, %r_stride;").unwrap();
    writeln!(out, "    bra LOOP;").unwrap();
    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled planar `Q4Block` dequantization kernel.
#[derive(Debug, Clone)]
pub struct Q4DequantizeKernel {
    kernel: PtxKernel,
    name: String,
    target: TargetArch,
    group_size: usize,
    numel: usize,
    sm_count: u32,
}

impl Q4DequantizeKernel {
    pub fn compile(
        ctx: &DeviceContext,
        stage: &Q4DequantizeStage,
        name: &str,
        target: TargetArch,
    ) -> Result<Self> {
        let numel: usize = stage.shape.iter().product();
        let _ = q4_layout(numel, stage.group_size)?;
        let ptx = emit_q4_dequantize_ptx(stage.group_size, stage.output_dtype, name, target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(name)?;
        let sm_count = ctx.props().sm_count.max(1) as u32;
        Ok(Self {
            kernel,
            name: name.to_string(),
            target,
            group_size: stage.group_size,
            numel,
            sm_count,
        })
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, ELEMENTWISE_THREADS, self.jit_stats(), 0)
    }

    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        input: BufferSlice,
        output: BufferSlice,
    ) -> Result<()> {
        if self.numel == 0 {
            return Ok(());
        }
        let layout = q4_layout(self.numel, self.group_size)?;
        let mut in_ptr = arena.device_ptr(input)?;
        let mut out_ptr = arena.device_ptr(output)?;
        let mut numel = self.numel as u32;
        let mut nibble_bytes = layout.nibble_bytes as u32;
        let mut scales_off = layout.scales_offset as u32;

        let mut params = [
            &mut in_ptr as *mut u64 as *mut c_void,
            &mut out_ptr as *mut u64 as *mut c_void,
            &mut numel as *mut u32 as *mut c_void,
            &mut nibble_bytes as *mut u32 as *mut c_void,
            &mut scales_off as *mut u32 as *mut c_void,
        ];

        let grid_x = nibble_bytes
            .div_ceil(ELEMENTWISE_THREADS)
            .min(self.sm_count * 16)
            .max(1);

        unsafe {
            self.kernel
                .launch(stream, [grid_x, 1, 1], [ELEMENTWISE_THREADS, 1, 1], 0, &mut params)?;
        }
        Ok(())
    }
}
