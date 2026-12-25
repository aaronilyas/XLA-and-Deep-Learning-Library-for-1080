//! Pure-Rust reference evaluator for [`xla_ir::Graph`].

use crate::error::{CpuRefError, Result};
use crate::tensor_data::TensorData;
use std::collections::HashMap;
use xla_ir::{contiguous_strides, DType, GemmEpilogue, Graph, NodeId, Op};

/// Reference CPU interpreter executing every [`Op`] and [`GemmEpilogue`] in an [`xla_ir::Graph`].
pub struct CpuEvaluator;

impl CpuEvaluator {
    /// Execute `graph` using `feeds` keyed by [`NodeId`], returning all evaluated node tensors.
    pub fn eval_all(
        graph: &Graph,
        feeds: &HashMap<NodeId, TensorData>,
    ) -> Result<HashMap<NodeId, TensorData>> {
        graph.validate()?;
        let mut values: HashMap<NodeId, TensorData> = HashMap::with_capacity(graph.nodes().len());

        for node in graph.nodes() {
            let out = match &node.op {
                Op::Input { name } | Op::Parameter { name, .. } => {
                    let feed = feeds.get(&node.id).ok_or_else(|| CpuRefError::MissingFeed {
                        node: node.id,
                        name: name.clone(),
                    })?;
                    if feed.shape() != node.meta.shape.as_slice() {
                        return Err(CpuRefError::FeedShapeMismatch {
                            node: node.id,
                            expected: node.meta.shape.clone(),
                            actual: feed.shape().to_vec(),
                        });
                    }
                    if feed.dtype() != node.meta.dtype {
                        return Err(CpuRefError::FeedDTypeMismatch {
                            node: node.id,
                            expected: node.meta.dtype,
                            actual: feed.dtype(),
                        });
                    }
                    if feed.meta().is_contiguous() && feed.meta().offset == 0 {
                        feed.clone()
                    } else {
                        feed.cast(feed.dtype())?
                    }
                }
                Op::Constant { value } => {
                    let data = vec![*value; node.meta.numel()];
                    TensorData::from_f32(node.meta.shape.clone(), &data)?
                }
                Op::Gemm {
                    lhs,
                    rhs,
                    transpose_lhs,
                    transpose_rhs,
                    epilogue,
                } => eval_gemm(
                    &values[lhs],
                    &values[rhs],
                    *transpose_lhs,
                    *transpose_rhs,
                    epilogue,
                    &values,
                    &node.meta.shape,
                )?,
                Op::Add(a, b) => eval_binary(&values[a], &values[b], node.meta.dtype, |x, y| x + y)?,
                Op::Mul(a, b) => eval_binary(&values[a], &values[b], node.meta.dtype, |x, y| x * y)?,
                Op::Max(a, b) => eval_binary(&values[a], &values[b], node.meta.dtype, |x, y| {
                    if x.is_nan() || y.is_nan() {
                        f32::NAN
                    } else if x >= y {
                        x
                    } else {
                        y
                    }
                })?,
                Op::Neg(x) => eval_unary(&values[x], node.meta.dtype, |v| -v)?,
                Op::Recip(x) => eval_unary(&values[x], node.meta.dtype, |v| 1.0 / v)?,
                Op::Exp(x) => eval_unary(&values[x], node.meta.dtype, f32::exp)?,
                Op::Log(x) => eval_unary(&values[x], node.meta.dtype, f32::ln)?,
                Op::Rsqrt(x) => eval_unary(&values[x], node.meta.dtype, |v| 1.0 / v.sqrt())?,
                Op::Cast { input, to } => values[input].cast(*to)?,
                Op::Where {
                    cond,
                    on_true,
                    on_false,
                } => {
                    let c = values[cond].to_f32_vec();
                    let t = values[on_true].to_f32_vec();
                    let f = values[on_false].to_f32_vec();
                    let out_vals: Vec<f32> = c
                        .iter()
                        .zip(t.iter().zip(f.iter()))
                        .map(|(&cv, (&tv, &fv))| if cv != 0.0 { tv } else { fv })
                        .collect();
                    TensorData::from_f32_as_dtype(
                        node.meta.shape.clone(),
                        &out_vals,
                        node.meta.dtype,
                    )?
                }
                Op::Sum {
                    input,
                    axes,
                    keep_dims,
                } => eval_reduce(&values[input], axes, *keep_dims, ReduceKind::Sum)?,
                Op::MaxReduce {
                    input,
                    axes,
                    keep_dims,
                } => eval_reduce(&values[input], axes, *keep_dims, ReduceKind::Max)?,
                Op::Reshape { input, shape } => values[input].reshape(shape.clone())?,
                Op::Permute { input, dims } => values[input].permute(dims)?,
                Op::Slice { input, ranges } => values[input].slice(ranges)?,
                Op::Broadcast { input, shape } => values[input].broadcast_to(shape.clone())?,
                Op::Pad {
                    input,
                    padding,
                    value,
                } => eval_pad(&values[input], padding, *value, &node.meta.shape)?,
                Op::BoundaryExport {
                    input,
                    compress_to,
                    scale,
                } => {
                    let vals = values[input].to_f32_vec();
                    boundary_compress(&node.meta.shape, &vals, *compress_to, *scale)?
                }
                Op::BoundaryImport {
                    input,
                    decompress_from,
                    output_dtype,
                    scale,
                } => boundary_decompress(
                    &values[input],
                    &node.meta.shape,
                    *decompress_from,
                    *output_dtype,
                    *scale,
                )?,
            };
            values.insert(node.id, out);
        }

        Ok(values)
    }

    /// Execute `graph` and return tensors for `graph.outputs()` in order.
    pub fn eval(
        graph: &Graph,
        feeds: &HashMap<NodeId, TensorData>,
    ) -> Result<Vec<TensorData>> {
        let all = Self::eval_all(graph, feeds)?;
        Ok(graph.outputs().iter().map(|id| all[id].clone()).collect())
    }

    /// Execute `graph` using `feeds` keyed by `Input`/`Parameter` name, returning `graph.outputs()`.
    pub fn eval_by_name(
        graph: &Graph,
        feeds: &HashMap<String, TensorData>,
    ) -> Result<Vec<TensorData>> {
        let by_id = map_feeds_by_name(graph, feeds)?;
        Self::eval(graph, &by_id)
    }

    /// Execute `graph` using `feeds` keyed by `Input`/`Parameter` name, returning all node tensors.
    pub fn eval_all_by_name(
        graph: &Graph,
        feeds: &HashMap<String, TensorData>,
    ) -> Result<HashMap<NodeId, TensorData>> {
        let by_id = map_feeds_by_name(graph, feeds)?;
        Self::eval_all(graph, &by_id)
    }
}

fn map_feeds_by_name(
    graph: &Graph,
    feeds: &HashMap<String, TensorData>,
) -> Result<HashMap<NodeId, TensorData>> {
    let mut by_id = HashMap::new();
    for node in graph.nodes() {
        if let Op::Input { name } | Op::Parameter { name, .. } = &node.op {
            let tensor = feeds
                .get(name)
                .ok_or_else(|| CpuRefError::MissingFeed {
                    node: node.id,
                    name: name.clone(),
                })?;
            by_id.insert(node.id, tensor.clone());
        }
    }
    Ok(by_id)
}

fn eval_unary<F: Fn(f32) -> f32>(input: &TensorData, out_dtype: DType, f: F) -> Result<TensorData> {
    let vals: Vec<f32> = input.to_f32_vec().into_iter().map(f).collect();
    TensorData::from_f32_as_dtype(input.shape().to_vec(), &vals, out_dtype)
}

fn eval_binary<F: Fn(f32, f32) -> f32>(
    lhs: &TensorData,
    rhs: &TensorData,
    out_dtype: DType,
    f: F,
) -> Result<TensorData> {
    let a = lhs.to_f32_vec();
    let b = rhs.to_f32_vec();
    let vals: Vec<f32> = a.iter().zip(b.iter()).map(|(&x, &y)| f(x, y)).collect();
    TensorData::from_f32_as_dtype(lhs.shape().to_vec(), &vals, out_dtype)
}

#[derive(Clone, Copy)]
enum ReduceKind {
    Sum,
    Max,
}

fn eval_pad(
    input: &TensorData,
    padding: &[(usize, usize)],
    value: f32,
    out_shape: &[usize],
) -> Result<TensorData> {
    let out_numel: usize = out_shape.iter().product();
    let mut out = vec![value; out_numel];
    let in_shape = input.shape();
    let in_numel: usize = in_shape.iter().product();

    if in_numel > 0 && out_numel > 0 {
        let in_vals = input.to_f32_vec();
        let rank = in_shape.len();
        if rank == 0 {
            out[0] = in_vals[0];
        } else {
            let out_strides = contiguous_strides(out_shape);
            let mut coords = vec![0usize; rank];
            for &val in &in_vals {
                let mut out_idx = 0usize;
                for d in 0..rank {
                    out_idx += (coords[d] + padding[d].0) * out_strides[d];
                }
                out[out_idx] = val;

                for d in (0..rank).rev() {
                    coords[d] += 1;
                    if coords[d] < in_shape[d] {
                        break;
                    }
                    coords[d] = 0;
                }
            }
        }
    }

    TensorData::from_f32_as_dtype(out_shape.to_vec(), &out, input.dtype())
}

fn eval_reduce(
    input: &TensorData,
    axes: &[usize],
    keep_dims: bool,
    kind: ReduceKind,
) -> Result<TensorData> {
    let in_shape = input.shape();
    let rank = in_shape.len();
    let mut reduced = vec![false; rank];
    for &ax in axes {
        reduced[ax] = true;
    }

    let mut out_shape = Vec::with_capacity(rank);
    for (i, &dim) in in_shape.iter().enumerate() {
        if reduced[i] {
            if keep_dims {
                out_shape.push(1);
            }
        } else {
            out_shape.push(dim);
        }
    }
    let out_strides = contiguous_strides(&out_shape);
    let out_numel: usize = out_shape.iter().product();

    let init = match kind {
        ReduceKind::Sum => 0.0f32,
        ReduceKind::Max => f32::NEG_INFINITY,
    };
    let mut acc = vec![init; out_numel];

    let in_vals = input.to_f32_vec();
    let in_numel = in_vals.len();
    let mut coords = vec![0usize; rank];

    for &val in in_vals.iter().take(in_numel) {
        let mut out_idx = 0usize;
        let mut out_dim = 0usize;
        for d in 0..rank {
            if reduced[d] {
                if keep_dims {
                    out_dim += 1;
                }
            } else {
                out_idx += coords[d] * out_strides[out_dim];
                out_dim += 1;
            }
        }

        match kind {
            ReduceKind::Sum => acc[out_idx] += val,
            ReduceKind::Max => {
                let cur = acc[out_idx];
                acc[out_idx] = if val.is_nan() || cur.is_nan() {
                    f32::NAN
                } else if val > cur {
                    val
                } else {
                    cur
                };
            }
        }

        for d in (0..rank).rev() {
            coords[d] += 1;
            if coords[d] < in_shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }

    TensorData::from_f32_as_dtype(out_shape, &acc, input.dtype())
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn boundary_compress(
    shape: &[usize],
    vals: &[f32],
    compress_to: DType,
    scale: f32,
) -> Result<TensorData> {
    match compress_to {
        DType::F32 => TensorData::from_f32(shape.to_vec(), vals),
        DType::F16 => TensorData::from_f32_as_f16(shape.to_vec(), vals),
        DType::I8 => {
            let q: Vec<i8> = vals
                .iter()
                .map(|&x| (x / scale).round().clamp(-128.0, 127.0) as i8)
                .collect();
            TensorData::from_i8(shape.to_vec(), &q)
        }
        DType::Q4Block { group_size } => TensorData::quantize_q4(shape.to_vec(), vals, group_size),
    }
}

fn boundary_decompress(
    input: &TensorData,
    shape: &[usize],
    decompress_from: DType,
    output_dtype: DType,
    scale: f32,
) -> Result<TensorData> {
    let vals = match decompress_from {
        DType::F32 | DType::F16 | DType::Q4Block { .. } => input.to_f32_vec(),
        DType::I8 => input
            .to_f32_vec()
            .into_iter()
            .map(|q| q * scale)
            .collect(),
    };
    TensorData::from_f32_as_dtype(shape.to_vec(), &vals, output_dtype)
}

fn eval_gemm(
    lhs: &TensorData,
    rhs: &TensorData,
    transpose_lhs: bool,
    transpose_rhs: bool,
    epilogue: &GemmEpilogue,
    values: &HashMap<NodeId, TensorData>,
    out_shape: &[usize],
) -> Result<TensorData> {
    let lhs_shape = lhs.shape();
    let rhs_shape = rhs.shape();
    let lr = lhs_shape.len();
    let rr = rhs_shape.len();

    let (m, k) = if transpose_lhs {
        (lhs_shape[lr - 1], lhs_shape[lr - 2])
    } else {
        (lhs_shape[lr - 2], lhs_shape[lr - 1])
    };
    let n = if transpose_rhs {
        rhs_shape[rr - 2]
    } else {
        rhs_shape[rr - 1]
    };

    let lhs_batch_shape = &lhs_shape[..lr - 2];
    let rhs_batch_shape = &rhs_shape[..rr - 2];
    let out_batch_shape = &out_shape[..out_shape.len() - 2];
    let batch_rank = out_batch_shape.len();
    let num_batches: usize = out_batch_shape.iter().product();

    let lhs_mat_stride = lhs_shape[lr - 2] * lhs_shape[lr - 1];
    let rhs_mat_stride = rhs_shape[rr - 2] * rhs_shape[rr - 1];
    let lhs_batch_strides = broadcast_batch_strides(lhs_batch_shape, batch_rank, lhs_mat_stride);
    let rhs_batch_strides = broadcast_batch_strides(rhs_batch_shape, batch_rank, rhs_mat_stride);

    let lhs_vals = lhs.to_f32_vec();
    let rhs_vals = rhs.to_f32_vec();

    let out_numel: usize = out_shape.iter().product();
    let mut out = vec![0.0f32; out_numel];

    let mut batch_coords = vec![0usize; batch_rank];
    for b_idx in 0..num_batches {
        let lhs_base: usize = batch_coords
            .iter()
            .zip(lhs_batch_strides.iter())
            .map(|(&c, &s)| c * s)
            .sum();
        let rhs_base: usize = batch_coords
            .iter()
            .zip(rhs_batch_strides.iter())
            .map(|(&c, &s)| c * s)
            .sum();
        let out_base = b_idx * m * n;

        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    let a_off = if transpose_lhs { p * m + i } else { i * k + p };
                    let b_off = if transpose_rhs { j * k + p } else { p * n + j };
                    acc = lhs_vals[lhs_base + a_off].mul_add(rhs_vals[rhs_base + b_off], acc);
                }
                out[out_base + i * n + j] = acc;
            }
        }

        for d in (0..batch_rank).rev() {
            batch_coords[d] += 1;
            if batch_coords[d] < out_batch_shape[d] {
                break;
            }
            batch_coords[d] = 0;
        }
    }

    // Apply epilogue
    match *epilogue {
        GemmEpilogue::None => TensorData::from_f32(out_shape.to_vec(), &out),
        GemmEpilogue::Bias { bias } => {
            add_broadcast_bias(&mut out, &values[&bias], out_shape)?;
            TensorData::from_f32(out_shape.to_vec(), &out)
        }
        GemmEpilogue::SiLU => {
            for v in &mut out {
                *v = silu(*v);
            }
            TensorData::from_f32(out_shape.to_vec(), &out)
        }
        GemmEpilogue::BiasSiLU { bias } => {
            add_broadcast_bias(&mut out, &values[&bias], out_shape)?;
            for v in &mut out {
                *v = silu(*v);
            }
            TensorData::from_f32(out_shape.to_vec(), &out)
        }
        GemmEpilogue::Cast { to } => TensorData::from_f32_as_dtype(out_shape.to_vec(), &out, to),
        GemmEpilogue::BiasCast { bias, to } => {
            add_broadcast_bias(&mut out, &values[&bias], out_shape)?;
            TensorData::from_f32_as_dtype(out_shape.to_vec(), &out, to)
        }
        GemmEpilogue::BoundaryExport { compress_to, scale } => {
            boundary_compress(out_shape, &out, compress_to, scale)
        }
    }
}

fn broadcast_batch_strides(
    batch_shape: &[usize],
    out_batch_rank: usize,
    mat_elems: usize,
) -> Vec<usize> {
    let raw = contiguous_strides(batch_shape);
    let pad = out_batch_rank - batch_shape.len();
    let mut strides = vec![0usize; out_batch_rank];
    for i in 0..batch_shape.len() {
        strides[pad + i] = if batch_shape[i] == 1 {
            0
        } else {
            raw[i] * mat_elems
        };
    }
    strides
}

fn add_broadcast_bias(out: &mut [f32], bias: &TensorData, out_shape: &[usize]) -> Result<()> {
    let bcast = bias.broadcast_to(out_shape.to_vec())?;
    let bvals = bcast.to_f32_vec();
    for (o, &b) in out.iter_mut().zip(bvals.iter()) {
        *o += b;
    }
    Ok(())
}
