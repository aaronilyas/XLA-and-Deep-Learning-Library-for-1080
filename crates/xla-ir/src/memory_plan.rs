//! Static interval-graph memory planner for zero-allocation GPU scratchpad reuse.
//!
//! Computes exact inclusive liveness intervals `[first_write, last_read]` over topological
//! execution order, folds zero-copy views (`Reshape`, `Permute`, `Slice`, `Broadcast`) onto
//! their physical backing buffers, and solves 1D interval packing using deterministic
//! greedy placement (comparing lowest-offset first-fit and best-fit hole selection) with
//! formal pairwise non-overlap verification.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};

use crate::error::{IrError, Result};
use crate::graph::Graph;
use crate::op::{NodeId, Op};

/// Default VRAM scratchpad alignment in bytes (matches `xla_runtime::DEFAULT_ALIGN = 256`).
pub const DEFAULT_MEMORY_ALIGN: usize = 256;

/// Lifetime and size specification for a single physical buffer to be placed in scratchpad.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferRequest {
    /// Physical buffer node identifier.
    pub id: NodeId,
    /// Exact logical buffer byte size.
    pub size_bytes: usize,
    /// Inclusive start time step (first write).
    pub first_write: usize,
    /// Inclusive end time step (last read).
    pub last_read: usize,
}

/// Static offset assignment for a single physical buffer inside the packed scratchpad.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferAssignment {
    pub id: NodeId,
    pub offset: usize,
    pub size_bytes: usize,
    pub aligned_size: usize,
    pub first_write: usize,
    pub last_read: usize,
}

/// Verified static offset assignment plan produced by [`pack_intervals`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntervalPackingPlan {
    pub align: usize,
    pub total_bytes: usize,
    pub peak_live_bytes: usize,
    pub naive_bytes: usize,
    pub assignments: Vec<BufferAssignment>,
    pub offset_by_id: HashMap<NodeId, usize>,
}

impl IntervalPackingPlan {
    /// Memory compression factor (`naive_bytes / total_bytes`, or `1.0` if empty).
    #[inline]
    pub fn compression_ratio(&self) -> f64 {
        if self.total_bytes == 0 {
            1.0
        } else {
            self.naive_bytes as f64 / self.total_bytes as f64
        }
    }

    /// Packing fragmentation factor (`total_bytes / peak_live_bytes`, ideal `1.0`).
    #[inline]
    pub fn fragmentation_ratio(&self) -> f64 {
        if self.peak_live_bytes == 0 {
            1.0
        } else {
            self.total_bytes as f64 / self.peak_live_bytes as f64
        }
    }

    /// Formal verifier checking alignment, bounds, lifetime validity, lookup-map consistency,
    /// and strict pairwise non-overlap of `[offset, offset + size_bytes)` for all buffer pairs
    /// whose inclusive `[first_write, last_read]` intervals overlap.
    pub fn verify_no_overlap(&self) -> Result<()> {
        if self.align == 0 || !self.align.is_power_of_two() {
            return Err(IrError::MemoryPlanError(format!(
                "invalid alignment {}: must be a non-zero power of two",
                self.align
            )));
        }
        if self.assignments.len() != self.offset_by_id.len() {
            return Err(IrError::MemoryPlanError(format!(
                "assignments len ({}) != offset_by_id len ({})",
                self.assignments.len(),
                self.offset_by_id.len()
            )));
        }

        let mut seen = HashSet::with_capacity(self.assignments.len());
        for a in &self.assignments {
            if !seen.insert(a.id) {
                return Err(IrError::MemoryPlanError(format!(
                    "duplicate buffer assignment for {}",
                    a.id
                )));
            }
            if a.first_write > a.last_read {
                return Err(IrError::MemoryPlanError(format!(
                    "invalid lifetime [{}, {}] for {}",
                    a.first_write, a.last_read, a.id
                )));
            }
            if !a.offset.is_multiple_of(self.align) {
                return Err(IrError::MemoryPlanError(format!(
                    "buffer {} offset {} is not aligned to {}",
                    a.id, a.offset, self.align
                )));
            }
            let expected_aligned = checked_align_up(a.size_bytes, self.align).ok_or_else(|| {
                IrError::MemoryPlanError(format!(
                    "aligned size overflow for {} (size={}, align={})",
                    a.id, a.size_bytes, self.align
                ))
            })?;
            if a.aligned_size != expected_aligned {
                return Err(IrError::MemoryPlanError(format!(
                    "buffer {} aligned_size {} != expected {}",
                    a.id, a.aligned_size, expected_aligned
                )));
            }
            let end = a.offset.checked_add(a.aligned_size).ok_or_else(|| {
                IrError::MemoryPlanError(format!("buffer {} offset + aligned_size overflow", a.id))
            })?;
            if end > self.total_bytes {
                return Err(IrError::MemoryPlanError(format!(
                    "buffer {} range [{}..{}) exceeds total_bytes {}",
                    a.id, a.offset, end, self.total_bytes
                )));
            }
            if self.offset_by_id.get(&a.id).copied() != Some(a.offset) {
                return Err(IrError::MemoryPlanError(format!(
                    "offset_by_id mismatch for {}",
                    a.id
                )));
            }
        }

        for i in 0..self.assignments.len() {
            let a = &self.assignments[i];
            if a.size_bytes == 0 {
                continue;
            }
            let a_end = a.offset + a.size_bytes;
            for b in &self.assignments[(i + 1)..] {
                if b.size_bytes == 0 {
                    continue;
                }
                let lifetimes_overlap = a.first_write <= b.last_read && b.first_write <= a.last_read;
                if lifetimes_overlap {
                    let b_end = b.offset + b.size_bytes;
                    if a.offset < b_end && b.offset < a_end {
                        return Err(IrError::MemoryPlanError(format!(
                            "live buffers {} [{}..{}) (t=[{},{}]) and {} [{}..{}) (t=[{},{}]) overlap",
                            a.id,
                            a.offset,
                            a_end,
                            a.first_write,
                            a.last_read,
                            b.id,
                            b.offset,
                            b_end,
                            b.first_write,
                            b.last_read
                        )));
                    }
                }
            }
        }

        Ok(())
    }
}

/// Options controlling IR-level static graph memory planning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphMemoryPlanOptions {
    /// Byte alignment for every packed scratchpad allocation.
    pub align: usize,
    /// Nodes routed directly to caller-owned external regions (e.g., saved activation slots,
    /// bridge gradients, weight gradient accumulators) rather than the transient scratchpad.
    pub external_outputs: HashSet<NodeId>,
}

impl Default for GraphMemoryPlanOptions {
    fn default() -> Self {
        Self {
            align: DEFAULT_MEMORY_ALIGN,
            external_outputs: HashSet::new(),
        }
    }
}

/// Complete IR-level static memory plan for a [`Graph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphMemoryPlan {
    /// Packed transient scratchpad assignments.
    pub packing: IntervalPackingPlan,
    /// Zero-copy view aliases (`view_node_id -> physical_base_node_id`).
    pub view_aliases: HashMap<NodeId, NodeId>,
    /// Inclusive liveness intervals `(first_write, last_read)` for all physical non-source nodes.
    pub live_intervals: HashMap<NodeId, (usize, usize)>,
    /// Sum of aligned byte sizes of unique physical nodes routed to `external_outputs`.
    pub external_output_bytes: usize,
}

impl GraphMemoryPlan {
    /// Verifies that the packed transient scratchpad plan has zero live byte-range overlaps.
    #[inline]
    pub fn verify(&self) -> Result<()> {
        self.packing.verify_no_overlap()
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PackingStrategy {
    LowestOffset,
    BestFitHole,
}

/// Solves 1D interval packing for `requests` at alignment `align`.
///
/// Runs two deterministic greedy strategies (size-descending lowest-offset and size-descending
/// best-fit hole), retains whichever achieves the smaller `total_bytes`, and verifies formal
/// pairwise non-overlap before returning.
pub fn pack_intervals(requests: &[BufferRequest], align: usize) -> Result<IntervalPackingPlan> {
    if align == 0 || !align.is_power_of_two() {
        return Err(IrError::MemoryPlanError(format!(
            "invalid alignment {align}: must be a non-zero power of two"
        )));
    }

    let mut seen_ids = HashSet::with_capacity(requests.len());
    let mut aligned_sizes = Vec::with_capacity(requests.len());
    let mut naive_bytes = 0usize;

    for req in requests {
        if !seen_ids.insert(req.id) {
            return Err(IrError::MemoryPlanError(format!(
                "duplicate BufferRequest for {}",
                req.id
            )));
        }
        if req.first_write > req.last_read {
            return Err(IrError::MemoryPlanError(format!(
                "invalid lifetime [{}, {}] for {}",
                req.first_write, req.last_read, req.id
            )));
        }
        let aligned_size = checked_align_up(req.size_bytes, align).ok_or_else(|| {
            IrError::MemoryPlanError(format!(
                "aligned size overflow for {} (size={}, align={align})",
                req.id, req.size_bytes
            ))
        })?;
        naive_bytes = naive_bytes.checked_add(aligned_size).ok_or_else(|| {
            IrError::MemoryPlanError("naive_bytes sum overflow during interval packing".into())
        })?;
        aligned_sizes.push(aligned_size);
    }

    // Exact sweep-line peak live bytes over inclusive [first_write, last_read].
    // At equal timestamps, starts (0) sort before ends (1) because intervals are inclusive.
    let mut events: Vec<(usize, u8, usize)> = Vec::with_capacity(requests.len() * 2);
    for (req, &asz) in requests.iter().zip(aligned_sizes.iter()) {
        if asz == 0 {
            continue;
        }
        events.push((req.first_write, 0, asz));
        events.push((req.last_read, 1, asz));
    }
    events.sort_unstable_by_key(|&(t, kind, _)| (t, kind));

    let mut current_live = 0usize;
    let mut peak_live_bytes = 0usize;
    for (_, kind, sz) in events {
        if kind == 0 {
            current_live = current_live.checked_add(sz).ok_or_else(|| {
                IrError::MemoryPlanError("peak_live_bytes overflow during sweep-line".into())
            })?;
            peak_live_bytes = peak_live_bytes.max(current_live);
        } else {
            current_live -= sz;
        }
    }

    // Deterministic size-descending ordering (tie-break by first_write, longer lifetime, id).
    let mut order: Vec<usize> = (0..requests.len()).collect();
    order.sort_by_key(|&idx| {
        let r = &requests[idx];
        (
            Reverse(aligned_sizes[idx]),
            r.first_write,
            Reverse(r.last_read),
            r.id,
        )
    });

    let (assign_lo, total_lo) = run_greedy_packer(
        requests,
        &aligned_sizes,
        &order,
        PackingStrategy::LowestOffset,
    )?;
    let (assign_bf, total_bf) = run_greedy_packer(
        requests,
        &aligned_sizes,
        &order,
        PackingStrategy::BestFitHole,
    )?;

    let (assignments, total_bytes) = if total_bf < total_lo {
        (assign_bf, total_bf)
    } else {
        (assign_lo, total_lo)
    };

    let mut offset_by_id = HashMap::with_capacity(assignments.len());
    for a in &assignments {
        offset_by_id.insert(a.id, a.offset);
    }

    let plan = IntervalPackingPlan {
        align,
        total_bytes,
        peak_live_bytes,
        naive_bytes,
        assignments,
        offset_by_id,
    };
    plan.verify_no_overlap()?;
    Ok(plan)
}

fn run_greedy_packer(
    requests: &[BufferRequest],
    aligned_sizes: &[usize],
    order: &[usize],
    strategy: PackingStrategy,
) -> Result<(Vec<BufferAssignment>, usize)> {
    let mut placed_slots: Vec<Option<BufferAssignment>> = vec![None; requests.len()];
    let mut placed_active: Vec<BufferAssignment> = Vec::with_capacity(requests.len());
    let mut occupied: Vec<(usize, usize)> = Vec::new();
    let mut total_bytes = 0usize;

    for &idx in order {
        let req = &requests[idx];
        let aligned_size = aligned_sizes[idx];

        let offset = if aligned_size == 0 {
            0
        } else {
            occupied.clear();
            for p in &placed_active {
                if p.aligned_size > 0
                    && p.first_write <= req.last_read
                    && req.first_write <= p.last_read
                {
                    occupied.push((p.offset, p.offset + p.aligned_size));
                }
            }
            occupied.sort_unstable_by_key(|&(start, end)| (start, end));

            let mut prev_end = 0usize;
            let mut chosen: Option<(usize, usize)> = None; // (offset, gap_len)

            for &(occ_start, occ_end) in &occupied {
                if occ_start > prev_end {
                    let gap_len = occ_start - prev_end;
                    if gap_len >= aligned_size {
                        match strategy {
                            PackingStrategy::LowestOffset => {
                                chosen = Some((prev_end, gap_len));
                                break;
                            }
                            PackingStrategy::BestFitHole => match chosen {
                                None => chosen = Some((prev_end, gap_len)),
                                Some((_, best_len)) if gap_len < best_len => {
                                    chosen = Some((prev_end, gap_len));
                                }
                                _ => {}
                            },
                        }
                    }
                }
                if occ_end > prev_end {
                    prev_end = occ_end;
                }
            }

            chosen.map_or(prev_end, |(off, _)| off)
        };

        let end = offset.checked_add(aligned_size).ok_or_else(|| {
            IrError::MemoryPlanError(format!("buffer {} offset overflow during packing", req.id))
        })?;
        total_bytes = total_bytes.max(end);

        let assignment = BufferAssignment {
            id: req.id,
            offset,
            size_bytes: req.size_bytes,
            aligned_size,
            first_write: req.first_write,
            last_read: req.last_read,
        };
        placed_slots[idx] = Some(assignment);
        if aligned_size > 0 {
            placed_active.push(assignment);
        }
    }

    let assignments: Vec<BufferAssignment> = placed_slots
        .into_iter()
        .map(|slot| slot.expect("every request must be assigned"))
        .collect();
    Ok((assignments, total_bytes))
}

/// Computes an IR-level static memory plan for `graph` at byte alignment `align`.
pub fn plan_graph_memory(graph: &Graph, align: usize) -> Result<GraphMemoryPlan> {
    plan_graph_memory_with_options(
        graph,
        &GraphMemoryPlanOptions {
            align,
            external_outputs: HashSet::new(),
        },
    )
}

/// Computes an IR-level static memory plan for `graph` using `options`.
///
/// - Zero-copy views (`Reshape`, `Permute`, `Slice`, `Broadcast`) allocate 0 bytes and extend
///   their physical base node's `last_read`.
/// - Graph sources (`Input`, `Parameter`, `Constant`) are excluded from the transient scratchpad.
/// - Nodes in `options.external_outputs` (resolved through views) are excluded from the
///   transient scratchpad and accounted for in `external_output_bytes`.
/// - Non-external `graph.outputs()` stay live through `graph.nodes().len()`.
pub fn plan_graph_memory_with_options(
    graph: &Graph,
    options: &GraphMemoryPlanOptions,
) -> Result<GraphMemoryPlan> {
    graph.validate()?;
    if options.align == 0 || !options.align.is_power_of_two() {
        return Err(IrError::MemoryPlanError(format!(
            "invalid alignment {}: must be a non-zero power of two",
            options.align
        )));
    }

    let n = graph.nodes().len();
    let mut base_of = vec![NodeId(0); n];
    let mut view_aliases = HashMap::new();
    let mut is_scratch_candidate = vec![false; n];
    let mut first_write = vec![0usize; n];
    let mut last_read = vec![0usize; n];

    for (idx, node) in graph.nodes().iter().enumerate() {
        if node.op.is_view() {
            let inp = node.inputs()[0];
            let base = base_of[inp.0];
            base_of[idx] = base;
            view_aliases.insert(node.id, base);
        } else {
            base_of[idx] = node.id;
            if !matches!(
                node.op,
                Op::Input { .. } | Op::Parameter { .. } | Op::Constant { .. }
            ) {
                is_scratch_candidate[idx] = true;
                first_write[idx] = idx;
                last_read[idx] = idx;
            }
        }

        // Extend physical base lifetimes for all operands consumed at step `idx`.
        for dep in node.inputs() {
            let phys = base_of[dep.0];
            if is_scratch_candidate[phys.0] {
                last_read[phys.0] = last_read[phys.0].max(idx);
            }
        }
    }

    // Resolve external outputs through views and tally aligned external byte budget.
    let mut external_phys = HashSet::new();
    let mut external_output_bytes = 0usize;
    for &ext_id in &options.external_outputs {
        if ext_id.0 >= n {
            return Err(IrError::InvalidNodeId(ext_id));
        }
        let phys = base_of[ext_id.0];
        if external_phys.insert(phys) {
            let sz = graph.meta(phys).checked_byte_size()?;
            let aligned = checked_align_up(sz, options.align).ok_or_else(|| {
                IrError::MemoryPlanError(format!("external output size overflow for {phys}"))
            })?;
            external_output_bytes = external_output_bytes.checked_add(aligned).ok_or_else(|| {
                IrError::MemoryPlanError("external_output_bytes sum overflow".into())
            })?;
        }
    }

    // Non-external graph outputs must survive past the final node.
    for &out_id in graph.outputs() {
        let phys = base_of[out_id.0];
        if is_scratch_candidate[phys.0] && !external_phys.contains(&phys) {
            last_read[phys.0] = n;
        }
    }

    let mut live_intervals = HashMap::new();
    let mut requests = Vec::new();

    for idx in 0..n {
        if !is_scratch_candidate[idx] {
            continue;
        }
        let id = NodeId(idx);
        live_intervals.insert(id, (first_write[idx], last_read[idx]));
        if external_phys.contains(&id) {
            continue;
        }
        let size_bytes = graph.meta(id).checked_byte_size()?;
        requests.push(BufferRequest {
            id,
            size_bytes,
            first_write: first_write[idx],
            last_read: last_read[idx],
        });
    }

    let packing = pack_intervals(&requests, options.align)?;
    Ok(GraphMemoryPlan {
        packing,
        view_aliases,
        live_intervals,
        external_output_bytes,
    })
}

#[inline]
pub(crate) fn checked_align_up(value: usize, align: usize) -> Option<usize> {
    debug_assert!(align > 0 && align.is_power_of_two());
    let mask = align - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;
    use crate::graph::GraphBuilder;

    #[test]
    fn interval_packing_compresses_chain_and_proves_no_overlap() {
        // Long chain of 16 tensors, each 4096 bytes, lifetime [t, t+1].
        // Peak live is 2 buffers (8192B), naive is 16 * 4096 = 65536B => 8x compression!
        let reqs: Vec<BufferRequest> = (0..16)
            .map(|i| BufferRequest {
                id: NodeId(i),
                size_bytes: 4096,
                first_write: i,
                last_read: i + 1,
            })
            .collect();

        let plan = pack_intervals(&reqs, DEFAULT_MEMORY_ALIGN).unwrap();
        plan.verify_no_overlap().unwrap();
        assert_eq!(plan.naive_bytes, 16 * 4096);
        assert_eq!(plan.peak_live_bytes, 2 * 4096);
        assert_eq!(plan.total_bytes, 2 * 4096);
        assert!((plan.compression_ratio() - 8.0).abs() < 1e-6);
        assert!((plan.fragmentation_ratio() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn interval_packing_handles_zero_byte_and_detects_corrupted_overlap() {
        let reqs = vec![
            BufferRequest {
                id: NodeId(0),
                size_bytes: 0,
                first_write: 0,
                last_read: 5,
            },
            BufferRequest {
                id: NodeId(1),
                size_bytes: 300,
                first_write: 0,
                last_read: 2,
            },
            BufferRequest {
                id: NodeId(2),
                size_bytes: 500,
                first_write: 2,
                last_read: 4,
            },
        ];
        let mut plan = pack_intervals(&reqs, 256).unwrap();
        assert_eq!(plan.offset_by_id[&NodeId(0)], 0);
        // Buffers 1 (512B) and 2 (512B) overlap at t=2, so total must be 1024B
        assert_eq!(plan.peak_live_bytes, 1024);
        assert_eq!(plan.total_bytes, 1024);
        plan.verify_no_overlap().unwrap();

        // Deliberately corrupt assignment 2 to overlap assignment 1
        let off1 = plan.offset_by_id[&NodeId(1)];
        for a in &mut plan.assignments {
            if a.id == NodeId(2) {
                a.offset = off1;
            }
        }
        plan.offset_by_id.insert(NodeId(2), off1);
        assert!(matches!(
            plan.verify_no_overlap(),
            Err(IrError::MemoryPlanError(_))
        ));
    }

    #[test]
    fn graph_memory_plan_view_folding_external_outputs_and_zero_byte_tensors() {
        let mut b = GraphBuilder::new();
        let x = b.input("x", vec![4, 8], DType::F32).unwrap();
        let w = b.parameter("w", vec![8, 8], DType::F32, true).unwrap();
        let h1 = b.matmul(x, w).unwrap(); // [4, 8], 128B -> aligned 256B
        let h1_r = b.reshape(h1, vec![2, 16]).unwrap(); // zero-copy view of h1
        let h1_p = b.permute(h1_r, vec![1, 0]).unwrap(); // zero-copy view of h1
        let h2 = b.neg(h1_p).unwrap(); // [16, 2], reads h1 at this step
        let h3 = b.exp(h2).unwrap(); // [16, 2]
        let h4 = b.add(h3, h3).unwrap(); // [16, 2]
        let g = b.build(vec![h4]).unwrap();

        let plan = plan_graph_memory(&g, DEFAULT_MEMORY_ALIGN).unwrap();
        plan.verify().unwrap();
        // Views map to physical h1 and are not placed in packing
        assert_eq!(plan.view_aliases.get(&h1_r), Some(&h1));
        assert_eq!(plan.view_aliases.get(&h1_p), Some(&h1));
        assert!(!plan.packing.offset_by_id.contains_key(&h1_r));
        assert!(!plan.packing.offset_by_id.contains_key(&h1_p));
        // Sources x, w are not in scratchpad
        assert!(!plan.packing.offset_by_id.contains_key(&x));
        assert!(!plan.packing.offset_by_id.contains_key(&w));
        // h1's last_read was extended to h2's step
        assert_eq!(plan.live_intervals[&h1], (h1.0, h2.0));
        // Output h4 stays live through graph.nodes().len()
        assert_eq!(plan.live_intervals[&h4], (h4.0, g.nodes().len()));
        // 4 physical intermediates (1024B naive), peak live is 2 (512B)
        assert_eq!(plan.packing.naive_bytes, 4 * 256);
        assert_eq!(plan.packing.total_bytes, 2 * 256);

        // Route h1 (via its view h1_p) and h4 to external_outputs
        let mut ext = HashSet::new();
        ext.insert(h1_p);
        ext.insert(h4);
        let ext_plan = plan_graph_memory_with_options(
            &g,
            &GraphMemoryPlanOptions {
                align: DEFAULT_MEMORY_ALIGN,
                external_outputs: ext,
            },
        )
        .unwrap();
        ext_plan.verify().unwrap();
        assert!(!ext_plan.packing.offset_by_id.contains_key(&h1));
        assert!(!ext_plan.packing.offset_by_id.contains_key(&h4));
        assert_eq!(ext_plan.external_output_bytes, 2 * 256);

        // Zero-byte tensor graph
        let mut zb = GraphBuilder::new();
        let zx = zb.input("zx", vec![0, 4], DType::F32).unwrap();
        let zy = zb.neg(zx).unwrap();
        let zg = zb.build(vec![zy]).unwrap();
        let zplan = plan_graph_memory(&zg, DEFAULT_MEMORY_ALIGN).unwrap();
        zplan.verify().unwrap();
        assert_eq!(zplan.packing.total_bytes, 0);
        assert_eq!(zplan.packing.offset_by_id[&zy], 0);
    }
}
