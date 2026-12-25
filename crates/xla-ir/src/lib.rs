//! Intermediate Representation (IR), shape/stride metadata, canonical `Q4Block` layout,
//! and static DAG construction/validation for XLA-for-1080.

pub mod autograd;
pub mod dce;
pub mod dtype;
pub mod error;
pub mod graph;
pub mod memory_plan;
pub mod op;
pub mod remat;
pub mod tensor;

pub use autograd::{
    differentiate, AutogradConfig, AutogradGraphs, AutogradMode, BridgeGradSpec, DecoupleStrategy,
    GradOutputSpec, SavedTensorSpec, SeedGrad,
};
pub use dce::{eliminate_dead_code, DceResult};
pub use dtype::{align_up, q4_layout, DType, Q4Layout, Q4_SCALES_ALIGN};
pub use error::{IrError, Result};
pub use graph::{Graph, GraphBuilder};
pub use memory_plan::{
    pack_intervals, plan_graph_memory, plan_graph_memory_with_options, BufferAssignment,
    BufferRequest, GraphMemoryPlan, GraphMemoryPlanOptions, IntervalPackingPlan,
    DEFAULT_MEMORY_ALIGN,
};
pub use op::{GemmEpilogue, Node, NodeId, Op};
pub use remat::{
    estimate_op_flops, estimate_training_vram, rebuild_autograd_with_saved_set,
    rematerialize_to_budget, RematConfig, RematDecision, RematResult, VramBreakdown,
};
pub use tensor::{broadcast_shape, contiguous_strides, TensorMeta};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_layout_canonical_alignment_and_counts() {
        // 32 elements, group_size=32: 16 nibble bytes (already 16B aligned), 1 scale (4B) => 20B
        let l = q4_layout(32, 32).unwrap();
        assert_eq!(l.nibble_bytes, 16);
        assert_eq!(l.scales_offset, 16);
        assert_eq!(l.num_blocks, 1);
        assert_eq!(l.scales_bytes, 4);
        assert_eq!(l.total_bytes, 20);

        // Odd element count: 33 elements, group_size=32 => 17 nibble bytes -> scales at 32, 2 blocks (8B) => 40B
        let l2 = q4_layout(33, 32).unwrap();
        assert_eq!(l2.nibble_bytes, 17);
        assert_eq!(l2.scales_offset, 32);
        assert_eq!(l2.num_blocks, 2);
        assert_eq!(l2.total_bytes, 40);

        // Zero elements
        let l0 = q4_layout(0, 32).unwrap();
        assert_eq!(l0.total_bytes, 0);

        // Invalid group sizes
        assert!(matches!(
            q4_layout(32, 0),
            Err(IrError::InvalidQ4GroupSize { group_size: 0 })
        ));
        assert!(matches!(
            q4_layout(32, 1),
            Err(IrError::InvalidQ4GroupSize { group_size: 1 })
        ));
        assert!(matches!(
            q4_layout(32, 3),
            Err(IrError::InvalidQ4GroupSize { group_size: 3 })
        ));
    }

    #[test]
    fn tensor_meta_views_and_q4_restrictions() {
        let meta = TensorMeta::contiguous(vec![2, 3, 4], DType::F32);
        assert_eq!(meta.numel(), 24);
        assert_eq!(meta.storage_numel(), 24);
        assert_eq!(meta.byte_size(), 96);
        assert!(meta.is_contiguous());

        let perm = meta.permute(&[2, 0, 1]).unwrap();
        assert_eq!(perm.shape, vec![4, 2, 3]);
        assert_eq!(perm.strides, vec![1, 12, 4]);
        assert!(!perm.is_contiguous());
        assert_eq!(perm.storage_numel(), 24);
        assert!(matches!(
            perm.reshape(vec![24]),
            Err(IrError::NonContiguous { .. })
        ));

        let sliced = meta.slice(&[(1, 2), (1, 3), (0, 2)]).unwrap();
        assert_eq!(sliced.shape, vec![1, 2, 2]);
        assert_eq!(sliced.offset, 12 + 4);
        assert_eq!(sliced.linear_index(&[0, 1, 1]), 16 + 4 + 1);

        let bcast = TensorMeta::contiguous(vec![1, 4], DType::F32)
            .broadcast_to(vec![3, 5, 4])
            .unwrap();
        assert_eq!(bcast.shape, vec![3, 5, 4]);
        assert_eq!(bcast.strides, vec![0, 0, 1]);
        assert_eq!(bcast.storage_numel(), 4);

        // Q4Block allows contiguous reshape, rejects permute/slice/broadcast_to
        let q4 = TensorMeta::contiguous(vec![4, 8], DType::q4(32).unwrap());
        let q4_r = q4.reshape(vec![2, 16]).unwrap();
        assert_eq!(q4_r.shape, vec![2, 16]);
        assert_eq!(q4_r.byte_size(), 20);
        assert!(matches!(
            q4.permute(&[1, 0]),
            Err(IrError::UnsupportedDType { .. })
        ));
        assert!(matches!(
            q4.slice(&[(0, 2), (0, 8)]),
            Err(IrError::UnsupportedDType { .. })
        ));
        assert!(matches!(
            q4.broadcast_to(vec![2, 4, 8]),
            Err(IrError::UnsupportedDType { .. })
        ));
    }

    #[test]
    fn graph_builder_auto_broadcast_and_validation() {
        let mut b = GraphBuilder::new();
        let x = b.input("x", vec![3, 5], DType::F32).unwrap();
        let bias = b.parameter("bias", vec![5], DType::F32, true).unwrap();
        let y = b.add(x, bias).unwrap();
        let z = b.sum(y, vec![1], false).unwrap();
        let g = b.build(vec![z]).unwrap();

        g.validate().unwrap();
        assert_eq!(g.inputs(), vec![x]);
        assert_eq!(g.parameters(), vec![bias]);
        // Node 2 should be an auto-inserted Broadcast of `bias` to [3, 5]
        assert!(matches!(
            g.node(NodeId(2)).op,
            Op::Broadcast { input, ref shape } if input == bias && shape == &vec![3, 5]
        ));
        assert_eq!(g.meta(z).shape, vec![3]);
        let printed = format!("{g}");
        assert!(printed.contains("Broadcast"));
        assert!(printed.contains("Sum"));
    }

    #[test]
    fn batched_gemm_and_epilogue_validation() {
        let mut b = GraphBuilder::new();
        let a = b.input("a", vec![2, 1, 7, 13], DType::F16).unwrap();
        let w = b
            .parameter("w", vec![1, 3, 11, 13], DType::q4(32).unwrap(), false)
            .unwrap();
        let bias = b.parameter("bias", vec![11], DType::F32, true).unwrap();
        let out = b
            .gemm(a, w, false, true, GemmEpilogue::BiasSiLU { bias })
            .unwrap();
        let g = b.build(vec![out]).unwrap();
        assert_eq!(g.meta(out).shape, vec![2, 3, 7, 11]);
        assert_eq!(g.meta(out).dtype, DType::F32);
    }
}
