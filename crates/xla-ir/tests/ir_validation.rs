//! Comprehensive IR validation, metadata, view, and Q4 layout tests for `xla-ir`.

use xla_ir::{
    align_up, broadcast_shape, contiguous_strides, q4_layout, DType, GemmEpilogue, Graph,
    GraphBuilder, IrError, Node, NodeId, Op, TensorMeta, Q4_SCALES_ALIGN,
};

#[test]
fn q4_layout_edge_lengths_and_alignment() {
    let lengths = [0usize, 1, 2, 3, 15, 16, 17, 31, 32, 33, 64, 65, 221];
    let group_sizes = [2usize, 16, 32, 64, 128];

    for &gs in &group_sizes {
        let dt = DType::q4(gs).expect("valid even group_size >= 2");
        assert!(dt.is_q4());
        assert!(!dt.is_float());
        assert_eq!(dt.element_bytes(), None);

        for &len in &lengths {
            let layout = q4_layout(len, gs).expect("q4_layout should succeed");
            assert_eq!(layout.num_elements, len);
            assert_eq!(layout.group_size, gs);
            assert_eq!(layout.nibble_bytes, len.div_ceil(2));
            assert_eq!(
                layout.scales_offset % Q4_SCALES_ALIGN,
                0,
                "scales_offset {} not 16B aligned for len={len}, gs={gs}",
                layout.scales_offset
            );
            assert_eq!(layout.scales_offset, align_up(layout.nibble_bytes, 16));
            assert!(layout.scales_offset >= layout.nibble_bytes);
            assert_eq!(layout.num_blocks, len.div_ceil(gs));
            assert_eq!(layout.scales_bytes, layout.num_blocks * 4);
            assert_eq!(layout.total_bytes, layout.scales_offset + layout.scales_bytes);
            assert_eq!(dt.storage_bytes(len).unwrap(), layout.total_bytes);
        }
    }

    // Invalid group sizes: 0, 1, odd values
    for invalid_gs in [0usize, 1, 3, 5, 15, 31, 33, 63] {
        assert_eq!(
            q4_layout(32, invalid_gs),
            Err(IrError::InvalidQ4GroupSize {
                group_size: invalid_gs
            })
        );
        assert_eq!(
            DType::q4(invalid_gs),
            Err(IrError::InvalidQ4GroupSize {
                group_size: invalid_gs
            })
        );
        let raw_invalid = DType::Q4Block {
            group_size: invalid_gs,
        };
        assert_eq!(
            raw_invalid.validate(),
            Err(IrError::InvalidQ4GroupSize {
                group_size: invalid_gs
            })
        );
        assert_eq!(
            raw_invalid.storage_bytes(32),
            Err(IrError::InvalidQ4GroupSize {
                group_size: invalid_gs
            })
        );
    }
}

#[test]
fn tensor_meta_validation_and_error_paths() {
    // Mismatched shape/strides rank
    assert!(matches!(
        TensorMeta::new(vec![2, 3], vec![3], 0, DType::F32),
        Err(IrError::InvalidShape { .. })
    ));

    // Non-contiguous or non-zero-offset Q4Block rejected
    let q4 = DType::q4(32).unwrap();
    assert!(matches!(
        TensorMeta::new(vec![4, 8], vec![1, 4], 0, q4),
        Err(IrError::NonContiguous { op: "Q4Block" })
    ));
    assert!(matches!(
        TensorMeta::new(vec![4, 8], vec![8, 1], 1, q4),
        Err(IrError::NonContiguous { op: "Q4Block" })
    ));

    // Contiguous Q4Block accepts reshape, rejects permute/slice/broadcast_to and mismatched reshape
    let q4_meta = TensorMeta::contiguous(vec![13, 17], q4);
    assert_eq!(q4_meta.numel(), 221);
    assert_eq!(q4_meta.storage_byte_size().unwrap(), q4_meta.byte_size());
    let q4_flat = q4_meta.reshape(vec![221]).unwrap();
    assert_eq!(q4_flat.shape, vec![221]);
    assert!(matches!(
        q4_meta.reshape(vec![220]),
        Err(IrError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        q4_meta.permute(&[1, 0]),
        Err(IrError::UnsupportedDType {
            op: "permute",
            dtype
        }) if dtype == q4
    ));
    assert!(matches!(
        q4_meta.slice(&[(0, 5), (0, 5)]),
        Err(IrError::UnsupportedDType {
            op: "slice",
            dtype
        }) if dtype == q4
    ));
    assert!(matches!(
        q4_meta.broadcast_to(vec![2, 13, 17]),
        Err(IrError::UnsupportedDType {
            op: "broadcast_to",
            dtype
        }) if dtype == q4
    ));

    // Size-1 dimension with arbitrary stride is still contiguous
    let size1_weird_stride = TensorMeta::new(vec![3, 1, 5], vec![5, 999, 1], 0, DType::F32).unwrap();
    assert!(size1_weird_stride.is_contiguous());
    assert_eq!(size1_weird_stride.reshape(vec![15]).unwrap().strides, vec![1]);

    // Invalid broadcast_shape & broadcast_to
    assert!(matches!(
        broadcast_shape(&[3, 5], &[4, 5]),
        Err(IrError::BroadcastIncompatible { .. })
    ));
    let m = TensorMeta::contiguous(vec![3, 5], DType::F16);
    assert!(matches!(
        m.broadcast_to(vec![5]),
        Err(IrError::BroadcastIncompatible { .. })
    ));
    assert!(matches!(
        m.broadcast_to(vec![2, 4, 5]),
        Err(IrError::BroadcastIncompatible { .. })
    ));

    // Invalid permute: wrong length, duplicate, out-of-bounds
    assert!(matches!(
        m.permute(&[0]),
        Err(IrError::InvalidPermutation { rank: 2, .. })
    ));
    assert!(matches!(
        m.permute(&[0, 0]),
        Err(IrError::InvalidPermutation { rank: 2, .. })
    ));
    assert!(matches!(
        m.permute(&[0, 2]),
        Err(IrError::InvalidPermutation { rank: 2, .. })
    ));

    // Invalid slice: wrong rank, start > end, end > dim
    assert!(matches!(
        m.slice(&[(0, 3)]),
        Err(IrError::InvalidShape { .. })
    ));
    assert!(matches!(
        m.slice(&[(2, 1), (0, 5)]),
        Err(IrError::InvalidSlice {
            axis: 0,
            start: 2,
            end: 1,
            dim: 3
        })
    ));
    assert!(matches!(
        m.slice(&[(0, 3), (0, 6)]),
        Err(IrError::InvalidSlice {
            axis: 1,
            start: 0,
            end: 6,
            dim: 5
        })
    ));

    // Empty (zero-length) slice is valid and reports storage_numel == 0
    let empty_slice = m.slice(&[(3, 3), (2, 2)]).unwrap();
    assert_eq!(empty_slice.shape, vec![0, 0]);
    assert_eq!(empty_slice.numel(), 0);
    assert_eq!(empty_slice.storage_numel(), 0);
    assert!(empty_slice.is_contiguous());

    // Contiguous strides for scalar and higher rank
    assert_eq!(contiguous_strides(&[]), Vec::<usize>::new());
    assert_eq!(contiguous_strides(&[7, 19, 11]), vec![209, 11, 1]);
}

#[test]
fn graph_validate_structural_and_corruption_errors() {
    // 1. Mismatched NodeId at index
    let bad_id_node = Node {
        id: NodeId(1),
        op: Op::Input { name: "x".into() },
        meta: TensorMeta::contiguous(vec![3], DType::F32),
    };
    assert!(matches!(
        Graph::from_parts(vec![bad_id_node], vec![NodeId(0)]),
        Err(IrError::ValidationError(_))
    ));

    // 2. Self-cycle (topological violation: node 0 depends on node 0)
    let self_cycle = Node {
        id: NodeId(0),
        op: Op::Neg(NodeId(0)),
        meta: TensorMeta::contiguous(vec![3], DType::F32),
    };
    assert_eq!(
        Graph::from_parts(vec![self_cycle], vec![NodeId(0)]),
        Err(IrError::TopologicalViolation {
            node: NodeId(0),
            dep: NodeId(0)
        })
    );

    // 3. Forward reference (node 0 depends on node 1)
    let n0 = Node {
        id: NodeId(0),
        op: Op::Neg(NodeId(1)),
        meta: TensorMeta::contiguous(vec![3], DType::F32),
    };
    let n1 = Node {
        id: NodeId(1),
        op: Op::Input { name: "x".into() },
        meta: TensorMeta::contiguous(vec![3], DType::F32),
    };
    assert_eq!(
        Graph::from_parts(vec![n0, n1], vec![NodeId(0)]),
        Err(IrError::TopologicalViolation {
            node: NodeId(0),
            dep: NodeId(1)
        })
    );

    // 4. Out-of-bounds dependency NodeId
    let oob_dep = Node {
        id: NodeId(0),
        op: Op::Neg(NodeId(99)),
        meta: TensorMeta::contiguous(vec![3], DType::F32),
    };
    assert_eq!(
        Graph::from_parts(vec![oob_dep], vec![NodeId(0)]),
        Err(IrError::InvalidNodeId(NodeId(99)))
    );

    // 5. Out-of-bounds output NodeId
    let valid_in = Node {
        id: NodeId(0),
        op: Op::Input { name: "x".into() },
        meta: TensorMeta::contiguous(vec![3], DType::F32),
    };
    assert_eq!(
        Graph::from_parts(vec![valid_in.clone()], vec![NodeId(5)]),
        Err(IrError::InvalidNodeId(NodeId(5)))
    );

    // 6. Corrupted output metadata (wrong shape claimed for Op::Neg)
    let corrupted_neg = Node {
        id: NodeId(1),
        op: Op::Neg(NodeId(0)),
        meta: TensorMeta::contiguous(vec![4], DType::F32),
    };
    assert!(matches!(
        Graph::from_parts(vec![valid_in.clone(), corrupted_neg], vec![NodeId(1)]),
        Err(IrError::ValidationError(_))
    ));

    // 7. Direct Op::Add with mismatched shapes (bypassing GraphBuilder auto-broadcast)
    let in_b = Node {
        id: NodeId(1),
        op: Op::Input { name: "y".into() },
        meta: TensorMeta::contiguous(vec![1], DType::F32),
    };
    let bad_add = Node {
        id: NodeId(2),
        op: Op::Add(NodeId(0), NodeId(1)),
        meta: TensorMeta::contiguous(vec![3], DType::F32),
    };
    assert!(matches!(
        Graph::from_parts(vec![valid_in.clone(), in_b, bad_add], vec![NodeId(2)]),
        Err(IrError::ShapeMismatch { .. })
    ));

    // 8. Constant with non-F32 or non-contiguous metadata
    let bad_const_dtype = Node {
        id: NodeId(0),
        op: Op::Constant { value: 1.0 },
        meta: TensorMeta::scalar(DType::F16),
    };
    assert!(matches!(
        Graph::from_parts(vec![bad_const_dtype], vec![NodeId(0)]),
        Err(IrError::UnsupportedDType {
            op: "Constant",
            dtype: DType::F16
        })
    ));
    let bad_const_off = Node {
        id: NodeId(0),
        op: Op::Constant { value: 1.0 },
        meta: TensorMeta::new(vec![2], vec![1], 1, DType::F32).unwrap(),
    };
    assert!(matches!(
        Graph::from_parts(vec![bad_const_off], vec![NodeId(0)]),
        Err(IrError::NonContiguous { op: "Constant" })
    ));
}

#[test]
fn builder_op_and_gemm_and_boundary_error_paths() {
    let mut b = GraphBuilder::new();
    let f32_a = b.input("f32_a", vec![3, 5], DType::F32).unwrap();
    let f16_a = b.input("f16_a", vec![3, 5], DType::F16).unwrap();
    let i8_a = b.input("i8_a", vec![3, 5], DType::I8).unwrap();
    let q4_a = b
        .input("q4_a", vec![3, 5], DType::q4(32).unwrap())
        .unwrap();
    let vec_1d = b.input("vec_1d", vec![5], DType::F32).unwrap();

    // Out-of-bounds NodeId in builder
    assert_eq!(b.neg(NodeId(999)), Err(IrError::InvalidNodeId(NodeId(999))));
    assert_eq!(b.meta(NodeId(999)), Err(IrError::InvalidNodeId(NodeId(999))));

    // Invalid Q4 group size on input/parameter/cast
    assert!(matches!(
        b.input("bad_q4", vec![4], DType::Q4Block { group_size: 3 }),
        Err(IrError::InvalidQ4GroupSize { group_size: 3 })
    ));
    assert!(matches!(
        b.parameter("bad_p", vec![4], DType::Q4Block { group_size: 1 }, false),
        Err(IrError::InvalidQ4GroupSize { group_size: 1 })
    ));
    assert!(matches!(
        b.cast(f32_a, DType::Q4Block { group_size: 0 }),
        Err(IrError::InvalidQ4GroupSize { group_size: 0 })
    ));

    // Elementwise dtype errors
    assert!(matches!(
        b.add(f32_a, f16_a),
        Err(IrError::DTypeMismatch {
            expected: DType::F32,
            actual: DType::F16
        })
    ));
    assert!(matches!(
        b.add(i8_a, i8_a),
        Err(IrError::UnsupportedDType {
            op: "Add",
            dtype: DType::I8
        })
    ));
    assert!(matches!(
        b.mul(q4_a, q4_a),
        Err(IrError::UnsupportedDType { op: "Mul", .. })
    ));
    assert!(matches!(
        b.max(i8_a, i8_a),
        Err(IrError::UnsupportedDType { op: "Max", .. })
    ));
    assert!(matches!(
        b.neg(i8_a),
        Err(IrError::UnsupportedDType { op: "Neg", .. })
    ));
    assert!(matches!(
        b.recip(q4_a),
        Err(IrError::UnsupportedDType { op: "Recip", .. })
    ));
    assert!(matches!(
        b.exp(i8_a),
        Err(IrError::UnsupportedDType { op: "Exp", .. })
    ));
    assert!(matches!(
        b.log(q4_a),
        Err(IrError::UnsupportedDType { op: "Log", .. })
    ));
    assert!(matches!(
        b.rsqrt(i8_a),
        Err(IrError::UnsupportedDType { op: "Rsqrt", .. })
    ));

    // Where errors
    assert!(matches!(
        b.where_op(q4_a, f32_a, f32_a),
        Err(IrError::UnsupportedDType {
            op: "Where::cond",
            ..
        })
    ));
    assert!(matches!(
        b.where_op(i8_a, q4_a, q4_a),
        Err(IrError::UnsupportedDType { op: "Where", .. })
    ));
    assert!(matches!(
        b.where_op(i8_a, f32_a, f16_a),
        Err(IrError::DTypeMismatch {
            expected: DType::F32,
            actual: DType::F16
        })
    ));

    // Reduction errors: empty axes, OOB axis, duplicate axis, non-float dtype
    assert_eq!(
        b.sum(f32_a, vec![], false),
        Err(IrError::EmptyReductionAxes)
    );
    assert_eq!(
        b.sum(f32_a, vec![2], false),
        Err(IrError::InvalidAxis { axis: 2, rank: 2 })
    );
    assert_eq!(
        b.max_reduce(f32_a, vec![1, 1], true),
        Err(IrError::DuplicateAxis { axis: 1 })
    );
    assert!(matches!(
        b.sum(i8_a, vec![0], false),
        Err(IrError::UnsupportedDType {
            op: "Sum",
            dtype: DType::I8
        })
    ));
    assert!(matches!(
        b.max_reduce(q4_a, vec![1], false),
        Err(IrError::UnsupportedDType {
            op: "MaxReduce",
            ..
        })
    ));

    // GEMM errors: rank < 2, K mismatch across transposes, batch mismatch, bad bias, bad epilogue
    assert!(matches!(
        b.gemm(vec_1d, f32_a, false, false, GemmEpilogue::None),
        Err(IrError::InvalidGemm { .. })
    ));
    assert!(matches!(
        b.gemm(f32_a, vec_1d, false, false, GemmEpilogue::None),
        Err(IrError::InvalidGemm { .. })
    ));
    // [3, 5] x [3, 5] with trans=(false, false) => K=5 vs K=3
    assert!(matches!(
        b.gemm(f32_a, f32_a, false, false, GemmEpilogue::None),
        Err(IrError::InvalidGemm { .. })
    ));
    // [3, 5] x [3, 5] with trans=(true, true) => K=3 vs K=5
    assert!(matches!(
        b.gemm(f32_a, f32_a, true, true, GemmEpilogue::None),
        Err(IrError::InvalidGemm { .. })
    ));
    // Incompatible batch broadcast: [2, 3, 5] x [3, 5, 7]
    let b2 = b.input("b2", vec![2, 3, 5], DType::F32).unwrap();
    let b3 = b.input("b3", vec![3, 5, 7], DType::F32).unwrap();
    assert!(matches!(
        b.gemm(b2, b3, false, false, GemmEpilogue::None),
        Err(IrError::BroadcastIncompatible { .. })
    ));
    // Q4 bias rejected
    let q4_bias = b
        .input("q4_bias", vec![3], DType::q4(16).unwrap())
        .unwrap();
    assert!(matches!(
        b.gemm(f32_a, f32_a, false, true, GemmEpilogue::Bias { bias: q4_bias }),
        Err(IrError::UnsupportedDType {
            op: "Gemm::Bias",
            ..
        })
    ));
    // Bias shape larger rank than output ([1, 3, 3] cannot broadcast into [3, 3])
    let big_bias = b.input("big_bias", vec![1, 3, 3], DType::F32).unwrap();
    assert!(matches!(
        b.gemm(f32_a, f32_a, false, true, GemmEpilogue::Bias { bias: big_bias }),
        Err(IrError::InvalidGemm { .. })
    ));
    // Bad BoundaryExport scale in GEMM epilogue
    for bad_scale in [0.0f32, -0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(matches!(
            b.gemm(
                f32_a,
                f32_a,
                false,
                true,
                GemmEpilogue::BoundaryExport {
                    compress_to: DType::I8,
                    scale: bad_scale
                }
            ),
            Err(IrError::InvalidScale { .. })
        ));
    }

    // Standalone BoundaryExport / BoundaryImport errors
    assert!(matches!(
        b.boundary_export(i8_a, DType::F16, 1.0),
        Err(IrError::UnsupportedDType {
            op: "BoundaryExport",
            dtype: DType::I8
        })
    ));
    assert!(matches!(
        b.boundary_export(f32_a, DType::I8, 0.0),
        Err(IrError::InvalidScale { .. })
    ));
    assert!(matches!(
        b.boundary_export(f32_a, DType::Q4Block { group_size: 3 }, 1.0),
        Err(IrError::InvalidQ4GroupSize { group_size: 3 })
    ));
    assert!(matches!(
        b.boundary_import(i8_a, DType::F16, DType::F32, 1.0),
        Err(IrError::DTypeMismatch {
            expected: DType::F16,
            actual: DType::I8
        })
    ));
    assert!(matches!(
        b.boundary_import(i8_a, DType::I8, DType::I8, 1.0),
        Err(IrError::UnsupportedDType {
            op: "BoundaryImport",
            dtype: DType::I8
        })
    ));
    assert!(matches!(
        b.boundary_import(i8_a, DType::I8, DType::F32, -1.0),
        Err(IrError::InvalidScale { .. })
    ));

    // Verify graph lookup helpers & Display on a valid build
    let out = b.gemm(f32_a, f32_a, false, true, GemmEpilogue::SiLU).unwrap();
    let g = b.build(vec![out]).unwrap();
    g.validate().unwrap();
    assert_eq!(g.node_by_name("f32_a"), Some(f32_a));
    assert_eq!(g.node_by_name("nonexistent"), None);
    assert!(g.get_node(out).is_some());
    assert!(g.get_node(NodeId(9999)).is_none());
    let s = format!("{g}");
    assert!(s.contains("Gemm"));
    assert!(s.contains("SiLU"));
}
