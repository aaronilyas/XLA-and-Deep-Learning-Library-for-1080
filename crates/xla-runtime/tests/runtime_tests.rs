use std::ffi::c_void;

use xla_runtime::{
    BufferSlice, DeviceContext, GpuEvent, JitStats, PinnedBufferPool, PtxModule, RuntimeError,
    StreamKind, TimingEvent, VramArena, DEFAULT_ALIGN, MIN_BUCKET_BYTES,
};

const VEC_ADD_PTX: &str = r#"
.version 7.8
.target sm_61
.address_size 64

.visible .entry vec_add_f32(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u32 param_n
)
{
    .reg .pred  %p<2>;
    .reg .b32   %r<5>;
    .reg .f32   %f<4>;
    .reg .b64   %rd<8>;

    ld.param.u64    %rd1, [param_a];
    ld.param.u64    %rd2, [param_b];
    ld.param.u64    %rd3, [param_c];
    ld.param.u32    %r1, [param_n];

    mov.u32         %r2, %ctaid.x;
    mov.u32         %r3, %ntid.x;
    mov.u32         %r4, %tid.x;
    mad.lo.u32      %r2, %r2, %r3, %r4;

    setp.ge.u32     %p1, %r2, %r1;
    @%p1 bra        DONE;

    mul.wide.u32    %rd4, %r2, 4;
    add.u64         %rd5, %rd1, %rd4;
    add.u64         %rd6, %rd2, %rd4;
    add.u64         %rd7, %rd3, %rd4;

    ld.global.f32   %f1, [%rd5];
    ld.global.f32   %f2, [%rd6];
    add.f32         %f3, %f1, %f2;
    st.global.f32   [%rd7], %f3;

DONE:
    ret;
}
"#;

fn f32_slice_as_bytes(data: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) }
}

fn bytes_as_f32_vec(bytes: &[u8]) -> Vec<f32> {
    let (chunks, rem) = bytes.as_chunks::<4>();
    assert!(rem.is_empty());
    chunks.iter().copied().map(f32::from_le_bytes).collect()
}

#[test]
fn device_context_and_gtx1080_props_and_streams() {
    let ctx = DeviceContext::new(0).expect("failed to initialize CUDA device 0");
    let props = ctx.props();

    assert_eq!(props.ordinal, 0);
    assert!(!props.name.is_empty());
    assert_eq!(props.sm_version(), (6, 1), "expected GTX 1080 sm_61, got {:?}", props);
    assert_eq!(props.target_arch(), "sm_61");
    assert!(props.total_vram_bytes >= 7 * 1024 * 1024 * 1024);
    assert!(props.sm_count >= 16);
    assert_eq!(props.warp_size, 32);
    assert_eq!(props.max_threads_per_block, 1024);
    assert!(props.max_smem_per_block >= 48 * 1024);
    assert!(props.max_smem_per_sm >= 48 * 1024);
    assert!(props.max_regs_per_block >= 65536);
    assert!(props.max_regs_per_sm >= 65536);
    assert!(props.async_engine_count >= 1);

    let compute_raw = ctx.compute_stream().raw();
    let tx_raw = ctx.tx_stream().raw();
    let rx_raw = ctx.rx_stream().raw();

    assert!(!compute_raw.is_null());
    assert!(!tx_raw.is_null());
    assert!(!rx_raw.is_null());
    assert_ne!(compute_raw, tx_raw);
    assert_ne!(compute_raw, rx_raw);
    assert_ne!(tx_raw, rx_raw);

    assert_eq!(ctx.stream(StreamKind::Compute).kind(), StreamKind::Compute);
    assert_eq!(ctx.stream(StreamKind::Tx).kind(), StreamKind::Tx);
    assert_eq!(ctx.stream(StreamKind::Rx).kind(), StreamKind::Rx);

    ctx.sync_stream(StreamKind::Compute).unwrap();
    ctx.sync_all().unwrap();
}

#[test]
fn vram_arena_alloc_checkpoint_slicing_and_async_ops() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    // Request non-multiple of 256 to verify rounding up to DEFAULT_ALIGN.
    let mut arena = VramArena::new(&ctx, 4000).expect("arena alloc");
    assert_eq!(arena.capacity(), 4096);
    assert_eq!(arena.used(), 0);
    assert_eq!(arena.remaining(), 4096);

    // Bump allocation & alignment checks.
    let s1 = arena.alloc_aligned(100).unwrap();
    assert_eq!(s1, BufferSlice::new(0, 100));
    assert_eq!(arena.used(), 100);

    let s2 = arena.alloc_aligned(64).unwrap();
    assert_eq!(s2.offset, DEFAULT_ALIGN);
    assert_eq!(s2.len, 64);

    // Custom power-of-two alignment.
    let s3 = arena.alloc(32, 512).unwrap();
    assert_eq!(s3.offset, 512);
    assert_eq!(s3.len, 32);

    // Invalid alignment error.
    assert!(matches!(
        arena.alloc(16, 0),
        Err(RuntimeError::InvalidAlignment { align: 0 })
    ));
    assert!(matches!(
        arena.alloc(16, 300),
        Err(RuntimeError::InvalidAlignment { align: 300 })
    ));

    // Checkpoint & restore.
    let mark = arena.checkpoint();
    let tmp = arena.alloc_aligned(1024).unwrap();
    assert!(tmp.end() <= arena.capacity());
    assert!(arena.used() > mark);
    arena.restore(mark);
    assert_eq!(arena.used(), mark);

    // Arena overflow error.
    assert!(matches!(
        arena.alloc_aligned(arena.capacity()),
        Err(RuntimeError::ArenaOverflow { .. })
    ));

    // Reset.
    arena.reset();
    assert_eq!(arena.used(), 0);

    // Static pre-planned slicing & subslice + out-of-bounds checks.
    let static_a = arena.slice_at(0, 512).unwrap();
    let static_b = arena.slice_at(512, 512).unwrap();
    let sub = static_a.subslice(128, 128).unwrap();
    assert_eq!(sub, BufferSlice::new(128, 128));
    assert!(matches!(
        static_a.subslice(400, 200),
        Err(RuntimeError::OutOfBounds { .. })
    ));
    assert!(matches!(
        arena.slice_at(4096, 1),
        Err(RuntimeError::OutOfBounds { .. })
    ));
    assert!(matches!(
        arena.device_ptr(BufferSlice::new(4000, 256)),
        Err(RuntimeError::OutOfBounds { .. })
    ));

    // Pointer arithmetic check.
    let ptr_a = arena.device_ptr(static_a).unwrap();
    let ptr_b = arena.device_ptr(static_b).unwrap();
    assert_eq!(ptr_b - ptr_a, 512);

    // Async memset_zero, copy_htod, copy_dtod, copy_dtoh.
    let src_bytes: Vec<u8> = (0..512).map(|i| (i % 251) as u8).collect();
    let mut dst_bytes = vec![0xAAu8; 512];

    arena
        .memset_zero_async(static_b, ctx.compute_stream())
        .unwrap();
    ctx.compute_stream().synchronize().unwrap();
    unsafe {
        arena
            .copy_dtoh_async(&mut dst_bytes, static_b, ctx.tx_stream())
            .unwrap();
    }
    ctx.tx_stream().synchronize().unwrap();
    assert!(dst_bytes.iter().all(|&b| b == 0));

    unsafe {
        arena
            .copy_htod_async(static_a, &src_bytes, ctx.rx_stream())
            .unwrap();
    }
    let h2d_done = GpuEvent::new(&ctx).unwrap();
    h2d_done.record(ctx.rx_stream()).unwrap();
    h2d_done.stream_wait(ctx.compute_stream()).unwrap();

    arena
        .copy_dtod_async(static_b, static_a, ctx.compute_stream())
        .unwrap();
    let d2d_done = GpuEvent::new(&ctx).unwrap();
    d2d_done.record(ctx.compute_stream()).unwrap();
    d2d_done.stream_wait(ctx.tx_stream()).unwrap();

    unsafe {
        arena
            .copy_dtoh_async(&mut dst_bytes, static_b, ctx.tx_stream())
            .unwrap();
    }
    ctx.tx_stream().synchronize().unwrap();
    assert_eq!(dst_bytes, src_bytes);

    // Size mismatch error.
    assert!(matches!(
        unsafe { arena.copy_htod_async(static_a, &[1u8, 2, 3], ctx.rx_stream()) },
        Err(RuntimeError::SizeMismatch {
            expected: 512,
            actual: 3
        })
    ));
}

#[test]
fn copy_dtod_async_rejects_overlap_and_allows_adjacent_or_zero_len() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let arena = VramArena::new(&ctx, 1024).expect("arena alloc");

    let s0 = arena.slice_at(0, 64).unwrap();
    let s_adj = arena.slice_at(64, 64).unwrap();
    let s_overlap_hi = arena.slice_at(32, 64).unwrap();
    let s_overlap_lo = arena.slice_at(16, 64).unwrap();
    let s_zero = arena.slice_at(64, 0).unwrap();

    // Identical non-empty range must be rejected.
    assert!(matches!(
        arena.copy_dtod_async(s0, s0, ctx.compute_stream()),
        Err(RuntimeError::OverlappingCopy {
            dst_offset: 0,
            src_offset: 0,
            len: 64
        })
    ));
    // Partial overlaps in both directions must be rejected.
    assert!(matches!(
        arena.copy_dtod_async(s_overlap_hi, s0, ctx.compute_stream()),
        Err(RuntimeError::OverlappingCopy {
            dst_offset: 32,
            src_offset: 0,
            len: 64
        })
    ));
    assert!(matches!(
        arena.copy_dtod_async(s0, s_overlap_lo, ctx.compute_stream()),
        Err(RuntimeError::OverlappingCopy {
            dst_offset: 0,
            src_offset: 16,
            len: 64
        })
    ));

    // Identical zero-length slices must succeed.
    arena
        .copy_dtod_async(s_zero, s_zero, ctx.compute_stream())
        .unwrap();

    // Adjacent slices ([0..64] <-> [64..128]) must succeed and transfer exact data.
    let pattern: Vec<u8> = (0..64).map(|i| (i * 3 + 7) as u8).collect();
    let mut readback = vec![0u8; 64];
    unsafe {
        arena
            .copy_htod_async(s0, &pattern, ctx.compute_stream())
            .unwrap();
    }
    arena
        .copy_dtod_async(s_adj, s0, ctx.compute_stream())
        .unwrap();
    arena
        .memset_zero_async(s0, ctx.compute_stream())
        .unwrap();
    arena
        .copy_dtod_async(s0, s_adj, ctx.compute_stream())
        .unwrap();
    unsafe {
        arena
            .copy_dtoh_async(&mut readback, s0, ctx.compute_stream())
            .unwrap();
    }
    ctx.compute_stream().synchronize().unwrap();
    assert_eq!(readback, pattern);
}

#[test]
fn pinned_buffer_pool_reuses_without_reallocation() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let pool = PinnedBufferPool::new(&ctx);

    // Steady-state loop acquiring and dropping buffers of two sizes.
    for iter in 0..16 {
        let mut small = pool.acquire(1024).unwrap();
        assert_eq!(small.capacity(), MIN_BUCKET_BYTES);
        assert_eq!(small.len(), 1024);
        small.as_mut_slice()[0] = (iter & 0xFF) as u8;

        let mut medium = pool.acquire(10_000).unwrap();
        assert_eq!(medium.capacity(), 16_384);
        assert_eq!(medium.len(), 10_000);
        medium.as_mut_slice()[9999] = (iter & 0xFF) as u8;
    }

    let stats = pool.stats();
    assert_eq!(
        stats.allocations_total, 2,
        "steady-state loop must only allocate once per bucket: {stats:?}"
    );
    assert_eq!(stats.pool_misses, 2);
    assert_eq!(stats.pool_hits, 30);
    assert_eq!(stats.pooled_buffers, 2);
    assert_eq!(stats.pooled_bytes, MIN_BUCKET_BYTES + 16_384);

    // Acquiring two buffers from the same bucket simultaneously causes 1 additional allocation.
    {
        let _a = pool.acquire(2048).unwrap();
        let _b = pool.acquire(2048).unwrap();
    }
    let stats2 = pool.stats();
    assert_eq!(stats2.allocations_total, 3);
    assert_eq!(stats2.pooled_buffers, 3);

    pool.clear();
    let stats3 = pool.stats();
    assert_eq!(stats3.pooled_buffers, 0);
    assert_eq!(stats3.pooled_bytes, 0);
}

#[test]
fn async_pipeline_overlap_ptx_jit_and_events() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let n: usize = 65_536;
    let byte_len = n * std::mem::size_of::<f32>();

    let mut arena = VramArena::new(&ctx, byte_len * 4).expect("arena alloc");
    let pool = PinnedBufferPool::new(&ctx);

    // Load PTX via cuModuleLoadDataEx with verbose JIT logging.
    let module = PtxModule::load(&ctx, VEC_ADD_PTX, None).expect("PTX JIT load failed");
    let stats = module.jit_stats();
    assert!(
        !stats.raw_log.is_empty(),
        "expected non-empty CUDA driver JIT verbose log"
    );
    let regs = stats
        .registers
        .expect("expected JitStats to parse register count from driver JIT log");
    assert!(regs > 0, "register count must be > 0, log:\n{}", stats.raw_log);
    assert_eq!(stats.stack_frame_bytes, Some(0), "log:\n{}", stats.raw_log);
    assert_eq!(stats.spill_stores_bytes, Some(0), "log:\n{}", stats.raw_log);
    assert_eq!(stats.spill_loads_bytes, Some(0), "log:\n{}", stats.raw_log);
    assert!(stats.cmem0_bytes.unwrap_or(0) > 0, "log:\n{}", stats.raw_log);

    // Also verify CU_JIT_MAX_REGISTERS option loads cleanly and caps register usage.
    let capped = PtxModule::load(&ctx, VEC_ADD_PTX, Some(16)).expect("capped PTX JIT load failed");
    let capped_regs = capped
        .jit_stats()
        .registers
        .expect("expected parsed registers for capped PTX");
    assert!(
        capped_regs <= 16,
        "expected <= 16 regs with max_registers=Some(16), got {capped_regs}"
    );

    let kernel = module.kernel("vec_add_f32").expect("kernel lookup");
    assert_eq!(kernel.num_regs().unwrap() as u32, regs);

    // Allocate device buffers from arena.
    let dev_a = arena.alloc_aligned(byte_len).unwrap();
    let dev_b = arena.alloc_aligned(byte_len).unwrap();
    let dev_c = arena.alloc_aligned(byte_len).unwrap();

    // Prepare pinned host inputs and output.
    let host_a_vec: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 10.0).collect();
    let host_b_vec: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 + 3.5).collect();

    let mut pin_a = pool.acquire(byte_len).unwrap();
    let mut pin_b = pool.acquire(byte_len).unwrap();
    let mut pin_c = pool.acquire(byte_len).unwrap();
    pin_a.copy_from_slice(f32_slice_as_bytes(&host_a_vec)).unwrap();
    pin_b.copy_from_slice(f32_slice_as_bytes(&host_b_vec)).unwrap();

    // Events for zero host-blocking cross-stream ordering + GPU timing.
    let rx_done = ctx.create_event().unwrap();
    let compute_done = ctx.create_event().unwrap();
    let t_start = TimingEvent::new(&ctx).unwrap();
    let t_end = TimingEvent::new(&ctx).unwrap();

    // 1. RX stream: H2D pinned transfers.
    unsafe {
        arena
            .copy_htod_pinned_async(dev_a, &pin_a, ctx.rx_stream())
            .unwrap();
        arena
            .copy_htod_pinned_async(dev_b, &pin_b, ctx.rx_stream())
            .unwrap();
    }
    rx_done.record(ctx.rx_stream()).unwrap();

    // 2. Compute stream: GPU-side wait on RX -> launch PTX kernel -> record compute_done.
    rx_done.stream_wait(ctx.compute_stream()).unwrap();
    t_start.record(ctx.compute_stream()).unwrap();

    let mut ptr_a = arena.device_ptr(dev_a).unwrap();
    let mut ptr_b = arena.device_ptr(dev_b).unwrap();
    let mut ptr_c = arena.device_ptr(dev_c).unwrap();
    let mut n_u32 = n as u32;
    let mut args: [*mut c_void; 4] = [
        (&mut ptr_a as *mut u64).cast(),
        (&mut ptr_b as *mut u64).cast(),
        (&mut ptr_c as *mut u64).cast(),
        (&mut n_u32 as *mut u32).cast(),
    ];

    let threads = 256u32;
    let blocks = (n as u32).div_ceil(threads);
    unsafe {
        kernel
            .launch(ctx.compute_stream(), [blocks, 1, 1], [threads, 1, 1], 0, &mut args)
            .expect("kernel launch");
    }
    t_end.record(ctx.compute_stream()).unwrap();
    compute_done.record(ctx.compute_stream()).unwrap();

    // 3. TX stream: GPU-side wait on compute -> D2H into pinned buffer.
    compute_done.stream_wait(ctx.tx_stream()).unwrap();
    unsafe {
        arena
            .copy_dtoh_pinned_async(&mut pin_c, dev_c, ctx.tx_stream())
            .unwrap();
    }

    // Wait only at the very end of the pipeline.
    ctx.tx_stream().synchronize().unwrap();
    assert!(rx_done.is_complete().unwrap());
    assert!(compute_done.is_complete().unwrap());

    let elapsed_ms = TimingEvent::elapsed_ms(&t_start, &t_end).unwrap();
    assert!(elapsed_ms >= 0.0 && elapsed_ms.is_finite());

    // Verify exact numerical output.
    let out = bytes_as_f32_vec(pin_c.as_slice());
    assert_eq!(out.len(), n);
    for i in 0..n {
        let expected = host_a_vec[i] + host_b_vec[i];
        assert_eq!(
            out[i], expected,
            "mismatch at index {i}: got {}, expected {}",
            out[i], expected
        );
    }
}

#[test]
fn invalid_ptx_returns_jit_error_with_driver_log() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let bad_ptx = ".version 7.8\n.target sm_61\n.address_size 64\n.visible .entry broken() { bad_opcode %r0; }\n";
    let err = PtxModule::load(&ctx, bad_ptx, None).expect_err("invalid PTX must fail JIT");
    match err {
        RuntimeError::PtxJitFailed { error_log, .. } => {
            assert!(
                !error_log.is_empty(),
                "expected non-empty JIT error log for invalid PTX"
            );
        }
        other => panic!("expected RuntimeError::PtxJitFailed, got {other:?}"),
    }
}

#[test]
fn jit_stats_parser_handles_full_ptxas_log() {
    let sample = r#"
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'gemm_tiled' for 'sm_61'
ptxas info    : Function properties for gemm_tiled
    16 bytes stack frame, 8 bytes spill stores, 12 bytes spill loads
ptxas info    : Used 48 registers, 8192 bytes smem, 360 bytes cmem[0]
"#
    .to_string();

    let stats = JitStats::parse(sample);
    assert_eq!(stats.registers, Some(48));
    assert_eq!(stats.stack_frame_bytes, Some(16));
    assert_eq!(stats.spill_stores_bytes, Some(8));
    assert_eq!(stats.spill_loads_bytes, Some(12));
    assert_eq!(stats.smem_bytes, Some(8192));
    assert_eq!(stats.cmem0_bytes, Some(360));

    let linker_sample = r#"
info    : 0 bytes gmem
info    : Function properties for 'vec_add_f32':
info    : used 8 registers, used 0 barriers, 0 stack, 0 bytes smem, 348 bytes cmem[0], 0 bytes lmem
"#
    .to_string();

    let lstats = JitStats::parse(linker_sample);
    assert_eq!(lstats.registers, Some(8));
    assert_eq!(lstats.stack_frame_bytes, Some(0));
    assert_eq!(lstats.spill_stores_bytes, Some(0));
    assert_eq!(lstats.spill_loads_bytes, Some(0));
    assert_eq!(lstats.smem_bytes, Some(0));
    assert_eq!(lstats.cmem0_bytes, Some(348));
}
