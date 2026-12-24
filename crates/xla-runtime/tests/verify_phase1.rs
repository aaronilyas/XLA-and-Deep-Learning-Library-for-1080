use std::ffi::c_void;
use std::sync::Arc;

use xla_runtime::{
    sys, BufferSlice, DeviceContext, GpuEvent, PinnedBuffer, PinnedBufferPool, PtxModule,
    RuntimeError, TimingEvent, VramArena, DEFAULT_ALIGN, MIN_BUCKET_BYTES,
};

/// PTX targeting sm_61 (Pascal / GTX 1080): c[i] = a[i] * scale + b[i]
const AXPY_SM61_PTX: &str = r#"
.version 7.8
.target sm_61
.address_size 64

.visible .entry axpy_f32_sm61(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .f32 param_scale,
    .param .u32 param_n
)
{
    .reg .pred  %p<2>;
    .reg .b32   %r<5>;
    .reg .f32   %f<5>;
    .reg .b64   %rd<8>;

    ld.param.u64    %rd1, [param_a];
    ld.param.u64    %rd2, [param_b];
    ld.param.u64    %rd3, [param_c];
    ld.param.f32    %f4, [param_scale];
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
    fma.rn.f32      %f3, %f1, %f4, %f2;
    st.global.f32   [%rd7], %f3;

DONE:
    ret;
}
"#;

/// PTX targeting sm_52 (Maxwell) compiled and executed on sm_61 (GTX 1080):
/// c[i] = a[i] * 2.0f + b[i]
const FMA_SM52_PTX: &str = r#"
.version 7.8
.target sm_52
.address_size 64

.visible .entry fma_f32_sm52(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u32 param_n
)
{
    .reg .pred  %p<2>;
    .reg .b32   %r<5>;
    .reg .f32   %f<5>;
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
    mov.f32         %f4, 0f40000000;
    fma.rn.f32      %f3, %f1, %f4, %f2;
    st.global.f32   [%rd7], %f3;

DONE:
    ret;
}
"#;

/// Register-heavy PTX kernel (20 independent global loads kept live simultaneously)
/// to ensure uncapped register usage > 16 so `CU_JIT_MAX_REGISTERS=16` is genuinely enforced.
const REG_HEAVY_SM61_PTX: &str = r#"
.version 7.8
.target sm_61
.address_size 64

.visible .entry reg_heavy_f32(
    .param .u64 param_in,
    .param .u64 param_out,
    .param .u32 param_n
)
{
    .reg .pred  %p<2>;
    .reg .b32   %r<5>;
    .reg .f32   %f<24>;
    .reg .b64   %rd<6>;

    ld.param.u64    %rd1, [param_in];
    ld.param.u64    %rd2, [param_out];
    ld.param.u32    %r1, [param_n];

    mov.u32         %r2, %ctaid.x;
    mov.u32         %r3, %ntid.x;
    mov.u32         %r4, %tid.x;
    mad.lo.u32      %r2, %r2, %r3, %r4;

    setp.ge.u32     %p1, %r2, %r1;
    @%p1 bra        DONE;

    mul.wide.u32    %rd3, %r2, 4;
    add.u64         %rd4, %rd1, %rd3;
    add.u64         %rd5, %rd2, %rd3;

    // Load 20 independent values (input buffer has n + 20 elements).
    ld.global.f32   %f0,  [%rd4];
    ld.global.f32   %f1,  [%rd4 + 4];
    ld.global.f32   %f2,  [%rd4 + 8];
    ld.global.f32   %f3,  [%rd4 + 12];
    ld.global.f32   %f4,  [%rd4 + 16];
    ld.global.f32   %f5,  [%rd4 + 20];
    ld.global.f32   %f6,  [%rd4 + 24];
    ld.global.f32   %f7,  [%rd4 + 28];
    ld.global.f32   %f8,  [%rd4 + 32];
    ld.global.f32   %f9,  [%rd4 + 36];
    ld.global.f32   %f10, [%rd4 + 40];
    ld.global.f32   %f11, [%rd4 + 44];
    ld.global.f32   %f12, [%rd4 + 48];
    ld.global.f32   %f13, [%rd4 + 52];
    ld.global.f32   %f14, [%rd4 + 56];
    ld.global.f32   %f15, [%rd4 + 60];
    ld.global.f32   %f16, [%rd4 + 64];
    ld.global.f32   %f17, [%rd4 + 68];
    ld.global.f32   %f18, [%rd4 + 72];
    ld.global.f32   %f19, [%rd4 + 76];

    // Cross-combine earliest with latest so all 20 loaded values stay live simultaneously.
    fma.rn.f32 %f20, %f0, %f19, %f10;
    fma.rn.f32 %f20, %f1, %f18, %f20;
    fma.rn.f32 %f20, %f2, %f17, %f20;
    fma.rn.f32 %f20, %f3, %f16, %f20;
    fma.rn.f32 %f20, %f4, %f15, %f20;
    fma.rn.f32 %f20, %f5, %f14, %f20;
    fma.rn.f32 %f20, %f6, %f13, %f20;
    fma.rn.f32 %f20, %f7, %f12, %f20;
    fma.rn.f32 %f20, %f8, %f11, %f20;
    fma.rn.f32 %f20, %f9, %f10, %f20;
    fma.rn.f32 %f20, %f0, %f1,  %f20;
    fma.rn.f32 %f20, %f18, %f19, %f20;

    st.global.f32   [%rd5], %f20;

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

/// Gate 1a: Awkward non-power-of-two buffer sizes across arena bump alloc, slice_at,
/// subslice, async H2D/D2H/D2D, memset_zero_async, memset_u8_async, and PinnedBufferPool.
#[test]
fn gate1_awkward_non_power_of_two_sizes() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let awkward_sizes: &[usize] = &[0, 1, 3, 7, 17, 255, 257, 4095, 4097, 65537];
    let total_needed: usize = awkward_sizes
        .iter()
        .map(|&s| (s.div_ceil(DEFAULT_ALIGN) + 1) * DEFAULT_ALIGN)
        .sum::<usize>()
        * 3
        + 4096;

    let mut arena = VramArena::new(&ctx, total_needed).expect("arena alloc");
    let pool = PinnedBufferPool::new(&ctx);

    for (idx, &size) in awkward_sizes.iter().enumerate() {
        arena.reset();
        let src_slice = arena.alloc_aligned(size).expect("bump alloc src");
        let dst_slice = arena.alloc_aligned(size).expect("bump alloc dst");
        assert_eq!(src_slice.offset % DEFAULT_ALIGN, 0);
        assert_eq!(dst_slice.offset % DEFAULT_ALIGN, 0);
        assert_eq!(src_slice.len, size);
        assert_eq!(dst_slice.len, size);

        // Also test static slice_at at an awkward odd offset (not aligned to 256).
        let odd_offset = dst_slice.end() + 13;
        let odd_slice = arena
            .slice_at(odd_offset, size)
            .expect("odd offset slice_at");
        assert_eq!(odd_slice.offset, odd_offset);
        assert_eq!(odd_slice.len, size);

        // Verify subslice on non-empty awkward sizes.
        if size >= 3 {
            let sub = odd_slice.subslice(1, size - 2).expect("awkward subslice");
            assert_eq!(sub.offset, odd_offset + 1);
            assert_eq!(sub.len, size - 2);
            let sub_ptr = arena.device_ptr(sub).unwrap();
            let base_ptr = arena.device_ptr(odd_slice).unwrap();
            assert_eq!(sub_ptr - base_ptr, 1);
        }

        // Fill dst with 0xCC, then memset_zero_async, verify all zeros.
        arena
            .memset_u8_async(dst_slice, 0xCC, ctx.compute_stream())
            .unwrap();
        arena
            .memset_zero_async(dst_slice, ctx.compute_stream())
            .unwrap();
        let mut check_zero = vec![0xFFu8; size];
        ctx.compute_stream().synchronize().unwrap();
        unsafe {
            arena
                .copy_dtoh_async(&mut check_zero, dst_slice, ctx.tx_stream())
                .unwrap();
        }
        ctx.tx_stream().synchronize().unwrap();
        assert!(
            check_zero.iter().all(|&b| b == 0),
            "size={size}: memset_zero_async failed"
        );

        // Prepare deterministic non-trivial byte pattern in PinnedBufferPool.
        let pattern: Vec<u8> = (0..size)
            .map(|i| ((i.wrapping_mul(31).wrapping_add(idx * 17 + 5)) & 0xFF) as u8)
            .collect();

        let mut pin_in = pool.acquire(size).expect("pool acquire in");
        let mut pin_out = pool.acquire(size).expect("pool acquire out");
        let expected_bucket = size.max(MIN_BUCKET_BYTES).next_power_of_two();
        assert_eq!(pin_in.capacity(), expected_bucket);
        assert_eq!(pin_in.len(), size);
        assert_eq!(pin_in.is_empty(), size == 0);
        pin_in.copy_from_slice(&pattern).unwrap();

        // Pipeline: H2D (pinned) -> D2D (to odd-offset slice) -> D2H (pinned).
        let ev1 = GpuEvent::new(&ctx).unwrap();
        let ev2 = GpuEvent::new(&ctx).unwrap();
        unsafe {
            arena
                .copy_htod_pinned_async(src_slice, &pin_in, ctx.rx_stream())
                .unwrap();
        }
        ev1.record(ctx.rx_stream()).unwrap();

        ev1.stream_wait(ctx.compute_stream()).unwrap();
        arena
            .copy_dtod_async(odd_slice, src_slice, ctx.compute_stream())
            .unwrap();
        ev2.record(ctx.compute_stream()).unwrap();

        ev2.stream_wait(ctx.tx_stream()).unwrap();
        unsafe {
            arena
                .copy_dtoh_pinned_async(&mut pin_out, odd_slice, ctx.tx_stream())
                .unwrap();
        }
        ctx.tx_stream().synchronize().unwrap();

        assert_eq!(
            pin_out.as_slice(),
            pattern.as_slice(),
            "byte mismatch for awkward size {size}"
        );
    }

    // Zero-capacity VramArena and zero-capacity PinnedBuffer edge cases.
    let mut zero_arena = VramArena::new(&ctx, 0).expect("zero arena");
    assert_eq!(zero_arena.capacity(), 0);
    assert_eq!(zero_arena.used(), 0);
    assert_eq!(zero_arena.remaining(), 0);
    let z = zero_arena.alloc_aligned(0).unwrap();
    assert_eq!(z, BufferSlice::new(0, 0));
    assert!(z.is_empty());
    zero_arena
        .memset_zero_async(z, ctx.compute_stream())
        .unwrap();
    unsafe {
        zero_arena
            .copy_htod_async(z, &[], ctx.rx_stream())
            .unwrap();
    }
    let mut empty_dst = [];
    unsafe {
        zero_arena
            .copy_dtoh_async(&mut empty_dst, z, ctx.tx_stream())
            .unwrap();
    }
    zero_arena
        .copy_dtod_async(z, z, ctx.compute_stream())
        .unwrap();
    assert!(matches!(
        zero_arena.alloc_aligned(1),
        Err(RuntimeError::ArenaOverflow { .. })
    ));

    let mut zero_pin = PinnedBuffer::new(&ctx, 0).expect("zero pinned buffer");
    assert_eq!(zero_pin.capacity(), 0);
    assert_eq!(zero_pin.len(), 0);
    assert!(zero_pin.is_empty());
    assert!(zero_pin.as_slice().is_empty());
    assert!(zero_pin.as_mut_slice().is_empty());
    assert!(matches!(
        zero_pin.set_len(1),
        Err(RuntimeError::OutOfBounds { .. })
    ));
}

/// Gate 1b: Exhaustive error/safety boundary checks including usize::MAX overflow,
/// OOM arena overflow, non-power-of-two alignments, mismatched lengths, OOB slices,
/// and invalid kernel launch dimensions.
#[test]
fn gate1_error_and_overflow_boundaries() {
    let ctx = DeviceContext::new(0).expect("CUDA init");

    // VramArena::new overflow when rounding up usize::MAX.
    assert!(matches!(
        VramArena::new(&ctx, usize::MAX),
        Err(RuntimeError::ArenaOverflow { .. })
    ));
    assert!(matches!(
        VramArena::new(&ctx, usize::MAX - 10),
        Err(RuntimeError::ArenaOverflow { .. })
    ));

    let mut arena = VramArena::new(&ctx, 1024).expect("arena alloc");
    assert_eq!(arena.capacity(), 1024);

    // Non-power-of-two alignments rejected.
    for bad_align in [0usize, 3, 5, 6, 7, 12, 100, 255, 257, 1023, usize::MAX] {
        assert!(
            matches!(
                arena.alloc(16, bad_align),
                Err(RuntimeError::InvalidAlignment { align }) if align == bad_align
            ),
            "expected InvalidAlignment for align={bad_align}"
        );
    }

    // usize::MAX arithmetic overflow in alloc at offset == 0 and offset > 0.
    assert!(matches!(
        arena.alloc(usize::MAX, 256),
        Err(RuntimeError::ArenaOverflow { .. })
    ));
    let first = arena.alloc(17, 1).unwrap();
    assert_eq!(first, BufferSlice::new(0, 17));
    assert!(matches!(
        arena.alloc(usize::MAX, 1),
        Err(RuntimeError::ArenaOverflow { .. })
    ));
    assert!(matches!(
        arena.alloc(usize::MAX - 10, 256),
        Err(RuntimeError::ArenaOverflow { .. })
    ));
    // Huge power-of-two alignment overflow.
    assert!(matches!(
        arena.alloc(1, 1usize << 63),
        Err(RuntimeError::ArenaOverflow { .. })
    ));
    // Exact fit succeeds, +1 overflows.
    arena.reset();
    let full = arena.alloc(1024, 256).unwrap();
    assert_eq!(full, BufferSlice::new(0, 1024));
    assert_eq!(arena.remaining(), 0);
    assert!(matches!(
        arena.alloc(1, 1),
        Err(RuntimeError::ArenaOverflow { .. })
    ));

    // usize::MAX arithmetic overflow in slice_at, subslice, device_ptr.
    assert!(matches!(
        arena.slice_at(usize::MAX, 1),
        Err(RuntimeError::OutOfBounds { .. })
    ));
    assert!(matches!(
        arena.slice_at(1, usize::MAX),
        Err(RuntimeError::OutOfBounds { .. })
    ));
    assert!(matches!(
        arena.slice_at(usize::MAX, usize::MAX),
        Err(RuntimeError::OutOfBounds { .. })
    ));
    assert!(matches!(
        arena.slice_at(1025, 0),
        Err(RuntimeError::OutOfBounds { .. })
    ));
    // Boundary zero-len slice at capacity is valid.
    assert_eq!(arena.slice_at(1024, 0).unwrap(), BufferSlice::new(1024, 0));

    assert!(matches!(
        full.subslice(usize::MAX, 1),
        Err(RuntimeError::OutOfBounds { .. })
    ));
    assert!(matches!(
        full.subslice(1, usize::MAX),
        Err(RuntimeError::OutOfBounds { .. })
    ));
    assert!(matches!(
        full.subslice(1025, 0),
        Err(RuntimeError::OutOfBounds { .. })
    ));
    // Synthetic slice with huge offset: abs_offset overflow in subslice.
    let synthetic = BufferSlice::new(usize::MAX - 4, 100);
    assert!(matches!(
        synthetic.subslice(10, 1),
        Err(RuntimeError::OutOfBounds { .. })
    ));
    assert!(matches!(
        arena.device_ptr(BufferSlice::new(usize::MAX, 1)),
        Err(RuntimeError::OutOfBounds { .. })
    ));
    assert!(matches!(
        arena.device_ptr(BufferSlice::new(1020, 8)),
        Err(RuntimeError::OutOfBounds { .. })
    ));

    // Mismatched copy lengths across H2D, D2H, D2D, and pinned copies.
    let s16 = arena.slice_at(0, 16).unwrap();
    let s32 = arena.slice_at(256, 32).unwrap();
    assert!(matches!(
        unsafe { arena.copy_htod_async(s16, &[0u8; 15], ctx.rx_stream()) },
        Err(RuntimeError::SizeMismatch {
            expected: 16,
            actual: 15
        })
    ));
    let mut small_dst = [0u8; 15];
    assert!(matches!(
        unsafe { arena.copy_dtoh_async(&mut small_dst, s16, ctx.tx_stream()) },
        Err(RuntimeError::SizeMismatch {
            expected: 16,
            actual: 15
        })
    ));
    assert!(matches!(
        arena.copy_dtod_async(s16, s32, ctx.compute_stream()),
        Err(RuntimeError::SizeMismatch {
            expected: 32,
            actual: 16
        })
    ));

    // PinnedBufferPool bucket overflow on usize::MAX and > usize::MAX/2.
    let pool = PinnedBufferPool::new(&ctx);
    assert!(matches!(
        pool.acquire(usize::MAX),
        Err(RuntimeError::OutOfBounds { .. })
    ));
    assert!(matches!(
        pool.acquire((usize::MAX / 2) + 2),
        Err(RuntimeError::OutOfBounds { .. })
    ));

    // PinnedBuffer OOB set_len / copy_from_slice.
    let mut pin = PinnedBuffer::new(&ctx, 17).unwrap();
    assert!(matches!(
        pin.set_len(18),
        Err(RuntimeError::OutOfBounds { .. })
    ));
    assert!(matches!(
        pin.copy_from_slice(&[0u8; 18]),
        Err(RuntimeError::OutOfBounds { .. })
    ));

    // PtxModule / PtxKernel boundary errors: interior NUL, missing symbol, zero grid/block.
    assert!(matches!(
        PtxModule::load(&ctx, ".version 7.8\0.target sm_61", None),
        Err(RuntimeError::InvalidCString(_))
    ));
    let module = PtxModule::load(&ctx, AXPY_SM61_PTX, None).unwrap();
    assert!(matches!(
        module.kernel("does_not_exist"),
        Err(RuntimeError::CudaDriver {
            code: sys::CUresult::CUDA_ERROR_NOT_FOUND,
            ..
        })
    ));
    assert!(matches!(
        module.kernel("bad\0name"),
        Err(RuntimeError::InvalidCString(_))
    ));
    let kernel = module.kernel("axpy_f32_sm61").unwrap();
    let mut empty_args: [*mut c_void; 0] = [];
    unsafe {
        assert!(matches!(
            kernel.launch(ctx.compute_stream(), [0, 1, 1], [32, 1, 1], 0, &mut empty_args),
            Err(RuntimeError::InvalidStreamOp(_))
        ));
        assert!(matches!(
            kernel.launch(ctx.compute_stream(), [1, 1, 1], [32, 0, 1], 0, &mut empty_args),
            Err(RuntimeError::InvalidStreamOp(_))
        ));
    }
}

/// Gate 2: Pipelined multi-stream stress test across 32 overlapped iterations with
/// ZERO host sync inside the submission loop, ring-buffered VRAM slots guarded by
/// GPU-only events (tx_done -> rx -> rx_done -> compute -> compute_done -> tx -> tx_done),
/// plus steady-state PinnedBufferPool verification (zero misses in steady state).
#[test]
fn gate2_multistream_pipelined_zero_host_sync_and_pool_steady_state() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let module = PtxModule::load(&ctx, AXPY_SM61_PTX, None).expect("load sm_61 PTX");
    let kernel = module.kernel("axpy_f32_sm61").expect("lookup axpy_f32_sm61");

    // Awkward non-power-of-two element count (16385 f32 = 65540 bytes).
    const N: usize = 16_385;
    const BYTE_LEN: usize = N * std::mem::size_of::<f32>();
    const RING_SLOTS: usize = 4;
    const ITERS: usize = 32;

    let mut arena =
        VramArena::new(&ctx, BYTE_LEN * 3 * RING_SLOTS + 16 * DEFAULT_ALIGN).expect("arena");

    struct DevSlot {
        a: BufferSlice,
        b: BufferSlice,
        c: BufferSlice,
        rx_done: GpuEvent,
        compute_done: GpuEvent,
        tx_done: GpuEvent,
    }

    let mut slots: Vec<DevSlot> = (0..RING_SLOTS)
        .map(|_| DevSlot {
            a: arena.alloc_aligned(BYTE_LEN).unwrap(),
            b: arena.alloc_aligned(BYTE_LEN).unwrap(),
            c: arena.alloc_aligned(BYTE_LEN).unwrap(),
            rx_done: ctx.create_event().unwrap(),
            compute_done: ctx.create_event().unwrap(),
            tx_done: ctx.create_event().unwrap(),
        })
        .collect();

    let pool = PinnedBufferPool::new(&ctx);

    // Pre-prepare 32 distinct host pinned inputs/outputs so all 32 iterations can be submitted
    // back-to-back with ZERO host sync inside the loop while keeping every DMA buffer live.
    let mut pin_as = Vec::with_capacity(ITERS);
    let mut pin_bs = Vec::with_capacity(ITERS);
    let mut pin_cs = Vec::with_capacity(ITERS);
    let mut scales = Vec::with_capacity(ITERS);
    let mut expected_all = Vec::with_capacity(ITERS);

    for iter in 0..ITERS {
        let scale = 1.25f32 + (iter as f32) * 0.125;
        let host_a: Vec<f32> = (0..N)
            .map(|i| (((i + iter * 7) % 1024) as f32) * 0.5 - 100.0)
            .collect();
        let host_b: Vec<f32> = (0..N)
            .map(|i| (((i * 3 + iter * 13) % 512) as f32) * 0.25 + 7.5)
            .collect();
        let expected: Vec<f32> = host_a
            .iter()
            .zip(host_b.iter())
            .map(|(&a, &b)| a.mul_add(scale, b))
            .collect();

        let mut pa = pool.acquire(BYTE_LEN).unwrap();
        let mut pb = pool.acquire(BYTE_LEN).unwrap();
        let pc = pool.acquire(BYTE_LEN).unwrap();
        pa.copy_from_slice(f32_slice_as_bytes(&host_a)).unwrap();
        pb.copy_from_slice(f32_slice_as_bytes(&host_b)).unwrap();

        pin_as.push(pa);
        pin_bs.push(pb);
        pin_cs.push(pc);
        scales.push(scale);
        expected_all.push(expected);
    }

    let threads = 256u32;
    let blocks = (N as u32).div_ceil(threads);

    // === ZERO-HOST-SYNC PIPELINED SUBMISSION LOOP (32 iterations on 4 ring slots) ===
    for iter in 0..ITERS {
        let slot = &mut slots[iter % RING_SLOTS];

        // Once the ring wraps around, RX must wait on GPU for previous TX on this slot.
        if iter >= RING_SLOTS {
            ctx.rx_stream().wait_event(&slot.tx_done).unwrap();
        }

        // 1. RX stream: H2D a and b, record rx_done.
        unsafe {
            arena
                .copy_htod_pinned_async(slot.a, &pin_as[iter], ctx.rx_stream())
                .unwrap();
            arena
                .copy_htod_pinned_async(slot.b, &pin_bs[iter], ctx.rx_stream())
                .unwrap();
        }
        slot.rx_done.record(ctx.rx_stream()).unwrap();

        // 2. Compute stream: wait rx_done -> launch PTX kernel -> record compute_done.
        ctx.compute_stream().wait_event(&slot.rx_done).unwrap();
        let mut ptr_a = arena.device_ptr(slot.a).unwrap();
        let mut ptr_b = arena.device_ptr(slot.b).unwrap();
        let mut ptr_c = arena.device_ptr(slot.c).unwrap();
        let mut scale = scales[iter];
        let mut n_u32 = N as u32;
        let mut args: [*mut c_void; 5] = [
            (&mut ptr_a as *mut u64).cast(),
            (&mut ptr_b as *mut u64).cast(),
            (&mut ptr_c as *mut u64).cast(),
            (&mut scale as *mut f32).cast(),
            (&mut n_u32 as *mut u32).cast(),
        ];
        unsafe {
            kernel
                .launch(
                    ctx.compute_stream(),
                    [blocks, 1, 1],
                    [threads, 1, 1],
                    0,
                    &mut args,
                )
                .unwrap();
        }
        slot.compute_done.record(ctx.compute_stream()).unwrap();

        // 3. TX stream: wait compute_done -> D2H c -> record tx_done.
        ctx.tx_stream().wait_event(&slot.compute_done).unwrap();
        unsafe {
            arena
                .copy_dtoh_pinned_async(&mut pin_cs[iter], slot.c, ctx.tx_stream())
                .unwrap();
        }
        slot.tx_done.record(ctx.tx_stream()).unwrap();
    }

    // Single host sync AFTER all 32 iterations have been submitted.
    ctx.tx_stream().synchronize().unwrap();
    assert!(ctx.tx_stream().is_idle().unwrap());

    // Verify exact bit-for-bit output (max error == 0.0) across all 32 iterations.
    let mut max_abs_err = 0.0f32;
    for iter in 0..ITERS {
        let out = bytes_as_f32_vec(pin_cs[iter].as_slice());
        assert_eq!(out.len(), N);
        for i in 0..N {
            let exp = expected_all[iter][i];
            let err = (out[i] - exp).abs();
            if err > max_abs_err {
                max_abs_err = err;
            }
            assert_eq!(
                out[i].to_bits(),
                exp.to_bits(),
                "iter {iter}, idx {i}: got {} ({:#x}), expected {} ({:#x})",
                out[i],
                out[i].to_bits(),
                exp,
                exp.to_bits()
            );
        }
    }
    assert_eq!(max_abs_err, 0.0);

    // Return all 96 pinned buffers to the pool and run a 24-iteration steady-state
    // wave loop verifying ZERO pool misses and ZERO new driver allocations!
    drop(pin_as);
    drop(pin_bs);
    drop(pin_cs);

    let baseline = pool.stats();
    assert_eq!(baseline.pooled_buffers, ITERS * 3);

    for wave in 0..24usize {
        let mut wave_as = Vec::with_capacity(RING_SLOTS);
        let mut wave_bs = Vec::with_capacity(RING_SLOTS);
        let mut wave_cs = Vec::with_capacity(RING_SLOTS);

        for s in 0..RING_SLOTS {
            let mut pa = pool.acquire(BYTE_LEN).unwrap();
            let mut pb = pool.acquire(BYTE_LEN).unwrap();
            let pc = pool.acquire(BYTE_LEN).unwrap();
            let val_a = (wave * RING_SLOTS + s + 1) as f32;
            let val_b = (s as f32) * 0.5;
            let ha = vec![val_a; N];
            let hb = vec![val_b; N];
            pa.copy_from_slice(f32_slice_as_bytes(&ha)).unwrap();
            pb.copy_from_slice(f32_slice_as_bytes(&hb)).unwrap();
            wave_as.push(pa);
            wave_bs.push(pb);
            wave_cs.push(pc);
        }

        // Submit all RING_SLOTS overlapped iterations with zero host sync inside.
        for s in 0..RING_SLOTS {
            let slot = &slots[s];
            unsafe {
                arena
                    .copy_htod_pinned_async(slot.a, &wave_as[s], ctx.rx_stream())
                    .unwrap();
                arena
                    .copy_htod_pinned_async(slot.b, &wave_bs[s], ctx.rx_stream())
                    .unwrap();
            }
            slot.rx_done.record(ctx.rx_stream()).unwrap();

            ctx.compute_stream().wait_event(&slot.rx_done).unwrap();
            let mut ptr_a = arena.device_ptr(slot.a).unwrap();
            let mut ptr_b = arena.device_ptr(slot.b).unwrap();
            let mut ptr_c = arena.device_ptr(slot.c).unwrap();
            let mut scale = 2.0f32;
            let mut n_u32 = N as u32;
            let mut args: [*mut c_void; 5] = [
                (&mut ptr_a as *mut u64).cast(),
                (&mut ptr_b as *mut u64).cast(),
                (&mut ptr_c as *mut u64).cast(),
                (&mut scale as *mut f32).cast(),
                (&mut n_u32 as *mut u32).cast(),
            ];
            unsafe {
                kernel
                    .launch(
                        ctx.compute_stream(),
                        [blocks, 1, 1],
                        [threads, 1, 1],
                        0,
                        &mut args,
                    )
                    .unwrap();
            }
            slot.compute_done.record(ctx.compute_stream()).unwrap();

            ctx.tx_stream().wait_event(&slot.compute_done).unwrap();
            unsafe {
                arena
                    .copy_dtoh_pinned_async(&mut wave_cs[s], slot.c, ctx.tx_stream())
                    .unwrap();
            }
        }

        ctx.tx_stream().synchronize().unwrap();
        for (s, wave_c) in wave_cs.iter().enumerate() {
            let expected_val = ((wave * RING_SLOTS + s + 1) as f32) * 2.0 + (s as f32) * 0.5;
            let out = bytes_as_f32_vec(wave_c.as_slice());
            assert!(out.iter().all(|&v| v.to_bits() == expected_val.to_bits()));
        }
    }

    let after = pool.stats();
    assert_eq!(
        after.pool_misses, baseline.pool_misses,
        "steady-state loop must have ZERO PinnedBufferPool misses: before={baseline:?}, after={after:?}"
    );
    assert_eq!(
        after.allocations_total, baseline.allocations_total,
        "steady-state loop must have ZERO cuMemHostAlloc calls"
    );
    assert_eq!(after.pool_hits - baseline.pool_hits, 24 * RING_SLOTS * 3);
}

/// Gate 3: PTX compatibility for both `.target sm_52` and `.target sm_61` on GTX 1080,
/// JitStats register/spill reporting across both cache miss and cache hit (repeated loads),
/// `max_registers` enforcement on a register-heavy kernel, and invalid PTX error logging.
#[test]
fn gate3_ptx_sm52_and_sm61_compat_and_jit_stats() {
    let ctx = DeviceContext::new(0).expect("CUDA init");

    // 1. Load sm_52 PTX twice (exercises both direct JIT log and ComputeCache linker fallback).
    for attempt in 0..2 {
        let mod_sm52 = PtxModule::load(&ctx, FMA_SM52_PTX, None)
            .unwrap_or_else(|e| panic!("sm_52 PTX load attempt {attempt} failed: {e}"));
        let stats = mod_sm52.jit_stats();
        let regs = stats
            .registers
            .unwrap_or_else(|| panic!("sm_52 attempt {attempt} missing register count: {stats:?}"));
        assert!(regs > 0, "sm_52 regs must be > 0");
        assert_eq!(stats.stack_frame_bytes, Some(0), "log: {}", stats.raw_log);
        assert_eq!(stats.spill_stores_bytes, Some(0), "log: {}", stats.raw_log);
        assert_eq!(stats.spill_loads_bytes, Some(0), "log: {}", stats.raw_log);

        let kernel = mod_sm52.kernel("fma_f32_sm52").expect("lookup sm_52 kernel");
        assert_eq!(kernel.num_regs().unwrap() as u32, regs);
        assert_eq!(kernel.local_mem_bytes().unwrap(), 0);
        assert!(kernel.max_threads_per_block().unwrap() > 0);

        // Execute sm_52 kernel on GTX 1080 with non-power-of-two length.
        let n = 4099usize;
        let byte_len = n * 4;
        let mut arena = VramArena::new(&ctx, byte_len * 3 + 4096).unwrap();
        let da = arena.alloc_aligned(byte_len).unwrap();
        let db = arena.alloc_aligned(byte_len).unwrap();
        let dc = arena.alloc_aligned(byte_len).unwrap();

        let ha: Vec<f32> = (0..n).map(|i| (i as f32) * 0.125 - 50.0).collect();
        let hb: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 + 1.0).collect();
        unsafe {
            arena
                .copy_htod_async(da, f32_slice_as_bytes(&ha), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(db, f32_slice_as_bytes(&hb), ctx.compute_stream())
                .unwrap();
        }

        let mut pa = arena.device_ptr(da).unwrap();
        let mut pb = arena.device_ptr(db).unwrap();
        let mut pc = arena.device_ptr(dc).unwrap();
        let mut n_u32 = n as u32;
        let mut args: [*mut c_void; 4] = [
            (&mut pa as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut pc as *mut u64).cast(),
            (&mut n_u32 as *mut u32).cast(),
        ];
        unsafe {
            kernel
                .launch(
                    ctx.compute_stream(),
                    [(n as u32).div_ceil(128), 1, 1],
                    [128, 1, 1],
                    0,
                    &mut args,
                )
                .unwrap();
        }
        let mut out_bytes = vec![0u8; byte_len];
        unsafe {
            arena
                .copy_dtoh_async(&mut out_bytes, dc, ctx.compute_stream())
                .unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();

        let out = bytes_as_f32_vec(&out_bytes);
        for i in 0..n {
            let expected = ha[i].mul_add(2.0, hb[i]);
            assert_eq!(out[i].to_bits(), expected.to_bits(), "sm_52 mismatch at {i}");
        }
    }

    // 2. Register-heavy sm_61 kernel: verify uncapped vs max_registers=Some(16) genuinely caps regs
    //    and both produce identical bit-for-bit numerical output.
    let uncapped = PtxModule::load(&ctx, REG_HEAVY_SM61_PTX, None).expect("uncapped reg_heavy");
    let capped = PtxModule::load(&ctx, REG_HEAVY_SM61_PTX, Some(16)).expect("capped reg_heavy");

    let k_uncapped = uncapped.kernel("reg_heavy_f32").unwrap();
    let k_capped = capped.kernel("reg_heavy_f32").unwrap();

    let uncapped_regs = k_uncapped.num_regs().unwrap() as u32;
    let capped_regs = k_capped.num_regs().unwrap() as u32;
    assert_eq!(uncapped.jit_stats().registers, Some(uncapped_regs));
    assert_eq!(capped.jit_stats().registers, Some(capped_regs));
    assert!(
        uncapped_regs > 16,
        "expected reg_heavy_f32 uncapped to exceed 16 regs, got {uncapped_regs}"
    );
    assert!(
        capped_regs <= 16,
        "CU_JIT_MAX_REGISTERS=16 failed to cap registers: got {capped_regs} (uncapped={uncapped_regs})"
    );
    assert!(capped_regs < uncapped_regs);

    let n = 1027usize;
    let in_bytes = (n + 20) * 4;
    let out_bytes_len = n * 4;
    let mut arena = VramArena::new(&ctx, in_bytes + out_bytes_len * 2 + 4096).unwrap();
    let d_in = arena.alloc_aligned(in_bytes).unwrap();
    let d_out1 = arena.alloc_aligned(out_bytes_len).unwrap();
    let d_out2 = arena.alloc_aligned(out_bytes_len).unwrap();
    let h_in: Vec<f32> = (0..(n + 20)).map(|i| (i as f32) * 0.01 - 2.0).collect();
    unsafe {
        arena
            .copy_htod_async(d_in, f32_slice_as_bytes(&h_in), ctx.compute_stream())
            .unwrap();
    }

    for (k, d_out) in [(&k_uncapped, d_out1), (&k_capped, d_out2)] {
        let mut p_in = arena.device_ptr(d_in).unwrap();
        let mut p_out = arena.device_ptr(d_out).unwrap();
        let mut n_u32 = n as u32;
        let mut args: [*mut c_void; 3] = [
            (&mut p_in as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut n_u32 as *mut u32).cast(),
        ];
        unsafe {
            k.launch(
                ctx.compute_stream(),
                [(n as u32).div_ceil(128), 1, 1],
                [128, 1, 1],
                0,
                &mut args,
            )
            .unwrap();
        }
    }

    let mut out1_bytes = vec![0u8; out_bytes_len];
    let mut out2_bytes = vec![0u8; out_bytes_len];
    unsafe {
        arena
            .copy_dtoh_async(&mut out1_bytes, d_out1, ctx.compute_stream())
            .unwrap();
        arena
            .copy_dtoh_async(&mut out2_bytes, d_out2, ctx.compute_stream())
            .unwrap();
    }
    ctx.compute_stream().synchronize().unwrap();
    assert_eq!(out1_bytes, out2_bytes, "capped vs uncapped kernel output mismatch");

    // 3. Invalid PTX (both syntax error and unsupported target/register error) returns error log.
    let invalid_sm52 = ".version 7.8\n.target sm_52\n.address_size 64\n.visible .entry bad() { mov.u32 %r999, %r0; }\n";
    let err = PtxModule::load(&ctx, invalid_sm52, None).expect_err("invalid sm_52 PTX must fail");
    match err {
        RuntimeError::PtxJitFailed { error_log, .. } => {
            assert!(
                !error_log.is_empty(),
                "expected non-empty error_log from CUDA driver"
            );
        }
        other => panic!("expected PtxJitFailed, got {other:?}"),
    }
}

/// Gate 4: Drop ordering safety (dropping DeviceContext before every resource, dropping
/// PtxModule before PtxKernel, dropping PinnedBufferPool before PooledPinnedBuffer),
/// cross-thread Send/Sync execution, and VRAM leak check over repeated VramArena cycles.
#[test]
fn gate4_drop_ordering_cross_thread_and_zero_vram_leak() {
    // 1. Drop DeviceContext BEFORE every child resource and verify clean destruction.
    let (arena, kernel, ev, tev, pin, pooled) = {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let arena = VramArena::new(&ctx, 1024 * 1024).unwrap();
        let module = PtxModule::load(&ctx, FMA_SM52_PTX, None).unwrap();
        let kernel = module.kernel("fma_f32_sm52").unwrap();
        // Drop PtxModule while PtxKernel is still alive!
        drop(module);
        let ev = GpuEvent::new(&ctx).unwrap();
        let tev = TimingEvent::new(&ctx).unwrap();
        let pin = PinnedBuffer::new(&ctx, 8192).unwrap();
        let pool = PinnedBufferPool::new(&ctx);
        let pooled = pool.acquire(4097).unwrap();
        // Drop PinnedBufferPool while PooledPinnedBuffer is still alive!
        drop(pool);
        // DeviceContext drops at the end of this block!
        (arena, kernel, ev, tev, pin, pooled)
    };

    // Resources are still valid after DeviceContext (and PtxModule/PinnedBufferPool) dropped.
    assert!(kernel.num_regs().unwrap() > 0);
    assert!(ev.is_complete().unwrap());
    assert!(tev.is_complete().unwrap());
    assert_eq!(pin.len(), 8192);
    assert_eq!(pooled.len(), 4097);

    // Explicitly drop everything in reverse/arbitrary order on a SEPARATE OS thread!
    std::thread::spawn(move || {
        drop(pooled);
        drop(pin);
        drop(tev);
        drop(ev);
        drop(kernel);
        drop(arena);
    })
    .join()
    .expect("cross-thread drop panicked");

    // 2. Cross-thread kernel launch + async transfer (verifies Send/Sync + bind_to_thread).
    let ctx = Arc::new(DeviceContext::new(0).expect("CUDA init"));
    let module = PtxModule::load(&ctx, FMA_SM52_PTX, None).unwrap();
    let kernel = module.kernel("fma_f32_sm52").unwrap();
    let mut arena = VramArena::new(&ctx, 64 * 1024).unwrap();
    let da = arena.alloc_aligned(1024).unwrap();
    let db = arena.alloc_aligned(1024).unwrap();
    let dc = arena.alloc_aligned(1024).unwrap();
    let ctx_clone = Arc::clone(&ctx);

    let result_vec = std::thread::spawn(move || {
        let ha: Vec<f32> = (0..256).map(|i| i as f32).collect();
        let hb: Vec<f32> = (0..256).map(|i| (i as f32) * 0.5).collect();
        unsafe {
            arena
                .copy_htod_async(da, f32_slice_as_bytes(&ha), ctx_clone.rx_stream())
                .unwrap();
            arena
                .copy_htod_async(db, f32_slice_as_bytes(&hb), ctx_clone.rx_stream())
                .unwrap();
        }
        let ev1 = ctx_clone.create_event().unwrap();
        ev1.record(ctx_clone.rx_stream()).unwrap();
        ctx_clone.compute_stream().wait_event(&ev1).unwrap();

        let mut pa = arena.device_ptr(da).unwrap();
        let mut pb = arena.device_ptr(db).unwrap();
        let mut pc = arena.device_ptr(dc).unwrap();
        let mut n = 256u32;
        let mut args: [*mut c_void; 4] = [
            (&mut pa as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut pc as *mut u64).cast(),
            (&mut n as *mut u32).cast(),
        ];
        unsafe {
            kernel
                .launch(
                    ctx_clone.compute_stream(),
                    [1, 1, 1],
                    [256, 1, 1],
                    0,
                    &mut args,
                )
                .unwrap();
        }
        let ev2 = ctx_clone.create_event().unwrap();
        ev2.record(ctx_clone.compute_stream()).unwrap();
        ctx_clone.tx_stream().wait_event(&ev2).unwrap();

        let mut out = vec![0u8; 1024];
        unsafe {
            arena
                .copy_dtoh_async(&mut out, dc, ctx_clone.tx_stream())
                .unwrap();
        }
        ctx_clone.tx_stream().synchronize().unwrap();
        bytes_as_f32_vec(&out)
    })
    .join()
    .expect("cross-thread execution panicked");

    for (i, &v) in result_vec.iter().enumerate() {
        let expected = (i as f32) * 2.0 + (i as f32) * 0.5;
        assert_eq!(v.to_bits(), expected.to_bits());
    }

    // 3. Repeated VramArena create/drop cycles exceeding total 8 GiB VRAM (100 * 128 MiB = 12.8 GiB)
    //    to prove cuMemFree_v2 cleanly frees VRAM with zero leaks.
    //    Wait briefly for sibling test threads or check that cumulative 12.8 GiB allocation
    //    never OOMs and post-loop free VRAM stays well within one allocation of baseline.
    ctx.bind_to_thread().unwrap();
    // Warm up one allocation/deallocation so driver internal pools stabilize.
    {
        let _warm = VramArena::new(&ctx, 128 * 1024 * 1024).unwrap();
    }
    let (free_before, total_vram) = query_vram_info();
    let cycle_bytes = 128 * 1024 * 1024usize;
    let cycles = 100usize;
    // Cumulative allocations (12.8 GiB) strictly exceed total physical VRAM (~8 GiB).
    assert!(cycle_bytes * cycles > total_vram);

    for _ in 0..cycles {
        let arena = VramArena::new(&ctx, cycle_bytes).expect("128 MiB arena alloc failed");
        let s = arena.slice_at(0, 4096).unwrap();
        arena.memset_zero_async(s, ctx.compute_stream()).unwrap();
        ctx.compute_stream().synchronize().unwrap();
    }

    let (free_after, _) = query_vram_info();
    let leaked_bytes = free_before.saturating_sub(free_after);
    // Allow small variance from parallel test threads / desktop compositor (< 64 MiB vs 12.8 GiB
    // allocated); when run single-threaded, leaked_bytes is 0.
    assert!(
        leaked_bytes < 64 * 1024 * 1024,
        "VRAM leak detected across 100x128MiB VramArena cycles: before={free_before}, after={free_after}, diff={leaked_bytes}"
    );

    // 4. Repeated PinnedBuffer create/drop cycles (256 * 2 MiB = 512 MiB) to verify cuMemFreeHost.
    for _ in 0..256 {
        let mut pin = PinnedBuffer::new(&ctx, 2 * 1024 * 1024).expect("2 MiB pinned alloc");
        pin.as_mut_slice()[0] = 0x5A;
        pin.as_mut_slice()[2 * 1024 * 1024 - 1] = 0xA5;
    }
}

fn query_vram_info() -> (usize, usize) {
    let mut free: usize = 0;
    let mut total: usize = 0;
    let res = unsafe { sys::cuMemGetInfo_v2(&mut free, &mut total) };
    assert_eq!(res, sys::CUresult::CUDA_SUCCESS, "cuMemGetInfo_v2 failed");
    (free, total)
}
