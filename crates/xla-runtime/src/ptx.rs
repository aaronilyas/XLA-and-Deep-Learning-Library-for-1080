//! Direct PTX module loading via `cuModuleLoadDataEx` with verbose JIT statistics parsing
//! and `cuLaunchKernel` execution.

use std::ffi::{c_void, CString};
use std::sync::{Arc, Mutex};

use cudarc::driver::{sys, CudaContext};

use crate::context::{ensure_same_context, DeviceContext, GpuStream};
use crate::error::{check_cu, Result, RuntimeError};

const JIT_INFO_LOG_CAPACITY: usize = 64 * 1024;
const JIT_ERROR_LOG_CAPACITY: usize = 64 * 1024;

/// Serializes PTX JIT compilation across threads because NVIDIA's internal
/// `libnvidia-ptxjitcompiler` log capture is not thread-safe under concurrent JIT calls.
static PTX_JIT_LOCK: Mutex<()> = Mutex::new(());

/// Parsed compiler resource statistics extracted from the CUDA Driver JIT verbose log.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct JitStats {
    pub registers: Option<u32>,
    pub stack_frame_bytes: Option<u32>,
    pub spill_stores_bytes: Option<u32>,
    pub spill_loads_bytes: Option<u32>,
    pub smem_bytes: Option<u32>,
    pub cmem0_bytes: Option<u32>,
    pub raw_log: String,
}

impl JitStats {
    /// Parse a CUDA driver JIT verbose log into structured resource metrics.
    ///
    /// Supports both the standalone `ptxas` log format (`cuModuleLoadDataEx` on cache miss)
    /// and the driver linker log format (`cuLinkAddData_v2` fallback on ComputeCache hit).
    pub fn parse(raw_log: String) -> Self {
        let registers = parse_max_preceding_u32(&raw_log, " registers");
        let stack_frame_bytes = parse_max_preceding_u32(&raw_log, " bytes stack frame")
            .or_else(|| parse_max_preceding_u32(&raw_log, " stack"));
        let lmem_bytes = parse_max_preceding_u32(&raw_log, " bytes lmem");
        let spill_stores_bytes = parse_max_preceding_u32(&raw_log, " bytes spill stores")
            .or_else(|| (lmem_bytes == Some(0)).then_some(0));
        let spill_loads_bytes = parse_max_preceding_u32(&raw_log, " bytes spill loads")
            .or_else(|| (lmem_bytes == Some(0)).then_some(0));
        let smem_bytes = parse_max_preceding_u32(&raw_log, " bytes smem");
        let cmem0_bytes = parse_max_preceding_u32(&raw_log, " bytes cmem[0]");

        Self {
            registers,
            stack_frame_bytes,
            spill_stores_bytes,
            spill_loads_bytes,
            smem_bytes,
            cmem0_bytes,
            raw_log,
        }
    }
}

/// Scans all occurrences of `suffix` in `text` and parses the unsigned integer token immediately
/// preceding each occurrence, returning the maximum value found (if any).
fn parse_max_preceding_u32(text: &str, suffix: &str) -> Option<u32> {
    let mut best: Option<u32> = None;
    let mut search_from = 0;

    while let Some(rel_idx) = text[search_from..].find(suffix) {
        let match_start = search_from + rel_idx;
        let prefix = text[..match_start].trim_end();
        let digits_start = prefix
            .rfind(|c: char| !c.is_ascii_digit())
            .map(|idx| idx + 1)
            .unwrap_or(0);
        let token = &prefix[digits_start..];
        if !token.is_empty() {
            if let Ok(val) = token.parse::<u32>() {
                best = Some(best.map_or(val, |prev| prev.max(val)));
            }
        }
        search_from = match_start + suffix.len();
    }

    best
}

#[derive(Debug)]
struct PtxModuleInner {
    raw: sys::CUmodule,
    jit_stats: JitStats,
    ctx: Arc<CudaContext>,
}

// SAFETY: CUmodule handles are safe to share across threads when the owning context is bound.
unsafe impl Send for PtxModuleInner {}
unsafe impl Sync for PtxModuleInner {}

impl Drop for PtxModuleInner {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.ctx.bind_to_thread();
            unsafe {
                let _ = sys::cuModuleUnload(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

/// A compiled PTX module loaded into a CUDA context via `cuModuleLoadDataEx`.
#[derive(Debug, Clone)]
pub struct PtxModule {
    inner: Arc<PtxModuleInner>,
}

impl PtxModule {
    /// Loads and JIT-compiles a raw PTX string via `cuModuleLoadDataEx` with verbose logging.
    ///
    /// Pass `max_registers: Some(n)` to cap registers per thread via `CU_JIT_MAX_REGISTERS`.
    pub fn load(ctx: &DeviceContext, ptx: &str, max_registers: Option<u32>) -> Result<Self> {
        let cuda_ctx = ctx.cuda_context();
        cuda_ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;

        let ptx_cstr = CString::new(ptx)?;

        let mut info_buf = vec![0u8; JIT_INFO_LOG_CAPACITY];
        let mut error_buf = vec![0u8; JIT_ERROR_LOG_CAPACITY];

        let mut options: Vec<sys::CUjit_option> = Vec::with_capacity(6);
        let mut option_values: Vec<*mut c_void> = Vec::with_capacity(6);

        use sys::CUjit_option_enum as Opt;

        options.push(Opt::CU_JIT_INFO_LOG_BUFFER);
        option_values.push(info_buf.as_mut_ptr() as *mut c_void);

        let info_size_idx = options.len();
        options.push(Opt::CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES);
        option_values.push(std::ptr::without_provenance_mut(info_buf.len()));

        options.push(Opt::CU_JIT_ERROR_LOG_BUFFER);
        option_values.push(error_buf.as_mut_ptr() as *mut c_void);

        let error_size_idx = options.len();
        options.push(Opt::CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES);
        option_values.push(std::ptr::without_provenance_mut(error_buf.len()));

        options.push(Opt::CU_JIT_LOG_VERBOSE);
        option_values.push(std::ptr::without_provenance_mut(1));

        if let Some(max_regs) = max_registers {
            options.push(Opt::CU_JIT_MAX_REGISTERS);
            option_values.push(std::ptr::without_provenance_mut(max_regs as usize));
        }

        let _jit_guard = PTX_JIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        let mut raw_mod: sys::CUmodule = std::ptr::null_mut();
        let res = unsafe {
            sys::cuModuleLoadDataEx(
                &mut raw_mod,
                ptx_cstr.as_ptr() as *const c_void,
                options.len() as u32,
                options.as_mut_ptr(),
                option_values.as_mut_ptr(),
            )
        };

        let info_reported = option_values[info_size_idx] as usize;
        let error_reported = option_values[error_size_idx] as usize;
        let mut info_log = extract_c_log(&info_buf, info_reported);
        let error_log = extract_c_log(&error_buf, error_reported);

        if res != sys::CUresult::CUDA_SUCCESS {
            return Err(RuntimeError::PtxJitFailed {
                code: res,
                error_log,
                info_log,
            });
        }

        // When the NVIDIA driver satisfies `cuModuleLoadDataEx` from its on-disk ComputeCache,
        // it skips invoking `ptxas` and leaves `CU_JIT_INFO_LOG_BUFFER` empty. Query the driver's
        // JIT linker (`cuLinkCreate_v2` + `cuLinkAddData_v2`) so `JitStats` (register count,
        // spill bytes, smem/cmem usage) are always reliably populated across repeated runs.
        if info_log.is_empty() {
            if let Some(linker_log) = collect_verbose_jit_log_via_linker(&ptx_cstr, max_registers) {
                info_log = linker_log;
            }
        }
        drop(_jit_guard);

        let jit_stats = JitStats::parse(info_log);

        Ok(Self {
            inner: Arc::new(PtxModuleInner {
                raw: raw_mod,
                jit_stats,
                ctx: cuda_ctx,
            }),
        })
    }

    /// Returns parsed JIT compilation statistics and the raw driver verbose log.
    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        &self.inner.jit_stats
    }

    /// Looks up a kernel entry function by name (`cuModuleGetFunction`).
    pub fn kernel(&self, name: &str) -> Result<PtxKernel> {
        self.inner
            .ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;

        let name_cstr = CString::new(name)?;
        let mut func: sys::CUfunction = std::ptr::null_mut();
        unsafe {
            check_cu(
                "cuModuleGetFunction",
                sys::cuModuleGetFunction(&mut func, self.inner.raw, name_cstr.as_ptr()),
            )?;
        }

        Ok(PtxKernel {
            func,
            name: name.to_string(),
            module: Arc::clone(&self.inner),
        })
    }

    /// Raw CUDA driver module handle.
    #[inline]
    pub fn raw(&self) -> sys::CUmodule {
        self.inner.raw
    }
}

/// A handle to a compiled PTX kernel entry point (`CUfunction`), keeping its parent module alive.
#[derive(Debug, Clone)]
pub struct PtxKernel {
    func: sys::CUfunction,
    name: String,
    module: Arc<PtxModuleInner>,
}

// SAFETY: CUfunction is tied to its CUmodule/CUcontext and safe to share when context is bound.
unsafe impl Send for PtxKernel {}
unsafe impl Sync for PtxKernel {}

impl PtxKernel {
    /// Entry-point function name.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Raw CUDA driver function handle.
    #[inline]
    pub fn raw(&self) -> sys::CUfunction {
        self.func
    }

    /// Parsed JIT statistics of the owning module.
    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        &self.module.jit_stats
    }

    /// Queries a `CUfunction_attribute` via `cuFuncGetAttribute`.
    pub fn attribute(&self, attrib: sys::CUfunction_attribute) -> Result<i32> {
        self.module
            .ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;
        let mut val: i32 = 0;
        unsafe {
            check_cu(
                "cuFuncGetAttribute",
                sys::cuFuncGetAttribute(&mut val, attrib, self.func),
            )?;
        }
        Ok(val)
    }

    /// Number of registers used by each thread of this kernel (reported by `cuFuncGetAttribute`).
    pub fn num_regs(&self) -> Result<i32> {
        self.attribute(sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_NUM_REGS)
    }

    /// Static shared memory bytes required per block (`cuFuncGetAttribute`).
    pub fn static_shared_mem_bytes(&self) -> Result<i32> {
        self.attribute(sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)
    }

    /// Local memory bytes per thread (`cuFuncGetAttribute`).
    pub fn local_mem_bytes(&self) -> Result<i32> {
        self.attribute(sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)
    }

    /// Maximum threads per block allowed for this kernel (`cuFuncGetAttribute`).
    pub fn max_threads_per_block(&self) -> Result<i32> {
        self.attribute(sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
    }

    /// Launches this kernel asynchronously on `stream` via `cuLaunchKernel`.
    ///
    /// # Safety
    /// - Every entry in `args` must point to a valid parameter matching the PTX `.param` signature
    ///   for the duration of the driver call.
    /// - Any device pointers passed inside `args` must remain valid until `stream` completes
    ///   execution of this kernel.
    pub unsafe fn launch(
        &self,
        stream: &GpuStream,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        args: &mut [*mut c_void],
    ) -> Result<()> {
        ensure_same_context(&self.module.ctx, stream.context(), "PtxKernel::launch")?;

        if grid.contains(&0) || block.contains(&0) {
            return Err(RuntimeError::InvalidStreamOp(format!(
                "PtxKernel::launch({}): grid {:?} and block {:?} dimensions must all be non-zero",
                self.name, grid, block
            )));
        }

        self.module
            .ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;

        let params_ptr = if args.is_empty() {
            std::ptr::null_mut()
        } else {
            args.as_mut_ptr()
        };

        check_cu(
            "cuLaunchKernel",
            sys::cuLaunchKernel(
                self.func,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_mem_bytes,
                stream.raw(),
                params_ptr,
                std::ptr::null_mut(),
            ),
        )
    }
}

fn extract_c_log(buf: &[u8], reported_len: usize) -> String {
    let limit = if reported_len > 0 && reported_len <= buf.len() {
        reported_len
    } else {
        buf.len()
    };
    let slice = &buf[..limit];
    let nul_pos = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..nul_pos]).into_owned()
}

/// Runs the CUDA driver's PTX JIT compiler via `cuLinkCreate_v2` + `cuLinkAddData_v2` to obtain
/// verbose `ptxas info` statistics when `cuModuleLoadDataEx` hit the on-disk ComputeCache.
fn collect_verbose_jit_log_via_linker(ptx_cstr: &CString, max_registers: Option<u32>) -> Option<String> {
    use sys::CUjit_option_enum as Opt;

    let mut info_buf = vec![0u8; JIT_INFO_LOG_CAPACITY];
    let mut error_buf = vec![0u8; JIT_ERROR_LOG_CAPACITY];

    let mut options: Vec<sys::CUjit_option> = Vec::with_capacity(6);
    let mut option_values: Vec<*mut c_void> = Vec::with_capacity(6);

    options.push(Opt::CU_JIT_INFO_LOG_BUFFER);
    option_values.push(info_buf.as_mut_ptr() as *mut c_void);

    let info_size_idx = options.len();
    options.push(Opt::CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES);
    option_values.push(std::ptr::without_provenance_mut(info_buf.len()));

    options.push(Opt::CU_JIT_ERROR_LOG_BUFFER);
    option_values.push(error_buf.as_mut_ptr() as *mut c_void);

    options.push(Opt::CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES);
    option_values.push(std::ptr::without_provenance_mut(error_buf.len()));

    options.push(Opt::CU_JIT_LOG_VERBOSE);
    option_values.push(std::ptr::without_provenance_mut(1));

    if let Some(max_regs) = max_registers {
        options.push(Opt::CU_JIT_MAX_REGISTERS);
        option_values.push(std::ptr::without_provenance_mut(max_regs as usize));
    }

    let mut state: sys::CUlinkState = std::ptr::null_mut();
    let create_res = unsafe {
        sys::cuLinkCreate_v2(
            options.len() as u32,
            options.as_mut_ptr(),
            option_values.as_mut_ptr(),
            &mut state,
        )
    };
    if create_res != sys::CUresult::CUDA_SUCCESS || state.is_null() {
        return None;
    }

    let unit_name = c"xla_module.ptx";
    let ptx_bytes = ptx_cstr.as_bytes_with_nul();
    let add_res = unsafe {
        sys::cuLinkAddData_v2(
            state,
            sys::CUjitInputType_enum::CU_JIT_INPUT_PTX,
            ptx_bytes.as_ptr() as *mut c_void,
            ptx_bytes.len(),
            unit_name.as_ptr(),
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };

    let mut cubin_out: *mut c_void = std::ptr::null_mut();
    let mut cubin_size: usize = 0;
    if add_res == sys::CUresult::CUDA_SUCCESS {
        let _ = unsafe { sys::cuLinkComplete(state, &mut cubin_out, &mut cubin_size) };
    }

    let _ = unsafe { sys::cuLinkDestroy(state) };

    if add_res != sys::CUresult::CUDA_SUCCESS {
        return None;
    }

    let info_reported = option_values[info_size_idx] as usize;
    let log = extract_c_log(&info_buf, info_reported);
    if log.is_empty() {
        None
    } else {
        Some(log)
    }
}
