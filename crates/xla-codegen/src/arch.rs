//! Target GPU architectures (`sm_61` Pascal / `sm_52` Maxwell) and theoretical occupancy math.

use xla_runtime::{DeviceProps, JitStats};

/// Supported NVIDIA PTX target architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetArch {
    /// NVIDIA Pascal (GTX 1080 / GP104, `sm_61`).
    Sm61,
    /// NVIDIA Maxwell (GTX 980 / Titan X / GM20x, `sm_52`).
    Sm52,
}

impl TargetArch {
    /// PTX `.target` directive string (`"sm_61"` or `"sm_52"`).
    #[inline]
    pub const fn ptx_target(self) -> &'static str {
        match self {
            TargetArch::Sm61 => "sm_61",
            TargetArch::Sm52 => "sm_52",
        }
    }

    /// Selects the closest supported target architecture from queried [`DeviceProps`].
    #[inline]
    pub fn from_device_props(props: &DeviceProps) -> Self {
        match props.sm_version() {
            (5, _) => TargetArch::Sm52,
            _ => TargetArch::Sm61,
        }
    }

    /// Maximum static + dynamic shared memory per block in bytes (48 KB on both sm_52 and sm_61).
    #[inline]
    pub const fn max_smem_per_block(self) -> u32 {
        48 * 1024
    }

    /// Maximum shared memory per SM in bytes (96 KB on both sm_52 and sm_61).
    #[inline]
    pub const fn max_smem_per_sm(self) -> u32 {
        96 * 1024
    }

    /// Maximum active warps per SM (64 warps = 2048 threads on both sm_52 and sm_61).
    #[inline]
    pub const fn max_warps_per_sm(self) -> u32 {
        64
    }

    /// Maximum active thread blocks per SM (32 on both sm_52 and sm_61).
    #[inline]
    pub const fn max_blocks_per_sm(self) -> u32 {
        32
    }

    /// Total 32-bit registers per SM (65,536 on both sm_52 and sm_61).
    #[inline]
    pub const fn max_regs_per_sm(self) -> u32 {
        65_536
    }

    /// Number of warp schedulers / register file partitions per SM (4 on sm_52 and sm_61).
    #[inline]
    pub const fn warp_schedulers_per_sm(self) -> u32 {
        4
    }
}

impl std::fmt::Display for TargetArch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.ptx_target())
    }
}

/// Theoretical SM occupancy breakdown for a compiled kernel on `sm_52` / `sm_61`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OccupancyInfo {
    pub active_blocks_per_sm: u32,
    pub active_warps_per_sm: u32,
    pub max_warps_per_sm: u32,
    /// Occupancy fraction in `0.0..=1.0`.
    pub occupancy: f64,
    pub blocks_by_threads: u32,
    pub blocks_by_regs: u32,
    pub blocks_by_smem: u32,
}

impl OccupancyInfo {
    /// Theoretical occupancy as a percentage (`0.0..=100.0`).
    #[inline]
    pub fn percent(&self) -> f64 {
        self.occupancy * 100.0
    }
}

/// Computes theoretical SM occupancy on `sm_52` or `sm_61` given block size, register count,
/// and total per-block shared memory bytes.
///
/// Uses the exact Maxwell/Pascal register allocation granularity (256 registers per warp,
/// partitioned across 4 warp schedulers per SM) and 256-byte shared memory granularity.
pub fn compute_occupancy(
    arch: TargetArch,
    threads_per_block: u32,
    regs_per_thread: u32,
    smem_bytes_per_block: u32,
) -> OccupancyInfo {
    let warps_per_block = threads_per_block.div_ceil(32).max(1);
    let max_warps = arch.max_warps_per_sm();
    let max_blocks = arch.max_blocks_per_sm();

    let blocks_by_threads = max_warps / warps_per_block;

    let blocks_by_regs = if regs_per_thread == 0 {
        max_blocks
    } else {
        // Maxwell/Pascal: register allocation granularity is 256 regs per warp across 4 schedulers.
        let regs_per_warp = (regs_per_thread * 32).div_ceil(256) * 256;
        let regs_per_sched = arch.max_regs_per_sm() / arch.warp_schedulers_per_sm();
        let warps_per_sched = regs_per_sched / regs_per_warp;
        let total_warps_by_regs = warps_per_sched * arch.warp_schedulers_per_sm();
        total_warps_by_regs / warps_per_block
    };

    let blocks_by_smem = if smem_bytes_per_block == 0 {
        max_blocks
    } else {
        let alloc_smem = smem_bytes_per_block.div_ceil(256) * 256;
        arch.max_smem_per_sm() / alloc_smem
    };

    let active_blocks_per_sm = max_blocks
        .min(blocks_by_threads)
        .min(blocks_by_regs)
        .min(blocks_by_smem);
    let active_warps_per_sm = active_blocks_per_sm * warps_per_block;
    let occupancy = f64::from(active_warps_per_sm) / f64::from(max_warps);

    OccupancyInfo {
        active_blocks_per_sm,
        active_warps_per_sm,
        max_warps_per_sm: max_warps,
        occupancy,
        blocks_by_threads,
        blocks_by_regs,
        blocks_by_smem,
    }
}

/// Convenience helper computing theoretical occupancy directly from [`JitStats`].
pub fn occupancy_from_jit_stats(
    arch: TargetArch,
    threads_per_block: u32,
    stats: &JitStats,
    fallback_smem_bytes: u32,
) -> Option<OccupancyInfo> {
    let regs = stats.registers?;
    let smem = stats.smem_bytes.unwrap_or(fallback_smem_bytes);
    Some(compute_occupancy(arch, threads_per_block, regs, smem))
}
