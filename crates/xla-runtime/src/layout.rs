//! Static 3-region VRAM arena partitioning for zero-allocation training and inference.
//!
//! Partitions a single upfront [`VramArena`] into three strictly disjoint, alignment-verified
//! contiguous regions:
//! 1. **Weights & Optimizer** ([`RegionKind::WeightsAndOptimizer`]): persistent model weights,
//!    F32 weight gradient accumulators, and optimizer state (`m`, `v`, master weights).
//! 2. **Saved Activations** ([`RegionKind::SavedActivations`]): `num_slots` equally strided,
//!    aligned activation slots (`slot_stride_bytes` each) for pipeline microbatch isolation
//!    (e.g., 1F1B / Zero-Bubble scheduling).
//! 3. **Transient Scratchpad** ([`RegionKind::TransientScratchpad`]): statically interval-packed
//!    ephemeral scratchpad reused across forward, `dX`, and `dW` graphs.

use crate::arena::{BufferSlice, VramArena, DEFAULT_ALIGN};
use crate::context::DeviceContext;
use crate::error::{Result, RuntimeError};

/// Logical category of a region inside a [`ThreeRegionArena`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum RegionKind {
    /// Persistent model parameters, weight gradient accumulators, and optimizer states.
    WeightsAndOptimizer,
    /// Multi-slot saved activations and Zero-Bubble bridge gradients (`num_slots` microbatches).
    SavedActivations,
    /// Ephemeral statically-packed scratchpad reused across execution graphs.
    TransientScratchpad,
}

/// Specification for partitioning a [`VramArena`] into 3 aligned disjoint regions.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ThreeRegionSpec {
    /// Byte size of the persistent Weights & Optimizer region (rounded up to `align`).
    pub weights_bytes: usize,
    /// Byte size of a single saved activation microbatch slot (rounded up to `align`).
    pub slot_bytes: usize,
    /// Number of independent saved activation slots (must be `>= 1`).
    pub num_slots: usize,
    /// Byte size of the transient scratchpad region (rounded up to `align`).
    pub transient_bytes: usize,
    /// Byte alignment for all regions and slot boundaries (must be a non-zero power of two).
    pub align: usize,
}

impl ThreeRegionSpec {
    /// Creates a new [`ThreeRegionSpec`] with default 256-byte alignment ([`DEFAULT_ALIGN`]).
    #[inline]
    pub const fn new(
        weights_bytes: usize,
        slot_bytes: usize,
        num_slots: usize,
        transient_bytes: usize,
    ) -> Self {
        Self {
            weights_bytes,
            slot_bytes,
            num_slots,
            transient_bytes,
            align: DEFAULT_ALIGN,
        }
    }

    /// Overrides the byte alignment requirement.
    #[inline]
    pub const fn with_align(mut self, align: usize) -> Self {
        self.align = align;
        self
    }

    /// Validates alignment, slot count (`num_slots >= 1`), and checks that total size does not overflow.
    pub fn validate(&self) -> Result<()> {
        if self.align == 0 || !self.align.is_power_of_two() {
            return Err(RuntimeError::InvalidAlignment { align: self.align });
        }
        if self.num_slots == 0 {
            return Err(RuntimeError::OutOfBounds {
                offset: 0,
                len: 1,
                capacity: 0,
            });
        }
        let _ = self.total_bytes()?;
        Ok(())
    }

    /// Computes the exact total aligned VRAM size in bytes required across all three regions.
    pub fn total_bytes(&self) -> Result<usize> {
        if self.align == 0 || !self.align.is_power_of_two() {
            return Err(RuntimeError::InvalidAlignment { align: self.align });
        }
        if self.num_slots == 0 {
            return Err(RuntimeError::OutOfBounds {
                offset: 0,
                len: 1,
                capacity: 0,
            });
        }
        let aligned_weights = checked_align_up(self.weights_bytes, self.align).ok_or(
            RuntimeError::ArenaOverflow {
                requested: self.weights_bytes,
                align: self.align,
                offset: 0,
                capacity: usize::MAX,
            },
        )?;
        let slot_stride = checked_align_up(self.slot_bytes, self.align).ok_or(
            RuntimeError::ArenaOverflow {
                requested: self.slot_bytes,
                align: self.align,
                offset: aligned_weights,
                capacity: usize::MAX,
            },
        )?;
        let saved_total = slot_stride
            .checked_mul(self.num_slots)
            .ok_or(RuntimeError::ArenaOverflow {
                requested: slot_stride,
                align: self.align,
                offset: aligned_weights,
                capacity: usize::MAX,
            })?;
        let aligned_transient = checked_align_up(self.transient_bytes, self.align).ok_or(
            RuntimeError::ArenaOverflow {
                requested: self.transient_bytes,
                align: self.align,
                offset: aligned_weights.saturating_add(saved_total),
                capacity: usize::MAX,
            },
        )?;
        aligned_weights
            .checked_add(saved_total)
            .and_then(|v| v.checked_add(aligned_transient))
            .ok_or(RuntimeError::ArenaOverflow {
                requested: aligned_transient,
                align: self.align,
                offset: aligned_weights.saturating_add(saved_total),
                capacity: usize::MAX,
            })
    }
}

/// Verified disjoint byte-range layout of the 3 static regions inside a [`VramArena`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RegionLayout {
    pub weights: BufferSlice,
    pub saved_activations: BufferSlice,
    pub slot_stride_bytes: usize,
    pub num_slots: usize,
    pub transient: BufferSlice,
    pub align: usize,
    pub total_bytes: usize,
}

impl RegionLayout {
    /// Partitions `arena` into three aligned, disjoint regions matching `spec` and verifies
    /// strict non-overlap against `arena.capacity()`.
    pub fn partition(arena: &mut VramArena, spec: &ThreeRegionSpec) -> Result<Self> {
        spec.validate()?;

        let aligned_weights = checked_align_up(spec.weights_bytes, spec.align).ok_or(
            RuntimeError::ArenaOverflow {
                requested: spec.weights_bytes,
                align: spec.align,
                offset: arena.used(),
                capacity: arena.capacity(),
            },
        )?;
        let slot_stride_bytes = checked_align_up(spec.slot_bytes, spec.align).ok_or(
            RuntimeError::ArenaOverflow {
                requested: spec.slot_bytes,
                align: spec.align,
                offset: arena.used(),
                capacity: arena.capacity(),
            },
        )?;
        let saved_total =
            slot_stride_bytes
                .checked_mul(spec.num_slots)
                .ok_or(RuntimeError::ArenaOverflow {
                    requested: slot_stride_bytes,
                    align: spec.align,
                    offset: arena.used(),
                    capacity: arena.capacity(),
                })?;
        let aligned_transient = checked_align_up(spec.transient_bytes, spec.align).ok_or(
            RuntimeError::ArenaOverflow {
                requested: spec.transient_bytes,
                align: spec.align,
                offset: arena.used(),
                capacity: arena.capacity(),
            },
        )?;
        let total_bytes = spec.total_bytes()?;

        let weights = arena.alloc(aligned_weights, spec.align)?;
        let saved_activations = arena.alloc(saved_total, spec.align)?;
        let transient = arena.alloc(aligned_transient, spec.align)?;

        let layout = Self {
            weights,
            saved_activations,
            slot_stride_bytes,
            num_slots: spec.num_slots,
            transient,
            align: spec.align,
            total_bytes,
        };
        layout.verify_disjoint(arena.capacity())?;
        Ok(layout)
    }

    /// Returns the [`BufferSlice`] for a given [`RegionKind`].
    #[inline]
    pub const fn region(&self, kind: RegionKind) -> BufferSlice {
        match kind {
            RegionKind::WeightsAndOptimizer => self.weights,
            RegionKind::SavedActivations => self.saved_activations,
            RegionKind::TransientScratchpad => self.transient,
        }
    }

    /// `O(1)` lookup of saved activation slot `slot_idx` (`0..self.num_slots`).
    pub fn slot(&self, slot_idx: usize) -> Result<BufferSlice> {
        if slot_idx >= self.num_slots {
            return Err(RuntimeError::OutOfBounds {
                offset: slot_idx,
                len: 1,
                capacity: self.num_slots,
            });
        }
        let rel_offset =
            slot_idx
                .checked_mul(self.slot_stride_bytes)
                .ok_or(RuntimeError::OutOfBounds {
                    offset: slot_idx,
                    len: self.slot_stride_bytes,
                    capacity: self.saved_activations.len,
                })?;
        self.saved_activations
            .subslice(rel_offset, self.slot_stride_bytes)
    }

    /// Bounds-checked sub-slice inside the Weights & Optimizer region.
    #[inline]
    pub fn weight_subslice(&self, rel_offset: usize, len: usize) -> Result<BufferSlice> {
        self.weights.subslice(rel_offset, len)
    }

    /// Bounds-checked sub-slice inside saved activation slot `slot_idx`.
    #[inline]
    pub fn slot_subslice(
        &self,
        slot_idx: usize,
        rel_offset: usize,
        len: usize,
    ) -> Result<BufferSlice> {
        self.slot(slot_idx)?.subslice(rel_offset, len)
    }

    /// Bounds-checked sub-slice inside the Transient Scratchpad region.
    #[inline]
    pub fn transient_subslice(&self, rel_offset: usize, len: usize) -> Result<BufferSlice> {
        self.transient.subslice(rel_offset, len)
    }

    /// Verifies alignment, capacity bounds, slot stride geometry, and strict pairwise
    /// non-overlap between `weights`, every activation slot `0..num_slots`, and `transient`.
    pub fn verify_disjoint(&self, arena_capacity: usize) -> Result<()> {
        if self.align == 0 || !self.align.is_power_of_two() {
            return Err(RuntimeError::InvalidAlignment { align: self.align });
        }
        if self.num_slots == 0 {
            return Err(RuntimeError::OutOfBounds {
                offset: 0,
                len: 1,
                capacity: 0,
            });
        }
        if !self.slot_stride_bytes.is_multiple_of(self.align) {
            return Err(RuntimeError::InvalidAlignment { align: self.align });
        }

        let expected_saved_len =
            self.slot_stride_bytes
                .checked_mul(self.num_slots)
                .ok_or(RuntimeError::OutOfBounds {
                    offset: self.saved_activations.offset,
                    len: self.saved_activations.len,
                    capacity: arena_capacity,
                })?;
        if self.saved_activations.len != expected_saved_len {
            return Err(RuntimeError::SizeMismatch {
                expected: expected_saved_len,
                actual: self.saved_activations.len,
            });
        }

        // Verify alignment and capacity bounds of all three top-level regions.
        let top_regions = [self.weights, self.saved_activations, self.transient];
        for r in top_regions {
            if !r.offset.is_multiple_of(self.align) {
                return Err(RuntimeError::InvalidAlignment { align: self.align });
            }
            let end = r.offset.checked_add(r.len).ok_or(RuntimeError::OutOfBounds {
                offset: r.offset,
                len: r.len,
                capacity: arena_capacity,
            })?;
            if end > arena_capacity {
                return Err(RuntimeError::OutOfBounds {
                    offset: r.offset,
                    len: r.len,
                    capacity: arena_capacity,
                });
            }
        }

        // Verify pairwise non-overlap of the three top-level regions.
        for i in 0..top_regions.len() {
            for j in (i + 1)..top_regions.len() {
                check_non_overlapping(top_regions[i], top_regions[j])?;
            }
        }

        // Collect all slots plus weights & transient and verify every slot's alignment,
        // containment in `saved_activations`, capacity bounds, and strict pairwise non-overlap.
        let mut all_slices = Vec::with_capacity(self.num_slots + 2);
        all_slices.push(self.weights);
        for s_idx in 0..self.num_slots {
            let slot = self.slot(s_idx)?;
            if !slot.offset.is_multiple_of(self.align) {
                return Err(RuntimeError::InvalidAlignment { align: self.align });
            }
            let slot_end = slot
                .offset
                .checked_add(slot.len)
                .ok_or(RuntimeError::OutOfBounds {
                    offset: slot.offset,
                    len: slot.len,
                    capacity: arena_capacity,
                })?;
            if slot.offset < self.saved_activations.offset
                || slot_end > self.saved_activations.end()
                || slot_end > arena_capacity
            {
                return Err(RuntimeError::OutOfBounds {
                    offset: slot.offset,
                    len: slot.len,
                    capacity: arena_capacity,
                });
            }
            all_slices.push(slot);
        }
        all_slices.push(self.transient);

        for i in 0..all_slices.len() {
            for j in (i + 1)..all_slices.len() {
                check_non_overlapping(all_slices[i], all_slices[j])?;
            }
        }

        Ok(())
    }
}

/// Single upfront [`VramArena`] paired with its verified static 3-region [`RegionLayout`].
#[derive(Debug)]
pub struct ThreeRegionArena {
    arena: VramArena,
    layout: RegionLayout,
}

impl ThreeRegionArena {
    /// Allocates a single upfront [`VramArena`] of exact `spec.total_bytes()` and partitions it
    /// into the 3 static regions.
    pub fn new(ctx: &DeviceContext, spec: ThreeRegionSpec) -> Result<Self> {
        spec.validate()?;
        let total = spec.total_bytes()?;
        let mut arena = VramArena::new(ctx, total)?;
        let layout = RegionLayout::partition(&mut arena, &spec)?;
        Ok(Self { arena, layout })
    }

    /// Underlying pre-allocated [`VramArena`].
    #[inline]
    pub fn arena(&self) -> &VramArena {
        &self.arena
    }

    /// Verified 3-region [`RegionLayout`].
    #[inline]
    pub fn layout(&self) -> &RegionLayout {
        &self.layout
    }

    /// Slice covering the persistent Weights & Optimizer region.
    #[inline]
    pub fn weights_region(&self) -> BufferSlice {
        self.layout.weights
    }

    /// Slice covering all `num_slots` saved activation slots.
    #[inline]
    pub fn saved_region(&self) -> BufferSlice {
        self.layout.saved_activations
    }

    /// Slice covering the reusable Transient Scratchpad region.
    #[inline]
    pub fn transient_region(&self) -> BufferSlice {
        self.layout.transient
    }

    /// Slice covering the requested [`RegionKind`].
    #[inline]
    pub fn region(&self, kind: RegionKind) -> BufferSlice {
        self.layout.region(kind)
    }

    /// `O(1)` lookup of saved activation slot `slot_idx`.
    #[inline]
    pub fn slot(&self, slot_idx: usize) -> Result<BufferSlice> {
        self.layout.slot(slot_idx)
    }

    /// Number of saved activation slots.
    #[inline]
    pub fn num_slots(&self) -> usize {
        self.layout.num_slots
    }

    /// Byte stride of each saved activation slot.
    #[inline]
    pub fn slot_stride_bytes(&self) -> usize {
        self.layout.slot_stride_bytes
    }

    /// Total planned bytes across all 3 regions.
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.layout.total_bytes
    }
}

#[inline]
fn checked_align_up(value: usize, align: usize) -> Option<usize> {
    debug_assert!(align > 0 && align.is_power_of_two());
    let mask = align - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

#[inline]
fn check_non_overlapping(a: BufferSlice, b: BufferSlice) -> Result<()> {
    if a.len == 0 || b.len == 0 {
        return Ok(());
    }
    if a.offset < b.end() && b.offset < a.end() {
        return Err(RuntimeError::OverlappingCopy {
            dst_offset: a.offset,
            src_offset: b.offset,
            len: a.len.min(b.len),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_region_spec_validation_and_totals() {
        let spec = ThreeRegionSpec::new(100, 300, 4, 50);
        assert_eq!(spec.align, DEFAULT_ALIGN);
        spec.validate().unwrap();
        // weights=256, slot_stride=512 * 4 = 2048, transient=256 => 2560
        assert_eq!(spec.total_bytes().unwrap(), 256 + 2048 + 256);

        // Invalid alignment
        assert!(matches!(
            ThreeRegionSpec::new(16, 16, 1, 16).with_align(0).validate(),
            Err(RuntimeError::InvalidAlignment { align: 0 })
        ));
        assert!(matches!(
            ThreeRegionSpec::new(16, 16, 1, 16).with_align(24).validate(),
            Err(RuntimeError::InvalidAlignment { align: 24 })
        ));

        // num_slots == 0 rejected
        assert!(matches!(
            ThreeRegionSpec::new(16, 16, 0, 16).validate(),
            Err(RuntimeError::OutOfBounds { .. })
        ));
    }

    #[test]
    fn region_layout_verify_disjoint_detects_overlap_and_oob() {
        // Valid manual layout
        let valid = RegionLayout {
            weights: BufferSlice::new(0, 256),
            saved_activations: BufferSlice::new(256, 1024),
            slot_stride_bytes: 512,
            num_slots: 2,
            transient: BufferSlice::new(1280, 512),
            align: 256,
            total_bytes: 1792,
        };
        valid.verify_disjoint(1792).unwrap();
        assert_eq!(valid.slot(0).unwrap(), BufferSlice::new(256, 512));
        assert_eq!(valid.slot(1).unwrap(), BufferSlice::new(768, 512));
        assert!(matches!(
            valid.slot(2),
            Err(RuntimeError::OutOfBounds {
                offset: 2,
                len: 1,
                capacity: 2
            })
        ));
        assert_eq!(
            valid.weight_subslice(16, 64).unwrap(),
            BufferSlice::new(16, 64)
        );
        assert_eq!(
            valid.slot_subslice(1, 32, 128).unwrap(),
            BufferSlice::new(800, 128)
        );
        assert_eq!(
            valid.transient_subslice(0, 512).unwrap(),
            BufferSlice::new(1280, 512)
        );
        assert!(matches!(
            valid.transient_subslice(256, 512),
            Err(RuntimeError::OutOfBounds { .. })
        ));

        // Exceeds capacity
        assert!(matches!(
            valid.verify_disjoint(1536),
            Err(RuntimeError::OutOfBounds { .. })
        ));

        // Overlapping weights and saved_activations
        let overlapping = RegionLayout {
            saved_activations: BufferSlice::new(0, 1024),
            ..valid
        };
        assert!(matches!(
            overlapping.verify_disjoint(2048),
            Err(RuntimeError::OverlappingCopy { .. })
        ));

        // Misaligned transient
        let misaligned = RegionLayout {
            transient: BufferSlice::new(1280 + 64, 256),
            ..valid
        };
        assert!(matches!(
            misaligned.verify_disjoint(2048),
            Err(RuntimeError::InvalidAlignment { align: 256 })
        ));
    }

    #[test]
    fn three_region_arena_single_and_eight_slots_gpu() {
        let ctx = DeviceContext::new(0).expect("CUDA init");

        // num_slots = 1
        let spec1 = ThreeRegionSpec::new(1000, 700, 1, 4096);
        let arena1 = ThreeRegionArena::new(&ctx, spec1).expect("ThreeRegionArena 1 slot");
        assert_eq!(arena1.num_slots(), 1);
        assert_eq!(arena1.slot_stride_bytes(), 768);
        assert_eq!(arena1.total_bytes(), 1024 + 768 + 4096);
        assert_eq!(arena1.arena().capacity(), arena1.total_bytes());
        assert_eq!(arena1.weights_region(), BufferSlice::new(0, 1024));
        assert_eq!(arena1.saved_region(), BufferSlice::new(1024, 768));
        assert_eq!(arena1.slot(0).unwrap(), BufferSlice::new(1024, 768));
        assert!(matches!(
            arena1.slot(1),
            Err(RuntimeError::OutOfBounds { .. })
        ));
        assert_eq!(arena1.transient_region(), BufferSlice::new(1792, 4096));
        arena1
            .layout()
            .verify_disjoint(arena1.arena().capacity())
            .unwrap();

        // num_slots = 8
        let spec8 = ThreeRegionSpec::new(500, 300, 8, 2000);
        let arena8 = ThreeRegionArena::new(&ctx, spec8).expect("ThreeRegionArena 8 slots");
        assert_eq!(arena8.num_slots(), 8);
        assert_eq!(arena8.slot_stride_bytes(), 512);
        assert_eq!(arena8.weights_region(), BufferSlice::new(0, 512));
        assert_eq!(arena8.saved_region(), BufferSlice::new(512, 8 * 512));
        assert_eq!(
            arena8.transient_region(),
            BufferSlice::new(512 + 8 * 512, 2048)
        );
        for s in 0..8 {
            let sl = arena8.slot(s).unwrap();
            assert_eq!(sl.offset, 512 + s * 512);
            assert_eq!(sl.len, 512);
            assert_eq!(sl.offset % DEFAULT_ALIGN, 0);
            let sub = arena8.layout().slot_subslice(s, 64, 128).unwrap();
            assert_eq!(sub, BufferSlice::new(sl.offset + 64, 128));
        }
        assert!(matches!(
            arena8.slot(8),
            Err(RuntimeError::OutOfBounds { .. })
        ));
        arena8
            .layout()
            .verify_disjoint(arena8.arena().capacity())
            .unwrap();
    }
}
