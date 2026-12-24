//! Pure-Rust IEEE 754 binary16 (`f16`) <-> binary32 (`f32`) conversion.
//!
//! Handles normal numbers, subnormals, round-to-nearest-ties-to-even,
//! signed zeros, signed infinities, and quiet NaNs.

/// Convert an `f32` to IEEE 754 `f16` bits (`u16`) using round-to-nearest-ties-to-even.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    // Inf or NaN
    if exp == 0xFF {
        if frac == 0 {
            return sign | 0x7C00;
        }
        // Preserve quiet NaN payload, force quiet bit (0x0200) so mantissa is non-zero.
        let payload = (frac >> 13) as u16;
        return sign | 0x7E00 | payload;
    }

    let unbiased = exp - 127;

    // Overflow to signed Inf
    if unbiased > 15 {
        return sign | 0x7C00;
    }

    // Normal in f16 (exponent in -14..=15)
    if unbiased >= -14 {
        let mut h_exp = (unbiased + 15) as u32;
        let mant = frac >> 13;
        let rem = frac & 0x1FFF;
        let round_up = rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0);
        let mut h_mant = mant + u32::from(round_up);
        if h_mant == 0x400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7C00;
            }
        }
        return sign | ((h_exp as u16) << 10) | (h_mant as u16);
    }

    // Subnormal in f16 (unbiased in -25..=-15).
    // Note: unbiased == -25 can round up to 0x0001 (2^-24) if frac > 0.
    if unbiased >= -25 {
        let sig = frac | 0x0080_0000;
        let shift = (-1 - unbiased) as u32; // in 14..=24
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let mant = sig >> shift;
        let rem = sig & mask;
        let round_up = rem > half || (rem == half && (mant & 1) != 0);
        let h_mant = mant + u32::from(round_up);
        // Note: if h_mant overflows 0x3FF -> 0x400, bit 10 becomes 1 (h_exp = 1, smallest normal).
        return sign | (h_mant as u16);
    }

    // Underflow to signed zero
    sign
}

/// Convert IEEE 754 `f16` bits (`u16`) to `f32` (exact, lossless for all finite values).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = (u32::from(bits & 0x8000)) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            // Signed zero
            return f32::from_bits(sign);
        }
        // Subnormal f16 -> normalized f32
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        let f_mant = m << 13;
        return f32::from_bits(sign | f_exp | f_mant);
    }

    if exp == 0x1F {
        if mant == 0 {
            // Signed Inf
            return f32::from_bits(sign | 0x7F80_0000);
        }
        // Quiet NaN preserving 10-bit payload
        return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
    }

    let f_exp = ((exp as i32 - 15 + 127) as u32) << 23;
    let f_mant = mant << 13;
    f32::from_bits(sign | f_exp | f_mant)
}
