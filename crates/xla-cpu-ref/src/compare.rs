//! Numerical comparison utilities for verifying GPU kernel outputs against CPU reference.

/// Floor denominator used in relative error calculation so near-zero expected values
/// do not divide by zero.
pub const REL_ERR_EPS: f32 = 1e-7;

/// Summary statistics comparing two `f32` slices element-by-element.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorStats {
    /// Maximum absolute error `|actual[i] - expected[i]|`.
    pub max_abs_err: f32,
    /// Maximum relative error `|actual[i] - expected[i]| / max(|expected[i]|, 1e-7)`.
    pub max_rel_err: f32,
    /// Root-mean-square error over all finite elements.
    pub rmse: f32,
    /// Index attaining `max_abs_err`.
    pub max_abs_idx: usize,
    /// Index attaining `max_rel_err`.
    pub max_rel_idx: usize,
    /// Number of compared elements.
    pub num_elements: usize,
    /// True if any element has a NaN or mismatched Inf/finite classification.
    pub has_nan_or_inf_mismatch: bool,
}

impl ErrorStats {
    /// Returns `true` if there is no NaN/Inf mismatch and errors are within `abs_tol` and `rel_tol`.
    #[inline]
    pub fn within_tol(&self, abs_tol: f32, rel_tol: f32) -> bool {
        !self.has_nan_or_inf_mismatch
            && self.max_abs_err <= abs_tol
            && self.max_rel_err <= rel_tol
    }
}

/// Compute comprehensive elementwise error statistics between `actual` and `expected`.
///
/// Panics if `actual.len() != expected.len()`.
pub fn compare_f32(actual: &[f32], expected: &[f32]) -> ErrorStats {
    assert_eq!(
        actual.len(),
        expected.len(),
        "compare_f32 length mismatch: actual {} vs expected {}",
        actual.len(),
        expected.len()
    );

    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut max_abs_idx = 0usize;
    let mut max_rel_idx = 0usize;
    let mut sq_sum = 0.0f64;
    let mut has_nan_or_inf_mismatch = false;

    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        if a.is_nan() || e.is_nan() {
            has_nan_or_inf_mismatch = true;
            continue;
        }
        if a.is_infinite() || e.is_infinite() {
            if a != e {
                has_nan_or_inf_mismatch = true;
            }
            continue;
        }
        let abs = (a - e).abs();
        let rel = if abs == 0.0 {
            0.0
        } else {
            abs / e.abs().max(REL_ERR_EPS)
        };
        if abs > max_abs {
            max_abs = abs;
            max_abs_idx = i;
        }
        if rel > max_rel {
            max_rel = rel;
            max_rel_idx = i;
        }
        sq_sum += f64::from(abs) * f64::from(abs);
    }

    let rmse = if actual.is_empty() {
        0.0
    } else {
        (sq_sum / actual.len() as f64).sqrt() as f32
    };

    ErrorStats {
        max_abs_err: max_abs,
        max_rel_err: max_rel,
        rmse,
        max_abs_idx,
        max_rel_idx,
        num_elements: actual.len(),
        has_nan_or_inf_mismatch,
    }
}

/// Compute maximum absolute error between `actual` and `expected` (`f32::NAN` if any NaN/Inf mismatch).
pub fn max_abs_err(actual: &[f32], expected: &[f32]) -> f32 {
    let stats = compare_f32(actual, expected);
    if stats.has_nan_or_inf_mismatch {
        f32::NAN
    } else {
        stats.max_abs_err
    }
}

/// Compute maximum relative error between `actual` and `expected` (`f32::NAN` if any NaN/Inf mismatch).
pub fn max_rel_err(actual: &[f32], expected: &[f32]) -> f32 {
    let stats = compare_f32(actual, expected);
    if stats.has_nan_or_inf_mismatch {
        f32::NAN
    } else {
        stats.max_rel_err
    }
}

/// NumPy-style elementwise `allclose`: `|actual[i] - expected[i]| <= atol + rtol * |expected[i]|`.
pub fn allclose_f32(actual: &[f32], expected: &[f32], rtol: f32, atol: f32) -> bool {
    if actual.len() != expected.len() {
        return false;
    }
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        if a.is_nan() || e.is_nan() {
            return false;
        }
        if a.is_infinite() || e.is_infinite() {
            if a != e {
                return false;
            }
            continue;
        }
        if (a - e).abs() > atol + rtol * e.abs() {
            return false;
        }
    }
    true
}
