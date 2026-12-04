//! Grade: each colour sample through a line, `a × v + b`, then clamped.

use crate::primitives::map_entry;
use crate::{Map, Params, flush, mul_add};

/// One sample through Grade's line and clamps, its whole per-pixel operation without gamma.
///
/// `a` and `b` are the host's, computed in f64 from the node's colours and rounded once, so that
/// both devices agree on them. The line is one fused step, which a GPU driver may split into a
/// multiply and an add. Each clamp is a bound, `low` 0 or −∞ and `high` 1 or +∞, applied by a
/// comparison and a select rather than `max` and `min`, so that a NaN stays NaN.
#[inline(always)]
pub fn grade_linear(v: f32, a: f32, b: f32, low: f32, high: f32) -> f32 {
    flush(clamp(mul_add(a, v, b), low, high))
}

/// `v` within `low` and `high`, a NaN passing through.
#[inline(always)]
fn clamp(v: f32, low: f32, high: f32) -> f32 {
    let clamped = if v < low { low } else { v };
    let clamped = if clamped > high { high } else { clamped };
    // The module asks for no NaN preservation, and a driver may take a comparison and a select
    // for `max`, which gives the bound for a NaN; NVIDIA's does. A test of the bits it cannot.
    if (v.to_bits() & !crate::SIGN) > f32::INFINITY.to_bits() {
        v
    } else {
        clamped
    }
}

/// Grade without gamma: one sample through the line and the clamps, each colour plane through
/// the map.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct GradeLinear {
    pub a: f32,
    pub b: f32,
    pub low: f32,
    pub high: f32,
}

// SAFETY: `#[repr(C)]`, four-byte fields.
unsafe impl Params for GradeLinear {}

impl Map<1, 1> for GradeLinear {
    const ENTRY: &'static str = ENTRY;

    #[inline(always)]
    fn apply(&self, [v]: [f32; 1]) -> [f32; 1] {
        [grade_linear(v, self.a, self.b, self.low, self.high)]
    }
}

map_entry!(1 => 1, GradeLinear);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{assert_exact, inputs};

    const INF: f32 = f32::INFINITY;

    /// Lines across the parameters' common values, one with a rounded slope, and steep ones.
    const LINES: [(f32, f32); 8] = [
        (1.0, 0.0),
        (2.0, 0.0),
        (0.5, 0.25),
        (1.25, -0.1),
        (-1.0, 1.0),
        (0.0, 0.18),
        (10000.0, 0.0),
        (1.0e-4, -3.0),
    ];

    /// Within `4ε × (|a × v| + |b|)` of the line in f64, clamped there: enough for a driver
    /// that splits the fused step, so that the GPU result is held to the CPU's by the same
    /// bound. Inputs whose line overflows in f32 are left out; the special values test them.
    #[test]
    fn grade_linear_is_within_its_bound_of_the_formula() {
        let mut worst = 0.0f64;
        for v in inputs() {
            for (a, b) in LINES {
                for (low, high) in [(-INF, INF), (0.0, INF), (-INF, 1.0), (0.0, 1.0)] {
                    let (av, bv) = (f64::from(a) * f64::from(v), f64::from(b));
                    let line = av + bv;
                    if line.abs() > f64::from(f32::MAX) {
                        continue;
                    }
                    let expected = line.clamp(f64::from(low), f64::from(high));
                    let bound = 4.0 * f64::from(f32::EPSILON) * (av.abs() + bv.abs());
                    let actual = grade_linear(v, a, b, low, high);
                    let error = (f64::from(actual) - expected).abs();
                    // A result below the smallest normal is flushed.
                    let flushed = expected.abs() < f64::from(f32::MIN_POSITIVE);
                    assert!(
                        error <= bound || flushed && actual == 0.0,
                        "{v:e} through {a} × v + {b} in [{low}, {high}] gave {actual:e}, \
                         not {expected:e}"
                    );
                    if bound > 0.0 && !flushed {
                        worst = worst.max(error / bound);
                    }
                }
            }
        }
        std::println!("grade_linear: at worst {worst:.3} of its bound from the formula");
    }

    #[test]
    fn grade_linear_special_values() {
        // The identity line keeps every finite value but a zero's sign: `-0 + 0` is `+0`.
        assert_exact(grade_linear(0.18, 1.0, 0.0, -INF, INF), 0.18);
        assert_exact(grade_linear(-0.0, 1.0, 0.0, -INF, INF), 0.0);
        // Infinities and NaN through the line, unclamped.
        assert_exact(grade_linear(INF, 2.0, 0.5, -INF, INF), INF);
        assert_exact(grade_linear(-INF, 2.0, 0.5, -INF, INF), -INF);
        assert!(grade_linear(f32::NAN, 2.0, 0.5, -INF, INF).is_nan());
        // A line that overflows f32, as a host's `a` from nearly equal points does: the
        // infinity times a pixel, NaN at zero.
        assert_exact(grade_linear(0.5, INF, 0.0, -INF, INF), INF);
        assert_exact(grade_linear(-0.5, INF, 0.0, -INF, INF), -INF);
        assert!(grade_linear(0.0, INF, 0.0, -INF, INF).is_nan());
        assert_exact(grade_linear(f32::MAX, 2.0, 0.0, -INF, INF), INF);
        // The clamps take the infinities to their bounds and keep a NaN.
        assert_exact(grade_linear(-INF, 1.0, 0.0, 0.0, INF), 0.0);
        assert_exact(grade_linear(INF, 1.0, 0.0, -INF, 1.0), 1.0);
        assert_exact(grade_linear(-0.5, 1.0, 0.0, 0.0, 1.0), 0.0);
        assert_exact(grade_linear(1.5, 1.0, 0.0, 0.0, 1.0), 1.0);
        assert!(grade_linear(f32::NAN, 1.0, 0.0, 0.0, 1.0).is_nan());
        // `-0` meets the black clamp as `+0` from the line, so stays `+0`.
        assert_exact(grade_linear(-0.0, 1.0, 0.0, 0.0, INF), 0.0);
        // A subnormal result is flushed, keeping its sign.
        assert_exact(grade_linear(f32::MIN_POSITIVE, 0.5, 0.0, -INF, INF), 0.0);
        assert_exact(grade_linear(-f32::MIN_POSITIVE, 0.5, 0.0, -INF, INF), -0.0);
    }
}
