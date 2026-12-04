//! Grade: each colour sample through a line, `a × v + b`, then clamped, then gamma.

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

/// Grade with gamma: the line and clamps, then gamma. Its own module, since a module holds one
/// map's entry point.
pub mod gamma {
    use super::grade_linear;
    use crate::primitives::map_entry;
    use crate::{Map, Params, SIGN, flush, mul_add, power};

    /// One sample through Grade's line and clamps, then gamma with `power`, the reciprocal of
    /// the node's Gamma: its whole per-pixel operation when that is not 1.
    ///
    /// The power takes the line's result as stored, flushed, so that no subnormal reaches it on
    /// either device.
    #[inline(always)]
    pub fn grade_gamma(v: f32, a: f32, b: f32, low: f32, high: f32, power: f32) -> f32 {
        gamma(grade_linear(v, a, b, low, high), power)
    }

    /// `u` below 0 unchanged, `u^p` on [0, 1), and at and above 1 the line meeting the power
    /// there with its slope, `1 + (u − 1) × p`, as Nuke's Grade does. It keeps 0 and 1 and only
    /// increases, so the clamps before it give what they would after. Not MaterialX's safepower,
    /// mirrored by the sign: it differs from Nuke outside [0, 1) and raises highlights to the
    /// power.
    ///
    /// All three are computed and one selected by the bits, without branches: as integers, a
    /// non-negative float's bits order as its value does and a NaN's lie above 1's, so a
    /// positive NaN takes the line, which keeps it, and a negative one, like −0, is unchanged.
    /// Compares of floats could fold into `max` and `min` on a driver, as the clamps' could.
    #[inline(always)]
    fn gamma(u: f32, p: f32) -> f32 {
        let bits = u.to_bits();
        // Of the magnitude, the only input whose power is selected, so that the power never
        // sees a negative, whose bits it was not written for.
        let curve = power(f32::from_bits(bits & !SIGN), p);
        let line = mul_add(u - 1.0, p, 1.0);
        let gamma = if bits < 1.0f32.to_bits() { curve } else { line };
        flush(if bits & SIGN != 0 { u } else { gamma })
    }

    /// Grade with gamma: one sample through the line, the clamps and gamma, each colour plane
    /// whose Gamma is not 1 through the map.
    #[derive(Clone, Copy, Debug, PartialEq)]
    #[repr(C)]
    pub struct GradeGamma {
        pub a: f32,
        pub b: f32,
        pub low: f32,
        pub high: f32,
        pub power: f32,
    }

    // SAFETY: `#[repr(C)]`, four-byte fields.
    unsafe impl Params for GradeGamma {}

    impl Map<1, 1> for GradeGamma {
        const ENTRY: &'static str = ENTRY;

        #[inline(always)]
        fn apply(&self, [v]: [f32; 1]) -> [f32; 1] {
            [grade_gamma(
                v, self.a, self.b, self.low, self.high, self.power,
            )]
        }
    }

    map_entry!(1 => 1, GradeGamma);

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::grade::tests::LINES;
        use crate::tests::{assert_exact, inputs};

        const INF: f32 = f32::INFINITY;

        /// The relative error allowed the power where the result is normal.
        const BUDGET: f64 = 1.0 / 65536.0;

        /// Across Gamma's range, the common display gamma, and the limits: 100 from Gamma 0.01
        /// and 10⁻⁶ from 10⁶.
        const POWERS: [f32; 6] = [100.0, 1.0e-6, 0.01, 1.0 / 2.2, 2.2, 5.0];

        /// Gamma in f64.
        fn reference(u: f64, p: f64) -> f64 {
            if u.is_sign_negative() {
                u
            } else if u < 1.0 {
                u.powf(p)
            } else {
                1.0 + (u - 1.0) * p
            }
        }

        /// Within `2⁻¹⁶ × |reference| + L` of the formula in f64 on the same f32 op values, L
        /// being gamma's own change across the line's bound, `4ε × (|a × v| + |b|)`, either side
        /// of the clamped line: the power's budget, and the line's error carried through gamma.
        /// A line flushed below the smallest normal, or a result there, may give 0. Lines and
        /// results that overflow f32 are left out; the special values test them.
        #[test]
        fn grade_gamma_is_within_its_bound_of_the_formula() {
            for power in POWERS {
                let p = f64::from(power);
                let mut worst = 0.0f64;
                for v in inputs() {
                    for (a, b) in LINES {
                        for (low, high) in [(-INF, INF), (0.0, INF), (-INF, 1.0), (0.0, 1.0)] {
                            let (av, bv) = (f64::from(a) * f64::from(v), f64::from(b));
                            if (av + bv).abs() > f64::from(f32::MAX) {
                                continue;
                            }
                            let u = (av + bv).clamp(f64::from(low), f64::from(high));
                            let delta = 4.0 * f64::from(f32::EPSILON) * (av.abs() + bv.abs());
                            let expected = reference(u, p);
                            let change = (reference(u + delta, p) - expected)
                                .max(expected - reference(u - delta, p));
                            let bound = BUDGET * expected.abs() + change;
                            if expected.abs() + bound > f64::from(f32::MAX) {
                                continue;
                            }
                            let actual = grade_gamma(v, a, b, low, high, power);
                            let error = (f64::from(actual) - expected).abs();
                            let normal = f64::from(f32::MIN_POSITIVE);
                            let flushed = u.abs() <= normal + delta
                                || expected.abs() < normal * (1.0 + BUDGET);
                            assert!(
                                error <= bound || flushed && actual == 0.0,
                                "{v:e} through {a} × v + {b} in [{low}, {high}] to the power \
                                 {power} gave {actual:e}, not {expected:e}"
                            );
                            if bound > 0.0 && !(flushed && actual == 0.0) {
                                worst = worst.max(error / bound);
                            }
                        }
                    }
                }
                std::println!(
                    "grade_gamma at p = {power}: at worst {worst:.3} of its bound from the formula"
                );
            }
        }

        #[test]
        fn grade_gamma_special_values() {
            for p in POWERS {
                // 0 through the power, 1 through the line, the infinities and NaN through both
                // pieces, and −0 unchanged, by the sign bit.
                assert_exact(gamma(0.0, p), 0.0);
                assert_exact(gamma(1.0, p), 1.0);
                assert_exact(gamma(INF, p), INF);
                assert_exact(gamma(-INF, p), -INF);
                assert_exact(gamma(-0.0, p), -0.0);
                assert!(gamma(f32::NAN, p).is_nan());
                assert!(gamma(-f32::NAN, p).is_nan());
                // The whole Grade gives −0 as +0, from the line's `−0 + 0`.
                assert_exact(grade_gamma(-0.0, 1.0, 0.0, -INF, INF, p), 0.0);
                // NaN through both clamps, and the infinities to their bounds.
                assert!(grade_gamma(f32::NAN, 1.0, 0.0, 0.0, 1.0, p).is_nan());
                assert_exact(grade_gamma(-INF, 1.0, 0.0, 0.0, INF, p), 0.0);
                assert_exact(grade_gamma(INF, 1.0, 0.0, -INF, 1.0, p), 1.0);
            }
            // The power 0 gives 1 on both pieces.
            assert_exact(gamma(0.5, 0.0), 1.0);
            assert_exact(gamma(2.0, 0.0), 1.0);
            // The line overflows f32, and a power below the smallest normal is flushed.
            assert_exact(gamma(f32::MAX, 100.0), INF);
            assert_exact(gamma(0.25, 100.0), 0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{assert_exact, inputs};

    const INF: f32 = f32::INFINITY;

    /// Lines across the parameters' common values, one with a rounded slope, and steep ones.
    pub(super) const LINES: [(f32, f32); 8] = [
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
