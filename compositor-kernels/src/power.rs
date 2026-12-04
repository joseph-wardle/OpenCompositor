//! `x` raised to a power, for gamma, written in plain f32 so that both devices compute it from
//! one source: std's `powf` is a libm call per lane on the CPU, and the GPU's `pow` is its own.

use core::f32::consts::{FRAC_1_SQRT_2, LN_2, LOG2_E};

use crate::{flush, mul_add, round_even};

/// `log2(1 + f) ÷ f` on `f` in [√½ − 1, √2 − 1), lowest degree first: Chebyshev interpolation
/// in f64 at eight nodes of the polynomial beyond the constant term, which is forced to
/// 1/ln 2.
const LOG2: [f32; 9] = [
    LOG2_E,
    -0.72134745,
    0.4809032,
    -0.36069033,
    0.28813577,
    -0.2393213,
    0.21402073,
    -0.20428053,
    0.12677345,
];

/// `2^r` on `r` in [−½, ½], lowest degree first: Chebyshev interpolation in f64 at five nodes
/// of the polynomial beyond the constant term, which is forced to 1. The linear term found
/// rounds to ln 2.
const EXP2: [f32; 6] = [1.0, LN_2, 0.2402235, 0.05550381, 0.009666368, 0.0013381302];

/// Added to a whole number under 2²² in magnitude, puts that number in the low bits of the
/// sum's mantissa.
const ROUNDER: f32 = 1.5 * (1 << 23) as f32;

/// `x` to the power `p`, for a zero or normal `x` below 1 and `p` from 0 to 100, the inputs
/// gamma gives it; others are unspecified. Within 2⁻¹⁶ of the true power, relative, where that
/// is normal, and a result below the smallest normal is flushed to 0. Zero to any power is 0,
/// and any other `x` to the power 0 is exactly 1.
///
/// Computed as `2^(p × log2 x)`: the logarithm from the exponent bits and a polynomial in the
/// mantissa, the power of two by rounding to the nearest whole number, a polynomial in what is
/// left, and that whole number put in the exponent bits. The test is the authority on the
/// accuracy.
#[inline(always)]
pub fn power(x: f32, p: f32) -> f32 {
    // The exponent that puts the mantissa in [√½, √2), so that its logarithm is small either
    // side of 0: the bits of √½ subtracted first make the exponent field's boundary √½.
    let bits = x.to_bits() as i32;
    let exponent = (bits - FRAC_1_SQRT_2.to_bits() as i32) >> 23;
    let f = f32::from_bits((bits - (exponent << 23)) as u32) - 1.0;
    let [l0, l1, l2, l3, l4, l5, l6, l7, l8] = LOG2;
    let s = mul_add(l8, f, l7);
    let s = mul_add(s, f, l6);
    let s = mul_add(s, f, l5);
    let s = mul_add(s, f, l4);
    let s = mul_add(s, f, l3);
    let s = mul_add(s, f, l2);
    let s = mul_add(s, f, l1);
    let s = mul_add(s, f, l0);
    let log2 = exponent as f32 + f * s;

    // At most 0 below 1; below −127 the power is flushed whatever it is, so the whole number
    // stays within the exponent field.
    let y = (p * log2).max(-127.0);
    let n = round_even(y);
    let r = y - n;
    let [e0, e1, e2, e3, e4, e5] = EXP2;
    let s = mul_add(e5, r, e4);
    let s = mul_add(s, r, e3);
    let s = mul_add(s, r, e2);
    let s = mul_add(s, r, e1);
    let s = mul_add(s, r, e0);
    // Not `as i32`, which saturates: that kept the CPU loop from vectorising.
    let n = (n + ROUNDER).to_bits() as i32 - ROUNDER.to_bits() as i32;
    // 2^n, and at −127 zero.
    let scale = f32::from_bits(((n + 127) as u32) << 23);
    let power = flush(s * scale);

    // The exponent bits read 0 as 2⁻¹²⁷.
    if x == 0.0 { 0.0 } else { power }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use super::*;
    use crate::tests::assert_exact;
    use crate::ulp_distance;

    /// The relative error allowed where the true power is normal.
    const BUDGET: f64 = 1.0 / 65536.0;

    /// The powers of the qualification: across gamma's range, the common display gamma, and the
    /// limits, p = 100 from gamma 0.01 and 10⁻⁶ from gamma 10⁶.
    const POWERS: [f32; 8] = [1.0e-6, 0.01, 0.2, 0.5, 1.0 / 2.2, 2.2, 5.0, 100.0];

    /// How far `power(x, p)` is from the true power, as a fraction of the budget, and in ULP
    /// from the true power rounded to f32; a flushed result where the true power is below the
    /// smallest normal, within the budget, is no error.
    fn error(x: f32, p: f32) -> (f64, u32) {
        let actual = power(x, p);
        let expected = f64::from(x).powf(f64::from(p));
        let flushable = expected < f64::from(f32::MIN_POSITIVE) * (1.0 + BUDGET);
        if actual == 0.0 && flushable {
            return (0.0, 0);
        }
        let relative = (f64::from(actual) - expected).abs() / expected;
        (relative / BUDGET, ulp_distance(actual, expected as f32))
    }

    /// Every exponent of x below 1, each with mantissas at its ends, either side of √½ and
    /// between, and the values just below 1.
    fn sample() -> Vec<f32> {
        let mut values = Vec::new();
        for exponent in -126..=-1 {
            for mantissa in [
                0x00_0000, 0x00_0001, 0x35_04f2, 0x35_04f3, 0x55_5555, 0x7f_ffff,
            ] {
                values.push(f32::from_bits(((exponent + 127) as u32) << 23 | mantissa));
            }
        }
        values.extend((1..=64).map(|k| 1.0 - k as f32 * f32::EPSILON / 2.0));
        values
    }

    #[test]
    fn power_is_within_its_budget_of_the_true_power() {
        for p in POWERS {
            let mut worst = (0.0f64, 0);
            for x in sample() {
                let (fraction, ulp) = error(x, p);
                assert!(
                    fraction <= 1.0,
                    "{x:e} to the power {p} gave {:e}, {fraction:.3} of the budget",
                    power(x, p)
                );
                worst = (worst.0.max(fraction), worst.1.max(ulp));
            }
            std::println!(
                "power at p = {p}: at worst {:.3} of its budget, {} ULP",
                worst.0,
                worst.1
            );
        }
    }

    #[test]
    fn power_special_values() {
        for p in [0.0, 1.0e-6, 0.5, 2.2, 100.0] {
            assert_exact(power(0.0, p), 0.0);
        }
        for x in [f32::MIN_POSITIVE, 1.0e-20, 0.5, 1.0 - f32::EPSILON / 2.0] {
            assert_exact(power(x, 0.0), 1.0);
        }
        // Powers below the smallest normal are flushed to positive zero, none negative.
        assert_exact(power(0.25, 100.0), 0.0);
        assert_exact(power(f32::MIN_POSITIVE, 2.0), 0.0);
        assert_exact(power(2.0f32.powi(-63), 2.0), 2.0f32.powi(-126));
        assert_exact(power(0.5, 2.0), 0.25);
    }

    /// Every normal x below 1 at each of the qualification's powers, on every thread: over a
    /// billion inputs a power, too long for CI, so offline, its worst results recorded in the PR
    /// with the hardware and toolchain.
    #[test]
    #[ignore = "every normal x below 1; run with --ignored --nocapture"]
    fn power_sweep_every_normal_x_below_1() {
        let first = f32::MIN_POSITIVE.to_bits();
        let end = 1.0f32.to_bits();
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()) as u32;
        let chunk = (end - first).div_ceil(threads);
        // p = 100 first: the budget there is the closest.
        for p in POWERS.into_iter().rev() {
            let worst = std::thread::scope(|scope| {
                let workers: Vec<_> = (0..threads)
                    .map(|t| {
                        let start = first + t * chunk;
                        let stop = (start + chunk).min(end);
                        scope.spawn(move || {
                            let mut worst = (0.0f64, 0u32, 0.0f32);
                            for bits in start..stop {
                                let x = f32::from_bits(bits);
                                let (fraction, ulp) = error(x, p);
                                if fraction > worst.0 {
                                    worst.0 = fraction;
                                    worst.2 = x;
                                }
                                worst.1 = worst.1.max(ulp);
                            }
                            worst
                        })
                    })
                    .collect();
                (workers.into_iter())
                    .map(|worker| worker.join().expect("a sweep thread"))
                    .fold((0.0f64, 0u32, 0.0f32), |a, b| {
                        let (fraction, x) = if b.0 > a.0 { (b.0, b.2) } else { (a.0, a.2) };
                        (fraction, a.1.max(b.1), x)
                    })
            });
            std::println!(
                "power at p = {p}: at worst {:.3} of its budget (x = {:e}), {} ULP",
                worst.0,
                worst.2,
                worst.1
            );
            assert!(worst.0 <= 1.0, "power at p = {p} exceeds its budget");
        }
    }
}
