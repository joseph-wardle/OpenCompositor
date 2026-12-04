//! Saturation: each colour moved away from, or towards, its grey by an amount.

use crate::primitives::map_entry;
use crate::{Map, Params, flush, mul_add};

/// The luminance weights of R, G and B: the working space's, Rec.709's, as MaterialX's
/// `rec709`. Their f32 values sum to exactly 1.
const WEIGHTS: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// One pixel's colour scaled about its luminance by `amount`, Saturation's whole per-pixel
/// operation: `l + amount × (c − l)` for each colour `c`, `l` the weighted sum of the three.
///
/// Amount 0 gives the luminance in every channel, 1 the colour within a few ULP, and a negative
/// amount reflects the colour through its grey. A grey colour stays grey, its value within an
/// ULP. A driver may split each fused step into a multiply and an add, which the bound of the
/// GPU result allows for.
#[inline(always)]
pub fn saturation([r, g, b]: [f32; 3], amount: f32) -> [f32; 3] {
    let [wr, wg, wb] = WEIGHTS;
    let l = mul_add(wb, b, mul_add(wg, g, wr * r));
    // Each channel written out: rust-gpu cannot compile an array's `map`.
    let scaled = |c: f32| flush(mul_add(amount, c - l, l));
    [scaled(r), scaled(g), scaled(b)]
}

/// Saturation: R, G and B through the map together, by an amount.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Saturation {
    pub amount: f32,
}

// SAFETY: `#[repr(C)]`, four-byte fields.
unsafe impl Params for Saturation {}

impl Map<3, 3> for Saturation {
    const ENTRY: &'static str = ENTRY;

    #[inline(always)]
    fn apply(&self, colour: [f32; 3]) -> [f32; 3] {
        saturation(colour, self.amount)
    }
}

map_entry!(3 => 3, Saturation);

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use super::*;
    use crate::tests::{assert_exact, inputs};
    use crate::ulp_distance;

    /// Amounts across the slider and to the limits, one of them rounded.
    const AMOUNTS: [f32; 7] = [0.0, 0.3, 1.0, 2.0, 4.0, -1.0, -16.0];

    /// The supported inputs short of the extremes, where no step overflows or goes subnormal:
    /// zero, or from 2⁻¹⁰⁰ to `MAX / 64` in magnitude.
    fn in_range() -> Vec<f32> {
        (inputs().into_iter())
            .filter(|v| *v == 0.0 || (2f32.powi(-100)..=f32::MAX / 64.0).contains(&v.abs()))
            .collect()
    }

    #[test]
    fn saturation_keeps_grey_neutral() {
        for v in in_range() {
            for amount in AMOUNTS {
                let [r, g, b] = saturation([v, v, v], amount);
                assert_eq!(
                    [g.to_bits(), b.to_bits()],
                    [r.to_bits(); 2],
                    "{v:e} at {amount}"
                );
                assert!(ulp_distance(r, v) <= 1, "{v:e} at {amount} gave {r:e}");
            }
        }
        // At Amount 0, any colour: three identical luminances.
        for v in in_range() {
            let [r, g, b] = saturation([v, 0.18, -2.5], 0.0);
            assert_eq!([g.to_bits(), b.to_bits()], [r.to_bits(); 2], "{v:e}");
        }
    }

    /// Within `4 · (1 + |amount|) · ε · max(|r|, |g|, |b|)` of the formula in f64 with the same
    /// weights, enough for a driver that splits each fused step, so that the GPU result can be
    /// held to this one by the same bound. Each channel goes over the inputs in range against a
    /// short list for the other two.
    #[test]
    fn saturation_is_within_its_bound_of_the_formula() {
        let others = [0.0, -0.0, 0.18, 1.0, -0.5, 1.0e4];
        let mut worst = 0.0f64;
        for v in in_range() {
            for (x, y) in others.into_iter().flat_map(|x| others.map(|y| (x, y))) {
                for colour in [[v, x, y], [x, v, y], [x, y, v]] {
                    for amount in AMOUNTS {
                        let [r, g, b] = colour.map(f64::from);
                        let [wr, wg, wb] = WEIGHTS.map(f64::from);
                        let l = wr * r + wg * g + wb * b;
                        let largest = r.abs().max(g.abs()).max(b.abs());
                        let bound = 4.0
                            * (1.0 + f64::from(amount).abs())
                            * f64::from(f32::EPSILON)
                            * largest;
                        let result = saturation(colour, amount);
                        for (c, actual) in [r, g, b].into_iter().zip(result) {
                            let expected = l + f64::from(amount) * (c - l);
                            let error = (f64::from(actual) - expected).abs();
                            assert!(
                                error <= bound,
                                "{colour:?} at {amount} gave {actual:e}, not {expected:e}"
                            );
                            if bound > 0.0 {
                                worst = worst.max(error / bound);
                            }
                        }
                    }
                }
            }
        }
        std::println!("saturation: at worst {worst:.3} of its bound from the formula");
    }

    #[test]
    fn saturation_special_values() {
        assert_eq!(saturation([0.0; 3], 2.0).map(f32::to_bits), [0; 3]);
        // A negative zero grey loses its sign: `c − l` is `-0 − -0`, positive zero.
        assert_eq!(saturation([-0.0; 3], 2.0).map(f32::to_bits), [0; 3]);
        // Amount 1 is the colour itself where the steps are exact.
        assert_eq!(saturation([1.0, 0.5, 0.25], 1.0), [1.0, 0.5, 0.25]);
        // An infinity makes its own channel NaN, `∞ − ∞`, and a NaN all three, at any amount.
        for amount in [0.0, 1.0, -1.0] {
            for (channel, v) in [(0, f32::INFINITY), (1, f32::NEG_INFINITY)] {
                let mut colour = [0.5; 3];
                colour[channel] = v;
                let result = saturation(colour, amount);
                assert!(result[channel].is_nan(), "{colour:?}: {result:?}");
            }
            let result = saturation([0.5, 0.5, f32::NAN], amount);
            assert!(result.iter().all(|v| v.is_nan()), "{result:?}");
        }
        // Overflow to the infinity of each channel's side of the grey.
        let [r, g, b] = saturation([f32::MAX, -f32::MAX, 0.0], 16.0);
        assert_exact(r, f32::INFINITY);
        assert_exact(g, f32::NEG_INFINITY);
        assert_exact(b, f32::INFINITY);
        // A subnormal luminance is flushed in every channel, keeping its sign.
        assert_eq!(
            saturation([f32::MIN_POSITIVE, 0.0, 0.0], 0.0).map(f32::to_bits),
            [0; 3]
        );
        assert_eq!(
            saturation([-f32::MIN_POSITIVE, -0.0, -0.0], 0.0).map(f32::to_bits),
            [(-0.0f32).to_bits(); 3]
        );
    }
}
