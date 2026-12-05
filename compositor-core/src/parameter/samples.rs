//! A parameter's time samples, and the value USD reads between them.

use std::sync::Arc;

use openusd::gf::{self, f16};
use openusd::sdf::compare_sample_times;

use super::Value;

/// One sample's number, in the type its file gives it: the type decides what is read between
/// two samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Number {
    Double(f64),
    Float(f32),
    Half(f16),
    Int(i32),
}

impl Number {
    pub(crate) fn value(self) -> f64 {
        match self {
            Number::Double(number) => number,
            Number::Float(number) => f64::from(number),
            Number::Half(number) => f64::from(number),
            Number::Int(number) => f64::from(number),
        }
    }
}

/// One sample's colour, R, G and B, in the type its file gives it, as [`Number`] is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Color {
    Double([f64; 3]),
    Float([f32; 3]),
    Half([f16; 3]),
}

impl Color {
    pub(crate) fn value(self) -> [f64; 3] {
        match self {
            Color::Double(color) => color,
            Color::Float(color) => color.map(f64::from),
            Color::Half(color) => color.map(f64::from),
        }
    }
}

/// A parameter's composed time samples, ascending in stage time, of which there is at least one,
/// all numbers or all colours. `None` is a blocked sample: from it to the next, the parameter
/// has no value.
///
/// Evaluation reads these in place of the stage, which stays on the thread that edits it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Samples {
    Numbers(Arc<[(f64, Option<Number>)]>),
    Colors(Arc<[(f64, Option<Color>)]>),
}

impl Samples {
    /// `None` for no samples, which animate nothing. The samples must be in the order
    /// `Attribute::time_samples` gives them.
    pub(crate) fn numbers(samples: Vec<(f64, Option<Number>)>) -> Option<Samples> {
        (!samples.is_empty()).then(|| Samples::Numbers(samples.into()))
    }

    /// As [`Samples::numbers`].
    pub(crate) fn colors(samples: Vec<(f64, Option<Color>)>) -> Option<Samples> {
        (!samples.is_empty()).then(|| Samples::Colors(samples.into()))
    }

    /// The frames that have a sample, ascending.
    pub(crate) fn frames(&self) -> Vec<f64> {
        match self {
            Samples::Numbers(numbers) => numbers.iter().map(|&(frame, _)| frame).collect(),
            Samples::Colors(colors) => colors.iter().map(|&(frame, _)| frame).collect(),
        }
    }

    /// The value at a frame as `UsdAttribute::Get` reads it from a stage interpolating linearly,
    /// by the same arithmetic as the `openusd` crate: `double`, `float` and `half` in a straight
    /// line between two samples, each in its own precision, a colour each component so, and
    /// anything else, `int` or a pair of two types, held from the earlier one. The end samples
    /// hold outside them. `None` from a blocked sample to the next; a block after a sample
    /// leaves that sample held up to it.
    pub(crate) fn at(&self, frame: f64) -> Option<Value> {
        Some(match self {
            Samples::Numbers(numbers) => Value::Float(match bracket(numbers, frame)? {
                Bracket::On(number) => number.value(),
                Bracket::Between(earlier, later, along) => match (earlier, later) {
                    (Number::Double(a), Number::Double(b)) => gf::lerp(a, b, along),
                    (Number::Float(a), Number::Float(b)) => f64::from(gf::lerp(a, b, along as f32)),
                    (Number::Half(a), Number::Half(b)) => {
                        f64::from(gf::lerp_half(a, b, along as f32))
                    }
                    _ => earlier.value(),
                },
            }),
            Samples::Colors(colors) => Value::Color(match bracket(colors, frame)? {
                Bracket::On(color) => color.value(),
                Bracket::Between(earlier, later, along) => match (earlier, later) {
                    (Color::Double(a), Color::Double(b)) => {
                        std::array::from_fn(|i| gf::lerp(a[i], b[i], along))
                    }
                    (Color::Float(a), Color::Float(b)) => {
                        std::array::from_fn(|i| f64::from(gf::lerp(a[i], b[i], along as f32)))
                    }
                    (Color::Half(a), Color::Half(b)) => {
                        std::array::from_fn(|i| f64::from(gf::lerp_half(a[i], b[i], along as f32)))
                    }
                    _ => earlier.value(),
                },
            }),
        })
    }
}

/// Where a frame falls among samples.
enum Bracket<T> {
    /// On a sample, or held from one.
    On(T),
    /// Between two, the fraction of the way from the earlier.
    Between(T, T, f64),
}

/// Where a frame falls among samples ascending in time, of which there is at least one; `None`
/// where a blocked sample leaves it no value.
fn bracket<T: Copy>(samples: &[(f64, Option<T>)], frame: f64) -> Option<Bracket<T>> {
    let (first, last) = (samples.first()?, samples.last()?);
    if compare_sample_times(frame, first.0).is_le() {
        return first.1.map(Bracket::On);
    }
    if compare_sample_times(frame, last.0).is_ge() {
        return last.1.map(Bracket::On);
    }
    let after = match samples.binary_search_by(|&(time, _)| compare_sample_times(time, frame)) {
        Ok(exact) => return samples[exact].1.map(Bracket::On),
        Err(after) => after,
    };
    let (from, earlier) = samples[after - 1];
    let (to, later) = samples[after];
    let earlier = earlier?;
    let Some(later) = later else {
        return Some(Bracket::On(earlier));
    };
    Some(Bracket::Between(
        earlier,
        later,
        (frame - from) / (to - from),
    ))
}
