//! Takes each colour channel's Blackpoint and Whitepoint to its Lift and Gain, then multiplies
//! and offsets it, leaving alpha, as Nuke's Grade does: per channel `a × v + b`, with
//! `a = Multiply × (Gain − Lift) ÷ (Whitepoint − Blackpoint)` and
//! `b = Offset + Lift − a × Blackpoint`. Equal points make `a` `10000 × Multiply`, Nuke's rule.
//!
//! Neither `a` nor `b` is guarded: nearly equal points overflow `a` in f32, and `Gain − Lift`
//! can overflow f64, `b` then NaN, so that pixels take what f32 arithmetic gives, as Nuke's do.
//!
//! Black Clamp, on by default as in Nuke, then takes what falls below 0 to 0, and White Clamp
//! what rises above 1 to 1.
//!
//! Gamma last, as Nuke's, with `p = 1 ÷ Gamma`: what lies in [0, 1) to the power `p`, from 1
//! up the line `1 + (v − 1) × p` meeting the power there with its slope, and below 0 unchanged.
//! It keeps 0 and 1, so the clamps give what they would after it.
//!
//! On premultiplied pixels only the scaling controls, Whitepoint, Gain and Multiply, give what
//! they give on straight ones, while Blackpoint, Lift and Offset stay 0 and Gamma 1; otherwise the artist
//! wraps Grade in Unpremult and Premult.

use std::ops::RangeInclusive;

use opencompositor_kernels::{GradeGamma, GradeLinear};

use crate::image::Channel;
use crate::nodes::exposure::COLOR_CORRECTION;
use crate::nodes::pointwise::ChannelMap;
use crate::nodes::{Expects, Makes, NodeInput, NodeType};
use crate::parameter::{ColorParameter, Parameter, ParameterKind, Resolved};

/// The whole finite range.
const ANY: RangeInclusive<f64> = -f64::MAX..=f64::MAX;

/// A colour parameter whose slider covers `slider`, within `limits`.
const fn color(
    name: &'static str,
    label: &'static str,
    default: f64,
    slider: RangeInclusive<f64>,
    limits: RangeInclusive<f64>,
) -> Parameter {
    Parameter {
        name,
        label,
        kind: ParameterKind::Color(ColorParameter {
            default: [default; 3],
            slider,
            limits,
        }),
    }
}

pub(super) const NODE_TYPE: NodeType = NodeType {
    name: "grade",
    label: "Grade",
    type_name: "OcGrade",
    step: "Create Grade",
    color: COLOR_CORRECTION,
    parameters: &[
        color("blackpoint", "Blackpoint", 0.0, -1.0..=1.0, ANY),
        color("whitepoint", "Whitepoint", 1.0, 0.0..=4.0, ANY),
        color("lift", "Lift", 0.0, -1.0..=1.0, ANY),
        color("gain", "Gain", 1.0, 0.0..=4.0, ANY),
        color("multiply", "Multiply", 1.0, 0.0..=4.0, ANY),
        color("offset", "Offset", 0.0, -1.0..=1.0, ANY),
        // Above 0, Nuke's step at 0 and below refused, and at most 10⁶, so that the power, its
        // reciprocal, is a normal f32 that sends no infinity through the line to NaN.
        color("gamma", "Gamma", 1.0, 0.2..=5.0, 0.01..=1.0e6),
        Parameter {
            name: "blackClamp",
            label: "Black Clamp",
            kind: ParameterKind::Bool { default: true },
        },
        Parameter {
            name: "whiteClamp",
            label: "White Clamp",
            kind: ParameterKind::Bool { default: false },
        },
    ],
    inputs: &[NodeInput {
        name: "source",
        label: "Source",
        repeating: false,
        required: true,
        expects: Expects::Either,
    }],
    makes: Makes::AsInputs,
};

/// Grade's maps in two lists whose channels are disjoint, `linear` run over the source and then
/// `gamma` over that result: a channel is in `gamma` when its Gamma's reciprocal, rounded to
/// f32, is not 1, and otherwise in `linear`, so that no power is computed to give 1. One op
/// deciding that per sample was probed and left: LLVM does not hoist the branch out of the
/// loop, so a default Grade would pay for the whole power on the CPU.
pub(crate) struct Maps {
    pub(crate) linear: Vec<ChannelMap<GradeLinear, 1, 1>>,
    pub(crate) gamma: Vec<ChannelMap<GradeGamma, 1, 1>>,
}

/// R, G and B each through its line, the clamps and gamma, `a`, `b` and the power computed here
/// in f64, on the host, so that both devices agree on them; alpha is the source's. A channel
/// whose line is the identity as rounded to f32, with both clamps off and Gamma 1, has no map,
/// so that its plane is its source's.
pub(crate) fn maps(values: &Resolved) -> Maps {
    let color = |name| values.color(name).expect("each colour has a default");
    let [blackpoint, whitepoint, lift, gain, multiply, offset, gamma] = [
        "blackpoint",
        "whitepoint",
        "lift",
        "gain",
        "multiply",
        "offset",
        "gamma",
    ]
    .map(color);
    let clamp = |name| values.bool(name).expect("each clamp has a default");
    let low = if clamp("blackClamp") {
        0.0
    } else {
        f32::NEG_INFINITY
    };
    let high = if clamp("whiteClamp") {
        1.0
    } else {
        f32::INFINITY
    };
    let mut maps = Maps {
        linear: Vec::new(),
        gamma: Vec::new(),
    };
    for (n, channel) in [Channel::R, Channel::G, Channel::B].into_iter().enumerate() {
        let a = if whitepoint[n] == blackpoint[n] {
            10000.0 * multiply[n]
        } else {
            multiply[n] * (gain[n] - lift[n]) / (whitepoint[n] - blackpoint[n])
        };
        let b = offset[n] + lift[n] - a * blackpoint[n];
        let (a, b) = (a as f32, b as f32);
        let power = (1.0 / gamma[n]) as f32;
        let (reads, writes) = ([channel], [channel]);
        if power != 1.0 {
            let op = GradeGamma {
                a,
                b,
                low,
                high,
                power,
            };
            maps.gamma.push(ChannelMap { op, reads, writes });
            continue;
        }
        let op = GradeLinear { a, b, low, high };
        let identity = op
            == GradeLinear {
                a: 1.0,
                b: 0.0,
                low: f32::NEG_INFINITY,
                high: f32::INFINITY,
            };
        if !identity {
            maps.linear.push(ChannelMap { op, reads, writes });
        }
    }
    maps
}
