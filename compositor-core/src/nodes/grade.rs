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
//! On premultiplied pixels only the scaling controls, Whitepoint, Gain and Multiply, give what
//! they give on straight ones, while Blackpoint, Lift and Offset stay 0; otherwise the artist
//! wraps Grade in Unpremult and Premult.

use opencompositor_kernels::GradeLinear;

use crate::image::Channel;
use crate::nodes::exposure::COLOR_CORRECTION;
use crate::nodes::pointwise::ChannelMap;
use crate::nodes::{Expects, Makes, NodeInput, NodeType};
use crate::parameter::{ColorParameter, Parameter, ParameterKind, Resolved};

/// A colour parameter over the whole finite range.
const fn color(name: &'static str, label: &'static str, default: f64) -> Parameter {
    Parameter {
        name,
        label,
        kind: ParameterKind::Color(ColorParameter {
            default: [default; 3],
            limits: -f64::MAX..=f64::MAX,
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
        color("blackpoint", "Blackpoint", 0.0),
        color("whitepoint", "Whitepoint", 1.0),
        color("lift", "Lift", 0.0),
        color("gain", "Gain", 1.0),
        color("multiply", "Multiply", 1.0),
        color("offset", "Offset", 0.0),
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

/// R, G and B each through its line and the clamps, `a` and `b` computed here in f64, on the
/// host, so that both devices agree on them; alpha is the source's. A channel whose line is the
/// identity as rounded to f32, with both clamps off, has no map, so that its plane is its
/// source's.
pub(crate) fn maps(values: &Resolved) -> Vec<ChannelMap<GradeLinear, 1, 1>> {
    let color = |name| values.color(name).expect("each colour has a default");
    let [blackpoint, whitepoint, lift, gain, multiply, offset] = [
        "blackpoint",
        "whitepoint",
        "lift",
        "gain",
        "multiply",
        "offset",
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
    let colour = [Channel::R, Channel::G, Channel::B];
    (colour.into_iter().enumerate())
        .filter_map(|(n, channel)| {
            let a = if whitepoint[n] == blackpoint[n] {
                10000.0 * multiply[n]
            } else {
                multiply[n] * (gain[n] - lift[n]) / (whitepoint[n] - blackpoint[n])
            };
            let b = offset[n] + lift[n] - a * blackpoint[n];
            let op = GradeLinear {
                a: a as f32,
                b: b as f32,
                low,
                high,
            };
            let identity = op
                == GradeLinear {
                    a: 1.0,
                    b: 0.0,
                    low: f32::NEG_INFINITY,
                    high: f32::INFINITY,
                };
            (!identity).then_some(ChannelMap {
                op,
                reads: [channel],
                writes: [channel],
            })
        })
        .collect()
}
