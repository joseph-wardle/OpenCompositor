//! Scales each pixel's colour about its luminance by its Amount and leaves A: towards grey below
//! 1, away from it above, and through it when negative. Equal on premultiplied and straight
//! pixels, since luminance scales with the colour.

use opencompositor_kernels::Saturation;

use crate::image::Channel;
use crate::nodes::exposure::COLOR_CORRECTION;
use crate::nodes::pointwise::ChannelMap;
use crate::nodes::{Expects, Makes, NodeInput, NodeType};
use crate::parameter::{FloatParameter, Parameter, ParameterKind, Resolved};

pub(super) const NODE_TYPE: NodeType = NodeType {
    name: "saturation",
    label: "Saturation",
    type_name: "OcSaturation",
    step: "Create Saturation",
    color: COLOR_CORRECTION,
    parameters: &[Parameter {
        name: "amount",
        label: "Amount",
        kind: ParameterKind::Float(FloatParameter {
            default: 1.0,
            slider: 0.0..=4.0,
            limits: -16.0..=16.0,
        }),
    }],
    inputs: &[NodeInput {
        name: "source",
        label: "Source",
        repeating: false,
        required: true,
        expects: Expects::Either,
    }],
    makes: Makes::AsInputs,
};

/// R, G and B through Saturation together, its Amount rounded once to f32; A is the source's.
/// At Amount 1 none, so that the image is its source's: the operation would move a colour by a
/// few ULP.
pub(crate) fn maps(values: &Resolved) -> Vec<ChannelMap<Saturation, 3, 3>> {
    let amount = values.float("amount").expect("Amount has a default") as f32;
    if amount == 1.0 {
        return Vec::new();
    }
    let colour = [Channel::R, Channel::G, Channel::B];
    vec![ChannelMap {
        op: Saturation { amount },
        reads: colour,
        writes: colour,
    }]
}
