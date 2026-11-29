//! Shows one frame of its source at every frame: its source's image at its Frame. It computes
//! nothing, so its image's key is its source's at that frame.

use crate::network::FrameMap;
use crate::nodes::{Expects, Makes, NodeInput, NodeType, time_offset};
use crate::parameter::{Parameter, ParameterKind, Resolved};

pub(super) const NODE_TYPE: NodeType = NodeType {
    name: "frame_hold",
    label: "FrameHold",
    type_name: "OcFrameHold",
    step: "Create FrameHold",
    color: time_offset::TIME,
    parameters: &[
        // Unset, the source passes through at every frame. A new FrameHold is left unset, not
        // given the current frame.
        Parameter {
            name: "frame",
            label: "Frame",
            kind: ParameterKind::Frame { default: None },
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

/// The source asked for the Frame, or while it is unset for the frame asked.
pub(crate) fn frame_map(values: &Resolved) -> FrameMap {
    values.float("frame").map_or(FrameMap::SAME, FrameMap::Hold)
}
