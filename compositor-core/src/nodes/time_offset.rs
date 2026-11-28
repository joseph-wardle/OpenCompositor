//! Shows its source from another frame: at each frame, its source's image at the frame less its
//! Offset. It computes nothing, so its image's key is its source's at that frame.

use open_ng::Color;

use crate::network::FrameMap;
use crate::nodes::{Expects, Makes, NodeInput, NodeType};
use crate::parameter::{Parameter, ParameterKind, Resolved};

pub(super) const NODE_TYPE: NodeType = NodeType {
    name: "time_offset",
    label: "TimeOffset",
    type_name: "OcTimeOffset",
    step: "Create TimeOffset",
    color: TIME,
    parameters: &[
        // Added to the source's frame, as a Reader's Offset is: at 10, its frame 1 shows at 11.
        Parameter {
            name: "offset",
            label: "Offset",
            kind: ParameterKind::Frame { default: Some(0.0) },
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

/// The colour of the nodes that change which frame their source shows.
pub(super) const TIME: Color = Color {
    r: 140,
    g: 85,
    b: 115,
};

/// The source asked for the frame less the Offset.
pub(crate) fn frame_map(values: &Resolved) -> FrameMap {
    let offset = values.float("offset").expect("a TimeOffset has an Offset");
    // From zero, so that an Offset of 0 shifts by 0 rather than -0.
    FrameMap::Shift(0.0 - offset)
}
