//! Names the file a render writes its image to, a sequence's frames numbered by a run of `#`. It
//! computes nothing and writes nothing when evaluated: its image is its source's, so its key is
//! its source's, and viewing or playing it writes no file.

use open_ng::Color;

use crate::nodes::{Expects, Makes, NodeInput, NodeType};
use crate::parameter::{Access, Parameter, ParameterKind};

pub(super) const NODE_TYPE: NodeType = NodeType {
    name: "writer",
    label: "Writer",
    type_name: "OcWriter",
    step: "Create Writer",
    color: Color {
        r: 150,
        g: 95,
        b: 70,
    },
    parameters: &[Parameter {
        name: "file",
        label: "File",
        kind: ParameterKind::File(Access::Write),
    }],
    // A render writes it as it is: EXR holds premultiplied colour.
    inputs: &[NodeInput {
        name: "image",
        label: "Image",
        repeating: false,
        required: true,
        expects: Expects::Premultiplied,
    }],
    makes: Makes::AsInputs,
};
