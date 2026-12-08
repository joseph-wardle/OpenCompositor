//! What is said beside a node's image: what it lacks, which makes the image incomplete, and what
//! may make it other than meant. Worded once, for the viewer's caption and for a render.

use std::fmt;
use std::sync::Arc;

use crate::files::{Files, readings};
use crate::network::{Missing, Network, NodeId, alpha_mismatches, missing};
use crate::nodes::Expects;

/// One thing said of a node or one upstream of it, worded from the node it is said beside.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Detail {
    /// The upstream node it is about; `None` for the node it is said beside.
    pub upstream: Option<String>,
    pub fact: Fact,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fact {
    /// A required input, by label, that takes no image.
    NotConnected(&'static str),
    /// A file parameter, by label, with no file to read.
    NotSet(&'static str),
    /// The node itself, which the stage defines wrongly, for the reason given.
    Refused(Arc<str>),
    /// An input, by label and with a repeating input's slot, expecting premultiplied colour and
    /// given straight. Its pixels are used unchanged.
    Straight(String),
    /// An input, as for `Straight`, expecting straight colour and given premultiplied.
    AlreadyPremultiplied(String),
    /// A Reader reading this frame of its sequence in place of one outside its range.
    Holds(i64),
}

/// What the node and its upstream lack, in [`missing`]'s order: anything here gives the empty
/// image where it is lacking.
pub fn lacks(network: &Network, node: NodeId) -> Vec<Detail> {
    (missing(network, node).into_iter())
        .map(|(id, missing)| {
            let fact = match missing {
                Missing::Input(input) => Fact::NotConnected(input.label),
                Missing::File(parameter) => Fact::NotSet(parameter.label),
                Missing::Refused(problem) => Fact::Refused(problem),
            };
            detail(network, node, id, fact)
        })
        .collect()
}

/// What may make the node's image at the frame other than meant: each input on it or upstream in
/// the wrong alpha state, then each Reader holding a frame, each said once.
pub fn warnings(network: &Network, files: &Files, node: NodeId, frame: f64) -> Vec<Detail> {
    let mut warnings = Vec::new();
    for (id, slot, expects) in alpha_mismatches(network, node) {
        let consumer = network.node(id).expect("upstream nodes exist");
        let input = (consumer.kind.node_type().inputs.iter())
            .find(|input| input.name == slot.input)
            .expect("a mismatch is on one of the type's inputs");
        let label = match slot.slot {
            0 => input.label.to_owned(),
            slot => format!("{} {slot}", input.label),
        };
        let fact = match expects {
            Expects::Premultiplied => Fact::Straight(label),
            Expects::Straight => Fact::AlreadyPremultiplied(label),
            Expects::Either => unreachable!("an input taking either state meets it"),
        };
        warnings.push(detail(network, node, id, fact));
    }
    for (id, reading) in readings(network, files, node, frame) {
        let Some(read) = reading.held() else {
            continue;
        };
        let held = detail(network, node, id, Fact::Holds(read));
        // A Reader asked for two frames past one end holds the same frame at both.
        if !warnings.contains(&held) {
            warnings.push(held);
        }
    }
    warnings
}

fn detail(network: &Network, beside: NodeId, about: NodeId, fact: Fact) -> Detail {
    let upstream = (about != beside).then(|| {
        let node = network.node(about).expect("upstream nodes exist");
        node.name().to_owned()
    });
    Detail { upstream, fact }
}

impl fmt::Display for Detail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (label, state) = match &self.fact {
            Fact::NotConnected(label) => (*label, "is not connected"),
            Fact::NotSet(label) => (*label, "is not set"),
            Fact::Straight(label) => (label.as_str(), "is straight"),
            Fact::AlreadyPremultiplied(label) => (label.as_str(), "is already premultiplied"),
            Fact::Refused(problem) => {
                return match &self.upstream {
                    Some(name) => write!(f, "{name}: {problem}"),
                    None => write!(f, "{problem}"),
                };
            }
            Fact::Holds(read) => {
                return match &self.upstream {
                    Some(name) => write!(f, "{name} holds frame {read}"),
                    None => write!(f, "holds frame {read}"),
                };
            }
        };
        match &self.upstream {
            Some(name) => write!(f, "{label} of {name} {state}"),
            None => write!(f, "{label} {state}"),
        }
    }
}
