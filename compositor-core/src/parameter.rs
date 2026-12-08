//! Parameters: what a node type offers to be set, read by the parameter panel, scripts and
//! validation alike, and the values a node resolves to.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::RangeInclusive;
use std::path::Path;
use std::sync::Arc;

use crate::files::with_hashes;
use crate::network::Node;

mod samples;

pub(crate) use samples::{Color, Number, Samples};

/// One parameter of a node type. OpenFX properties beyond these stay in the plugin adapter.
#[derive(Clone, Debug, PartialEq)]
pub struct Parameter {
    /// Unchanged across versions and labels: scripts and authored values address it.
    pub name: &'static str,
    pub label: &'static str,
    pub kind: ParameterKind,
}

/// Each kind carries its own default and limits. Kinds beyond these arrive with their first user.
#[derive(Clone, Debug, PartialEq)]
pub enum ParameterKind {
    Float(FloatParameter),
    /// A whole frame number, within [`FRAME_LIMIT`] of 0. Without a default, what an unset value
    /// means is the node's, as each parameter says.
    Frame {
        default: Option<f64>,
    },
    /// A file, with no default: until one is set, the node has none, and reports a file it reads
    /// as missing. A sequence writes its frame number as a run of `#`; printf's `%04d` is stored
    /// so.
    File(Access),
    Color(ColorParameter),
    /// On or off.
    Bool {
        default: bool,
    },
}

/// Which way a file parameter's file goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    /// The node reads it to make its image.
    Read,
    /// A render writes the node's image to it. The node's image never needs it, so it is never
    /// missing.
    Write,
}

impl ParameterKind {
    /// What an absent value reads as, if anything.
    pub fn default_value(&self) -> Option<Value> {
        match self {
            ParameterKind::Float(float) => Some(Value::Float(float.default)),
            ParameterKind::Frame { default } => default.map(Value::Float),
            ParameterKind::File(_) => None,
            ParameterKind::Color(color) => Some(Value::Color(color.default)),
            ParameterKind::Bool { default } => Some(Value::Bool(*default)),
        }
    }

    /// Whether a value can vary with time. Only a number or a colour can: a Reader scans its
    /// range once, and an animated frame on a time node would be a retime, which this version
    /// does not do.
    pub fn takes_keys(&self) -> bool {
        matches!(self, ParameterKind::Float(_) | ParameterKind::Color(_))
    }
}

/// A real number, as OpenFX's doubles are. Values are always finite.
#[derive(Clone, Debug, PartialEq)]
pub struct FloatParameter {
    pub default: f64,
    /// The range a slider covers. A typed value may go beyond it, as far as the limits.
    pub slider: RangeInclusive<f64>,
    /// The values the node accepts at all.
    pub limits: RangeInclusive<f64>,
}

/// A colour, R, G and B, each a real number within the limits. Values are always finite.
#[derive(Clone, Debug, PartialEq)]
pub struct ColorParameter {
    pub default: [f64; 3],
    /// The range a slider covers, in each component. A typed value may go beyond it, as far as
    /// the limits.
    pub slider: RangeInclusive<f64>,
    /// The values each component accepts at all.
    pub limits: RangeInclusive<f64>,
}

/// How far from 0 a frame parameter may be: far beyond any sequence, and well inside the integers
/// an `f64` holds exactly.
pub const FRAME_LIMIT: f64 = 1e9;

/// One parameter's value, of the kind its description names.
///
/// Two numbers are equal when their bits are, so that a value always equals itself and equal
/// values hash alike, whatever number it holds: `-0` is not `0`, and a NaN equals itself. A
/// node's values are finite with `-0` stored as `0`, so among them this is the numbers' own
/// equality.
#[derive(Clone, Debug)]
pub enum Value {
    /// A number, for a float or a frame.
    Float(f64),
    /// Kept as the artist chose it, never empty. Shared, so cloning a node to move it does not
    /// copy the path. A relative path is read as the layer authoring it anchors it, which
    /// [`resolve`] gives; one no layer anchors is read nowhere.
    File(Arc<Path>),
    /// R, G and B.
    Color([f64; 3]),
    Bool(bool),
}

impl PartialEq for Value {
    fn eq(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::Float(a), Value::Float(b)) => a.to_bits() == b.to_bits(),
            (Value::File(a), Value::File(b)) => a == b,
            (Value::Color(a), Value::Color(b)) => a.map(f64::to_bits) == b.map(f64::to_bits),
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Float(_) | Value::File(_) | Value::Color(_) | Value::Bool(_), _) => false,
        }
    }
}

impl Eq for Value {}

impl Hash for Value {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Value::Float(number) => number.to_bits().hash(state),
            Value::File(path) => path.hash(state),
            Value::Color(color) => color.map(f64::to_bits).hash(state),
            Value::Bool(on) => on.hash(state),
        }
    }
}

/// Checks a value against the named parameter's description. Returns the description's own name,
/// which outlives the caller's, with the value as it is stored.
pub(crate) fn validate(
    parameters: &'static [Parameter],
    name: &str,
    value: Value,
) -> Result<(&'static str, Value), ValueError> {
    let parameter = describe(parameters, name)?;
    let value = match (&parameter.kind, value) {
        (ParameterKind::Float(float), Value::Float(value)) => {
            if !value.is_finite() {
                return Err(ValueError::NotFinite);
            }
            if !float.limits.contains(&value) {
                return Err(ValueError::OutOfLimits(float.limits.clone()));
            }
            // Adding zero turns -0 into 0, so equal values are stored as equal bits and a
            // result's key, which compares values, never tells them apart.
            Value::Float(value + 0.0)
        }
        (ParameterKind::Frame { .. }, Value::Float(frame)) => {
            if !frame.is_finite() {
                return Err(ValueError::NotFinite);
            }
            if frame.fract() != 0.0 {
                return Err(ValueError::NotWhole);
            }
            if frame.abs() > FRAME_LIMIT {
                return Err(ValueError::OutOfLimits(-FRAME_LIMIT..=FRAME_LIMIT));
            }
            Value::Float(frame + 0.0)
        }
        // Whether the file exists is the read's to say.
        (ParameterKind::File(_), Value::File(path)) if path.as_os_str().is_empty() => {
            return Err(ValueError::EmptyPath);
        }
        // USD holds asset paths as strings.
        (ParameterKind::File(_), Value::File(path)) if path.to_str().is_none() => {
            return Err(ValueError::NotUnicode);
        }
        (ParameterKind::File(_), Value::File(path)) => Value::File(with_hashes(path)),
        (ParameterKind::Color(color), Value::Color(components)) => {
            if !components.iter().all(|component| component.is_finite()) {
                return Err(ValueError::NotFinite);
            }
            if !components
                .iter()
                .all(|component| color.limits.contains(component))
            {
                return Err(ValueError::OutOfLimits(color.limits.clone()));
            }
            Value::Color(components.map(|component| component + 0.0))
        }
        (ParameterKind::Bool { .. }, Value::Bool(on)) => Value::Bool(on),
        (
            ParameterKind::Float(_)
            | ParameterKind::Frame { .. }
            | ParameterKind::File(_)
            | ParameterKind::Color(_)
            | ParameterKind::Bool { .. },
            _,
        ) => {
            return Err(ValueError::WrongKind);
        }
    };
    Ok((parameter.name, value))
}

/// The named parameter's description.
pub(crate) fn describe(
    parameters: &'static [Parameter],
    name: &str,
) -> Result<&'static Parameter, ValueError> {
    parameters
        .iter()
        .find(|parameter| parameter.name == name)
        .ok_or(ValueError::UnknownParameter)
}

/// Why a value was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum ValueError {
    /// The node's type has no parameter of that name.
    UnknownParameter,
    /// The value is of another kind than the parameter, such as a number for a file.
    WrongKind,
    NotFinite,
    /// A frame with a fraction.
    NotWhole,
    OutOfLimits(RangeInclusive<f64>),
    EmptyPath,
    NotUnicode,
    /// A relative path set in a project with no file to read it beside.
    Unanchored,
    /// The parameter is animated by what this version cannot edit: a spline or value clips, or
    /// anything on a parameter that takes no keys.
    Animated,
    /// A key on a parameter that takes none, as a Reader's.
    NoKeys,
    /// A key that is no whole number, or beyond an `int`, where the parameter's file types it
    /// `int`: nothing is retyped under time samples.
    NotInt,
}

impl fmt::Display for ValueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ValueError::UnknownParameter => write!(f, "no such parameter"),
            ValueError::WrongKind => write!(f, "the value is of another kind"),
            ValueError::NotFinite => write!(f, "the value is not a finite number"),
            ValueError::NotWhole => write!(f, "the value is not a whole frame"),
            ValueError::OutOfLimits(limits) => write!(
                f,
                "the value is outside {} to {}",
                limits.start(),
                limits.end()
            ),
            ValueError::EmptyPath => write!(f, "the path is empty"),
            ValueError::NotUnicode => write!(f, "the path is not Unicode"),
            ValueError::Unanchored => write!(
                f,
                "a relative path needs the project saved, to read beside it"
            ),
            ValueError::Animated => write!(
                f,
                "the parameter is animated in a way this version cannot edit"
            ),
            ValueError::NoKeys => write!(f, "the parameter takes no keys"),
            ValueError::NotInt => write!(
                f,
                "its file types the parameter int, whose keys are whole numbers"
            ),
        }
    }
}

impl std::error::Error for ValueError {}

/// A node's values as evaluation sees them, in description order: one per parameter that has a
/// value or a default.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Resolved {
    values: Vec<(&'static str, Value)>,
}

impl Resolved {
    pub fn get(&self, name: &str) -> Option<&Value> {
        self.values
            .iter()
            .find(|(parameter, _)| *parameter == name)
            .map(|(_, value)| value)
    }

    /// The named value if it is a number.
    pub fn float(&self, name: &str) -> Option<f64> {
        match self.get(name)? {
            &Value::Float(value) => Some(value),
            Value::File(_) | Value::Color(_) | Value::Bool(_) => None,
        }
    }

    /// The named value if it is a file.
    pub fn file(&self, name: &str) -> Option<&Arc<Path>> {
        match self.get(name)? {
            Value::File(path) => Some(path),
            Value::Float(_) | Value::Color(_) | Value::Bool(_) => None,
        }
    }

    /// The named value if it is a colour.
    pub fn color(&self, name: &str) -> Option<[f64; 3]> {
        match self.get(name)? {
            &Value::Color(color) => Some(color),
            Value::Float(_) | Value::File(_) | Value::Bool(_) => None,
        }
    }

    /// The named value if it is on or off.
    pub fn bool(&self, name: &str) -> Option<bool> {
        match self.get(name)? {
            &Value::Bool(on) => Some(on),
            Value::Float(_) | Value::File(_) | Value::Color(_) => None,
        }
    }
}

/// The boundary between what was authored and what executes: the node's authored values over its
/// version's defaults, each relative file anchored to the layer that authored it, and each
/// animated value as USD reads its time samples at the frame.
///
/// Setting a value equal to its default and resetting it resolve alike, though only the first
/// keeps the value authored. A frame at which an animated parameter's samples are blocked
/// resolves as an absent value does.
pub fn resolve(node: &Node, frame: f64) -> Resolved {
    // Between two samples inside the limits, rounding can land an ulp outside. Adding zero
    // stores equal values as equal bits, as validation does.
    let within = |number: f64, limits: &RangeInclusive<f64>| {
        number.clamp(*limits.start(), *limits.end()) + 0.0
    };
    let values = (node.kind.node_type().parameters)
        .iter()
        .filter_map(|parameter| {
            let sampled = || {
                Some(
                    match (&parameter.kind, node.samples(parameter.name)?.at(frame)?) {
                        (ParameterKind::Float(float), Value::Float(number)) => {
                            Value::Float(within(number, &float.limits))
                        }
                        (ParameterKind::Color(color), Value::Color(components)) => Value::Color(
                            components.map(|component| within(component, &color.limits)),
                        ),
                        // Compiling refuses samples of any other kind.
                        (_, value) => value,
                    },
                )
            };
            let value = match node.anchored(parameter.name) {
                Some(path) => Value::File(path.clone()),
                None => sampled()
                    .or_else(|| node.authored_value(parameter.name).cloned())
                    .or_else(|| parameter.kind.default_value())?,
            };
            Some((parameter.name, value))
        })
        .collect();
    Resolved { values }
}

#[cfg(test)]
mod tests;
