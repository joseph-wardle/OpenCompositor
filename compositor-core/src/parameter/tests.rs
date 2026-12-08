use std::collections::HashSet;
use std::path::Path;

use open_ng::Point;

use super::*;
use crate::nodes::{NodeKind, node_kinds};

fn exposure() -> Node {
    Node::new(NodeKind::Exposure, "Exposure", Point { x: 0.0, y: 0.0 })
}

fn reader() -> Node {
    Node::new(NodeKind::Reader, "Reader", Point { x: 0.0, y: 0.0 })
}

fn stops(node: &Node) -> Option<Value> {
    resolve(node, 1.0).get("stops").cloned()
}

#[test]
fn built_in_descriptions_are_consistent() {
    for kind in node_kinds() {
        let parameters = kind.node_type().parameters;
        let names: HashSet<_> = parameters.iter().map(|parameter| parameter.name).collect();
        assert_eq!(names.len(), parameters.len(), "{kind:?}: names repeat");
        for parameter in parameters {
            if let ParameterKind::Frame {
                default: Some(default),
            } = parameter.kind
            {
                assert!(
                    default.fract() == 0.0 && default.abs() <= FRAME_LIMIT,
                    "{}",
                    parameter.name
                );
            }
            let (defaults, slider, limits) = match &parameter.kind {
                ParameterKind::Float(float) => (
                    std::slice::from_ref(&float.default),
                    &float.slider,
                    &float.limits,
                ),
                ParameterKind::Color(color) => (&color.default[..], &color.slider, &color.limits),
                ParameterKind::Frame { .. }
                | ParameterKind::File(_)
                | ParameterKind::Bool { .. } => {
                    continue;
                }
            };
            assert!(
                limits.start().is_finite() && limits.end().is_finite() && !limits.is_empty(),
                "{}",
                parameter.name
            );
            assert!(
                defaults.iter().all(|default| limits.contains(default)),
                "{}",
                parameter.name
            );
            assert!(
                !slider.is_empty()
                    && limits.contains(slider.start())
                    && limits.contains(slider.end()),
                "{}",
                parameter.name
            );
        }
    }
}

#[test]
fn an_unset_value_resolves_to_its_default() {
    let node = exposure();
    assert_eq!(node.authored_value("stops"), None);
    assert_eq!(stops(&node), Some(Value::Float(0.0)));
}

#[test]
fn a_value_set_to_its_default_stays_set_until_reset() {
    let mut node = exposure();
    node.set_value("stops", Value::Float(1.5)).unwrap();
    assert_eq!(stops(&node), Some(Value::Float(1.5)));

    node.set_value("stops", Value::Float(0.0)).unwrap();
    assert_eq!(node.authored_value("stops"), Some(&Value::Float(0.0)));
    let set_to_default = resolve(&node, 1.0);

    node.reset("stops").unwrap();
    assert_eq!(node.authored_value("stops"), None);
    assert_eq!(resolve(&node, 1.0), set_to_default);
    assert_eq!(node, exposure());
}

#[test]
fn values_the_description_does_not_allow_are_refused() {
    let mut node = exposure();
    node.set_value("stops", Value::Float(2.0)).unwrap();
    let limits = -64.0..=64.0;

    let refusals = [
        ("stops", f64::NAN, ValueError::NotFinite),
        ("stops", f64::INFINITY, ValueError::NotFinite),
        ("stops", 64.5, ValueError::OutOfLimits(limits.clone())),
        ("stops", -100.0, ValueError::OutOfLimits(limits)),
        ("Stops", 1.0, ValueError::UnknownParameter),
    ];
    for (name, value, error) in refusals {
        assert_eq!(
            node.set_value(name, Value::Float(value)),
            Err(error),
            "{name} {value}"
        );
    }
    assert_eq!(
        node.set_value("stops", Value::File(Path::new("a.exr").into())),
        Err(ValueError::WrongKind)
    );
    assert_eq!(node.reset("gain"), Err(ValueError::UnknownParameter));
    assert_eq!(stops(&node), Some(Value::Float(2.0)));

    // A typed value may go beyond the slider, up to the limits.
    node.set_value("stops", Value::Float(64.0)).unwrap();
    assert_eq!(stops(&node), Some(Value::Float(64.0)));
}

#[test]
fn a_file_is_absent_until_set_and_never_empty() {
    let mut node = reader();
    assert_eq!(resolve(&node, 1.0).get("file"), None);

    let refusals = [
        (Value::File(Path::new("").into()), ValueError::EmptyPath),
        (Value::Float(1.0), ValueError::WrongKind),
    ];
    for (value, error) in refusals {
        assert_eq!(
            node.set_value("file", value.clone()),
            Err(error),
            "{value:?}"
        );
    }
    assert_eq!(
        node.set_value("stops", Value::Float(1.0)),
        Err(ValueError::UnknownParameter)
    );
    assert_eq!(node, reader());

    // USD holds asset paths as strings, so a path that is not Unicode would be authored as another.
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let latin1 = Path::new(std::ffi::OsStr::from_bytes(b"/shots/caf\xe9.exr"));
        assert_eq!(
            node.set_value("file", Value::File(latin1.into())),
            Err(ValueError::NotUnicode)
        );
    }

    // Whether the file exists is the read's to say.
    node.set_value("file", Value::File(Path::new("missing.exr").into()))
        .unwrap();
    assert_eq!(
        resolve(&node, 1.0).file("file").map(|path| &**path),
        Some(Path::new("missing.exr"))
    );
    node.reset("file").unwrap();
    assert_eq!(node, reader());
}

#[test]
fn negative_zero_is_stored_as_zero() {
    let mut node = exposure();
    node.set_value("stops", Value::Float(-0.0)).unwrap();
    let stored = resolve(&node, 1.0).float("stops").unwrap();
    assert_eq!(stored.to_bits(), 0.0f64.to_bits());
}

#[test]
fn values_are_equal_when_their_bits_are() {
    let hash = |value: &Value| {
        let mut hasher = std::hash::DefaultHasher::new();
        value.hash(&mut hasher);
        hasher.finish()
    };
    let nan = Value::Float(f64::NAN);
    assert_eq!(nan, nan);
    assert_eq!(hash(&nan), hash(&nan.clone()));
    assert_ne!(Value::Float(-0.0), Value::Float(0.0));
    assert_eq!(Value::Float(0.5), Value::Float(0.5));
    assert_eq!(hash(&Value::Float(0.5)), hash(&Value::Float(0.5)));
    assert_ne!(Value::Float(0.5), Value::File(Path::new("a.exr").into()));

    // A colour, component by component.
    let colour = Value::Color([0.5, f64::NAN, 2.0]);
    assert_eq!(colour, colour.clone());
    assert_eq!(hash(&colour), hash(&colour.clone()));
    assert_ne!(
        Value::Color([-0.0, 1.0, 1.0]),
        Value::Color([0.0, 1.0, 1.0])
    );
    assert_ne!(Value::Color([0.5; 3]), Value::Float(0.5));
}

#[test]
fn a_colour_is_finite_within_its_limits_and_stores_negative_zero_as_zero() {
    let mut node = Node::new(NodeKind::Grade, "Grade", Point { x: 0.0, y: 0.0 });
    assert_eq!(resolve(&node, 1.0).color("gain"), Some([1.0, 1.0, 1.0]));
    for refused in [[f64::NAN, 0.0, 0.0], [0.0, 0.0, f64::INFINITY]] {
        assert_eq!(
            node.set_value("gain", Value::Color(refused)),
            Err(ValueError::NotFinite)
        );
    }
    assert_eq!(
        node.set_value("gain", Value::Float(1.0)),
        Err(ValueError::WrongKind)
    );
    node.set_value("gain", Value::Color([-0.0, f64::MAX, -f64::MAX]))
        .unwrap();
    let stored = resolve(&node, 1.0).color("gain").unwrap();
    assert_eq!(
        stored.map(f64::to_bits),
        [0.0, f64::MAX, -f64::MAX].map(f64::to_bits)
    );
}

#[test]
fn a_frame_is_whole_and_unset_without_a_default() {
    let mut node = reader();
    let resolved = resolve(&node, 1.0);
    assert_eq!(
        (resolved.float("first"), resolved.float("offset")),
        (None, Some(0.0))
    );

    let limits = -FRAME_LIMIT..=FRAME_LIMIT;
    let refusals = [
        (1.5, ValueError::NotWhole),
        (f64::NAN, ValueError::NotFinite),
        (FRAME_LIMIT + 1.0, ValueError::OutOfLimits(limits)),
    ];
    for (value, error) in refusals {
        assert_eq!(
            node.set_value("first", Value::Float(value)),
            Err(error),
            "{value}"
        );
    }
    node.set_value("first", Value::Float(-1001.0)).unwrap();
    node.set_value("offset", Value::Float(-0.0)).unwrap();
    let resolved = resolve(&node, 1.0);
    assert_eq!(resolved.float("first"), Some(-1001.0));
    assert_eq!(
        resolved.float("offset").unwrap().to_bits(),
        0.0f64.to_bits()
    );
}

#[test]
fn a_printf_frame_number_in_a_file_is_stored_as_hashes() {
    let mut node = reader();
    node.set_value("file", Value::File(Path::new("plate.%04d.exr").into()))
        .unwrap();
    assert_eq!(
        node.authored_value("file"),
        Some(&Value::File(Path::new("plate.####.exr").into()))
    );
}
