//! The stage compiled to the network, kept current from the stage's change notices. The form it
//! reads is [`author`](crate::author)'s.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use imbl::OrdMap;
use open_ng::Point;
use openusd::sdf;
use openusd::usd::{Attribute, CommittedChange, ResolveInfoSource, Stage};
use openusd::vt;

use crate::author::{COMP_TYPE, ColorType, OUTPUT, POSITION};
use crate::network::{InputSlot, MAX_SLOTS, Network, Node, NodeId, Timeline, TimelineError};
use crate::nodes::NodeKind;
use crate::parameter::{
    Color, Number, Parameter, ParameterKind, Samples, Value, describe, validate,
};

const IN_CYCLE: &str = "takes its own image, through a cycle of wires";

/// Session IDs by prim path. A node returning through undo or redo is the node it was: a path
/// names the node that last took it, and that node's leaving it by an undo gives the path back
/// to the node before. A renamed node keeps its ID at its new path, and a path it alone has had
/// names it still.
#[derive(Clone, Debug, Default)]
pub(crate) struct Ids {
    /// The nodes that have taken each path, the last of them the one it names.
    by_path: HashMap<sdf::Path, Vec<NodeId>>,
    /// By ID, from 1.
    paths: Vec<sdf::Path>,
}

impl Ids {
    pub(crate) fn intern(&mut self, path: &sdf::Path) -> NodeId {
        if let Some(id) = self.get(path) {
            return id;
        }
        self.paths.push(path.clone());
        let id = NodeId(self.paths.len() as u64);
        self.by_path.insert(path.clone(), vec![id]);
        id
    }

    pub(crate) fn contains(&self, path: &sdf::Path) -> bool {
        self.by_path.contains_key(path)
    }

    /// The node a path names, which may have left it since.
    pub(crate) fn get(&self, path: &sdf::Path) -> Option<NodeId> {
        self.by_path.get(path)?.last().copied()
    }

    /// Moves the node to `path`, which then names it. The path it leaves goes back to the node
    /// that had it before, if one did, so that undoing a rename onto a deleted node's name lets
    /// the next undo bring that node back as itself.
    pub(crate) fn rename(&mut self, id: NodeId, path: &sdf::Path) {
        let index = usize::try_from(id.0 - 1).expect("an ID from 1");
        let left = std::mem::replace(&mut self.paths[index], path.clone());
        if let Some(owners) = self.by_path.get_mut(&left)
            && owners.len() > 1
            && let Some(last) = owners.iter().rposition(|&owner| owner == id)
        {
            owners.remove(last);
        }
        let owners = self.by_path.entry(path.clone()).or_default();
        if owners.last() != Some(&id) {
            owners.push(id);
        }
    }

    pub(crate) fn path(&self, id: NodeId) -> Option<&sdf::Path> {
        let index = usize::try_from(id.0.checked_sub(1)?).ok()?;
        self.paths.get(index)
    }
}

/// The prim paths the stage reported changed since the last update.
#[derive(Debug, Default)]
struct Notices {
    /// Each to be read again with everything beneath it.
    resynced: Vec<sdf::Path>,
    /// Each to be read again alone.
    changed: Vec<sdf::Path>,
}

/// Compiles the stage's comp root to the network and keeps it current.
///
/// A node depends on its own prim and on the prims its inputs connect to, whose type and
/// activity decide whether a connection reaches a node's image; a notice rebuilds the nodes that
/// read what it names. Cycles are judged over the whole network, only when a connection or a
/// node changed.
#[derive(Debug)]
pub(crate) struct Compiler {
    /// The comp root, the prim whose children are the nodes.
    comp: Option<sdf::Path>,
    ids: Ids,
    /// Each node as its own prim defines it.
    defined: OrdMap<NodeId, Arc<Node>>,
    /// The nodes whose connections each prim's type and activity decide, by that prim.
    dependents: BTreeMap<sdf::Path, BTreeSet<NodeId>>,
    /// The prims each node depends on besides its own, to forget them when it is read again.
    dependencies: BTreeMap<NodeId, Vec<sdf::Path>>,
    /// The nodes in a cycle, refused in the network.
    in_cycles: BTreeSet<NodeId>,
    network: Network,
    timeline: Timeline,
    timeline_error: Option<TimelineError>,
    notices: Rc<RefCell<Notices>>,
}

impl Compiler {
    /// Compiles the whole stage and watches it for changes, continuing the IDs given: a path one
    /// names keeps its ID.
    pub(crate) fn new(stage: &Stage, ids: Ids) -> Compiler {
        let notices = Rc::new(RefCell::new(Notices::default()));
        let sink = notices.clone();
        stage
            .add_sink(move |_: &Stage, change: &CommittedChange<'_>| {
                let mut notices = sink.borrow_mut();
                notices.resynced.extend_from_slice(change.resynced);
                let changed = (change.changed_info_only.iter()).chain(change.recomposed);
                notices.changed.extend(changed.cloned());
            })
            .expect("a new stage is not being edited");
        let mut compiler = Compiler {
            comp: None,
            ids,
            defined: OrdMap::new(),
            dependents: BTreeMap::new(),
            dependencies: BTreeMap::new(),
            in_cycles: BTreeSet::new(),
            network: Network::default(),
            timeline: Timeline::default(),
            timeline_error: None,
            notices,
        };
        compiler
            .notices
            .borrow_mut()
            .resynced
            .push(sdf::Path::abs_root());
        compiler.update(stage);
        compiler
    }

    pub(crate) fn network(&self) -> &Network {
        &self.network
    }

    pub(crate) fn comp(&self) -> Option<&sdf::Path> {
        self.comp.as_ref()
    }

    pub(crate) fn ids(&self) -> &Ids {
        &self.ids
    }

    pub(crate) fn intern(&mut self, path: &sdf::Path) -> NodeId {
        self.ids.intern(path)
    }

    /// Moves the node to `path` before an update reads the stage there.
    pub(crate) fn rename(&mut self, id: NodeId, path: &sdf::Path) {
        self.ids.rename(id, path);
    }

    /// The project's frames and rate: the root layer's, or the default's where it authors none or
    /// authors a timeline that is refused.
    pub(crate) fn timeline(&self) -> Timeline {
        self.timeline
    }

    /// Why the authored timeline was refused, if it was.
    pub(crate) fn timeline_error(&self) -> Option<TimelineError> {
        self.timeline_error
    }

    /// Brings the network up to date with what the stage reported since the last update. Returns
    /// whether it reported anything, which may change no node.
    pub(crate) fn update(&mut self, stage: &Stage) -> bool {
        let notices = std::mem::take(&mut *self.notices.borrow_mut());
        if notices.resynced.is_empty() && notices.changed.is_empty() {
            return false;
        }
        self.read_timeline(stage);
        let comp_resynced = (notices.resynced.iter())
            .any(|path| path.is_abs_root() || self.comp.as_ref().is_none_or(|comp| comp == path));
        let mut everything = comp_resynced;
        // The default prim is a field of `/`, which changes without a resync.
        if comp_resynced || notices.changed.iter().any(sdf::Path::is_abs_root) {
            let comp = discover_comp(stage);
            everything |= comp != self.comp;
            self.comp = comp;
        }
        let mut dirty: BTreeSet<sdf::Path> = BTreeSet::new();
        if let Some(comp) = &self.comp {
            for path in notices.resynced.iter().chain(&notices.changed) {
                dirty.extend(node_ancestor(comp, &path.prim_path()));
            }
        }
        if everything {
            dirty.extend(
                self.defined
                    .keys()
                    .filter_map(|&id| self.ids.path(id).cloned()),
            );
            if let Some(comp) = &self.comp {
                let children = (stage.prim(comp.clone()).ok())
                    .and_then(|prim| prim.children().ok())
                    .unwrap_or_default();
                dirty.extend(children.iter().map(|child| child.path().clone()));
            }
        }
        let dependents: Vec<NodeId> = (dirty.iter())
            .filter_map(|path| self.dependents.get(path))
            .flatten()
            .copied()
            .collect();
        dirty.extend(
            dependents
                .into_iter()
                .filter_map(|id| self.ids.path(id).cloned()),
        );
        let mut rewired = false;
        for path in dirty {
            let id = self.ids.intern(&path);
            // A path its node has left, which it is no longer read from.
            if self.ids.path(id) != Some(&path) {
                continue;
            }
            self.forget_dependencies(id);
            let node = self.define(stage, id, &path).map(Arc::new);
            let before = match &node {
                Some(node) => self.defined.insert(id, node.clone()),
                None => self.defined.remove(&id),
            };
            rewired |= match (&before, &node) {
                (Some(before), Some(after)) => !before.inputs().eq(after.inputs()),
                (None, None) => false,
                _ => true,
            };
        }
        if rewired {
            self.in_cycles = cycles(&self.defined);
        }
        self.network.nodes = self.defined.clone();
        for &id in &self.in_cycles {
            let node = (self.network.nodes.get_mut(&id)).expect("cycles are of nodes");
            Arc::make_mut(node).refuse(IN_CYCLE);
        }
        true
    }

    fn forget_dependencies(&mut self, id: NodeId) {
        for prim in self.dependencies.remove(&id).unwrap_or_default() {
            if let Some(dependents) = self.dependents.get_mut(&prim) {
                dependents.remove(&id);
                if dependents.is_empty() {
                    self.dependents.remove(&prim);
                }
            }
        }
    }

    fn read_timeline(&mut self, stage: &Stage) {
        let authored = |field: &str| match stage.stage_metadata(field) {
            Ok(Some(value)) => number(&value).map(Number::value),
            _ => None,
        };
        let default = Timeline::default();
        let first = authored("startTimeCode").unwrap_or(default.first());
        let last = authored("endTimeCode").unwrap_or(default.last());
        // A frame is a time code, so the rate is the time codes in a second, which USD reads
        // from `framesPerSecond` where `timeCodesPerSecond` is not authored.
        let rate = stage.time_codes_per_second();
        match default
            .with_range(first, last)
            .and_then(|timeline| timeline.with_rate(rate))
        {
            Ok(timeline) => {
                self.timeline = timeline;
                self.timeline_error = None;
            }
            Err(error) => {
                self.timeline = default;
                self.timeline_error = Some(error);
            }
        }
    }

    /// The node a prim defines, refused for any of its own faults, or `None` if the prim is no
    /// node. Records which other prims decide its connections.
    fn define(&mut self, stage: &Stage, id: NodeId, path: &sdf::Path) -> Option<Node> {
        if path.parent().as_ref() != self.comp.as_ref() {
            return None;
        }
        let prim = stage.prim(path.clone()).ok()?;
        let kind = node_kind(&prim)?;
        let position = (stage.attribute(path.append_property(POSITION).ok()?).ok())
            .and_then(|attribute| attribute.get::<vt::Value>().ok().flatten())
            .and_then(|value| match value {
                vt::Value::Vec2f(position) => Some(Point {
                    x: position.x,
                    y: position.y,
                }),
                vt::Value::Vec2d(position) => Some(Point {
                    x: position.x as f32,
                    y: position.y as f32,
                }),
                _ => None,
            })
            .unwrap_or(Point { x: 0.0, y: 0.0 });
        let mut node = Node::new(kind.clone(), path.name().unwrap_or_default(), position);
        if !prim.is_active().unwrap_or(false) {
            node.deactivate();
        }
        let mut dependencies = Vec::new();
        for property in prim.property_names().unwrap_or_default() {
            let Some(name) = property.as_str().strip_prefix("inputs:") else {
                continue;
            };
            let Some(attribute) = (path.append_property(property.as_str()).ok())
                .and_then(|property| stage.attribute(property).ok())
            else {
                continue;
            };
            if let Ok(parameter) = describe(kind.node_type().parameters, name) {
                match animation(&attribute) {
                    Animation::None => {}
                    Animation::Samples => {
                        match samples(&kind, parameter, &attribute) {
                            Ok(Some(samples)) => node.animate(parameter.name, samples),
                            Ok(None) => {}
                            Err(problem) => node.refuse(problem),
                        }
                        continue;
                    }
                    unread @ (Animation::Clips | Animation::Spline) => {
                        node.refuse(format!(
                            "{} is animated by {}, which this version cannot evaluate",
                            parameter.label,
                            match unread {
                                Animation::Clips => "value clips",
                                _ => "a spline",
                            }
                        ));
                        continue;
                    }
                }
                let Ok(Some(authored)) = attribute.get::<vt::Value>() else {
                    continue;
                };
                let value = match (&parameter.kind, &authored) {
                    (ParameterKind::File(_), vt::Value::AssetPath(asset)) => {
                        Value::File(Path::new(asset.authored_path.as_str()).into())
                    }
                    (ParameterKind::Float(_) | ParameterKind::Frame { .. }, value) => {
                        match number(value).map(Number::value) {
                            Some(number) => Value::Float(number),
                            None => {
                                node.refuse(wrong_type(parameter.label, &attribute, "a number"));
                                continue;
                            }
                        }
                    }
                    (ParameterKind::File(_), _) => {
                        node.refuse(wrong_type(parameter.label, &attribute, "a file"));
                        continue;
                    }
                    (ParameterKind::Bool { .. }, &vt::Value::Bool(on)) => Value::Bool(on),
                    (ParameterKind::Bool { .. }, _) => {
                        node.refuse(wrong_type(parameter.label, &attribute, "a bool"));
                        continue;
                    }
                    (ParameterKind::Color(_), value) => match color(&attribute, value) {
                        Some(color) => Value::Color(color.value()),
                        None => {
                            node.refuse(wrong_type(parameter.label, &attribute, "a colour"));
                            continue;
                        }
                    },
                };
                match node.set_value(parameter.name, value) {
                    Ok(()) => {
                        if let Some(anchored) = anchored(&node, parameter.name, &attribute) {
                            node.anchor(parameter.name, anchored);
                        }
                    }
                    Err(error) => node.refuse(format!("{}: {error}", parameter.label)),
                }
                continue;
            }
            let Some(slot) = input_slot(&kind, name) else {
                if let Some(repeating) = (kind.node_type().inputs.iter())
                    .find(|input| input.repeating && name.starts_with(input.name))
                {
                    node.refuse(format!(
                        "inputs:{name} is not a slot of {}: slots are inputs:{}1 to inputs:{}{MAX_SLOTS}",
                        repeating.label, repeating.name, repeating.name
                    ));
                }
                continue;
            };
            let label = slot_label(&kind, slot);
            let targets = attribute.connections().unwrap_or_default();
            let invalid = invalid_connection(stage, self.comp.as_ref(), &targets);
            let [target] = targets.as_slice() else {
                if let Some(invalid) = invalid {
                    node.refuse(format!("{label}: {invalid}"));
                }
                continue;
            };
            let source = target.prim_path();
            dependencies.push(source.clone());
            match invalid {
                None => node.connect(slot, self.ids.intern(&source)),
                Some(invalid) => node.refuse(format!(
                    "{label} is connected to {}, but {invalid}",
                    target.as_str()
                )),
            }
        }
        for prim in &dependencies {
            self.dependents.entry(prim.clone()).or_default().insert(id);
        }
        self.dependencies.insert(id, dependencies);
        Some(node)
    }
}

/// Why an input's connections give it no node's image. As UsdShade reports a connection to no
/// valid source, it is the path the input names, never a node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvalidConnection {
    /// An input takes one connection.
    Several(usize),
    NoPrim,
    /// A prim of no node type, or one beneath a node.
    NotANode,
    /// A node's property other than its image.
    NotAnImage,
    OutsideComp,
}

impl fmt::Display for InvalidConnection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InvalidConnection::Several(count) => {
                write!(f, "it has {count} connections, and an input takes one")
            }
            InvalidConnection::NoPrim => write!(f, "no prim is there"),
            InvalidConnection::NotANode => write!(f, "the prim is no node"),
            InvalidConnection::NotAnImage => write!(f, "it is not the node's image"),
            InvalidConnection::OutsideComp => write!(f, "it is outside the comp"),
        }
    }
}

impl std::error::Error for InvalidConnection {}

/// Why connections to `targets` give an input of a node under the comp root `comp` no image, or
/// `None` if they give it one, or there are none.
pub(crate) fn invalid_connection(
    stage: &Stage,
    comp: Option<&sdf::Path>,
    targets: &[sdf::Path],
) -> Option<InvalidConnection> {
    let target = match targets {
        [] => return None,
        [target] => target,
        targets => return Some(InvalidConnection::Several(targets.len())),
    };
    let source = target.prim_path();
    let Some(comp) = comp.filter(|comp| source.has_prefix(comp) && source != **comp) else {
        return Some(InvalidConnection::OutsideComp);
    };
    let prim = (stage.prim(source.clone()).ok()).filter(|prim| prim.is_valid().unwrap_or(false));
    let Some(prim) = prim else {
        return Some(InvalidConnection::NoPrim);
    };
    let kind = (prim.type_name().ok().flatten()).and_then(|name| NodeKind::of_type(name.as_str()));
    if source.parent().as_ref() != Some(comp) || kind.is_none() {
        return Some(InvalidConnection::NotANode);
    }
    match target.split_property() {
        Some((_, property)) if property == OUTPUT => None,
        _ => Some(InvalidConnection::NotAnImage),
    }
}

/// A relative file the node authors, anchored to the layer whose opinion won, as USD anchors
/// it: a path opening with `.` beside that layer, and a search path there only if it names a
/// file there. `None` for an absolute path, and for one no layer anchors: an anonymous layer's,
/// or a search path naming nothing beside its layer.
fn anchored(node: &Node, parameter: &str, attribute: &Attribute) -> Option<Arc<Path>> {
    let Some(Value::File(file)) = node.authored_value(parameter) else {
        return None;
    };
    if file.is_absolute() {
        return None;
    }
    let authored = file
        .to_str()
        .expect("validation refuses a path that is not Unicode");
    let info = attribute.resolve_info().ok()?;
    let layer = &info.spec_site()?.layer;
    // USD would read it from the working directory.
    if layer.is_anonymous() {
        return None;
    }
    let anchored = layer.absolute_path(authored).ok()?;
    let anchored = Path::new(&anchored);
    anchored.is_absolute().then(|| anchored.into())
}

/// The comp root the graph shows: the default prim if it is a comp, else the first comp at the
/// top of the stage.
fn discover_comp(stage: &Stage) -> Option<sdf::Path> {
    let is_comp = |path: &sdf::Path| {
        (stage.prim(path.clone()).ok())
            .and_then(|prim| prim.type_name().ok().flatten())
            .is_some_and(|type_name| type_name.as_str() == COMP_TYPE)
    };
    let top = |name: &str| sdf::Path::abs_root().append_path(name).ok();
    if let Some(path) = stage.default_prim().and_then(|name| top(name.as_str()))
        && is_comp(&path)
    {
        return Some(path);
    }
    (stage.root_prims().unwrap_or_default().iter())
        .filter_map(|name| top(name.as_str()))
        .find(is_comp)
}

/// The child of `comp` that `prim` is or lies beneath, if it is beneath `comp`.
fn node_ancestor(comp: &sdf::Path, prim: &sdf::Path) -> Option<sdf::Path> {
    (prim.ancestors()).find(|ancestor| ancestor.parent().as_ref() == Some(comp))
}

/// The kind of node a prim is, if it is a prim of a known type, active or not.
fn node_kind(prim: &openusd::usd::Prim) -> Option<NodeKind> {
    if !prim.is_valid().unwrap_or(false) {
        return None;
    }
    NodeKind::of_type(prim.type_name().ok()??.as_str())
}

/// A number of any type a `double` parameter reads, in its own type.
fn number(value: &vt::Value) -> Option<Number> {
    match *value {
        vt::Value::Double(number) => Some(Number::Double(number)),
        vt::Value::Float(number) => Some(Number::Float(number)),
        vt::Value::Half(number) => Some(Number::Half(number)),
        vt::Value::Int(number) => Some(Number::Int(number)),
        _ => None,
    }
}

/// A colour parameter's value, R, G and B in its own type, if the attribute is typed a colour:
/// a `float3` or a `vector3f` holds the same triple in another role, and is refused, as USD and
/// MaterialX keep role.
fn color(attribute: &Attribute, value: &vt::Value) -> Option<Color> {
    ColorType::of_type(&attribute.type_name().ok()??)?;
    match *value {
        vt::Value::Vec3f(color) => Some(Color::Float([color.x, color.y, color.z])),
        vt::Value::Vec3d(color) => Some(Color::Double([color.x, color.y, color.z])),
        vt::Value::Vec3h(color) => Some(Color::Half([color.x, color.y, color.z])),
        _ => None,
    }
}

/// What makes an attribute's value vary with time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Animation {
    None,
    /// Time samples, the strongest value opinion.
    Samples,
    Clips,
    Spline,
}

/// How an attribute's strongest value opinion varies with time, if it does.
pub(crate) fn animation(attribute: &Attribute) -> Animation {
    let sampled = match attribute.resolve_info().map(|info| info.source()) {
        Ok(ResolveInfoSource::ValueClips) => return Animation::Clips,
        Ok(ResolveInfoSource::TimeSamples) => true,
        _ => false,
    };
    // The crate holds a spline without resolving it. USD reads one before the default beside it
    // and after the samples beside it.
    (attribute.property_stack().unwrap_or_default().iter())
        .find_map(|site| {
            let layer = site.layer.borrow();
            let has = |key: sdf::FieldKey| layer.data().has_field(&site.path, key.as_str());
            if sampled && has(sdf::FieldKey::TimeSamples) {
                Some(Animation::Samples)
            } else if has(sdf::FieldKey::Spline) {
                Some(Animation::Spline)
            } else {
                has(sdf::FieldKey::Default).then_some(Animation::None)
            }
        })
        .unwrap_or(if sampled {
            Animation::Samples
        } else {
            Animation::None
        })
}

/// Whether an attribute's value varies with time: its strongest value opinion is time samples,
/// value clips or a spline.
pub(crate) fn is_animated(attribute: &Attribute) -> bool {
    animation(attribute) != Animation::None
}

/// An animated parameter's composed samples in stage time, each checked as a value of the
/// parameter is, or why they are refused. `Ok(None)` if there are none after all.
fn samples(
    kind: &NodeKind,
    parameter: &'static Parameter,
    attribute: &Attribute,
) -> Result<Option<Samples>, String> {
    let label = parameter.label;
    match parameter.kind {
        ParameterKind::Float(_) => checked_samples(kind, parameter, attribute, |value| {
            let number = number(value).ok_or_else(|| wrong_type(label, attribute, "a number"))?;
            Ok((number, Value::Float(number.value())))
        })
        .map(Samples::numbers),
        ParameterKind::Color(_) => checked_samples(kind, parameter, attribute, |value| {
            let color =
                color(attribute, value).ok_or_else(|| wrong_type(label, attribute, "a colour"))?;
            Ok((color, Value::Color(color.value())))
        })
        .map(Samples::colors),
        ParameterKind::Frame { .. } | ParameterKind::File(_) | ParameterKind::Bool { .. } => {
            Err(format!(
                "{label} is animated, which this version cannot evaluate for a {}",
                kind.node_type().label
            ))
        }
    }
}

/// An attribute's composed samples, each read as one of the parameter's, with the value it is,
/// and checked as that value of the parameter.
fn checked_samples<T>(
    kind: &NodeKind,
    parameter: &'static Parameter,
    attribute: &Attribute,
    read: impl Fn(&vt::Value) -> Result<(T, Value), String>,
) -> Result<Vec<(f64, Option<T>)>, String> {
    let composed = (attribute.time_samples().ok().flatten()).unwrap_or_default();
    (composed.into_iter())
        .map(|(time, value)| {
            if matches!(value, vt::Value::ValueBlock | vt::Value::None) {
                return Ok((time, None));
            }
            let (sample, value) = read(&value)?;
            validate(kind.node_type().parameters, parameter.name, value)
                .map_err(|error| format!("{} at frame {time}: {error}", parameter.label))?;
            Ok((time, Some(sample)))
        })
        .collect()
}

fn wrong_type(label: &str, attribute: &Attribute, wanted: &str) -> String {
    let found = (attribute.type_name().ok().flatten()).map_or_else(
        || "nothing".to_owned(),
        |type_name| type_name.as_str().to_owned(),
    );
    format!("{label} is authored as {found}, not {wanted}")
}

/// The input slot an `inputs:` attribute name is, as the kind declares it.
pub(crate) fn input_slot(kind: &NodeKind, name: &str) -> Option<InputSlot<'static>> {
    kind.node_type().inputs.iter().find_map(|input| {
        if !input.repeating {
            return (input.name == name).then_some(InputSlot {
                input: input.name,
                slot: 0,
            });
        }
        let digits = name.strip_prefix(input.name)?;
        let well_spelled = !digits.starts_with('0') && digits.bytes().all(|b| b.is_ascii_digit());
        let slot: u32 = digits.parse().ok().filter(|_| well_spelled)?;
        (1..=MAX_SLOTS).contains(&slot).then_some(InputSlot {
            input: input.name,
            slot,
        })
    })
}

pub(crate) fn slot_label(kind: &NodeKind, slot: InputSlot<'_>) -> String {
    let label = (kind.node_type().inputs.iter())
        .find(|input| input.name == slot.input)
        .map_or(slot.input, |input| input.label);
    InputSlot {
        input: label,
        slot: slot.slot,
    }
    .to_string()
}

/// The nodes in a cycle of wires, a node wired to itself included: the members of each strongly
/// connected component with a cycle, by Tarjan's algorithm, without recursion.
fn cycles(nodes: &OrdMap<NodeId, Arc<Node>>) -> BTreeSet<NodeId> {
    let sources = |id: NodeId| -> Vec<NodeId> {
        (nodes.get(&id).into_iter())
            .flat_map(|node| node.inputs().map(|(_, source)| source))
            .collect()
    };
    let mut search = Tarjan::default();
    let mut in_cycles = BTreeSet::new();
    for &start in nodes.keys() {
        if search.order.contains_key(&start) {
            continue;
        }
        search.enter(start);
        let mut work = vec![(start, sources(start))];
        while let Some((id, pending)) = work.last_mut() {
            let id = *id;
            if let Some(source) = pending.pop() {
                match search.order.get(&source) {
                    None => {
                        search.enter(source);
                        work.push((source, sources(source)));
                    }
                    Some(&order) if search.on_stack.contains(&source) => search.lower(id, order),
                    Some(_) => {}
                }
                continue;
            }
            work.pop();
            let low = search.low[&id];
            if let Some(&(parent, _)) = work.last() {
                search.lower(parent, low);
            }
            if low == search.order[&id] {
                let mut component = Vec::new();
                loop {
                    let member = search.stack.pop().expect("the component is on the stack");
                    search.on_stack.remove(&member);
                    component.push(member);
                    if member == id {
                        break;
                    }
                }
                if component.len() > 1 || sources(id).contains(&id) {
                    in_cycles.extend(component);
                }
            }
        }
    }
    in_cycles
}

#[derive(Default)]
struct Tarjan {
    /// Each node's place in the search.
    order: BTreeMap<NodeId, usize>,
    /// The earliest place reachable from each node through nodes still on the stack.
    low: BTreeMap<NodeId, usize>,
    stack: Vec<NodeId>,
    on_stack: BTreeSet<NodeId>,
}

impl Tarjan {
    fn enter(&mut self, id: NodeId) {
        let order = self.order.len();
        self.order.insert(id, order);
        self.low.insert(id, order);
        self.stack.push(id);
        self.on_stack.insert(id);
    }

    fn lower(&mut self, id: NodeId, to: usize) {
        let low = self.low.get_mut(&id).expect("entered");
        *low = (*low).min(to);
    }
}
