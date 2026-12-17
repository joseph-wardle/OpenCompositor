//! Rendering Writers' images to their files over a range of frames, for the command line and the
//! GUI alike. Nothing is written until every check has passed; a frame is written beside its file
//! and renamed over it, so no file is ever left half-written under its own name.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ffi::OsString;
use std::fmt;
use std::fs::File;
use std::io::{self, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use crate::details::{Detail, lacks, warnings};
use crate::encode::{EXR_ENCODING, EncodeError, encode_exr};
use crate::evaluate::{EvalError, Evaluator, GpuEvaluation, ResultKey, result_key};
use crate::files::{Files, Pattern, Scan, readings};
use crate::image::Image;
use crate::network::{Network, NodeId, TimelineError};
use crate::nodes::NodeKind;
use crate::parameter::resolve;
use crate::session::Session;

/// Whole frames, first to last, both included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frames {
    pub first: i64,
    pub last: i64,
}

impl Frames {
    /// Frames written `FIRST-LAST` with whole signed numbers, one `-` joining them: `1001-1100`,
    /// `-10--5`, or one frame as `1001-1001`.
    pub fn parse(text: &str) -> Result<Frames, FramesError> {
        // The joining `-` is the first one after a digit.
        let join = (text.char_indices().skip(1))
            .find(|&(index, c)| c == '-' && text.as_bytes()[index - 1].is_ascii_digit())
            .map(|(index, _)| index)
            .ok_or(FramesError::Unreadable)?;
        let whole = |number: &str| {
            let digits = number.strip_prefix('-').unwrap_or(number);
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                return Err(FramesError::Unreadable);
            }
            number.parse().map_err(|_| FramesError::Unreadable)
        };
        let frames = Frames {
            first: whole(&text[..join])?,
            last: whole(&text[join + 1..])?,
        };
        if frames.last < frames.first {
            return Err(FramesError::LastBeforeFirst);
        }
        Ok(frames)
    }

    /// Every whole frame in the session's range, from the first whole frame inside it to the
    /// last. Refused where the stage's range was refused, since the session then plays the
    /// default's.
    pub fn of_stage(session: &Session) -> Result<Frames, RenderError> {
        if let Some(error) = session.timeline_error() {
            return Err(RenderError::StageRange(error));
        }
        let timeline = session.timeline();
        let (first, last) = (timeline.first().ceil(), timeline.last().floor());
        if last < first {
            return Err(RenderError::NoWholeFrame {
                first: timeline.first(),
                last: timeline.last(),
            });
        }
        // A range wider than an `i64` has no frame to render that a file can name anyway.
        Ok(Frames {
            first: first as i64,
            last: last as i64,
        })
    }

    fn all(self) -> impl Iterator<Item = i64> {
        self.first..=self.last
    }

    fn is_one(self) -> bool {
        self.first == self.last
    }
}

/// Why `--frames` was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FramesError {
    Unreadable,
    LastBeforeFirst,
}

impl fmt::Display for FramesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FramesError::Unreadable => f.write_str(
                "frames are whole numbers written FIRST-LAST, as 1001-1100, -10--5 or 1001-1001",
            ),
            FramesError::LastBeforeFirst => f.write_str("the last frame is before the first"),
        }
    }
}

/// The Writers among the nodes chosen, or if none is a Writer every active one, in the
/// network's order: other nodes chosen are left out, as a selection holding a whole branch has
/// them. A chosen Writer that is inactive is refused, and so is having no active Writer at all.
pub fn writers(network: &Network, chosen: &[NodeId]) -> Result<Vec<NodeId>, RenderError> {
    let all: Vec<(NodeId, &str, bool)> = (network.nodes())
        .filter(|(_, node)| node.kind == NodeKind::Writer)
        .map(|(id, node)| (id, node.name(), node.is_active()))
        .collect();
    let picked: Vec<_> = (all.iter())
        .filter(|(id, ..)| chosen.contains(id))
        .collect();
    if picked.is_empty() {
        let active: Vec<NodeId> = (all.iter())
            .filter(|&&(_, _, active)| active)
            .map(|&(id, ..)| id)
            .collect();
        if active.is_empty() {
            let inactive = all.iter().map(|&(_, name, _)| name.to_owned()).collect();
            return Err(RenderError::NoActiveWriter { inactive });
        }
        return Ok(active);
    }
    if let Some((_, name, _)) = picked.iter().find(|&&&(_, _, active)| !active) {
        return Err(RenderError::InactiveWriter((*name).to_owned()));
    }
    Ok(picked.iter().map(|&&(id, ..)| id).collect())
}

/// The Writer of that name, as the command line names one.
pub fn writer_named(network: &Network, name: &str) -> Result<NodeId, RenderError> {
    (network.nodes())
        .find(|(_, node)| node.kind == NodeKind::Writer && node.name() == name)
        .map(|(id, _)| id)
        .ok_or_else(|| RenderError::UnknownWriter(name.to_owned()))
}

/// What a render tells its caller as it goes, owned so that it can go to another thread.
#[derive(Clone, Debug, PartialEq)]
pub enum Report {
    Warning(RenderWarning),
    /// A frame's file, written in full.
    Wrote {
        writer: String,
        frame: i64,
        file: PathBuf,
    },
}

/// Something that may make a Writer's image other than meant, at the first frame it occurs.
#[derive(Clone, Debug, PartialEq)]
pub struct RenderWarning {
    pub writer: String,
    pub frame: i64,
    pub warning: String,
}

impl fmt::Display for RenderWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let RenderWarning {
            writer,
            frame,
            warning,
        } = self;
        write!(f, "{writer}: {warning} (from frame {frame})")
    }
}

/// A render that wrote every frame, as its summary words it.
#[derive(Clone, Debug, PartialEq)]
pub struct Rendered {
    /// Files written, one for each Writer at each frame.
    pub written: usize,
    pub writers: usize,
    pub frames: Frames,
    /// The GPU adapter's name, or "the CPU".
    pub device: String,
    pub elapsed: Duration,
}

impl fmt::Display for Rendered {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Rendered {
            written,
            writers,
            frames,
            device,
            elapsed,
        } = self;
        let plural = if *writers == 1 { "" } else { "s" };
        write!(
            f,
            "wrote {written} frames of {writers} Writer{plural}, frames {} to {}, as {EXR_ENCODING}, on {device}, in {:.1} s",
            frames.first,
            frames.last,
            elapsed.as_secs_f64()
        )
    }
}

/// Writes each Writer's image at each frame to its file, frame by frame and within a frame
/// Writer by Writer, so that Writers sharing a comp compute its frame once. Evaluates on the GPU
/// of `gpu`, reading each image back, or without one on the CPU. Before writing anything it
/// scans each sequence read, checks each Writer, and creates missing directories.
///
/// `Ok(None)` if `stop` returned true first: the frame being written is removed, and those
/// already written stay. A failure stops the render at once, as does `stop`.
#[expect(
    clippy::too_many_arguments,
    reason = "what to render, what evaluates it, and how it reports and stops"
)]
pub fn render(
    network: &Network,
    rate: f64,
    writers: &[NodeId],
    frames: Frames,
    evaluator: &mut Evaluator,
    mut gpu: Option<&mut GpuEvaluation>,
    report: &mut dyn FnMut(Report),
    stop: &(dyn Fn() -> bool + Sync),
) -> Result<Option<()>, RenderError> {
    let files = scan(network, writers, frames)?;
    let outputs = check(network, &files, writers, frames)?;
    let mut warned: HashMap<NodeId, HashSet<String>> = HashMap::new();
    for frame in frames.all() {
        for output in &outputs {
            let mut warn = |warning: String| {
                if warned
                    .entry(output.writer)
                    .or_default()
                    .insert(warning.clone())
                {
                    report(Report::Warning(RenderWarning {
                        writer: output.name.clone(),
                        frame,
                        warning,
                    }));
                }
            };
            let at = frame as f64;
            let key = result_key(network, &files, output.writer, at).expect("the Writer exists");
            let image = match image_at(evaluator, gpu.as_deref_mut(), &key, stop) {
                None => return Ok(None),
                Some(Err(error)) => return Err(output.failed(frame, Failure::Evaluate(error))),
                Some(Ok(image)) => image,
            };
            for warning in warnings(network, &files, output.writer, at) {
                warn(warning.to_string());
            }
            let file = output.file(frame);
            let partial = partial(&file);
            let encoded = File::create(&partial)
                .map_err(Failure::Write)
                .and_then(|written| {
                    encode_exr(&image, rate, BufWriter::new(written), stop).map_err(Failure::Encode)
                })
                .and_then(|encoded| match encoded {
                    Some(encoded) => std::fs::rename(&partial, &file)
                        .map(|()| Some(encoded))
                        .map_err(Failure::Write),
                    None => Ok(None),
                });
            let encoded = match encoded {
                Ok(Some(encoded)) => encoded,
                stopped_or_failed => {
                    // Whatever is left of it is no frame; a failure to remove it changes nothing.
                    let _ = std::fs::remove_file(&partial);
                    return match stopped_or_failed {
                        Err(failure) => Err(output.failed(frame, failure)),
                        _ => Ok(None),
                    };
                }
            };
            if encoded.beyond_half > 0 {
                warn("values beyond half's range are written as infinities".to_owned());
            }
            report(Report::Wrote {
                writer: output.name.clone(),
                frame,
                file,
            });
        }
    }
    Ok(Some(()))
}

/// The image a key names, computed on the GPU of `gpu` and read back, or on the CPU without one;
/// `None` if `stop` returned true first.
fn image_at(
    evaluator: &mut Evaluator,
    gpu: Option<&mut GpuEvaluation>,
    key: &ResultKey,
    stop: &(dyn Fn() -> bool + Sync),
) -> Option<Result<Image, EvalError>> {
    let Some(gpu) = gpu else {
        return evaluator.evaluate(key, stop);
    };
    // As the worker does: the frame's files are read together, not one by one as it is recorded.
    if let Err(error) = evaluator.read_for_gpu(key, &gpu.retained_keys(), stop)? {
        return Some(Err(error));
    }
    match evaluator.evaluate_on(gpu, key, stop)? {
        Ok(image) => gpu.read_back(key, &image, stop),
        Err(error) => Some(Err(error)),
    }
}

/// Scans each sequence the Writers' upstream Readers read, as the GUI does in the background:
/// an unscanned sequence would read each frame's own file without holding past its end.
fn scan(network: &Network, writers: &[NodeId], frames: Frames) -> Result<Files, RenderError> {
    let mut files = Files::default();
    let mut scanned = BTreeSet::new();
    for &writer in writers {
        for id in network.upstream(writer) {
            let node = network.node(id).expect("upstream nodes exist");
            if node.kind != NodeKind::Reader || node.problem().is_some() {
                continue;
            }
            // A file is the same at every frame.
            let resolved = resolve(node, frames.first as f64);
            let Some(sequence) = resolved.file("file").and_then(Pattern::parse) else {
                continue;
            };
            if !scanned.insert(sequence.path().clone()) {
                continue;
            }
            let scan = Scan::of(&sequence).map_err(|error| RenderError::Scan {
                reader: node.name().to_owned(),
                sequence: sequence.path().to_path_buf(),
                error,
            })?;
            files.record(&sequence, scan);
        }
    }
    Ok(files)
}

/// A Writer that passed its checks, with where it writes.
struct Output {
    writer: NodeId,
    name: String,
    /// Its File, and the sequence it writes if that has a run of `#`.
    file: Arc<Path>,
    sequence: Option<Pattern>,
}

impl Output {
    fn file(&self, frame: i64) -> PathBuf {
        match &self.sequence {
            Some(sequence) => sequence.frame_path(frame),
            None => self.file.to_path_buf(),
        }
    }

    fn failed(&self, frame: i64, failure: Failure) -> RenderError {
        RenderError::Failed {
            writer: self.name.clone(),
            frame,
            failure,
        }
    }
}

/// Checks every Writer before anything is written, then creates the directories they write to,
/// each checked writable by creating and removing the first `.tmp` written there: the one test
/// true on read-only mounts, under ACLs and on NFS.
fn check(
    network: &Network,
    files: &Files,
    writers: &[NodeId],
    frames: Frames,
) -> Result<Vec<Output>, RenderError> {
    let mut outputs = Vec::new();
    for &writer in writers {
        let node = network.node(writer).expect("a Writer of the network");
        let name = node.name().to_owned();
        let refused = |refusal| RenderError::Refused {
            writer: name.clone(),
            refusal,
        };
        let lacking = lacks(network, writer);
        if !lacking.is_empty() {
            return Err(refused(RenderRefusal::Lacks(lacking)));
        }
        let resolved = resolve(node, frames.first as f64);
        let file = match resolved.file("file") {
            Some(file) if !file.as_os_str().is_empty() => file.clone(),
            _ => return Err(refused(RenderRefusal::NoFile)),
        };
        if file.is_relative() {
            return Err(refused(RenderRefusal::Unanchored));
        }
        let extension = file
            .extension()
            .map(|extension| extension.to_string_lossy());
        if !extension
            .as_ref()
            .is_some_and(|e| e.eq_ignore_ascii_case("exr"))
        {
            return Err(refused(RenderRefusal::Format(
                extension.map(|e| e.into_owned()),
            )));
        }
        let sequence = Pattern::parse(&file);
        if sequence.is_none() && !frames.is_one() {
            return Err(refused(RenderRefusal::NoFrameNumber));
        }
        outputs.push(Output {
            writer,
            name,
            file,
            sequence,
        });
    }
    check_collisions(network, files, &outputs, frames)?;
    let mut directories = BTreeSet::new();
    for output in &outputs {
        let first = output.file(frames.first);
        let directory = first.parent().unwrap_or(Path::new("/")).to_path_buf();
        if !directories.insert(directory.clone()) {
            continue;
        }
        let unwritable = |error| RenderError::Refused {
            writer: output.name.clone(),
            refusal: RenderRefusal::Unwritable {
                directory: directory.clone(),
                error,
            },
        };
        std::fs::create_dir_all(&directory).map_err(unwritable)?;
        let probe = partial(&first);
        File::create(&probe).map_err(unwritable)?;
        let _ = std::fs::remove_file(&probe);
    }
    Ok(outputs)
}

/// Refuses a frame written twice, by two Writers, or over a file a rendered Writer's Readers
/// read in the range. Paths compare as anchored, so a symlinked alias escapes.
fn check_collisions(
    network: &Network,
    files: &Files,
    outputs: &[Output],
    frames: Frames,
) -> Result<(), RenderError> {
    let mut written: HashMap<PathBuf, &str> = HashMap::new();
    for output in outputs {
        for frame in frames.all() {
            let file = output.file(frame);
            if let Some(&other) = written.get(&file) {
                return Err(RenderError::Refused {
                    writer: output.name.clone(),
                    refusal: RenderRefusal::Collides {
                        file,
                        with: other.to_owned(),
                    },
                });
            }
            written.insert(file, &output.name);
            // Without a run of `#` the File is every frame's, and only one frame is rendered.
            if output.sequence.is_none() {
                break;
            }
        }
    }
    for output in outputs {
        for frame in frames.all() {
            for (reader, reading) in readings(network, files, output.writer, frame as f64) {
                let file = reading.file();
                if let Some(&writer) = written.get(file.as_ref()) {
                    let reader = network.node(reader).expect("a Reader of the network");
                    return Err(RenderError::Refused {
                        writer: writer.to_owned(),
                        refusal: RenderRefusal::Collides {
                            file: file.to_path_buf(),
                            with: reader.name().to_owned(),
                        },
                    });
                }
            }
        }
    }
    Ok(())
}

/// Where a frame is written before it is renamed over its file: the file's name and `.tmp`.
fn partial(file: &Path) -> PathBuf {
    let mut name = OsString::from(file.as_os_str());
    name.push(".tmp");
    name.into()
}

#[derive(Debug)]
pub enum RenderError {
    /// The stage's frame range, which the session replaced with the default's.
    StageRange(TimelineError),
    NoWholeFrame {
        first: f64,
        last: f64,
    },
    /// No Writer was named and none is active. The inactive ones, by name.
    NoActiveWriter {
        inactive: Vec<String>,
    },
    UnknownWriter(String),
    InactiveWriter(String),
    Scan {
        reader: String,
        sequence: PathBuf,
        error: io::Error,
    },
    /// A Writer that cannot render, found before anything was written.
    Refused {
        writer: String,
        refusal: RenderRefusal,
    },
    /// A frame that could not be written. Frames written before it stay.
    Failed {
        writer: String,
        frame: i64,
        failure: Failure,
    },
}

/// Why a Writer cannot render.
#[derive(Debug)]
pub enum RenderRefusal {
    /// What it or a node upstream lacks.
    Lacks(Vec<Detail>),
    NoFile,
    /// A relative File with no saved layer to anchor it.
    Unanchored,
    /// The File's extension, if it has one, which names no format a render writes.
    Format(Option<String>),
    /// A File without a run of `#` for more than one frame.
    NoFrameNumber,
    /// A frame's file that another Writer writes, or that a Reader, by name, reads.
    Collides {
        file: PathBuf,
        with: String,
    },
    Unwritable {
        directory: PathBuf,
        error: io::Error,
    },
}

#[derive(Debug)]
pub enum Failure {
    Evaluate(EvalError),
    Encode(EncodeError),
    Write(io::Error),
}

impl fmt::Display for RenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RenderError::StageRange(error) => {
                write!(f, "the stage's frame range was refused ({error})")
            }
            RenderError::NoWholeFrame { first, last } => {
                write!(f, "the frame range {first} to {last} has no whole frame")
            }
            RenderError::NoActiveWriter { inactive } if inactive.is_empty() => {
                f.write_str("no active Writer to render: the project has none")
            }
            RenderError::NoActiveWriter { inactive } => write!(
                f,
                "no active Writer to render: {} inactive",
                inactive.join(", ")
            ),
            RenderError::UnknownWriter(name) => write!(f, "{name}: no Writer of that name"),
            RenderError::InactiveWriter(name) => write!(f, "{name}: the Writer is inactive"),
            RenderError::Scan {
                reader,
                sequence,
                error,
            } => write!(
                f,
                "{reader}: could not scan {}: {error}",
                sequence.display()
            ),
            RenderError::Refused { writer, refusal } => write!(f, "{writer}: {refusal}"),
            RenderError::Failed {
                writer,
                frame,
                failure,
            } => write!(f, "{writer}: frame {frame}: {failure}"),
        }
    }
}

impl fmt::Display for RenderRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RenderRefusal::Lacks(details) => {
                let details: Vec<String> = details.iter().map(ToString::to_string).collect();
                f.write_str(&details.join("; "))
            }
            RenderRefusal::NoFile => f.write_str("File is not set"),
            RenderRefusal::Unanchored => {
                f.write_str("File is a relative path, and no saved layer anchors it")
            }
            RenderRefusal::Format(Some(extension)) => {
                write!(
                    f,
                    "cannot write .{extension} files; only EXR (.exr) is supported"
                )
            }
            RenderRefusal::Format(None) => {
                f.write_str("File has no extension; only EXR (.exr) is supported")
            }
            RenderRefusal::NoFrameNumber => f.write_str(
                "File has no run of # for the frame number, and more than one frame is rendered",
            ),
            RenderRefusal::Collides { file, with } => {
                write!(f, "{} is also written or read by {with}", file.display())
            }
            RenderRefusal::Unwritable { directory, error } => {
                write!(f, "cannot write to {}: {error}", directory.display())
            }
        }
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Failure::Evaluate(error) => error.fmt(f),
            Failure::Encode(error) => error.fmt(f),
            Failure::Write(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for RenderError {}

#[cfg(test)]
mod tests;
