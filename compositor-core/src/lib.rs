//! OpenCompositor without its Qt shell: the project's stage, its history and its presentation in OpenNG,
//! evaluation, and the application the shell dispatches events to, all usable and testable without
//! a window or a GPU.

mod app;
mod author;
mod compile;
mod details;
mod encode;
mod evaluate;
mod files;
#[cfg(test)]
mod fixtures;
mod gpu;
mod history;
mod image;
mod kernels;
mod network;
mod nodes;
mod panel;
mod parameter;
mod playback;
mod presentation;
mod read;
mod render;
mod session;
mod viewer;
mod viewer_cache;
mod worker;

/// What `benches/kernels.rs` measures. The benchmark is a crate of its own, so this is the one
/// place the pool and the CPU kernels are reachable from outside; nothing else is public here.
#[doc(hidden)]
pub mod bench {
    pub use crate::evaluate::Pool;
    pub use crate::kernels::cpu::{Level, Stopped, fold, line, map, map_span};
}

pub use app::{
    Anchor, Answer, App, Command, Displayed, Event, FileIntent, Input, Key, Leave, Message, Notice,
    Pane, Question, RenderEnd, RenderProgress, Request, Severity,
};
pub use compile::InvalidConnection;
pub use details::{Detail, Fact, lacks, warnings};
pub use encode::{EXR_ENCODING, EncodeError, Encoded, encode_exr};
pub use evaluate::{
    DeviceLost, EvalError, Evaluator, GpuEvaluation, GpuImage, Recorded, ResultKey, result_key,
};
pub use files::{Files, Pattern, Reading, Scan, input_range, readings};
pub use gpu::{FrameCheck, FrameTiming, GpuMemory, NativeWindow, PaneSize, headless_evaluation};
pub use image::{Channel, Chromaticities, Image, ImageInfo, Oversize, Plane, Warning, Window};
pub use network::{
    Assignment, Changes, ConnectionError, InputSlot, MAX_SLOTS, Marks, Missing, Network, Node,
    NodeId, Slot, Timeline, TimelineError, alpha_mismatches, missing,
};
pub use nodes::{Expects, Makes, NodeInput, NodeKind, NodeType, node_kinds};
pub use panel::{Panel, Row, ValueState};
pub use parameter::{
    Access, ColorParameter, FRAME_LIMIT, FloatParameter, Parameter, ParameterKind, Resolved, Value,
    ValueError, resolve,
};
pub use playback::{
    Direction, FrameMark, MAX_MARKED_FRAMES, PlaybackMode, RangeSource, Timebar, TimecodeError,
    ntsc_rate, parse_timecode, timecode,
};
pub use read::{MAX_PIXELS, ReadError, Refusal, read_image};
pub use render::{
    Failure, Frames, FramesError, RenderError, RenderRefusal, RenderWarning, Rendered, Report,
    render, writer_named, writers,
};
pub use session::{
    EditError, FileError, KeyState, NameError, Property, PropertyError, RefusedConnection,
    RelativePaths, Reload, Scalar, ScalarKind, Session,
};
pub use viewer::{EXPOSURE_STEP, MAX_EXPOSURE, Placement, Viewer};
pub use viewer_cache::{DEFAULT_BUDGET, ViewerCache, ViewerCopy};
pub use worker::{
    Evaluated, EvaluationDevice, FEEDBACK_INTERVAL, StagingTiming, Timing, ViewerError, ViewerImage,
};
