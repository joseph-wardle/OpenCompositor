//! File › Render: the Writers rendered over the stage's frames on a thread of their own, from a
//! snapshot of the session taken at the click, while the shell shows a modal dialog.

use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Instant;

use super::{App, Message, Notice, Request, Severity, Waker};
use crate::evaluate::{Evaluator, GpuEvaluation};
use crate::gpu::SharedDevice;
use crate::network::{Network, NodeId};
use crate::render::{Frames, RenderError, RenderWarning, Rendered, Report, render, writers};
use crate::worker::EvaluationDevice;

/// What the render's dialog shows: a line saying where the render is, a bar over the files
/// written, and Cancel, disabled once pressed.
#[derive(Clone, Debug, PartialEq)]
pub struct RenderProgress {
    pub text: String,
    pub written: usize,
    /// Files the render writes in all, one for each Writer at each frame.
    pub total: usize,
    pub cancelling: bool,
}

/// How a render ended, the last thing its thread tells the GUI thread.
#[derive(Debug)]
pub enum RenderEnd {
    /// Every frame written.
    Finished,
    Cancelled,
    /// Refused before anything was written, or stopped at a frame that failed.
    Failed(RenderError),
    /// Stopped by a bug, which panicked.
    Panicked,
}

/// A render running, which is stopped and waited for when dropped.
#[derive(Debug)]
pub(super) struct Rendering {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    frames: Frames,
    writers: usize,
    /// The GPU adapter's name, or "the CPU".
    device: String,
    started: Instant,
    written: usize,
    warnings: Vec<RenderWarning>,
    cancelling: bool,
}

impl Rendering {
    fn progress(&self) -> RenderProgress {
        let Frames { first, last } = self.frames;
        // Frame by frame, and within a frame Writer by Writer.
        let done = i64::try_from(self.written / self.writers).unwrap_or(i64::MAX);
        let frame = first.saturating_add(done).min(last);
        let total = self.total();
        let written = self.written;
        RenderProgress {
            text: format!("Frame {frame} of {first}–{last} · {written} of {total} files"),
            written,
            total,
            cancelling: self.cancelling,
        }
    }

    fn total(&self) -> usize {
        let frames = usize::try_from(self.frames.last - self.frames.first)
            .map_or(usize::MAX, |n| n.saturating_add(1));
        frames.saturating_mul(self.writers)
    }

    /// Waits for the thread, which has said it ended, and says how it ended.
    fn end(mut self, end: RenderEnd) -> Vec<Request> {
        if let Some(thread) = self.thread.take() {
            // The thread catches its own panics.
            let _ = thread.join();
        }
        let written = self.written;
        let mut detail: Vec<String> = Vec::new();
        if written > 0 && !matches!(end, RenderEnd::Finished) {
            detail.push(format!(
                "{} written before it are kept.",
                frames_written(written)
            ));
        }
        detail.extend(self.warnings.iter().map(ToString::to_string));
        let detail = detail.join("\n");
        let outcome = match end {
            RenderEnd::Finished => {
                let rendered = Rendered {
                    written,
                    writers: self.writers,
                    frames: self.frames,
                    device: std::mem::take(&mut self.device),
                    elapsed: self.started.elapsed(),
                };
                let text = sentence(&rendered.to_string());
                if self.warnings.is_empty() {
                    Request::ShowStatus(text)
                } else {
                    Request::ShowMessage(Message {
                        severity: Severity::Warning,
                        text,
                        detail,
                    })
                }
            }
            RenderEnd::Cancelled if written == 0 => {
                Request::ShowStatus("Render cancelled before any frame was written".to_owned())
            }
            RenderEnd::Cancelled => Request::ShowStatus(format!(
                "Render cancelled after {}; they are kept",
                frames_written(written)
            )),
            RenderEnd::Failed(error @ RenderError::Failed { .. }) => {
                Request::ShowMessage(Message {
                    severity: Severity::Error,
                    text: format!("The render failed: {error}"),
                    detail,
                })
            }
            RenderEnd::Failed(error) => refused(&error, detail),
            RenderEnd::Panicked => Request::ShowMessage(Message {
                severity: Severity::Error,
                text: "The render stopped on a bug".to_owned(),
                detail,
            }),
        };
        vec![Request::ShowRenderProgress(None), outcome]
    }
}

impl Drop for Rendering {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl App {
    /// Starts rendering the selected Writers, or every active one, over the stage's frames on
    /// the device the worker evaluates on, from the session as it is now. Refused at once, with
    /// nothing started, where that needs no file read. Nothing while a render runs.
    pub(super) fn render(&mut self) -> Vec<Request> {
        if self.rendering.is_some() {
            return Vec::new();
        }
        self.playback.stop();
        let frames = match Frames::of_stage(&self.session) {
            Ok(frames) => frames,
            Err(error @ RenderError::StageRange(_)) => {
                let text = format!("Cannot render: {error}; set the frame range under the viewer");
                return vec![error_message(text, String::new())];
            }
            Err(error) => return vec![refused(&error, String::new())],
        };
        let network = self.session.network();
        let writers = match writers(network, self.session.selection()) {
            Ok(writers) => writers,
            Err(error) => return vec![refused(&error, String::new())],
        };
        let device = match self.device {
            EvaluationDevice::Cpu => None,
            EvaluationDevice::Gpu => match self.gpu.shared_device() {
                Some(device) => Some(device),
                None => {
                    let text = "Cannot render: the GPU is unavailable; Viewer › Evaluate on the \
                                CPU renders on the CPU";
                    return vec![error_message(text.to_owned(), String::new())];
                }
            },
        };
        let rendering = start(
            network.clone(),
            self.session.timeline().rate(),
            writers,
            frames,
            device,
            self.waker.clone(),
        );
        let progress = rendering.progress();
        self.rendering = Some(rendering);
        vec![Request::ShowRenderProgress(Some(progress))]
    }

    /// Follows what the render reported: each file written moves its dialog on.
    pub(super) fn render_reported(&mut self, report: Report) -> Vec<Request> {
        let Some(rendering) = &mut self.rendering else {
            return Vec::new();
        };
        match report {
            Report::Warning(warning) => {
                rendering.warnings.push(warning);
                Vec::new()
            }
            Report::Wrote { .. } => {
                rendering.written += 1;
                vec![Request::ShowRenderProgress(Some(rendering.progress()))]
            }
        }
    }

    /// Stops the render at its next check, keeping its dialog until it has ended.
    pub(super) fn cancel_render(&mut self) -> Vec<Request> {
        let Some(rendering) = &mut self.rendering else {
            return Vec::new();
        };
        rendering.stop.store(true, Ordering::Relaxed);
        rendering.cancelling = true;
        vec![Request::ShowRenderProgress(Some(rendering.progress()))]
    }

    pub(super) fn render_ended(&mut self, end: RenderEnd) -> Vec<Request> {
        match self.rendering.take() {
            Some(rendering) => rendering.end(end),
            None => Vec::new(),
        }
    }
}

/// Renders on a thread of its own, with an evaluator of its own and on the GPU of `device` if
/// given, telling the GUI thread through `waker` what [`render`] reports, then how it ended.
fn start(
    network: Network,
    rate: f64,
    writers: Vec<NodeId>,
    frames: Frames,
    device: Option<SharedDevice>,
    waker: Waker,
) -> Rendering {
    let stop = Arc::new(AtomicBool::new(false));
    let mut rendering = Rendering {
        stop: Arc::clone(&stop),
        thread: None,
        frames,
        writers: writers.len(),
        device: device
            .as_ref()
            .map_or_else(|| "the CPU".to_owned(), |device| device.adapter.clone()),
        started: Instant::now(),
        written: 0,
        warnings: Vec::new(),
        cancelling: false,
    };
    let thread = std::thread::Builder::new()
        .name("render".to_owned())
        .spawn(move || {
            // The evaluator and the GPU's state go before the end is told, so that nothing the
            // render retained outlives it.
            let rendered = std::panic::catch_unwind(AssertUnwindSafe(|| {
                let mut gpu = device
                    .map(|device| GpuEvaluation::new(&device.device, &device.queue, device.lost));
                render(
                    &network,
                    rate,
                    &writers,
                    frames,
                    &mut Evaluator::new(),
                    gpu.as_mut(),
                    &mut |report| waker.wake(Notice::Rendering(report)),
                    &|| stop.load(Ordering::Relaxed),
                )
            }));
            let end = match rendered {
                Ok(Ok(Some(()))) => RenderEnd::Finished,
                Ok(Ok(None)) => RenderEnd::Cancelled,
                Ok(Err(error)) => RenderEnd::Failed(error),
                Err(_) => RenderEnd::Panicked,
            };
            waker.wake(Notice::RenderEnded(end));
        })
        .expect("the system starts a thread");
    rendering.thread = Some(thread);
    rendering
}

/// A render refused before anything was written.
fn refused(error: &RenderError, detail: String) -> Request {
    error_message(format!("Cannot render: {error}"), detail)
}

fn error_message(text: String, detail: String) -> Request {
    Request::ShowMessage(Message {
        severity: Severity::Error,
        text,
        detail,
    })
}

/// Files written, as the summary counts them.
fn frames_written(count: usize) -> String {
    match count {
        1 => "1 frame".to_owned(),
        count => format!("{count} frames"),
    }
}

/// The text as a sentence, which a summary worded for the command line does not start as.
fn sentence(text: &str) -> String {
    let mut chars = text.chars();
    chars
        .next()
        .map(|first| first.to_uppercase().chain(chars).collect())
        .unwrap_or_default()
}
