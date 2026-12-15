//! `[--cpu] --render PROJECT [--frames FIRST-LAST] [--writer NAME]...`: renders the project's
//! Writers without starting Qt, on a GPU of its own unless `--cpu` came first. Every active
//! Writer over the stage's whole frames by default. Prints a line per frame written, warnings and
//! failures on standard error, and a summary naming the device. Exits 0 once every frame is
//! written, 1 on a failure, 2 on a usage error.

use std::ffi::OsString;
use std::time::Instant;

use opencompositor_core::{
    EvaluationDevice, Evaluator, Frames, RenderError, Rendered, Report, Session,
    headless_evaluation, render, writer_named, writers,
};

use crate::absolute;

/// Renders on the device as the arguments after `--render` say, and returns the exit code.
pub fn run(device: EvaluationDevice, arguments: &[OsString]) -> i32 {
    let Some((project, frames, names)) = parse(arguments) else {
        return 2;
    };
    let failed = |error: &dyn std::fmt::Display| {
        eprintln!("opencompositor: {error}");
        1
    };
    let session = match Session::open(&absolute(project)) {
        Ok(session) => session,
        Err(error) => return failed(&error),
    };
    for error in session.composition_errors() {
        eprintln!("warning: {error}");
    }
    let frames = match frames.map_or_else(|| Frames::of_stage(&session), Ok) {
        Ok(frames) => frames,
        Err(error @ RenderError::StageRange(_)) => {
            return failed(&format!("{error}; give --frames"));
        }
        Err(error) => return failed(&error),
    };
    let network = session.network();
    let named: Result<Vec<_>, _> = (names.iter())
        .map(|name| writer_named(network, name))
        .collect();
    let writers = match named.and_then(|named| writers(network, &named)) {
        Ok(writers) => writers,
        Err(error) => return failed(&error),
    };
    let mut gpu = match device {
        EvaluationDevice::Cpu => None,
        EvaluationDevice::Gpu => match headless_evaluation() {
            Ok(evaluation) => Some(evaluation),
            Err(error) => return failed(&format!("{error}; --cpu renders on the CPU")),
        },
    };
    let start = Instant::now();
    let mut written = 0;
    let rendered = render(
        network,
        session.timeline().rate(),
        &writers,
        frames,
        &mut Evaluator::new(),
        gpu.as_mut().map(|(evaluation, _)| evaluation),
        &mut |report| match report {
            Report::Warning(warning) => eprintln!("warning: {warning}"),
            Report::Wrote {
                writer,
                frame,
                file,
            } => {
                written += 1;
                println!("{writer} {frame} {}", file.display());
            }
        },
        &|| false,
    );
    match rendered {
        Ok(_) => {
            let rendered = Rendered {
                written,
                writers: writers.len(),
                frames,
                device: gpu.map_or_else(|| "the CPU".to_owned(), |(_, adapter)| adapter),
                elapsed: start.elapsed(),
            };
            println!("{rendered}");
            0
        }
        Err(error) => failed(&error),
    }
}

/// The project, `--frames` if given, and the Writers named; `None` after printing why the
/// arguments are not a render's.
fn parse(arguments: &[OsString]) -> Option<(&OsString, Option<Frames>, Vec<&str>)> {
    let usage = |why: &str| {
        eprintln!("opencompositor: {why}");
        eprintln!(
            "usage: opencompositor [--cpu] --render PROJECT [--frames FIRST-LAST] [--writer NAME]..."
        );
        None
    };
    let Some((project, mut rest)) = arguments.split_first() else {
        return usage("no project to render");
    };
    let (mut frames, mut names) = (None, Vec::new());
    while let Some((flag, after)) = rest.split_first() {
        // Before its value, so that `--cpu` after the project is named as misplaced.
        if !matches!(flag.to_str(), Some("--frames" | "--writer")) {
            return usage(&format!("{} is not a render's option", flag.display()));
        }
        let Some(value) = after.first() else {
            return usage(&format!("{} needs a value", flag.display()));
        };
        let Some(value) = value.to_str() else {
            return usage(&format!("{} is not UTF-8", value.display()));
        };
        match flag.to_str() {
            Some("--frames") if frames.is_none() => match Frames::parse(value) {
                Ok(parsed) => frames = Some(parsed),
                Err(error) => return usage(&format!("--frames {value}: {error}")),
            },
            Some("--frames") => return usage("--frames is given twice"),
            _ => names.push(value),
        }
        rest = &after[1..];
    }
    Some((project, frames, names))
}
