//! File › Render as the artist reaches it: what renders, from which session, its dialog, and
//! how it ends.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

use open_ng::Point;

use super::create;
use crate::app::{App, Command, Event, Message, Notice, RenderProgress, Request, Severity};
use crate::fixtures::{directory, write_png};
use crate::image::Channel;
use crate::network::NodeId;
use crate::parameter::Value;
use crate::read::read_image;
use crate::render::Report;
use crate::worker::EvaluationDevice;

/// An app evaluating on the device, whose render's notices come back to the test.
fn app_on(device: EvaluationDevice) -> (App, Receiver<Notice>) {
    let (sender, notices) = mpsc::channel();
    let app = App::new(device, move |notice| {
        if matches!(notice, Notice::Rendering(_) | Notice::RenderEnded(_)) {
            let _ = sender.send(notice);
        }
    });
    (app, notices)
}

/// A comp in the test's directory `name` over frames 1 to `last`: a Reader of an opaque grey
/// still, then the nodes of `types` in a chain, each inserted after the one before. Returns the
/// directory and the chain's nodes, the Reader first.
fn comp(app: &mut App, name: &str, types: &[&str], last: f64) -> (PathBuf, Vec<NodeId>) {
    let directory = directory(name);
    let still = directory.join("grey.png");
    write_png(&still, 4, 4, png::ColorType::Rgb, &[128; 4 * 4 * 3]);
    let mut chain = vec![create(app, still.to_str().unwrap())];
    for type_name in types {
        let after = *chain.last().unwrap();
        let changes = (app.session)
            .create_node(type_name, Point::default(), Some(after))
            .unwrap();
        chain.push(*changes.nodes.first().unwrap());
    }
    app.session.set_frame_range(1.0, last).unwrap();
    (directory, chain)
}

fn set_file(app: &mut App, writer: NodeId, file: &Path) {
    let file = Value::File(file.into());
    app.session.set_value(writer, "file", file).unwrap();
}

fn command(app: &mut App, command: Command) -> Vec<Request> {
    app.dispatch(Event::Command(command))
}

/// Dispatches what the render tells until it has ended, as the shell would. Returns the
/// requests made on the way.
fn finish(app: &mut App, notices: &Receiver<Notice>) -> Vec<Request> {
    let mut requests = Vec::new();
    loop {
        let notice = notices
            .recv_timeout(Duration::from_secs(10))
            .expect("the render ends");
        let ended = matches!(notice, Notice::RenderEnded(_));
        requests.extend(app.dispatch(Event::from(notice)));
        if ended {
            return requests;
        }
    }
}

/// Waits for the render's first file, dispatching it.
fn first_written(app: &mut App, notices: &Receiver<Notice>) {
    loop {
        let notice = notices
            .recv_timeout(Duration::from_secs(10))
            .expect("a frame is written");
        let wrote = matches!(notice, Notice::Rendering(Report::Wrote { .. }));
        app.dispatch(Event::from(notice));
        if wrote {
            return;
        }
    }
}

fn progress(requests: &[Request]) -> Vec<Option<&RenderProgress>> {
    (requests.iter())
        .filter_map(|request| match request {
            Request::ShowRenderProgress(progress) => Some(progress.as_ref()),
            _ => None,
        })
        .collect()
}

fn message(requests: &[Request]) -> Option<&Message> {
    requests.iter().find_map(|request| match request {
        Request::ShowMessage(message) => Some(message),
        _ => None,
    })
}

fn status(requests: &[Request]) -> Option<&str> {
    requests.iter().find_map(|request| match request {
        Request::ShowStatus(text) => Some(text.as_str()),
        _ => None,
    })
}

/// The files in a directory, by name, sorted.
fn listing(directory: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

fn red_at_origin(file: &Path) -> f32 {
    read_image(file).unwrap().plane(Channel::R)[0]
}

#[test]
fn a_render_writes_the_session_as_it_was_at_the_click() {
    let (mut app, notices) = app_on(EvaluationDevice::Cpu);
    let (directory, chain) = comp(
        &mut app,
        "app-render-snapshot",
        &["exposure", "writer"],
        3.0,
    );
    let [_, exposure, writer] = chain[..] else {
        unreachable!()
    };
    set_file(&mut app, writer, &directory.join("out.####.exr"));
    app.session
        .set_value(exposure, "stops", Value::Float(1.0))
        .unwrap();
    let grey = red_at_origin(&directory.join("grey.png"));

    let started = command(&mut app, Command::Render);
    // An edit after the click, as the floating panel of a broken modality would make.
    app.session
        .set_value(exposure, "stops", Value::Float(3.0))
        .unwrap();
    let ended = finish(&mut app, &notices);

    assert_eq!(
        progress(&started),
        [Some(&RenderProgress {
            text: "Frame 1 of 1–3 · 0 of 3 files".to_owned(),
            written: 0,
            total: 3,
            cancelling: false,
        })]
    );
    let shown = progress(&ended);
    assert_eq!(shown.last(), Some(&None), "the dialog closes at the end");
    assert_eq!(
        shown[..shown.len() - 1]
            .iter()
            .map(|progress| progress.unwrap().written)
            .collect::<Vec<_>>(),
        [1, 2, 3]
    );
    let summary = status(&ended).expect("a summary in the status bar");
    assert!(
        summary.starts_with("Wrote 3 frames of 1 Writer, frames 1 to 3, as ")
            && summary.contains(", on the CPU, in "),
        "{summary}"
    );
    assert_eq!(message(&ended), None);
    for frame in 1..=3 {
        let file = directory.join(format!("out.{frame:04}.exr"));
        let expected = half::f16::from_f32(grey * 2.0).to_f32();
        assert_eq!(red_at_origin(&file), expected, "frame {frame} at one stop");
    }
}

#[test]
fn the_selected_writers_render_and_without_one_every_active_writer() {
    let (mut app, notices) = app_on(EvaluationDevice::Cpu);
    let (directory, chain) = comp(&mut app, "app-render-selected", &["writer", "writer"], 1.0);
    let [_, first, second] = chain[..] else {
        unreachable!()
    };
    set_file(&mut app, first, &directory.join("first.exr"));
    set_file(&mut app, second, &directory.join("second.exr"));
    assert_eq!(app.session().selection(), [second]);

    command(&mut app, Command::Render);
    finish(&mut app, &notices);
    assert_eq!(listing(&directory), ["grey.png", "second.exr"]);

    // A Reader selected, and no Writer.
    create(&mut app, directory.join("grey.png").to_str().unwrap());
    command(&mut app, Command::Render);
    let ended = finish(&mut app, &notices);
    assert_eq!(listing(&directory), ["first.exr", "grey.png", "second.exr"]);
    let summary = status(&ended).unwrap();
    assert!(
        summary.starts_with("Wrote 2 frames of 2 Writers, "),
        "{summary}"
    );
}

#[test]
fn a_render_refused_at_the_click_opens_no_dialog() {
    let (mut app, _notices) = app_on(EvaluationDevice::Cpu);
    let (directory, chain) = comp(&mut app, "app-render-refused", &["writer"], 1.0);
    let writer = chain[1];
    set_file(&mut app, writer, &directory.join("out.exr"));
    app.session.toggle_active(&[writer]).unwrap();

    let selected = command(&mut app, Command::Render);
    create(&mut app, directory.join("grey.png").to_str().unwrap());
    let none_active = command(&mut app, Command::Render);

    let error = |text: &str| Message {
        severity: Severity::Error,
        text: text.to_owned(),
        detail: String::new(),
    };
    let name = app
        .session()
        .network()
        .node(writer)
        .unwrap()
        .name()
        .to_owned();
    assert_eq!(
        message(&selected),
        Some(&error(&format!(
            "Cannot render: {name}: the Writer is inactive"
        )))
    );
    assert_eq!(
        message(&none_active),
        Some(&error(&format!(
            "Cannot render: no active Writer to render: {name} inactive"
        )))
    );
    assert_eq!(progress(&selected), []);
    assert_eq!(progress(&none_active), []);
    assert_eq!(listing(&directory), ["grey.png"]);
}

#[test]
fn a_gpu_session_without_a_device_refuses_to_render() {
    let (mut app, _notices) = app_on(EvaluationDevice::Gpu);
    let (directory, chain) = comp(&mut app, "app-render-no-gpu", &["writer"], 1.0);
    set_file(&mut app, chain[1], &directory.join("out.exr"));

    let requests = command(&mut app, Command::Render);

    let message = message(&requests).expect("an error");
    assert_eq!(message.severity, Severity::Error);
    assert!(
        message.text.contains("Viewer › Evaluate on the CPU"),
        "{}",
        message.text
    );
    assert_eq!(progress(&requests), []);
}

#[test]
fn cancel_keeps_the_dialog_until_the_render_ends_and_keeps_the_frames_written() {
    let (mut app, notices) = app_on(EvaluationDevice::Cpu);
    let (directory, chain) = comp(&mut app, "app-render-cancel", &["writer"], 20_000.0);
    set_file(&mut app, chain[1], &directory.join("out.#####.exr"));

    command(&mut app, Command::Render);
    first_written(&mut app, &notices);
    assert_eq!(
        command(&mut app, Command::Render),
        [],
        "one render at a time"
    );
    let cancelling = app.dispatch(Event::RenderCancelled);
    let ended = finish(&mut app, &notices);

    let [Some(shown)] = progress(&cancelling)[..] else {
        panic!("{cancelling:?}")
    };
    assert!(shown.cancelling);
    assert_eq!(progress(&ended).last(), Some(&None));
    let written = listing(&directory).len() - 1;
    let kept = format!("Render cancelled after {written} frame");
    assert!(
        status(&ended).is_some_and(|status| status.starts_with(&kept)),
        "{ended:?}"
    );
    assert!(
        listing(&directory)
            .iter()
            .all(|name| !name.ends_with(".tmp")),
        "the interrupted frame is removed"
    );
}

#[test]
fn a_warning_or_a_failure_is_told_in_a_message() {
    let (mut app, notices) = app_on(EvaluationDevice::Cpu);
    let (directory, chain) = comp(
        &mut app,
        "app-render-outcomes",
        &["unpremult", "writer"],
        2.0,
    );
    let writer = chain[2];
    let name = app
        .session()
        .network()
        .node(writer)
        .unwrap()
        .name()
        .to_owned();
    set_file(&mut app, writer, &directory.join("out.####.exr"));

    command(&mut app, Command::Render);
    let warned = finish(&mut app, &notices);
    set_file(&mut app, writer, &directory.join("out.exr"));
    let started = command(&mut app, Command::Render);
    let refused = finish(&mut app, &notices);

    let warning = message(&warned).expect("a warning");
    assert_eq!(warning.severity, Severity::Warning);
    assert!(warning.text.starts_with("Wrote 2 frames of 1 Writer, "));
    assert!(
        warning.detail.starts_with(&format!("{name}: "))
            && warning.detail.ends_with("(from frame 1)"),
        "{}",
        warning.detail
    );
    assert_eq!(status(&warned), None);
    // Refused on the render's thread, after its dialog opened.
    assert_eq!(progress(&started).len(), 1);
    assert_eq!(progress(&refused), [None]);
    let error = message(&refused).expect("an error");
    assert_eq!(error.severity, Severity::Error);
    assert!(
        error
            .text
            .starts_with(&format!("Cannot render: {name}: File has no run of #")),
        "{}",
        error.text
    );
}

#[test]
fn dropping_the_app_stops_its_render() {
    let (mut app, notices) = app_on(EvaluationDevice::Cpu);
    let (directory, chain) = comp(&mut app, "app-render-dropped", &["writer"], 20_000.0);
    set_file(&mut app, chain[1], &directory.join("out.#####.exr"));

    command(&mut app, Command::Render);
    first_written(&mut app, &notices);
    drop(app);

    assert!(
        listing(&directory)
            .iter()
            .all(|name| !name.ends_with(".tmp"))
    );
    let ended = std::iter::from_fn(|| notices.try_recv().ok())
        .any(|notice| matches!(notice, Notice::RenderEnded(_)));
    assert!(ended, "its thread ended before the app was gone");
}
