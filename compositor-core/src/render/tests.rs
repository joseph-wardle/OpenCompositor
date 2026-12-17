use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use half::f16;
use open_ng::Point;

use super::*;
use crate::evaluate::tests::{exposure, graph, reader, write_png};
use crate::fixtures::{directory, png_sequence};
use crate::image::{Channel, Image};
use crate::kernels::headless;
use crate::network::Node;
use crate::parameter::Value;
use crate::read::read_image;

const ORIGIN: Point = Point { x: 0.0, y: 0.0 };

fn writer(name: &str, file: Option<&Path>) -> Node {
    let mut node = Node::new(NodeKind::Writer, name, ORIGIN);
    if let Some(file) = file {
        node.set_value("file", Value::File(file.into())).unwrap();
    }
    node
}

/// Reader → Writer, as nodes 1 and 2.
fn reading(source: &Path, file: &Path) -> Network {
    graph(
        [reader(source), writer("Write1", Some(file))],
        &[(2, "image".into(), 1)],
    )
}

fn frames(first: i64, last: i64) -> Frames {
    Frames { first, last }
}

/// What a render on the CPU reported, each line as the command line would word it, and its
/// outcome.
fn run(
    network: &Network,
    writers: &[NodeId],
    frames: Frames,
    stop: &(dyn Fn() -> bool + Sync),
) -> (Vec<String>, Result<Option<()>, RenderError>) {
    run_on(network, writers, frames, None, stop)
}

/// What a render on the GPU of `gpu`, or without one on the CPU, reported, as [`run`] says.
fn run_on(
    network: &Network,
    writers: &[NodeId],
    frames: Frames,
    gpu: Option<&mut GpuEvaluation>,
    stop: &(dyn Fn() -> bool + Sync),
) -> (Vec<String>, Result<Option<()>, RenderError>) {
    let mut reports = Vec::new();
    let rendered = render(
        network,
        24.0,
        writers,
        frames,
        &mut Evaluator::new(),
        gpu,
        &mut |report| {
            reports.push(match report {
                Report::Warning(warning) => warning.to_string(),
                Report::Wrote {
                    writer,
                    frame,
                    file,
                } => format!("{writer}: {frame} {}", file.file_name().unwrap().display()),
            });
        },
        stop,
    );
    (reports, rendered)
}

fn refusal(network: &Network, writers: &[NodeId], frames: Frames) -> RenderRefusal {
    match run(network, writers, frames, &|| false).1 {
        Err(RenderError::Refused { refusal, .. }) => refusal,
        other => panic!("expected a refusal, got {other:?}"),
    }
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

fn rounded_to_half(image: &Image, channel: Channel) -> Vec<f32> {
    (image.plane(channel).iter())
        .map(|&value| f16::from_f32(value).to_f32())
        .collect()
}

#[test]
fn each_frame_is_written_as_its_evaluated_image_rounded_to_half() {
    let directory = directory("render");
    let still = directory.join("still.png");
    write_png(&still, 200);
    let network = reading(&still, &directory.join("out.####.exr"));

    let (reports, rendered) = run(&network, &[NodeId(2)], frames(1, 3), &|| false);

    assert!(matches!(rendered, Ok(Some(()))), "{rendered:?}");
    assert_eq!(
        reports,
        [
            "Write1: 1 out.0001.exr",
            "Write1: 2 out.0002.exr",
            "Write1: 3 out.0003.exr"
        ]
    );
    assert_eq!(
        listing(&directory),
        ["out.0001.exr", "out.0002.exr", "out.0003.exr", "still.png"]
    );
    let evaluated = read_image(&still).unwrap();
    let written = read_image(&directory.join("out.0002.exr")).unwrap();
    assert_eq!(written.display_window(), evaluated.display_window());
    assert_eq!(written.data_window(), evaluated.data_window());
    for channel in Channel::ALL {
        assert_eq!(
            written.plane(channel)[..],
            rounded_to_half(&evaluated, channel)[..],
            "{channel:?}"
        );
    }
}

#[test]
fn an_existing_frame_is_replaced_and_missing_directories_are_created() {
    let directory = directory("render");
    let still = directory.join("still.png");
    write_png(&still, 200);
    let file = directory.join("new/nested/out.exr");

    let (_, rendered) = run(&reading(&still, &file), &[NodeId(2)], frames(7, 7), &|| {
        false
    });
    assert!(matches!(rendered, Ok(Some(()))), "{rendered:?}");
    assert!(read_image(&file).is_ok());

    std::fs::write(&file, b"an old render").unwrap();
    let (_, rendered) = run(&reading(&still, &file), &[NodeId(2)], frames(7, 7), &|| {
        false
    });
    assert!(matches!(rendered, Ok(Some(()))), "{rendered:?}");
    assert!(read_image(&file).is_ok());
    assert_eq!(listing(file.parent().unwrap()), ["out.exr"]);
}

#[test]
fn a_render_scans_its_sequences_and_warns_once_from_the_first_frame_held() {
    let sequence = png_sequence("plate", 1..=2, |_| (2, 1));
    let out = directory("out").join("out.####.exr");

    let (reports, rendered) = run(
        &reading(&sequence, &out),
        &[NodeId(2)],
        frames(1, 4),
        &|| false,
    );

    assert!(matches!(rendered, Ok(Some(()))), "{rendered:?}");
    let warnings: Vec<&String> = (reports.iter())
        .filter(|report| report.contains("from frame"))
        .collect();
    assert_eq!(warnings, ["Write1: Reader holds frame 2 (from frame 3)"]);
    assert_eq!(
        reports[2],
        warnings[0].as_str(),
        "before frame 3 is written"
    );
}

#[test]
fn values_beyond_half_warn_once() {
    let directory = directory("render");
    let still = directory.join("still.png");
    write_png(&still, 255);
    // White at 2^20.
    let network = graph(
        [
            reader(&still),
            exposure(Some(20.0)),
            writer("Write1", Some(&directory.join("out.####.exr"))),
        ],
        &[(2, "source".into(), 1), (3, "image".into(), 2)],
    );

    let (reports, rendered) = run(&network, &[NodeId(3)], frames(1, 2), &|| false);

    assert!(matches!(rendered, Ok(Some(()))), "{rendered:?}");
    assert_eq!(
        reports,
        [
            "Write1: values beyond half's range are written as infinities (from frame 1)",
            "Write1: 1 out.0001.exr",
            "Write1: 2 out.0002.exr",
        ]
    );
}

#[test]
fn a_failed_frame_stops_the_render_keeping_the_frames_before_it() {
    // Frame 2 is missing from inside the sequence's range.
    let sequence = png_sequence("plate", [1, 3], |_| (2, 1));
    let out = directory("out");

    let (_, rendered) = run(
        &reading(&sequence, &out.join("out.####.exr")),
        &[NodeId(2)],
        frames(1, 3),
        &|| false,
    );

    match rendered {
        Err(RenderError::Failed {
            writer,
            frame: 2,
            failure: Failure::Evaluate(_),
        }) => assert_eq!(writer, "Write1"),
        other => panic!("expected frame 2 to fail, got {other:?}"),
    }
    assert_eq!(listing(&out), ["out.0001.exr"]);
}

#[test]
fn a_stopped_render_removes_the_frame_it_was_writing() {
    let directory = directory("render");
    let still = directory.join("still.png");
    write_png(&still, 200);
    let out = directory.join("out");
    let network = reading(&still, &out.join("out.####.exr"));
    // Asked by the first frame's evaluation, then by its encoder's threads.
    let asked = AtomicUsize::new(0);
    let part_way = || asked.fetch_add(1, Ordering::Relaxed) >= 2;

    let (reports, rendered) = run(&network, &[NodeId(2)], frames(1, 3), &part_way);

    assert!(matches!(rendered, Ok(None)), "{rendered:?}");
    assert!(reports.is_empty(), "{reports:?}");
    assert_eq!(listing(&out), [] as [&str; 0]);
}

#[test]
fn frames_are_whole_signed_numbers_joined_by_one_dash() {
    assert_eq!(Frames::parse("1001-1100"), Ok(frames(1001, 1100)));
    assert_eq!(Frames::parse("-10--5"), Ok(frames(-10, -5)));
    assert_eq!(Frames::parse("-3-4"), Ok(frames(-3, 4)));
    assert_eq!(Frames::parse("7-7"), Ok(frames(7, 7)));
    assert_eq!(Frames::parse("5-1"), Err(FramesError::LastBeforeFirst));
    for unreadable in [
        "", "1001", "1-", "-1", "1.5-3", "1-3x2", "1-3,5", "1--", "+1-3", "1 -3", "a-b", "1-2-3",
    ] {
        assert_eq!(
            Frames::parse(unreadable),
            Err(FramesError::Unreadable),
            "{unreadable:?}"
        );
    }
}

#[test]
fn a_stage_renders_its_whole_frames() {
    let mut session = Session::new();
    assert_eq!(Frames::of_stage(&session).unwrap(), frames(1, 100));
    session.set_frame_range(1.5, 3.5).unwrap();
    assert_eq!(Frames::of_stage(&session).unwrap(), frames(2, 3));
    session.set_frame_range(1.2, 1.8).unwrap();
    assert!(matches!(
        Frames::of_stage(&session),
        Err(RenderError::NoWholeFrame { .. })
    ));
}

#[test]
fn every_active_writer_renders_unless_writers_are_chosen() {
    let mut inactive = writer("Write2", None);
    inactive.deactivate();
    let network = graph(
        [
            writer("Write1", None),
            inactive,
            writer("Write3", None),
            reader(Path::new("/in.exr")),
        ],
        &[],
    );

    assert_eq!(writers(&network, &[]).unwrap(), [NodeId(1), NodeId(3)]);
    // Other nodes chosen are left out, and without a Writer among them every active one renders.
    assert_eq!(
        writers(&network, &[NodeId(4)]).unwrap(),
        [NodeId(1), NodeId(3)]
    );
    assert_eq!(
        writers(&network, &[NodeId(3), NodeId(4), NodeId(1), NodeId(3)]).unwrap(),
        [NodeId(1), NodeId(3)],
        "in the network's order, once each"
    );
    assert!(matches!(
        writers(&network, &[NodeId(1), NodeId(2)]),
        Err(RenderError::InactiveWriter(name)) if name == "Write2"
    ));
}

#[test]
fn a_writer_is_named_only_by_a_writer() {
    let network = graph([writer("Write1", None), reader(Path::new("/in.exr"))], &[]);

    assert_eq!(writer_named(&network, "Write1").unwrap(), NodeId(1));
    let reader_name = network.node(NodeId(2)).unwrap().name().to_owned();
    assert!(matches!(
        writer_named(&network, &reader_name),
        Err(RenderError::UnknownWriter(name)) if name == reader_name
    ));
}

#[test]
fn the_summary_and_warnings_read_as_the_command_line_prints_them() {
    let rendered = Rendered {
        written: 300,
        writers: 2,
        frames: frames(1001, 1150),
        device: "the CPU".to_owned(),
        elapsed: Duration::from_millis(18_340),
    };
    assert_eq!(
        rendered.to_string(),
        format!(
            "wrote 300 frames of 2 Writers, frames 1001 to 1150, as {EXR_ENCODING}, on the CPU, in 18.3 s"
        )
    );
    let one = Rendered {
        written: 1,
        writers: 1,
        ..rendered
    };
    assert!(one.to_string().starts_with("wrote 1 frames of 1 Writer, "));
    let warning = RenderWarning {
        writer: "Write1".to_owned(),
        frame: 1003,
        warning: "is straight".to_owned(),
    };
    assert_eq!(warning.to_string(), "Write1: is straight (from frame 1003)");
}

#[test]
fn no_active_writer_is_refused_naming_the_inactive_ones() {
    let mut inactive = writer("Write1", None);
    inactive.deactivate();

    match writers(&graph([inactive], &[]), &[]) {
        Err(RenderError::NoActiveWriter { inactive }) => assert_eq!(inactive, ["Write1"]),
        other => panic!("expected no active Writer, got {other:?}"),
    }
    assert!(matches!(
        writers(&Network::default(), &[]),
        Err(RenderError::NoActiveWriter { inactive }) if inactive.is_empty()
    ));
}

#[test]
fn a_writer_that_cannot_render_is_refused_before_anything_is_written() {
    let directory = directory("render");
    let still = directory.join("still.png");
    write_png(&still, 200);
    let out = directory.join("out");
    let one = frames(1, 1);

    let unset = graph(
        [reader(&still), writer("Write1", None)],
        &[(2, "image".into(), 1)],
    );
    assert!(matches!(
        refusal(&unset, &[NodeId(2)], one),
        RenderRefusal::NoFile
    ));

    let unconnected = graph([writer("Write1", Some(&out.join("a.exr")))], &[]);
    assert!(matches!(
        refusal(&unconnected, &[NodeId(1)], one),
        RenderRefusal::Lacks(details) if details.len() == 1
    ));

    let png = reading(&still, &out.join("a.png"));
    assert!(matches!(
        refusal(&png, &[NodeId(2)], one),
        RenderRefusal::Format(Some(extension)) if extension == "png"
    ));
    let upper = reading(&still, &out.join("a.EXR"));
    assert!(matches!(
        run(&upper, &[NodeId(2)], one, &|| false).1,
        Ok(Some(()))
    ));
    std::fs::remove_dir_all(&out).unwrap();

    let relative = reading(&still, Path::new("./a.exr"));
    assert!(matches!(
        refusal(&relative, &[NodeId(2)], one),
        RenderRefusal::Unanchored
    ));

    let unnumbered = reading(&still, &out.join("a.exr"));
    assert!(matches!(
        refusal(&unnumbered, &[NodeId(2)], frames(1, 2)),
        RenderRefusal::NoFrameNumber
    ));

    assert!(!out.exists());
}

#[test]
fn frames_written_twice_or_read_by_the_render_are_refused() {
    let directory = directory("render");
    let still = directory.join("still.png");
    write_png(&still, 200);
    let out = directory.join("out");
    // A sequence is scanned before the checks, which needs its directory.
    std::fs::create_dir(&out).unwrap();

    let file = out.join("comp.####.exr");
    let twice = graph(
        [
            reader(&still),
            writer("Write1", Some(&file)),
            writer("Write2", Some(&file)),
        ],
        &[(2, "image".into(), 1), (3, "image".into(), 1)],
    );
    assert!(matches!(
        refusal(&twice, &[NodeId(2), NodeId(3)], frames(1, 2)),
        RenderRefusal::Collides { with, .. } if with == "Write1"
    ));

    // A Writer whose Reader reads a frame it would write.
    let precomp = graph(
        [
            reader(out.join("comp.####.exr")),
            writer("Write1", Some(&file)),
        ],
        &[(2, "image".into(), 1)],
    );
    assert!(matches!(
        refusal(&precomp, &[NodeId(2)], frames(1, 2)),
        RenderRefusal::Collides { with, .. } if with == "Reader"
    ));

    assert_eq!(listing(&out), [] as [&str; 0]);
}

#[cfg(unix)]
#[test]
fn a_directory_the_render_cannot_write_to_is_refused() {
    use std::os::unix::fs::PermissionsExt;

    let directory = directory("render");
    let still = directory.join("still.png");
    write_png(&still, 200);
    let locked = directory.join("locked");
    std::fs::create_dir(&locked).unwrap();
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).unwrap();
    // Root writes anywhere.
    if File::create(locked.join("probe")).is_ok() {
        return;
    }

    let refused = refusal(
        &reading(&still, &locked.join("out.exr")),
        &[NodeId(2)],
        frames(1, 1),
    );

    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert!(
        matches!(refused, RenderRefusal::Unwritable { .. }),
        "{refused:?}"
    );
}

#[test]
fn a_render_on_the_gpu_writes_what_one_on_the_cpu_writes() {
    let directory = directory("render-gpu");
    let still = directory.join("still.png");
    write_png(&still, 200);
    let exposed = |file: &Path| {
        graph(
            [
                reader(&still),
                exposure(Some(1.0)),
                writer("Write1", Some(file)),
            ],
            &[(2, "source".into(), 1), (3, "image".into(), 2)],
        )
    };
    let (on_cpu, on_gpu) = (directory.join("cpu.exr"), directory.join("gpu.exr"));
    let (device, queue) = headless::device();
    let mut gpu = GpuEvaluation::new(&device, &queue, Arc::default());

    let (_, cpu) = run(&exposed(&on_cpu), &[NodeId(3)], frames(1, 1), &|| false);
    let (_, rendered) = run_on(
        &exposed(&on_gpu),
        &[NodeId(3)],
        frames(1, 1),
        Some(&mut gpu),
        &|| false,
    );

    assert!(matches!(cpu, Ok(Some(()))), "{cpu:?}");
    assert!(matches!(rendered, Ok(Some(()))), "{rendered:?}");
    assert_eq!(read_image(&on_gpu).unwrap(), read_image(&on_cpu).unwrap());
}

#[test]
fn a_render_on_a_lost_gpu_fails_at_its_first_frame_and_writes_nothing() {
    let directory = directory("render-lost");
    let still = directory.join("still.png");
    write_png(&still, 200);
    let (device, queue) = headless::device();
    let mut gpu = GpuEvaluation::new(&device, &queue, Arc::new(AtomicBool::new(true)));

    let (reports, rendered) = run_on(
        &reading(&still, &directory.join("out.####.exr")),
        &[NodeId(2)],
        frames(1, 2),
        Some(&mut gpu),
        &|| false,
    );

    assert!(reports.is_empty(), "{reports:?}");
    assert!(
        matches!(
            &rendered,
            Err(RenderError::Failed {
                frame: 1,
                failure: Failure::Evaluate(EvalError::GpuLost { .. }),
                ..
            })
        ),
        "{rendered:?}"
    );
    assert_eq!(listing(&directory), ["still.png"]);
}
