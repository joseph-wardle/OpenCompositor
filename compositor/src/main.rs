//! OpenCompositor's Qt shell. Qt owns the windows, docks, dialogs and event loop; the core's
//! [`App`] owns everything else. Everything here runs on Qt's GUI thread.

mod check;
mod creation;
mod drag;
mod keys;
mod lifecycle;
mod pace;
mod pane;
mod panel;
mod playback_check;
mod qt;
mod render;
mod timebar;

use std::cell::{Cell, OnceCell, RefCell};
use std::ffi::OsString;
use std::os::unix::ffi::OsStringExt;
use std::path::PathBuf;
use std::pin::Pin;
use std::time::Instant;

use cxx_qt::{QMetaObjectConnectionGuard, Threading};
use cxx_qt_lib::{QList, QString, QStringList};
use opencompositor_core::{
    Access, App, Command, Direction, EXPOSURE_STEP, EvaluationDevice, Event, FileIntent,
    FrameCheck, FrameTiming, MAX_EXPOSURE, Notice, Pane, Request, Session, Severity, Slot,
};

use crate::check::Seen;
use crate::qt::ffi;

/// A `Qt::DockWidgetArea` value.
const TOP_DOCK_AREA: i32 = 4;

thread_local! {
    /// Borrowed only while the app handles an event, during which nothing calls Qt: Qt can call
    /// back into the shell synchronously, as when floating a dock destroys a pane's surface.
    static APP: RefCell<Option<App>> = const { RefCell::new(None) };
    static WIDGETS: OnceCell<Widgets> = const { OnceCell::new() };
    /// The menus' commands, by the index each item passes to `run_command`.
    static COMMANDS: OnceCell<Vec<Command>> = const { OnceCell::new() };
    /// Whether a scripted check runs, whose untitled projects are never autosaved, so that no
    /// later start offers to recover them.
    static CHECKING: Cell<bool> = const { Cell::new(false) };
    /// Each pane's connection to Qt Wayland's `surfaceRoleDestroyed`.
    static SURFACE_WATCHES: RefCell<[Option<QMetaObjectConnectionGuard>; Pane::COUNT]> =
        RefCell::new(Default::default());
}

/// The Qt objects the shell acts on. Docks are hidden when closed, not deleted, so all of them
/// live until the main window is destroyed after the event loop.
#[derive(Clone, Copy, Debug)]
pub struct Widgets {
    pub window: *mut ffi::QMainWindow,
    pub docks: [*mut ffi::QDockWidget; Pane::COUNT],
    pub panes: [*mut qt::Pane; Pane::COUNT],
    pub panel: *mut ffi::ParameterPanel,
    pub creation_menu: *mut ffi::CreationMenu,
    /// Under the viewer: its caption, readout and exposure.
    pub strip: *mut ffi::ViewerStrip,
    /// The strip's first line.
    pub caption: *mut ffi::QLabel,
    /// At the status bar's right, while the GPU is unavailable or has reported errors.
    pub gpu_label: *mut ffi::QLabel,
    pub render_dialog: *mut ffi::RenderDialog,
    pub undo: *mut ffi::QAction,
    pub redo: *mut ffi::QAction,
}

/// What the shell was started to do besides showing the window.
enum Check {
    Lifecycle(PathBuf),
    Drag(PathBuf, drag::Drag, bool),
    Playback(playback_check::Run),
}

fn usage() -> ! {
    eprintln!(
        "usage: opencompositor [--cpu] [FILE | --render PROJECT [--frames FIRST-LAST] [--writer NAME]... | --lifecycle-check IMAGE | --drag-check IMAGE [TYPE [PARAMETER]] [keyed] | --playback-check IMAGE_PATTERN [exposure | blur | merge SECOND_PATTERN] [BUDGET_MIB] [cold] [keyed]]"
    );
    std::process::exit(2)
}

fn main() {
    let mut arguments: Vec<OsString> = std::env::args_os().skip(1).collect();
    let device = if arguments.first().is_some_and(|flag| flag == "--cpu") {
        arguments.remove(0);
        EvaluationDevice::Cpu
    } else {
        EvaluationDevice::Gpu
    };
    // Before Qt starts, so that a render needs no display.
    if arguments.first().is_some_and(|flag| flag == "--render") {
        std::process::exit(render::run(device, &arguments[1..]));
    }
    let mut project = None;
    let check = match &arguments[..] {
        [] => None,
        [file] if !file.to_string_lossy().starts_with("--") => {
            project = Some(absolute(file));
            None
        }
        [flag, image] if flag == "--lifecycle-check" => Some(Check::Lifecycle(absolute(image))),
        [flag, image, rest @ ..] if flag == "--drag-check" => {
            let (rest, keyed) = match rest {
                [rest @ .., last] if last == "keyed" => (rest, true),
                rest => (rest, false),
            };
            let names: Option<Vec<&str>> = rest.iter().map(|name| name.to_str()).collect();
            let parsed = match names.as_deref() {
                Some([]) => drag::run_all(&absolute(image), device, keyed),
                Some(&[type_name]) => drag::Drag::parse(type_name, None),
                Some(&[type_name, parameter]) => drag::Drag::parse(type_name, Some(parameter)),
                _ => usage(),
            };
            match parsed {
                Ok(drag) => Some(Check::Drag(absolute(image), drag, keyed)),
                Err(refusal) => {
                    eprintln!("opencompositor: {refusal}");
                    usage()
                }
            }
        }
        [flag, pattern, rest @ ..] if flag == "--playback-check" => {
            match playback_check::Run::parse(pattern, rest) {
                Some(run) => Some(Check::Playback(run)),
                None => usage(),
            }
        }
        _ => usage(),
    };
    // The shim calls Qt's private API, which has no ABI guarantee across Qt releases, while the
    // dynamic loader accepts any Qt exporting the unversioned Qt_6_PRIVATE_API symbols.
    let (compiled, running) = (ffi::qt_compiled_version(), ffi::qt_runtime_version());
    if compiled != running {
        eprintln!(
            "opencompositor was built against Qt {compiled} but loaded Qt {running}; rebuild it"
        );
        std::process::exit(2);
    }

    ffi::new_application();
    let waker = ffi::new_waker();
    // SAFETY: the waker is live. Its thread handle outlives it: queueing fails once it is deleted.
    let waker_thread = unsafe { &*waker }.qt_thread();
    let mut app = App::new(device, move |notice| {
        // Fails only once the waker is deleted at exit, when nothing is left to tell.
        let _ = waker_thread.queue(move |_| receive(notice));
    });
    match check {
        Some(Check::Lifecycle(_)) => app.check_frames(),
        Some(Check::Drag(..) | Check::Playback { .. }) => app.time_frames(),
        None => {}
    }
    APP.with(|cell| *cell.borrow_mut() = Some(app));

    let mut window = ffi::new_main_window(close_requested);
    window.pin_mut().set_dock_nesting_enabled(true);
    window.pin_mut().resize(1400, 900);
    let window_ptr = window.as_mut_ptr();
    // SAFETY: the window is live; it owns the menus.
    let [file_menu, edit_menu, node_menu, viewer_menu, window_menu] =
        ["&File", "&Edit", "&Node", "&Viewer", "&Window"]
            .map(|title| unsafe { ffi::new_menu(window_ptr, &QString::from(title)) });
    let mut commands = Vec::new();
    let mut add = |menu, text: &str, shortcut: &str, command| {
        let [text, shortcut] = [text, shortcut].map(QString::from);
        // SAFETY: the menu is live; it owns the action.
        let action =
            unsafe { ffi::new_action(menu, &text, &shortcut, run_command, commands.len()) };
        commands.push(command);
        action
    };
    add(file_menu, "&New", "Ctrl+N", Command::New);
    add(file_menu, "&Open…", "Ctrl+O", Command::Open);
    add(file_menu, "&Save", "Ctrl+S", Command::Save);
    add(file_menu, "Save &As…", "Ctrl+Shift+S", Command::SaveAs);
    // SAFETY: the file menu is live.
    unsafe { ffi::add_separator(file_menu) };
    add(file_menu, "&Read Files…", "R", Command::ReadFiles);
    add(
        file_menu,
        "Re&load the Selected Readers",
        "",
        Command::Reload,
    );
    // SAFETY: the file menu is live.
    unsafe { ffi::add_separator(file_menu) };
    // D, since Read Files has R.
    add(file_menu, "Ren&der", "", Command::Render);
    // SAFETY: the file menu is live.
    unsafe { ffi::add_separator(file_menu) };
    add(file_menu, "&Quit", "Ctrl+Q", Command::Quit);
    let undo = add(edit_menu, "&Undo", "Ctrl+Z", Command::Undo);
    let redo = add(edit_menu, "&Redo", "Ctrl+Shift+Z", Command::Redo);
    // SAFETY: the node menu is live; it owns the note.
    unsafe { ffi::add_note(node_menu, &QString::from("Create a Node\tTab")) };
    add(node_menu, "Toggle &Active\tD", "", Command::ToggleActive);
    // The key filter takes the digit row by position and H for the pane under the pointer, so
    // these items only name their keys, after a tab, rather than binding shortcuts.
    let slot_menus = [
        ("&View Slot", "", Command::ViewSlot as fn(Slot) -> Command),
        (
            "&Mark the Selected Node in Slot",
            "Ctrl+",
            Command::MarkSlot,
        ),
        ("&Frame the Node in Slot", "Shift+", Command::FrameMark),
    ];
    for (title, modifier, command) in slot_menus {
        // SAFETY: the viewer menu is live; it owns the submenu.
        let menu = unsafe { ffi::new_submenu(viewer_menu, &QString::from(title)) };
        for digit in (1..=9).chain([0]) {
            let slot = Slot::new(digit).expect("a digit");
            add(
                menu,
                &format!("Slot {digit}\t{modifier}{digit}"),
                "",
                command(slot),
            );
        }
    }
    // SAFETY: the viewer menu is live.
    unsafe { ffi::add_separator(viewer_menu) };
    add(viewer_menu, "&Fit the Image\tH", "", Command::FitImage);
    add(
        viewer_menu,
        "&Actual Size\tShift+H",
        "",
        Command::ActualSize,
    );
    // SAFETY: the viewer menu is live; it owns the note.
    unsafe { ffi::add_note(viewer_menu, &QString::from("Pan\tSpace+Drag, Middle-Drag")) };
    // SAFETY: the viewer menu is live.
    unsafe { ffi::add_separator(viewer_menu) };
    add(viewer_menu, "&Brighten\tE", "", Command::ExposureUp);
    add(viewer_menu, "&Darken\tShift+E", "", Command::ExposureDown);
    add(
        viewer_menu,
        "&Reset the Exposure\tCtrl+E",
        "",
        Command::ResetExposure,
    );
    // SAFETY: the viewer menu is live.
    unsafe { ffi::add_separator(viewer_menu) };
    let playback = [
        ("&Play Forwards\tL", Command::Play(Direction::Forward)),
        ("Play &Backwards\tJ", Command::Play(Direction::Backward)),
        ("&Stop\tK", Command::Stop),
        ("Step F&orwards\tRight", Command::Step(Direction::Forward)),
        ("Step Back&wards\tLeft", Command::Step(Direction::Backward)),
        ("&Next Key\tAlt+Right", Command::GoToKey(Direction::Forward)),
        (
            "Previous &Key\tAlt+Left",
            Command::GoToKey(Direction::Backward),
        ),
        ("F&irst Frame", Command::FirstFrame),
        ("&Last Frame", Command::LastFrame),
    ];
    for (text, command) in playback {
        add(viewer_menu, text, "", command);
    }
    // SAFETY: the viewer menu is live.
    unsafe { ffi::add_separator(viewer_menu) };
    add(
        viewer_menu,
        "Evaluate on the &GPU",
        "",
        Command::EvaluateOn(EvaluationDevice::Gpu),
    );
    add(
        viewer_menu,
        "Evaluate on the &CPU",
        "",
        Command::EvaluateOn(EvaluationDevice::Cpu),
    );
    COMMANDS.with(|cell| cell.set(commands).expect("menus are made once"));
    let docks = Pane::ALL.map(|pane| {
        let title = match pane {
            Pane::Graph => "Node Graph",
            Pane::Viewer => "Viewer",
        };
        // SAFETY: the window and menu are live; the window owns the dock.
        unsafe {
            ffi::new_dock(
                window_ptr,
                window_menu,
                &QString::from(title),
                TOP_DOCK_AREA,
            )
        }
    });
    let panes = Pane::ALL.map(|pane| ffi::new_pane(pane.index()));
    let [graph_dock, viewer_dock] = Pane::ALL.map(|pane| docks[pane.index()]);
    // SAFETY: the window, menu and docks are live.
    let panel = unsafe {
        ffi::new_parameter_panel(
            window_ptr,
            window_menu,
            viewer_dock,
            graph_dock,
            panel::gesture,
        )
    };
    // SAFETY: the docks are live; each owns its pane, and the viewer's its strip, from here on.
    let (strip, caption) = unsafe {
        ffi::container(panes[Pane::Graph.index()], graph_dock);
        let strip = ffi::container_with_strip(
            panes[Pane::Viewer.index()],
            viewer_dock,
            f64::from(MAX_EXPOSURE),
            f64::from(EXPOSURE_STEP),
            exposure_set,
            timebar::gesture,
            &timebar::rates(),
        );
        (strip, ffi::strip_caption(strip))
    };
    // SAFETY: the window is live; it owns the menu.
    let creation_menu = unsafe { ffi::new_creation_menu(window_ptr, creation::chosen) };
    // SAFETY: the window is live; it owns the label.
    let gpu_label = unsafe { ffi::new_permanent_status(window_ptr) };
    // SAFETY: the window is live; it owns the dialog.
    let render_dialog = unsafe { ffi::new_render_dialog(window_ptr, render_cancelled) };
    WIDGETS.with(|cell| {
        cell.set(Widgets {
            window: window_ptr,
            docks,
            panes,
            panel,
            creation_menu,
            strip,
            caption,
            gpu_label,
            render_dialog,
            undo,
            redo,
        })
        .expect("widgets are made once")
    });
    show_undo_labels([None, None]);
    // SAFETY: the window is live.
    unsafe { ffi::show_project(window_ptr, &QString::from("Untitled"), false) };
    keys::start();
    window.pin_mut().show();
    CHECKING.set(check.is_some());
    match project {
        Some(file) => dispatch(Event::ProjectChosen(Some(file))),
        None if check.is_none() => dispatch(Event::Started),
        None => {}
    }
    match check {
        Some(Check::Lifecycle(image)) => lifecycle::start(image),
        Some(Check::Drag(image, drag, keyed)) => drag::start(image, drag, keyed),
        Some(Check::Playback(run)) => playback_check::start(run),
        None => {}
    }
    let status = ffi::exec();

    // The app goes before the window: its surfaces before the panes' native windows, and its
    // requests with it, so that the events destroying the window dispatch to nothing. Its worker
    // delivers nothing after it.
    drop(APP.with(|cell| cell.borrow_mut().take()));
    // SAFETY: nothing else deletes the waker. Results queued to it are dropped without running.
    unsafe { ffi::delete_waker(waker) };
    drop(window);
    std::process::exit(status);
}

pub fn absolute(path: &OsString) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.into())
}

/// Hands an event to the app, then does what it asks.
pub fn dispatch(event: Event) {
    let drawn = match event {
        Event::Draw(pane) => Some(pane),
        _ => None,
    };
    let Some(requests) = APP.with(|cell| cell.borrow_mut().as_mut().map(|app| app.dispatch(event)))
    else {
        return;
    };
    if let Some(pane) = drawn
        && let Some(frame) = frame_timing(pane)
    {
        check::observe(Seen::Frame(pane, frame));
    }
    for request in requests {
        perform(request);
    }
}

/// Edits the session, then does what the app asks. Returns what the edit returned.
pub fn edit<R>(edit: impl FnOnce(&mut Session) -> R) -> R {
    let (requests, edited) = APP.with(|cell| {
        let mut app = cell.borrow_mut();
        app.as_mut()
            .expect("the panel and the drag check edit while the app runs")
            .edit(edit)
    });
    for request in requests {
        perform(request);
    }
    edited
}

/// Reads the app: its session in the checks, its panel for a gesture on it.
pub fn read_app<R>(read: impl FnOnce(&App) -> R) -> R {
    APP.with(|cell| read(cell.borrow().as_ref().expect("the app runs")))
}

/// Names in the Edit menu what undo and redo would do, and disables either when there is nothing.
fn show_undo_labels(labels: [Option<&str>; 2]) {
    let widgets = widgets();
    for ((action, verb), label) in [(widgets.undo, "&Undo"), (widgets.redo, "&Redo")]
        .into_iter()
        .zip(labels)
    {
        let text = match label {
            Some(label) => format!("{verb} {label}"),
            None => verb.to_owned(),
        };
        // SAFETY: the Edit menu owns the action, and lives as long as the window.
        unsafe { ffi::set_action(action, &QString::from(&text), label.is_some()) };
    }
}

fn exposure_set(stops: f64) {
    dispatch(Event::ViewerExposureSet(stops as f32));
}

fn run_command(index: usize) {
    let command =
        COMMANDS.with(|cell| cell.get().expect("menus are made before the event loop")[index]);
    if matches!(
        command,
        Command::New
            | Command::Open
            | Command::Save
            | Command::SaveAs
            | Command::Render
            | Command::Quit
    ) {
        ffi::commit_focused_field();
    }
    dispatch(Event::Command(command));
}

fn close_requested() {
    ffi::commit_focused_field();
    dispatch(Event::Command(Command::Quit));
}

pub fn perform(request: Request) {
    let widgets = widgets();
    match request {
        Request::Redraw(pane) => pace::redraw(pane),
        Request::AttachSurface(pane) => {
            let attached = with_pane_window(pane, |mut window| {
                let size = pane::size(&window);
                pane::native_window(window.as_mut(), pane).map(|native| (native, size))
            });
            if let Some((window, size)) = attached {
                dispatch(Event::SurfaceCreated { pane, window, size });
            }
        }
        Request::ChooseFiles(intent) => {
            let title = match intent {
                FileIntent::CreateReaders(_) => "Read Files",
                FileIntent::SetFile { .. } => "Choose a File",
            };
            let title = QString::from(title);
            let paths = if let FileIntent::SetFile {
                access: Access::Write,
                ..
            } = intent
            {
                // SAFETY: the window is live.
                let chosen = unsafe { ffi::choose_file_to_write(widgets.window, &title) };
                (!chosen.is_empty())
                    .then(|| path(&chosen))
                    .into_iter()
                    .collect()
            } else {
                let several = intent.allows_several();
                // SAFETY: the window is live.
                let chosen = unsafe { ffi::choose_files(widgets.window, &title, several) };
                QList::from(&chosen).iter().map(path).collect()
            };
            dispatch(Event::FilesChosen { intent, paths });
        }
        // SAFETY: the window is live.
        Request::ShowStatus(text) => unsafe {
            ffi::show_status(widgets.window, &QString::from(&text))
        },
        // SAFETY: the window is live.
        Request::ShowError(text) => unsafe {
            ffi::show_error(widgets.window, &QString::from(&text))
        },
        // SAFETY: the caption lives as long as the viewer's dock.
        Request::ShowViewerCaption(text) => unsafe {
            ffi::set_caption(widgets.caption, &QString::from(&text))
        },
        // SAFETY: the strip lives as long as the viewer's dock.
        Request::ShowReadout(text) => unsafe {
            ffi::set_readout(widgets.strip, &QString::from(&text))
        },
        // SAFETY: the strip lives as long as the viewer's dock.
        Request::ShowViewerExposure(stops) => unsafe {
            ffi::show_viewer_exposure(widgets.strip, f64::from(stops))
        },
        Request::ShowUndoLabels { undo, redo } => show_undo_labels([undo, redo]),
        Request::ShowCreationMenu(anchor) => creation::show(anchor),
        Request::ShowPanel(shown) => panel::show(shown.as_ref()),
        // SAFETY: the window owns the label, and lives as long as it.
        Request::ShowGpuLabel(text) => unsafe {
            let text = QString::from(text.as_deref().unwrap_or_default());
            ffi::set_permanent_status(widgets.gpu_label, &text)
        },
        Request::RetryDeviceCreation { attempt, after } => {
            let milliseconds = i32::try_from(after.as_millis()).unwrap_or(i32::MAX);
            ffi::single_shot(milliseconds, retry_device_creation, attempt as usize);
        }
        Request::Autosave { .. } if CHECKING.get() => {}
        Request::Autosave { after } => {
            let milliseconds = i32::try_from(after.as_millis()).unwrap_or(i32::MAX);
            ffi::single_shot(milliseconds, autosave, 0);
        }
        Request::CollectPixelRead { after } => {
            let milliseconds = i32::try_from(after.as_millis()).unwrap_or(i32::MAX);
            ffi::single_shot(milliseconds, collect_pixel_read, 0);
        }
        Request::Advance { after } => {
            // Qt's timers count whole milliseconds, so the advance is at the nearest; the clock
            // keeps time from when it started, not from each tick.
            let milliseconds = (after.as_micros() + 500) / 1000;
            let milliseconds = i32::try_from(milliseconds).unwrap_or(i32::MAX);
            ffi::single_shot(milliseconds, advance, 0);
        }
        Request::ShowTimebar(shown) => timebar::show(&shown),
        // SAFETY: the window is live.
        Request::ShowProject { name, modified } => unsafe {
            ffi::show_project(widgets.window, &QString::from(&name), modified)
        },
        Request::ChooseProject => {
            // SAFETY: the window is live.
            let chosen = unsafe { ffi::choose_project(widgets.window) };
            let file = (!chosen.is_empty()).then(|| path(&chosen));
            dispatch(Event::ProjectChosen(file));
        }
        Request::ChooseSaveAs { suggested, then } => {
            let suggested = QString::from(&*suggested.to_string_lossy());
            // SAFETY: the window is live.
            let chosen = unsafe { ffi::choose_save_as(widgets.window, &suggested) };
            let file = (!chosen.is_empty()).then(|| path(&chosen));
            dispatch(Event::SaveAsChosen { file, then });
        }
        Request::Ask(question) => {
            let mut labels = QList::<QString>::default();
            for (label, _) in &question.answers {
                labels.append(QString::from(label));
            }
            let [text, detail] = [&question.text, &question.detail].map(QString::from);
            let labels = QStringList::from(&labels);
            // SAFETY: the window is live.
            let chosen = unsafe { ffi::ask(widgets.window, &text, &detail, &labels) };
            let mut answers = question.answers;
            let (_, answer) = answers.swap_remove(chosen.min(answers.len() - 1));
            dispatch(Event::Answered(answer));
        }
        Request::ShowMessage(message) => {
            let severity = match message.severity {
                Severity::Warning => ffi::MessageSeverity::Warning,
                Severity::Error => ffi::MessageSeverity::Error,
            };
            let [text, detail] = [&message.text, &message.detail].map(QString::from);
            // SAFETY: the window is live.
            unsafe { ffi::show_message(widgets.window, severity, &text, &detail) };
        }
        // SAFETY: the window owns the dialog, and lives as long as it.
        Request::ShowRenderProgress(Some(progress)) => unsafe {
            let count = |files: usize| i32::try_from(files).unwrap_or(i32::MAX);
            ffi::show_render_progress(
                widgets.render_dialog,
                &QString::from(&progress.text),
                count(progress.written),
                count(progress.total),
                progress.cancelling,
            )
        },
        // SAFETY: as above.
        Request::ShowRenderProgress(None) => unsafe {
            ffi::close_render_dialog(widgets.render_dialog)
        },
        Request::Quit => ffi::exit(0),
    }
}

fn render_cancelled() {
    dispatch(Event::RenderCancelled);
}

/// One whose timer fires after the app has dropped dispatches to nothing.
fn advance(_: usize) {
    let started = Instant::now();
    dispatch(Event::Advance(started));
    check::observe(Seen::Advanced(started.elapsed()));
}

/// Dispatches a notice from another thread, and tells the checks.
fn receive(notice: Notice) {
    let lost = matches!(notice, Notice::DeviceLost { .. });
    let received = Instant::now();
    let delivered = match &notice {
        Notice::Evaluated(evaluated) => Some(Seen::Delivered {
            job: evaluated.job(),
            frame: evaluated.frame(),
            timing: evaluated.timing,
            window: evaluated.data_window(),
            received,
        }),
        Notice::DeviceLost { .. }
        | Notice::Scanned { .. }
        | Notice::Copied(_)
        | Notice::Rendering(_)
        | Notice::RenderEnded(_) => None,
    };
    dispatch(Event::from(notice));
    if lost {
        check::observe(Seen::Retired(received.elapsed()));
    }
    if let Some(delivered) = delivered {
        check::observe(delivered);
    }
}

/// Every attempt is dispatched; the app ignores all but the last. One whose timer fires after
/// the app has dropped dispatches to nothing.
fn retry_device_creation(attempt: usize) {
    let started = Instant::now();
    dispatch(Event::RetryDeviceCreation(attempt as u64));
    check::observe(Seen::Attempted(started.elapsed()));
}

/// One whose timer fires after the app has dropped dispatches to nothing.
fn autosave(_: usize) {
    dispatch(Event::Autosave);
}

/// One whose timer fires after the app has dropped dispatches to nothing.
fn collect_pixel_read(_: usize) {
    dispatch(Event::CollectPixelRead);
}

pub fn path(name: &QString) -> PathBuf {
    let bytes = ffi::encode_name(name);
    PathBuf::from(OsString::from_vec(bytes.as_slice().to_vec()))
}

pub fn has_surface(pane: Pane) -> bool {
    APP.with(|cell| {
        cell.borrow()
            .as_ref()
            .is_some_and(|app| app.has_surface(pane))
    })
}

/// What the pane's frames have proved, in the lifecycle check.
pub fn frame_check(pane: Pane) -> Option<FrameCheck> {
    APP.with(|cell| cell.borrow().as_ref()?.frame_check(pane))
}

/// Destroys the GPU device, in the lifecycle check.
pub fn destroy_device() {
    APP.with(|cell| {
        if let Some(app) = cell.borrow_mut().as_mut() {
            app.destroy_device();
        }
    });
}

/// Has the viewer cache hold at most `bytes` of copies, in the playback check.
pub fn set_viewer_cache_budget(bytes: u64) {
    APP.with(|cell| {
        if let Some(app) = cell.borrow_mut().as_mut() {
            app.set_viewer_cache_budget(bytes);
        }
    });
}

/// How many GPU errors this session left uncaptured.
pub fn gpu_errors() -> u64 {
    APP.with(|cell| cell.borrow().as_ref().map_or(0, |app| app.gpu_errors()))
}

/// The latest job given the worker.
pub fn latest_job() -> u64 {
    APP.with(|cell| cell.borrow().as_ref().map_or(0, App::latest_job))
}

pub fn frame_timing(pane: Pane) -> Option<FrameTiming> {
    APP.with(|cell| cell.borrow().as_ref()?.frame_timing(pane))
}

/// Runs the callbacks of the GPU's completed work, in the drag check.
pub fn poll_gpu() {
    APP.with(|cell| {
        if let Some(app) = cell.borrow().as_ref() {
            app.poll_gpu();
        }
    });
}

pub fn evaluation_device() -> EvaluationDevice {
    APP.with(|cell| (cell.borrow().as_ref()).map_or(EvaluationDevice::Cpu, App::evaluation_device))
}

/// The job whose image the viewer last presented.
pub fn presented_job() -> Option<u64> {
    APP.with(|cell| cell.borrow().as_ref()?.presented_job())
}

pub fn widgets() -> Widgets {
    WIDGETS.with(|cell| *cell.get().expect("widgets are made before the event loop"))
}

/// Calls `use_window` with the pane's window. The reference ends with it.
fn with_pane_window<R>(pane: Pane, use_window: impl FnOnce(Pin<&mut qt::Pane>) -> R) -> R {
    let window = widgets().panes[pane.index()];
    // SAFETY: a pane lives as long as its dock, until the main window is destroyed after the app,
    // and requests come only from the app or the lifecycle check's steps in the event loop. The
    // reference may overlap the one Qt passes to the pane's `event` further up the stack, since
    // requests are performed while dispatching its events, but `Pane` is a zero-sized opaque type:
    // neither covers memory that Rust reads or writes, and Qt reaches the window only from C++.
    // Rust reads the pane's own state with `rust()` alone; a `rust_mut()` held across a dispatch
    // would put a real `&mut PaneRust` under one held further up.
    use_window(unsafe { Pin::new_unchecked(&mut *window) })
}

/// Follows Qt Wayland's `surfaceRoleDestroyed` for the pane's current window, replacing the
/// previous connection, whose window Qt may since have replaced.
pub fn watch_surface(pane: Pane, wayland: Pin<&mut qt::QWaylandWindow>) {
    let connection =
        wayland.on_surface_role_destroyed(move |_| dispatch(Event::SurfaceDestroyed(pane)));
    let previous = SURFACE_WATCHES.with(|cell| cell.borrow_mut()[pane.index()].replace(connection));
    drop(previous);
}
