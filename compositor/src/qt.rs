//! Every Qt declaration the shell uses: Qt's own headers where `cxx` can bind them, and
//! `cpp/shim.h` one-liners where it cannot.

pub use crate::timebar::frame_label;

#[cxx_qt::bridge]
pub mod ffi {
    unsafe extern "C++" {
        include!("cxx-qt-lib/qstring.h");
        type QString = cxx_qt_lib::QString;
        include!("cxx-qt-lib/qstringlist.h");
        type QStringList = cxx_qt_lib::QStringList;
        include!("cxx-qt-lib/qbytearray.h");
        type QByteArray = cxx_qt_lib::QByteArray;
        include!(<QtCore/QEvent>);
        /// Opaque: the shim reads its fields.
        #[allow(missing_debug_implementations)]
        type QEvent;
        include!(<QtWidgets/QMenu>);
        #[allow(missing_debug_implementations)]
        type QMenu;
        include!(<QtGui/QAction>);
        #[allow(missing_debug_implementations)]
        type QAction;
        include!(<QtWidgets/QLabel>);
        #[allow(missing_debug_implementations)]
        type QLabel;
        include!(<QtWidgets/QSlider>);
        #[allow(missing_debug_implementations)]
        type QSlider;

        fn value(self: &QSlider) -> i32;
    }

    unsafe extern "C++Qt" {
        include!(<QtWidgets/QMainWindow>);
        include!(<QtWidgets/QDockWidget>);
        include!(<QtWidgets/QWidget>);
        include!(<QtGui/QWindow>);
        include!(<QtGui/QScreen>);

        #[qobject]
        type QWidget;
        #[qobject]
        type QMainWindow;
        #[qobject]
        type QDockWidget;
        #[qobject]
        type QWindow;
        #[qobject]
        type QScreen;

        fn resize(self: Pin<&mut QMainWindow>, width: i32, height: i32);
        fn show(self: Pin<&mut QMainWindow>);
        #[cxx_name = "setWindowTitle"]
        fn set_window_title(self: Pin<&mut QMainWindow>, title: &QString);
        #[cxx_name = "setDockNestingEnabled"]
        fn set_dock_nesting_enabled(self: Pin<&mut QMainWindow>, enabled: bool);

        #[cxx_name = "setFloating"]
        fn set_floating(self: Pin<&mut QDockWidget>, floating: bool);
        fn raise(self: Pin<&mut QDockWidget>);
        fn show(self: Pin<&mut QDockWidget>);
        fn close(self: Pin<&mut QDockWidget>) -> bool;

        #[cxx_name = "refreshRate"]
        fn refresh_rate(self: &QScreen) -> f64;
    }

    // Qt Wayland's per-window object (private QPA API), for its native surface.
    unsafe extern "C++Qt" {
        include!(<qpa/qplatformwindow_p.h>);
        #[qobject]
        #[namespace = "QNativeInterface::Private"]
        type QWaylandWindow;

        /// Emitted when Qt Wayland unmaps the window and before it destroys the window's
        /// `wl_surface`, including when floating a dock recreates it without a platform surface
        /// event. (`surfaceDestroyed` comes only after the `wl_surface` is gone.)
        #[qsignal]
        #[cxx_name = "surfaceRoleDestroyed"]
        fn surface_role_destroyed(self: Pin<&mut QWaylandWindow>);
    }

    // A pane: a native window the GPU draws, inside a dock.
    extern "RustQt" {
        #[qobject]
        #[base = QWindow]
        type Pane = super::PaneRust;
    }

    // QWindow's constructor takes a QWindow parent, not CXX-Qt's default QObject one.
    impl cxx_qt::Constructor<(usize,), NewArguments = (usize,)> for Pane {}

    unsafe extern "RustQt" {
        #[cxx_override]
        unsafe fn event(self: Pin<&mut Pane>, event: *mut QEvent) -> bool;

        #[inherit]
        #[cxx_name = "event"]
        unsafe fn base_event(self: Pin<&mut Pane>, event: *mut QEvent) -> bool;

        #[inherit]
        #[cxx_name = "requestUpdate"]
        fn request_update(self: Pin<&mut Pane>);
        #[inherit]
        #[cxx_name = "devicePixelRatio"]
        fn device_pixel_ratio(self: &Pane) -> f64;
        #[inherit]
        fn width(self: &Pane) -> i32;
        #[inherit]
        fn height(self: &Pane) -> i32;
        #[inherit]
        fn screen(self: &Pane) -> *mut QScreen;
        #[inherit]
        #[cxx_name = "isExposed"]
        fn is_exposed(self: &Pane) -> bool;
    }

    // Receives the evaluator's results on the GUI thread. It lives as long as the event loop, unlike a
    // pane, which closes with its dock.
    extern "RustQt" {
        #[qobject]
        type Waker = super::WakerRust;
    }

    impl cxx_qt::Threading for Waker {}

    /// What the shell reads from a Qt event, positions in logical pixels.
    #[derive(Debug)]
    struct InputFields {
        x: f64,
        y: f64,
        button: i32,
        shift: bool,
        ctrl: bool,
        /// Keys only.
        alt: bool,
        /// Keys only: the Super or Windows key on Linux.
        meta: bool,
        wheel_y: i32,
        key: i32,
        /// The key's position on the keyboard: an XKB keycode on Wayland and X11.
        native_scan_code: u32,
        auto_repeat: bool,
        surface_about_to_be_destroyed: bool,
    }

    /// The parameter panel as Rust sends it.
    #[derive(Debug)]
    struct PanelData {
        /// Whether a node is shown, or that none is selected.
        shown: bool,
        /// The shown node's id: rows of another node than last shown are made anew, otherwise
        /// they refresh in place.
        node: u64,
        /// The node's prim name, which the artist can type over to rename it.
        name: QString,
        /// The node's type, shown beside a name that does not say it, or empty.
        type_label: QString,
        pinned: bool,
        /// Why the stage's definition of the node was refused, or empty.
        problem: QString,
        rows: Vec<PanelRow>,
    }

    #[derive(Debug)]
    struct PanelRow {
        name: QString,
        label: QString,
        kind: RowKind,
        authored: bool,
        tooltip: QString,
        text: QString,
        /// Color only: R, G and B, each in its own field.
        components: [QString; 3],
        /// Bool only: whether the box is checked.
        checked: bool,
        /// Float and Color: the slider's positions from 0, and where it is.
        ticks: i32,
        tick: i32,
        /// Color only: whether R, G and B are equal as shown, which shows the slider.
        grey: bool,
        /// Property only: whether a value can be typed, and whether evaluation ignores it. A
        /// connection is never typed into.
        editable: bool,
        unused: bool,
        /// What the row's key button shows.
        keys: RowKeys,
    }

    /// How a row stands in time at the frame, as its key button shows it.
    #[derive(Debug)]
    #[repr(u8)]
    enum RowKeys {
        /// The row takes no keys, and has no button.
        None,
        Constant,
        /// Keyed in the project file, with no key at the frame.
        Keyed,
        KeyHere,
        /// Animated by another file.
        Elsewhere,
    }

    /// How a message box is marked.
    #[derive(Debug)]
    #[repr(u8)]
    enum MessageSeverity {
        Warning,
        Error,
    }

    #[derive(Debug)]
    #[repr(u8)]
    enum RowKind {
        Float,
        /// A whole frame number, in a field alone.
        Frame,
        /// A file the node reads: Browse… and Reload.
        File,
        /// A file a render writes: Browse… to name one, which need not exist, and no Reload.
        FileToWrite,
        /// R, G and B, each a number in its own field.
        Color,
        /// On or off, a checkbox.
        Bool,
        /// One of the node's other properties, under its full name, removed where a parameter
        /// is reset.
        Property,
        /// A declared input whose connections were refused, read-only, disconnected where a
        /// parameter is reset.
        Connection,
    }

    /// What the artist did to the panel, on the row of the parameter named, or to the node's name
    /// for a rename.
    #[derive(Debug)]
    struct PanelGesture {
        kind: PanelGestureKind,
        parameter: QString,
        /// Where the slider is, for a drag began or dragged.
        tick: i32,
        /// What was typed, into a field of either kind or the name.
        text: QString,
        /// Which of a colour's fields was typed into or dragged: R 0, G 1, B 2.
        component: i32,
        /// For a field drag, the pixels across since the last move, and the power of ten each
        /// pixel's step is shifted by: 1 with Shift, −1 with Ctrl.
        pixels: i32,
        shift: i32,
    }

    #[derive(Debug)]
    #[repr(u8)]
    enum PanelGestureKind {
        DragBegan,
        Dragged,
        DragEnded,
        DragCancelled,
        /// A number field dragged across from its first pixel, which begins the edit, as
        /// DragBegan does; the slider's DragEnded and DragCancelled end it.
        FieldDragBegan,
        FieldDragged,
        Typed,
        Reset,
        Browse,
        /// Reload files, on a file's row.
        Reload,
        /// The key button: set a key at the frame, or remove the one there.
        KeyToggled,
        Pin,
        Unpin,
        /// A new name typed for the node.
        Renamed,
        /// A checkbox clicked, turning its value over.
        Toggled,
    }

    /// The timebar as Rust sends it.
    #[derive(Debug)]
    struct TimebarData {
        first: f64,
        last: f64,
        frame: f64,
        /// Frames per second, which the bar's ticks follow.
        rate: f64,
        /// Whether the texts and the ticks read as timecode rather than as numbers.
        timecode: bool,
        frame_text: QString,
        first_text: QString,
        last_text: QString,
        rate_text: QString,
        playing: Playing,
        real_time: bool,
        looping: bool,
        /// Whether the range is the viewed node's input range rather than the timeline's.
        input: bool,
        input_found: bool,
        /// How playback keeps up, or nothing.
        status: QString,
        /// Each whole frame's from the first.
        marks: Vec<FrameMark>,
        /// The frames at which the parameter panel's node has a key.
        key_frames: Vec<f64>,
    }

    #[derive(Debug)]
    #[repr(u8)]
    enum Playing {
        Stopped,
        Forward,
        Backward,
    }

    /// [`opencompositor_core::FrameMark`], for the bar.
    #[derive(Debug)]
    struct FrameMark {
        cached: bool,
        missing: bool,
        held: bool,
    }

    /// What the artist did to the timebar.
    #[derive(Debug)]
    struct TimebarGesture {
        kind: TimebarGestureKind,
        /// The frame scrubbed to.
        frame: f64,
        text: QString,
    }

    #[derive(Debug)]
    #[repr(u8)]
    enum TimebarGestureKind {
        Scrubbed,
        FrameTyped,
        FirstTyped,
        LastTyped,
        RateTyped,
        /// Escape in a field: show the timebar as it was.
        Restore,
        FirstFrame,
        StepBackward,
        /// Plays backwards, or stops if it does.
        PlayBackward,
        /// Plays forwards, or stops if it does.
        PlayForward,
        StepForward,
        LastFrame,
        /// Each of these three turns its choice to the other of what the timebar shows.
        ToggleLooping,
        ToggleRealTime,
        ToggleTimecode,
        GlobalRange,
        InputRange,
    }

    extern "Rust" {
        /// A frame as the bar labels it: its number, or its timecode at the rate.
        fn frame_label(frame: f64, rate: f64, timecode: bool) -> String;
    }

    #[namespace = "shim"]
    unsafe extern "C++" {
        include!("shim.h");

        #[allow(missing_debug_implementations)]
        type ParameterPanel;
        #[allow(missing_debug_implementations)]
        type CreationMenu;
        #[allow(missing_debug_implementations)]
        type ViewerStrip;
        #[allow(missing_debug_implementations)]
        type RenderDialog;

        fn new_application();
        fn exec() -> i32;
        fn exit(code: i32);
        fn platform_name() -> QString;
        /// The Qt the shim was compiled against.
        fn qt_compiled_version() -> QString;
        /// The Qt loaded at run time.
        fn qt_runtime_version() -> QString;
        fn single_shot(ms: i32, callback: fn(usize), argument: usize);

        /// The window, which calls `close_requested` instead of closing.
        fn new_main_window(close_requested: fn()) -> UniquePtr<QMainWindow>;
        /// Names the project in the title, marked if modified.
        unsafe fn show_project(window: *mut QMainWindow, name: &QString, modified: bool);
        /// A menu at the end of the window's menu bar, which owns it.
        unsafe fn new_menu(window: *mut QMainWindow, title: &QString) -> *mut QMenu;
        /// A menu at the end of `menu`, which owns it.
        unsafe fn new_submenu(menu: *mut QMenu, title: &QString) -> *mut QMenu;
        unsafe fn add_separator(menu: *mut QMenu);
        /// A disabled menu item that only explains.
        unsafe fn add_note(menu: *mut QMenu, text: &QString);
        /// A menu item that calls `triggered(command)`, also from its shortcut, whichever pane has
        /// the keyboard.
        unsafe fn new_action(
            menu: *mut QMenu,
            text: &QString,
            shortcut: &QString,
            triggered: fn(usize),
            command: usize,
        ) -> *mut QAction;
        unsafe fn set_action(action: *mut QAction, text: &QString, enabled: bool);
        /// A dock in a `Qt::DockWidgetArea`, listed in `menu`.
        unsafe fn new_dock(
            window: *mut QMainWindow,
            menu: *mut QMenu,
            title: &QString,
            area: i32,
        ) -> *mut QDockWidget;
        /// Puts the pane in the dock, which owns it from then on.
        unsafe fn container(pane: *mut Pane, dock: *mut QDockWidget) -> *mut QWidget;
        /// Puts the pane in the dock above the viewer's strip, which the dock owns too: its
        /// timebar, which sends each gesture to `timebar_gesture`, caption, readout and exposure
        /// control, from `-limit` to `limit` stops by `step`. The control sends each value the
        /// artist sets to `exposure_set`.
        unsafe fn container_with_strip(
            pane: *mut Pane,
            dock: *mut QDockWidget,
            limit: f64,
            step: f64,
            exposure_set: fn(f64),
            timebar_gesture: fn(TimebarGesture),
            rates: &QStringList,
        ) -> *mut ViewerStrip;
        unsafe fn show_timebar(strip: *mut ViewerStrip, data: &TimebarData);
        /// The strip's one-line caption.
        unsafe fn strip_caption(strip: *mut ViewerStrip) -> *mut QLabel;
        unsafe fn set_readout(strip: *mut ViewerStrip, text: &QString);
        /// Shows the stops in the exposure control without sending them.
        unsafe fn show_viewer_exposure(strip: *mut ViewerStrip, stops: f64);
        /// The parameter panel, in a "Parameters" dock listed in `menu`, which divides the
        /// viewer's dock area: the viewer over the graph, the panel beside both. The window owns
        /// the dock, and the dock the panel. It sends each gesture to `send`.
        unsafe fn new_parameter_panel(
            window: *mut QMainWindow,
            menu: *mut QMenu,
            viewer: *mut QDockWidget,
            graph: *mut QDockWidget,
            send: fn(PanelGesture),
        ) -> *mut ParameterPanel;
        unsafe fn show_panel(panel: *mut ParameterPanel, data: &PanelData);
        /// The dock the panel is in, for the lifecycle check.
        unsafe fn panel_dock(panel: *mut ParameterPanel) -> *mut QDockWidget;
        /// The named row's slider, or null, for the drag check.
        unsafe fn panel_slider(panel: *mut ParameterPanel, name: &QString) -> *mut QSlider;
        /// How many pixels a drag along the panel slider's groove covers.
        unsafe fn slider_span(slider: *mut QSlider) -> i32;
        /// Sends the panel slider's window a left-button mouse event of the `QEvent::Type`, where
        /// the slider's handle sits `pixel` along its span, as the platform does, for the checks.
        unsafe fn drag_slider(slider: *mut QSlider, kind: i32, pixel: i32);
        /// Clicks the named row's key button, for the lifecycle check. Returns whether the row
        /// shows one.
        unsafe fn click_key_button(panel: *mut ParameterPanel, name: &QString) -> bool;
        /// Presses and releases the `Qt::Key` typing `text` in the window, with Alt held or not,
        /// as the platform does, for the checks.
        unsafe fn press_key(window: *mut QMainWindow, key: i32, text: &QString, alt: bool);
        /// Whether a popup, such as a menu, has the keyboard and pointer.
        fn popup_open() -> bool;
        /// Whether a modal dialog blocks input to the other windows.
        fn modal_open() -> bool;
        /// The node creation menu, which the window owns. It sends the index of the label chosen
        /// to `chosen`.
        unsafe fn new_creation_menu(
            window: *mut QMainWindow,
            chosen: fn(usize),
        ) -> *mut CreationMenu;
        unsafe fn open_creation_menu(menu: *mut CreationMenu, labels: &QStringList);
        /// Sets the caption's text, and its tooltip for when the text is clipped.
        unsafe fn set_caption(label: *mut QLabel, text: &QString);
        unsafe fn label_text(label: *mut QLabel) -> QString;
        unsafe fn tabify(
            window: *mut QMainWindow,
            first: *mut QDockWidget,
            second: *mut QDockWidget,
        );
        /// Shows the text in the status bar for a few seconds.
        unsafe fn show_status(window: *mut QMainWindow, text: &QString);
        /// Shows the text in the status bar until another status replaces it.
        unsafe fn show_error(window: *mut QMainWindow, text: &QString);
        /// A hidden label at the status bar's right, which owns it, beside any status shown.
        unsafe fn new_permanent_status(window: *mut QMainWindow) -> *mut QLabel;
        /// Shows the text in the label, or hides it when the text is empty.
        unsafe fn set_permanent_status(label: *mut QLabel, text: &QString);
        /// Runs a modal file dialog. Its nested event loop delivers paints, resizes, timers and
        /// the evaluator's results, but no input to the panes.
        unsafe fn choose_files(
            window: *mut QMainWindow,
            title: &QString,
            several: bool,
        ) -> QStringList;
        /// Runs a modal dialog naming a file to write, which need not exist, as `choose_files`
        /// does. Empty if cancelled.
        unsafe fn choose_file_to_write(window: *mut QMainWindow, title: &QString) -> QString;
        /// Runs a modal dialog choosing a USD file to open, as `choose_files` does. Empty if
        /// cancelled.
        unsafe fn choose_project(window: *mut QMainWindow) -> QString;
        /// Runs a modal dialog choosing where to save, starting at `suggested`. Empty if
        /// cancelled.
        unsafe fn choose_save_as(window: *mut QMainWindow, suggested: &QString) -> QString;
        /// Runs a modal message box with a button per answer, the first the default and the last
        /// the escape. Returns the index of the answer chosen.
        unsafe fn ask(
            window: *mut QMainWindow,
            text: &QString,
            detail: &QString,
            answers: &QStringList,
        ) -> usize;
        /// Runs a modal message box marked as `severity`, closed with OK.
        unsafe fn show_message(
            window: *mut QMainWindow,
            severity: MessageSeverity,
            text: &QString,
            detail: &QString,
        );
        /// The render's dialog, hidden, which the window owns. Its Cancel, Escape and closing it
        /// call `cancelled`, and leave it open.
        unsafe fn new_render_dialog(window: *mut QMainWindow, cancelled: fn())
        -> *mut RenderDialog;
        /// Shows the dialog, application-modal, with the text and a bar at `written` of `total`,
        /// and Cancel disabled as "Cancelling…" once `cancelling`.
        unsafe fn show_render_progress(
            dialog: *mut RenderDialog,
            text: &QString,
            written: i32,
            total: i32,
            cancelling: bool,
        );
        unsafe fn close_render_dialog(dialog: *mut RenderDialog);
        /// Takes the keyboard from a focused text field, which applies what was typed in it.
        fn commit_focused_field();
        /// A path as the file system names it.
        fn encode_name(path: &QString) -> QByteArray;
        /// A file system name as a path.
        fn decode_name(name: &[u8]) -> QString;
        fn close_modal_dialog();

        /// Calls `handle(event type, fields)` for every key press and release in the application,
        /// before any window or widget receives it, and for the application losing the
        /// keyboard. The event goes no further if `handle` returns true.
        fn filter_keys(handle: fn(i32, InputFields) -> bool);
        /// Whether a text field, a dialog, a menu or a widget's grab has the keyboard, rather
        /// than the window.
        fn keyboard_taken() -> bool;

        fn new_pane(index: usize) -> *mut Pane;
        fn new_waker() -> *mut Waker;
        unsafe fn delete_waker(waker: *mut Waker);

        unsafe fn event_type(event: *const QEvent) -> i32;
        unsafe fn input_fields(event: *const QEvent) -> InputFields;
        fn wayland_display() -> usize;
        fn wayland_window(pane: Pin<&mut Pane>) -> *mut QWaylandWindow;
        fn wayland_surface(window: Pin<&mut QWaylandWindow>) -> usize;
        fn x11_display() -> usize;
        fn x11_window(pane: &Pane) -> u64;
    }
}

use std::pin::Pin;

use cxx_qt::CxxQtType;

pub use ffi::{Pane, QWaylandWindow};

/// A pane holds only its index into [`opencompositor_core::Pane::ALL`]; the state is the app's.
#[derive(Debug)]
pub struct PaneRust {
    index: usize,
}

#[derive(Debug, Default)]
pub struct WakerRust;

impl cxx_qt::Constructor<(usize,)> for ffi::Pane {
    type BaseArguments = ();
    type InitializeArguments = ();
    type NewArguments = (usize,);

    fn route_arguments(arguments: (usize,)) -> ((usize,), (), ()) {
        (arguments, (), ())
    }

    fn new((index,): (usize,)) -> PaneRust {
        PaneRust { index }
    }
}

impl ffi::Pane {
    /// # Safety
    ///
    /// Qt passes a live event for the duration of the call.
    unsafe fn event(self: Pin<&mut Self>, event: *mut ffi::QEvent) -> bool {
        let pane = opencompositor_core::Pane::ALL[self.rust().index];
        // SAFETY: as above.
        unsafe { crate::pane::event(self, pane, event) }
    }
}
