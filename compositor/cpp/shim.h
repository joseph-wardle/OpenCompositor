// What cxx cannot bind: one-liners for constructors, statics, templates and casts, and the plain
// Qt widgets that Rust fills and that send its gestures back.
#pragma once
#include <QtCore/QByteArray>
#include <QtCore/QEvent>
#include <QtCore/QString>
#include <QtCore/QStringList>
#include <QtGui/QAction>
#include <QtWidgets/QDialog>
#include <QtWidgets/QDockWidget>
#include <QtWidgets/QFrame>
#include <QtWidgets/QLabel>
#include <QtWidgets/QMainWindow>
#include <QtWidgets/QMenu>
#include <QtWidgets/QSlider>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>
#include <qpa/qplatformwindow_p.h>

#include "rust/cxx.h"

class Pane;
class Waker;
struct InputFields;
struct PanelData;
struct PanelRow;
struct PanelGesture;
enum class PanelGestureKind : uint8_t;
enum class RowKind : uint8_t;
enum class MessageSeverity : uint8_t;
enum class RowKeys : uint8_t;
struct TimebarData;
struct TimebarGesture;
enum class TimebarGestureKind : uint8_t;
class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QLineEdit;
class QProgressBar;
class QPushButton;
class QListWidget;
class QListWidgetItem;
class QScrollArea;
class QToolButton;

namespace shim {
using QWaylandWindow = QNativeInterface::Private::QWaylandWindow;

// One node's parameters in rows, shown as Rust sends them, each gesture on them sent back with the
// row's parameter name. Rows are rebuilt only when the node changed, otherwise refreshed in place,
// so that a drag survives the refreshes it causes. Nothing is sent during a refresh.
class ParameterPanel : public QWidget {
  public:
    ParameterPanel(rust::Fn<void(PanelGesture)> gestures, QWidget *parent);
    void show_panel(const PanelData &data);
    // The named row's slider, or null.
    QSlider *slider(const QString &name) const;
    // Clicks the named row's key button, if it shows one.
    bool click_key_button(const QString &name);

  protected:
    bool eventFilter(QObject *watched, QEvent *event) override;

  private:
    struct Row {
        QString name;
        QLabel *label;
        // Null for a colour.
        QLineEdit *field;
        // A colour's R, G and B; null for every other row.
        std::array<QLineEdit *, 3> components;
        // A bool's box; null for every other row.
        QCheckBox *check;
        // A float's or a colour's; null for every other row.
        QSlider *slider;
        // Null for a row that never takes keys; hidden while it takes none.
        QToolButton *key;
        // What the key button last showed, so that it is drawn anew only when that changes.
        std::optional<RowKeys> keys;
        // The field's text as last refreshed, which Escape restores.
        QString shown;
        // The same for each of a colour's fields.
        std::array<QString, 3> shown_components;
        bool authored;
        RowKind kind;
    };
    // Whether the rows shown are those `data` names, with the same kinds.
    bool same_rows(const PanelData &data) const;
    void rebuild(const PanelData &data);
    void refresh(Row &row, const PanelRow &data);
    Row *row(const QString &name);
    // The field's text, if the artist changed it.
    void committed(const QString &name);
    // One of a colour's fields' text, if the artist changed it.
    void committed_component(const QString &name, int component);
    // Adds Reset to Default to the menu and pops it up, deleting it once closed.
    void popup_reset_menu(const QString &name, QMenu *menu, const QPoint &at);
    void send(PanelGestureKind kind, const QString &parameter, int tick = 0,
              const QString &text = QString(), int component = 0, int pixels = 0,
              int shift = 0);

    rust::Fn<void(PanelGesture)> gestures;
    bool refreshing = false;
    std::optional<uint64_t> node;
    QLineEdit *name;
    QString shown_name;
    QLabel *type;
    QToolButton *pin;
    QLabel *problem;
    QLabel *empty;
    QScrollArea *scroll;
    std::vector<Row> rows;
};

// The application's window.
class MainWindow : public QMainWindow {
  public:
    explicit MainWindow(rust::Fn<void()> close_requested);

  protected:
    void closeEvent(QCloseEvent *event) override;

  private:
    rust::Fn<void()> close_requested;
};

class FrameBar;

// The timeline under the viewer, shown as Rust sends it. Each gesture is sent back; nothing is sent
// while Rust shows the timebar.
class Timebar : public QWidget {
  public:
    Timebar(rust::Fn<void(TimebarGesture)> gestures, const QStringList &rates, QWidget *parent);
    void show_timebar(const TimebarData &data);

  protected:
    bool eventFilter(QObject *watched, QEvent *event) override;

  private:
    // A field that sends what is typed into it as the gesture, if the artist changed it.
    QLineEdit *field(TimebarGestureKind kind, const QString &tooltip);
    QToolButton *button(TimebarGestureKind kind, const QIcon &icon, const QString &tooltip);
    void send(TimebarGestureKind kind, double frame = 0, const QString &text = QString());

    rust::Fn<void(TimebarGesture)> gestures;
    bool refreshing = false;
    FrameBar *bar;
    QComboBox *rate;
    QLabel *status;
    QToolButton *timecode;
    QToolButton *play_backward;
    QToolButton *play_forward;
    QLineEdit *frame;
    QToolButton *looping;
    QToolButton *mode;
    QComboBox *range;
    QLineEdit *first;
    QLineEdit *last;
    QIcon play_backward_icon, play_forward_icon, stop_icon;
    QIcon loop_icon, once_icon;
};

// Under the viewer. The exposure sends each value the artist sets, in stops; nothing is sent when
// Rust shows a value.
class ViewerStrip : public QWidget {
  public:
    ViewerStrip(double limit, double step, rust::Fn<void(double)> exposure_set,
                rust::Fn<void(TimebarGesture)> timebar_gestures, const QStringList &rates,
                QWidget *parent);
    Timebar *timebar;
    QLabel *caption;
    QLabel *readout;
    QDoubleSpinBox *exposure;
};

// The node creation menu: a field over the types, which typing filters. Choosing a type sends
// its index among the labels it was opened with; closing it any other way sends nothing.
class CreationMenu : public QFrame {
  public:
    CreationMenu(rust::Fn<void(size_t)> chosen, QWidget *parent);
    // Opens at the pointer with the labels, the first current.
    void open(const QStringList &labels);

  protected:
    bool eventFilter(QObject *watched, QEvent *event) override;

  private:
    void filter(const QString &text);
    // Makes the next shown item `step` away current, if there is one.
    void step_current(int step);
    void choose(QListWidgetItem *item);

    rust::Fn<void(size_t)> chosen;
    QLineEdit *field;
    QListWidget *list;
};

// The render's progress, open from the click until the app closes it. Not QProgressDialog, whose
// Cancel, Escape and close all hide it at once, while the render may still be removing its
// interrupted file: here each only tells Rust, and the dialog stays.
class RenderDialog : public QDialog {
  public:
    RenderDialog(rust::Fn<void()> cancelled, QWidget *parent);
    void show_progress(const QString &text, int written, int total, bool cancelling);
    // Escape, and closing it, which QDialog turns into a rejection.
    void reject() override;

  private:
    rust::Fn<void()> cancelled;
    QLabel *label;
    QProgressBar *bar;
    QPushButton *cancel;
};

void new_application();
int exec();
void exit(int code);
QString platform_name();
QString qt_compiled_version();
QString qt_runtime_version();
void single_shot(int ms, rust::Fn<void(size_t)> callback, size_t argument);

std::unique_ptr<QMainWindow> new_main_window(rust::Fn<void()> close_requested);
void show_project(QMainWindow *window, const QString &name, bool modified);
QMenu *new_menu(QMainWindow *window, const QString &title);
QMenu *new_submenu(QMenu *menu, const QString &title);
void add_separator(QMenu *menu);
void add_note(QMenu *menu, const QString &text);
QAction *new_action(QMenu *menu, const QString &text, const QString &shortcut,
                rust::Fn<void(size_t)> triggered, size_t command);
void set_action(QAction *action, const QString &text, bool enabled);
QDockWidget *new_dock(QMainWindow *window, QMenu *menu, const QString &title, int area);
QWidget *container(Pane *pane, QDockWidget *dock);
ViewerStrip *container_with_strip(Pane *pane, QDockWidget *dock, double limit, double step,
                                  rust::Fn<void(double)> exposure_set,
                                  rust::Fn<void(TimebarGesture)> timebar_gestures,
                                  const QStringList &rates);
void show_timebar(ViewerStrip *strip, const TimebarData &data);
QLabel *strip_caption(ViewerStrip *strip);
void set_readout(ViewerStrip *strip, const QString &text);
void show_viewer_exposure(ViewerStrip *strip, double stops);
ParameterPanel *new_parameter_panel(QMainWindow *window, QMenu *menu, QDockWidget *viewer,
                                    QDockWidget *graph, rust::Fn<void(PanelGesture)> send);
void show_panel(ParameterPanel *panel, const PanelData &data);
QDockWidget *panel_dock(ParameterPanel *panel);
QSlider *panel_slider(ParameterPanel *panel, const QString &name);
int slider_span(QSlider *slider);
void drag_slider(QSlider *slider, int type, int pixel);
bool click_key_button(ParameterPanel *panel, const QString &name);
void press_key(QMainWindow *window, int key, const QString &text, bool alt);
bool popup_open();
bool modal_open();
CreationMenu *new_creation_menu(QMainWindow *window, rust::Fn<void(size_t)> chosen);
void open_creation_menu(CreationMenu *menu, const QStringList &labels);
void set_caption(QLabel *label, const QString &text);
QString label_text(QLabel *label);
void tabify(QMainWindow *window, QDockWidget *first, QDockWidget *second);
void show_status(QMainWindow *window, const QString &text);
void show_error(QMainWindow *window, const QString &text);
QLabel *new_permanent_status(QMainWindow *window);
void set_permanent_status(QLabel *label, const QString &text);
QStringList choose_files(QMainWindow *window, const QString &title, bool several);
QString choose_file_to_write(QMainWindow *window, const QString &title);
QString choose_project(QMainWindow *window);
QString choose_save_as(QMainWindow *window, const QString &suggested);
size_t ask(QMainWindow *window, const QString &text, const QString &detail,
           const QStringList &answers);
void show_message(QMainWindow *window, MessageSeverity severity, const QString &text,
                  const QString &detail);
RenderDialog *new_render_dialog(QMainWindow *window, rust::Fn<void()> cancelled);
void show_render_progress(RenderDialog *dialog, const QString &text, int written, int total,
                          bool cancelling);
void close_render_dialog(RenderDialog *dialog);
void commit_focused_field();
QByteArray encode_name(const QString &path);
QString decode_name(rust::Slice<const uint8_t> name);
void close_modal_dialog();

void filter_keys(rust::Fn<bool(int, InputFields)> handle);
bool keyboard_taken();

Pane *new_pane(size_t index);
Waker *new_waker();
void delete_waker(Waker *waker);

int event_type(const QEvent *event);
InputFields input_fields(const QEvent *event);
size_t wayland_display();
QWaylandWindow *wayland_window(Pane &pane);
size_t wayland_surface(QWaylandWindow &window);
size_t x11_display();
uint64_t x11_window(const Pane &pane);
} // namespace shim
