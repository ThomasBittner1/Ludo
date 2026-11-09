"""Tune HSV masks and Hough circles: Q quits, S saves, R reloads, Space pauses."""

import argparse
import copy
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import QLibraryInfo, QObject, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QImage, QKeySequence, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QDialog, QGroupBox, QHBoxLayout, QLabel,
    QScrollArea, QShortcut, QSizePolicy, QSlider, QTabWidget, QVBoxLayout, QWidget,
)


CAMERA_INDEX = 4
SETTINGS_FILE = Path(__file__).resolve().with_suffix(".json")
PREVIEW_WINDOW = "Pieces - Original / detection blend"
COLORS = ("yellow", "blue", "black", "red")


def create_application():
    # Linux OpenCV wheels set this path to their own, incompatible Qt plugin.
    # Use PyQt's plugin for the UI and restore the environment afterwards.
    # OpenCV handles capture and processing; all windows belong to PyQt.
    plugin_path = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH")
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QLibraryInfo.location(QLibraryInfo.PluginsPath)
    try:
        return QApplication(sys.argv[:1])
    finally:
        if plugin_path is None:
            os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
        else:
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = plugin_path


@dataclass(frozen=True)
class SliderSpec:
    key: str
    label: str
    minimum: int
    maximum: int
    scale: int = 1
    step: int = 1
    tooltip: str = ""


SLIDER_GROUPS = (
    ("HSV range (H min > H max wraps around red)", (
        SliderSpec("h_min", "H min", 0, 179),
        SliderSpec("h_max", "H max", 0, 179),
        SliderSpec("s_min", "S min", 0, 255),
        SliderSpec("s_max", "S max", 0, 255),
        SliderSpec("v_min", "V min", 0, 255),
        SliderSpec("v_max", "V max", 0, 255),
    )),
    ("Mask cleanup (radius 0 disables opening/closing)", (
        SliderSpec("opening_radius", "Opening radius (px)", 0, 10),
        SliderSpec("closing_radius", "Closing radius (px)", 0, 10),
        SliderSpec("blur_kernel", "Median blur kernel (px)", 1, 31, step=2),
    )),
    ("Hough circles", (
        SliderSpec("dp", "Accumulator resolution (dp)", 10, 40, scale=10, tooltip=(
            "Resolution of the grid used to vote for circle centers.\n"
            "1 uses image resolution; 2 uses half the width and height.\n"
            "Higher values make center positions coarser and use less accumulator memory."
        )),
        SliderSpec("min_dist", "Minimum center distance (px)", 1, 500, tooltip=(
            "Minimum spacing between detected circle centers in full-resolution pixels.\n"
            "Increase to suppress duplicate circles around the same piece.\n"
            "Too high can hide nearby pieces."
        )),
        SliderSpec("param1", "Canny high threshold (param1)", 1, 500, tooltip=(
            "High threshold for Hough's internal Canny edge detector; the low threshold is half.\n"
            "Increase to require stronger edges.\n"
            "Decrease to include weaker edges, potentially adding noise."
        )),
        SliderSpec("param2", "Circle vote threshold (param2)", 1, 150, tooltip=(
            "Votes required to accept a circle center.\n"
            "Increase for fewer, more strongly supported detections.\n"
            "Decrease to find more circles, at the risk of false detections."
        )),
        SliderSpec("min_radius", "Minimum radius (px)", 0, 300, tooltip=(
            "Smallest circle radius to search for, in full-resolution pixels.\n"
            "Increase to reject small blobs. Radius is half the diameter."
        )),
        SliderSpec("max_radius", "Maximum radius (px)", 1, 300, tooltip=(
            "Largest circle radius to search for, in full-resolution pixels.\n"
            "Decrease to reject large circles. A narrow radius range helps detection."
        )),
    )),
)
SPECS = {spec.key: spec for _, group in SLIDER_GROUPS for spec in group}


def default_settings():
    settings = {"version": 1, "active_color": "yellow", "blend_percent": 100, "colors": {}}
    hsv_ranges = {
        "yellow": (20, 40, 80, 255, 70, 255),
        "blue": (95, 130, 70, 255, 50, 255),
        "black": (0, 179, 0, 255, 0, 65),
        "red": (170, 10, 100, 255, 70, 255),
    }
    for color, bounds in hsv_ranges.items():
        settings["colors"][color] = dict(
            zip(("h_min", "h_max", "s_min", "s_max", "v_min", "v_max"), bounds)
        )
        settings["colors"][color].update(
            opening_radius=1, closing_radius=1, blur_kernel=5,
            dp=1.2, min_dist=30, param1=80, param2=20,
            min_radius=5, max_radius=30,
        )
    return settings


def validate_settings(settings):
    """Reject invalid files before changing any live controls."""
    if not isinstance(settings, dict) or settings.get("version") != 1:
        raise ValueError("Expected a settings object with version 1.")
    if settings.get("active_color") not in COLORS:
        raise ValueError("Unknown active color.")
    blend = settings.get("blend_percent", 100)
    if isinstance(blend, bool) or not isinstance(blend, int) or not 0 <= blend <= 100:
        raise ValueError("blend_percent must be an integer from 0 to 100.")
    groups = settings.get("colors")
    if not isinstance(groups, dict):
        raise ValueError("Missing color settings.")
    for color in COLORS:
        values = groups.get(color)
        if not isinstance(values, dict):
            raise ValueError(f"Missing {color} settings.")
        for key, spec in SPECS.items():
            value = values.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{color}.{key} must be numeric.")
            scaled = value * spec.scale
            if (
                not math.isfinite(scaled)
                or not spec.minimum <= scaled <= spec.maximum
                or not math.isclose(scaled, round(scaled), abs_tol=1e-8)
                or (round(scaled) - spec.minimum) % spec.step
            ):
                raise ValueError(f"{color}.{key} is outside its slider range or step.")
        for lower, upper in (
            ("s_min", "s_max"), ("v_min", "v_max"), ("min_radius", "max_radius"),
        ):
            if values[lower] > values[upper]:
                raise ValueError(f"{color}.{lower} must not exceed {upper}.")
    return settings


def load_settings(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return validate_settings(json.load(file))


def save_settings(path, settings):
    validate_settings(settings)
    path = Path(path)
    # Replacing a completed temporary file preserves the previous save on failure.
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def detect_pieces(frame, values):
    """Return the cleaned HSV mask and circles measured in full-resolution pixels."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = (values["h_min"], values["s_min"], values["v_min"])
    upper = (values["h_max"], values["s_max"], values["v_max"])
    if lower[0] <= upper[0]:
        mask = cv2.inRange(hsv, lower, upper)
    else:
        low_red = cv2.inRange(hsv, (0, *lower[1:]), upper)
        high_red = cv2.inRange(hsv, lower, (179, *upper[1:]))
        mask = cv2.bitwise_or(low_red, high_red)

    for key, operation in (
        ("opening_radius", cv2.MORPH_OPEN), ("closing_radius", cv2.MORPH_CLOSE),
    ):
        radius = values[key]
        if radius:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
            mask = cv2.morphologyEx(mask, operation, kernel)
    blurred = cv2.medianBlur(mask, values["blur_kernel"])
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT,
        dp=values["dp"], minDist=values["min_dist"],
        param1=values["param1"], param2=values["param2"],
        minRadius=values["min_radius"], maxRadius=values["max_radius"],
    )
    return mask, circles


class SliderRow(QWidget):
    changed = pyqtSignal()

    def __init__(self, spec, parent=None):
        super().__init__(parent)
        self.spec = spec
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(spec.minimum, spec.maximum)
        self.slider.setSingleStep(spec.step)
        self.slider.setPageStep(spec.step * 5)
        self.number = QLabel()
        self.number.setMinimumWidth(35)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        label = QLabel(spec.label)
        label.setMinimumWidth(220)
        for widget in (self, label, self.slider, self.number):
            widget.setToolTip(spec.tooltip)
        layout.addWidget(label)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.number)
        self.slider.valueChanged.connect(self._changed)

    def _changed(self, value):
        # Mouse dragging can land between the odd blur kernel sizes.
        value = self.spec.minimum + round(
            (value - self.spec.minimum) / self.spec.step
        ) * self.spec.step
        self.slider.blockSignals(True)
        self.slider.setValue(value)
        self.slider.blockSignals(False)
        self.number.setText(f"{self.value():g}")
        self.changed.emit()

    def value(self):
        value = self.slider.value()
        return value / self.spec.scale if self.spec.scale != 1 else value

    def set_value(self, value):
        self.slider.setValue(round(value * self.spec.scale))
        self.number.setText(f"{self.value():g}")


class BlendSlider(QSlider):
    """Allow dragging anywhere on the bar, including when the handle is at 100%."""

    def __init__(self):
        super().__init__(Qt.Horizontal)
        self.setRange(0, 100)
        self.setToolTip("Click or drag anywhere: 0% original, 100% detection result.")

    def _move_to(self, event):
        percent = round(100 * event.pos().x() / max(1, self.width() - 1))
        self.setValue(max(0, min(100, percent)))
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.setSliderDown(True)
            self._move_to(event)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.isSliderDown():
            self._move_to(event)
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.isSliderDown():
            self._move_to(event)
            self.setSliderDown(False)
        else:
            super().mouseReleaseEvent(event)


class ImagePreview(QLabel):
    def __init__(self):
        super().__init__()
        self.image = QPixmap()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(160, 90)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setStyleSheet("background: black;")

    def show_frame(self, frame):
        height, width = frame.shape[:2]
        image = QImage(frame.data, width, height, frame.strides[0], QImage.Format_BGR888)
        self.image = QPixmap.fromImage(image.copy())
        self._rescale()

    def _rescale(self):
        if not self.image.isNull():
            self.setPixmap(self.image.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()


class PreviewWindow(QWidget):
    closed = pyqtSignal()

    def __init__(self, blend_percent):
        super().__init__()
        self.setWindowTitle(PREVIEW_WINDOW)
        self.resize(960, 590)
        layout = QVBoxLayout(self)
        self.image = ImagePreview()
        layout.addWidget(self.image, 1)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Original"))
        self.blend_slider = BlendSlider()
        self.blend_slider.setValue(blend_percent)
        controls.addWidget(self.blend_slider, 1)
        controls.addWidget(QLabel("Detection"))
        self.blend_value = QLabel(f"{blend_percent}%")
        self.blend_value.setMinimumWidth(45)
        self.blend_slider.valueChanged.connect(lambda value: self.blend_value.setText(f"{value}%"))
        controls.addWidget(self.blend_value)
        layout.addLayout(controls)

    def closeEvent(self, event):
        self.closed.emit()
        super().closeEvent(event)


class ControlsDialog(QDialog):
    settings_changed = pyqtSignal()
    save_requested = pyqtSignal()
    reload_requested = pyqtSignal()
    pause_requested = pyqtSignal()

    def __init__(self, settings, settings_path):
        super().__init__()
        self.setWindowTitle("Piece detection settings")
        self.resize(640, 790)
        self.rows = {}
        layout = QVBoxLayout(self)
        instructions = QLabel(
            "Q: quit   |   S: save   |   R: reload saved   |   Space: pause/resume\n"
            "Preview slider: 0% original, 100% detection.\n"
            "The selected tab controls which color is detected."
        )
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        for color in COLORS:
            tab = QWidget()
            tab_layout = QVBoxLayout(tab)
            self.rows[color] = {}
            for title, specs in SLIDER_GROUPS:
                box = QGroupBox(title)
                group_layout = QVBoxLayout(box)
                for spec in specs:
                    row = SliderRow(spec)
                    row.changed.connect(lambda c=color, k=spec.key: self._value_changed(c, k))
                    self.rows[color][spec.key] = row
                    group_layout.addWidget(row)
                tab_layout.addWidget(box)
            tab_layout.addStretch()
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(tab)
            self.tabs.addTab(scroll, color.title())
        self.tabs.currentChanged.connect(lambda _: self.settings_changed.emit())

        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        path_label = QLabel(f"Settings: {settings_path}")
        path_label.setWordWrap(True)
        path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(path_label)
        # One shortcut per action works in both the settings and preview windows.
        self.shortcuts = []
        for key, callback in (
            ("Q", self.reject), ("S", self.save_requested.emit),
            ("R", self.reload_requested.emit), ("Space", self.pause_requested.emit),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ApplicationShortcut)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(callback)
            self.shortcuts.append(shortcut)
        self.apply_settings(settings)

    def _value_changed(self, color, key):
        # Keep ordinary min/max pairs ordered; hue intentionally allows wrapping.
        pairs = (("s_min", "s_max"), ("v_min", "v_max"), ("min_radius", "max_radius"))
        rows = self.rows[color]
        for lower, upper in pairs:
            if key in (lower, upper) and rows[lower].value() > rows[upper].value():
                other = upper if key == lower else lower
                rows[other].set_value(rows[key].value())
        self.settings_changed.emit()

    def settings(self):
        return {
            "version": 1,
            "active_color": COLORS[self.tabs.currentIndex()],
            "colors": {
                color: {key: row.value() for key, row in rows.items()}
                for color, rows in self.rows.items()
            },
        }

    def apply_settings(self, settings, *, restore_selection=True):
        settings = validate_settings(copy.deepcopy(settings))
        # Do not let intermediate slider signals enforce old bounds during reload.
        for color, rows in self.rows.items():
            for key, row in rows.items():
                row.blockSignals(True)
                row.set_value(settings["colors"][color][key])
                row.blockSignals(False)
        if restore_selection:
            self.tabs.setCurrentIndex(COLORS.index(settings["active_color"]))
        self.settings_changed.emit()


class CameraPreview(QObject):
    def __init__(self, app, source, dialog, settings_path, blend_percent=100):
        super().__init__()
        self.app = app
        self.source = source
        self.dialog = dialog
        self.settings_path = settings_path
        self.frame = None
        self.result = None
        self.paused = False
        self.blend_percent = blend_percent
        self.window = PreviewWindow(blend_percent)
        self.window.blend_slider.valueChanged.connect(self.set_blend)
        self.window.closed.connect(app.quit)
        self.dirty = True
        self.display_dirty = True
        self.timer = QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self.tick)
        self.dialog.settings_changed.connect(self.invalidate)
        self.dialog.save_requested.connect(self.save)
        self.dialog.reload_requested.connect(self.reload)
        self.dialog.pause_requested.connect(self.toggle_pause)
        self.dialog.finished.connect(app.quit)
        app.aboutToQuit.connect(self.timer.stop)

    def invalidate(self):
        self.dirty = True
        self.display_dirty = True

    def toggle_pause(self):
        self.paused = not self.paused
        self.invalidate()

    def set_blend(self, percent):
        self.blend_percent = percent
        self.display_dirty = True

    def save(self):
        try:
            settings = self.dialog.settings()
            settings["blend_percent"] = self.blend_percent
            save_settings(self.settings_path, settings)
        except (OSError, ValueError) as error:
            self.dialog.status.setText(f"Could not save settings: {error}")
        else:
            self.dialog.status.setText("Saved all four colors, the active selection, and the preview blend.")

    def reload(self):
        try:
            settings = load_settings(self.settings_path)
        except (OSError, ValueError) as error:
            self.dialog.status.setText(f"Could not reload settings: {error}")
        else:
            self.dialog.apply_settings(settings, restore_selection=False)
            self.set_blend(settings.get("blend_percent", 100))
            self.window.blend_slider.setValue(self.blend_percent)
            self.dialog.status.setText("Reloaded saved settings for all four colors and the preview blend.")

    def tick(self):
        try:
            if not self.paused or self.frame is None:
                success, frame = self.source.read()
                if not success:
                    raise RuntimeError("Could not read a frame from the camera.")
                self.frame = frame
                self.dirty = True
            if self.dirty:
                settings = self.dialog.settings()
                color = settings["active_color"]
                mask, circles = detect_pieces(self.frame, settings["colors"][color])
                self.result = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                count = 0 if circles is None else len(circles[0])
                if circles is not None:
                    for x, y, radius in circles[0]:
                        center = (round(float(x)), round(float(y)))
                        cv2.circle(self.result, center, round(float(radius)), (0, 255, 0), 2)
                        cv2.circle(self.result, center, 3, (0, 0, 255), -1)
                status = f"{color.title()} | {'PAUSED' if self.paused else 'LIVE'} | {count} circles"
                cv2.putText(self.result, status, (20, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(self.result, status, (20, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 255), 1, cv2.LINE_AA)
                self.dirty = False
                self.display_dirty = True
            if self.display_dirty:
                alpha = self.blend_percent / 100.0
                display_frame = cv2.addWeighted(self.frame, 1.0 - alpha, self.result, alpha, 0)
                self.window.image.show_frame(display_frame)
                self.display_dirty = False
        except (cv2.error, RuntimeError) as error:
            print(f"Camera preview stopped: {error}", file=sys.stderr)
            self.app.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", default=str(CAMERA_INDEX),
                        help="Camera index or device path (default: %(default)s).")
    parser.add_argument("--settings", type=Path, default=SETTINGS_FILE,
                        help="JSON settings file (default: %(default)s).")
    args = parser.parse_args()
    camera = int(args.camera) if args.camera.isdecimal() else args.camera
    settings = default_settings()
    message = "Using defaults. Press S to save them."
    if args.settings.exists():
        try:
            settings = load_settings(args.settings)
            message = "Loaded saved settings."
        except (OSError, ValueError) as error:
            message = f"Could not load saved settings; using defaults: {error}"
            print(message, file=sys.stderr)

    source = cv2.VideoCapture(camera)
    try:
        if not source.isOpened():
            raise RuntimeError(
                f"Could not open camera {camera!r}. "
                "Select a capture device with --camera INDEX or --camera /dev/videoN."
            )
        source.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        source.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        app = create_application()
        dialog = ControlsDialog(settings, args.settings)
        dialog.status.setText(message)
        preview = CameraPreview(app, source, dialog, args.settings, settings.get("blend_percent", 100))
        preview.window.show()
        dialog.show()
        preview.timer.start()
        return app.exec_()
    finally:
        source.release()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (cv2.error, RuntimeError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
