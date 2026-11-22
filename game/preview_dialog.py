"""Shared Qt image preview with pause, zoom and persistent window state."""

import json
import math
import os
import pathlib
import sys
import time

import cv2
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

import iphone_camera


class VideoSource:
    """Own live capture or looping playback, with optional raw-frame recording."""

    def __init__(self, url=None, *, do_record=False, play_from_recording=False, recording_file=None):
        if do_record and play_from_recording:
            raise ValueError("DO_RECORD and PLAY_FROM_RECORDING cannot both be True.")
        if (do_record or play_from_recording) and recording_file is None:
            raise ValueError("A recording file is required for recording or playback.")
        self.url = url
        self.do_record = do_record
        self.play_from_recording = play_from_recording
        self.recording_file = str(recording_file) if recording_file is not None else None
        self.capture = self.writer = None
        self.recording_size = None
        self.sequence = 0
        self.last_poll = None
        self.next_frame_at = 0.0
        self.deadline = 0.0
        self.fps = 30.0
        self.frame_index = -1
        self.frame_count = 0

    def start(self):
        if self.capture is not None:
            return self
        try:
            if self.play_from_recording:
                self.capture = cv2.VideoCapture(self.recording_file)
                if not self.capture.isOpened():
                    raise RuntimeError(f"Cannot open recording: {self.recording_file}")
                fps = self.capture.get(cv2.CAP_PROP_FPS)
                self.fps = fps if math.isfinite(fps) and fps > 0 else 30.0
                count = self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
                self.frame_count = int(count) if math.isfinite(count) and count > 0 else 0
                self.frame_index = -1
            else:
                self.capture = iphone_camera.IPhoneCamera(url=self.url)
                self.capture.start()
            self.deadline = time.monotonic() + iphone_camera.STARTUP_TIMEOUT
        except Exception:
            self.close()
            raise
        return self

    __enter__ = start

    def latest(self, *, after_sequence=0):
        self.start()
        now = time.monotonic()
        # Pausing before the first frame must not consume the startup timeout.
        if self.last_poll is None or now - self.last_poll > iphone_camera.IO_TIMEOUT:
            self.deadline = now + iphone_camera.STARTUP_TIMEOUT
        self.last_poll = now
        if self.play_from_recording:
            if now < self.next_frame_at:
                return None
            success, frame = self.capture.read()
            if not success:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.frame_index = -1
                success, frame = self.capture.read()
            if not success:
                raise RuntimeError(f"Cannot read recording: {self.recording_file}")
            period = 1.0 / self.fps
            if self.next_frame_at < now - period:
                self.next_frame_at = now
            self.next_frame_at += period
            self.frame_index += 1
            self.sequence = max(self.sequence, after_sequence) + 1
            return iphone_camera.CameraFrame(frame, self.sequence, now, now)
        sample = self.capture.latest(after_sequence=max(self.sequence, after_sequence))
        if sample is None:
            error = self.capture.stats()["last_error"]
            if error == "HTTP 401":
                raise RuntimeError("HTTP 401: check camera credentials in iphone_camera.py")
            if self.sequence == 0 and now >= self.deadline:
                raise RuntimeError(f"No camera frame: {error or 'stream stalled'}")
            return None
        self.sequence = sample.sequence
        if self.do_record:
            size = sample.image.shape[1::-1]
            if self.writer is None:
                self.writer = cv2.VideoWriter(self.recording_file, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, size)
                if not self.writer.isOpened():
                    raise RuntimeError(f"Cannot write recording: {self.recording_file}")
                self.recording_size = size
            if size != self.recording_size:
                raise RuntimeError("Camera resolution changed while recording. Start a new recording.")
            self.writer.write(sample.image)
        return sample

    def step(self, direction, *, after_sequence=0):
        """Read an adjacent recording frame, clamping at the recording's ends."""
        if not self.play_from_recording:
            raise ValueError("Frame stepping requires recording playback.")
        if direction not in (-1, 1):
            raise ValueError("Frame direction must be -1 or 1.")
        self.start()
        target = max(0, self.frame_index + direction)
        if self.frame_count:
            target = min(target, self.frame_count - 1)
        if not self.capture.set(cv2.CAP_PROP_POS_FRAMES, target):
            raise RuntimeError(f"Cannot seek recording to frame {target + 1}: {self.recording_file}")
        success, frame = self.capture.read()
        if not success:
            raise RuntimeError(f"Cannot read recording frame {target + 1}: {self.recording_file}")
        now = time.monotonic()
        self.frame_index = target
        self.next_frame_at = now + 1.0 / self.fps
        self.sequence = max(self.sequence, after_sequence) + 1
        return iphone_camera.CameraFrame(frame, self.sequence, now, now)

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def __exit__(self, *args):
        self.close()


def create_application():
    # OpenCV wheels can select an incompatible Qt plugin; use PyQt's own plugin.
    plugin_path = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH")
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QtCore.QLibraryInfo.location(QtCore.QLibraryInfo.PluginsPath)
    try:
        return QtWidgets.QApplication([])
    finally:
        if plugin_path is None:
            os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
        else:
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = plugin_path


class ImagePreview(QtWidgets.QLabel):
    def __init__(self):
        super().__init__()
        self.display_scale = (1.0, 1.0)
        self.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        self.setStyleSheet("background: black;")

    def show_frame(self, frame, image_scale=1.0):
        original_height, original_width = frame.shape[:2]
        if image_scale != 1.0:
            size = (max(1, round(original_width * image_scale)),
                    max(1, round(original_height * image_scale)))
            frame = cv2.resize(frame, size, interpolation=(
                cv2.INTER_AREA if image_scale < 1 else cv2.INTER_LINEAR))
        height, width = frame.shape[:2]
        self.display_scale = (width / original_width, height / original_height)
        image = QtGui.QImage(frame.data, width, height, frame.strides[0], QtGui.QImage.Format_BGR888)
        self.setPixmap(QtGui.QPixmap.fromImage(image.copy()))
        self.resize(width, height)


class PreviewWindow(QtWidgets.QMainWindow):
    pause_changed = QtCore.pyqtSignal(bool)

    def __init__(self, title, settings_path, *, image=None):
        super().__init__()
        self.paused = False
        self.settings_path = pathlib.Path(settings_path)
        self.image_scale = 1.0
        self.saved_scroll = [0, 0]
        self.saved_settings = {}
        self._preview_frame = None
        window_size = self.load_settings()
        self.image = image if image is not None else ImagePreview()
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidget(self.image)
        content = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        self.controls_layout = QtWidgets.QVBoxLayout()
        layout.addLayout(self.controls_layout)
        layout.addWidget(self.scroll, 1)
        self.setCentralWidget(content)
        self.resize(*window_size)
        self.setWindowTitle(title)
        self.shortcuts = []
        shortcut = QtWidgets.QShortcut(QtGui.QKeySequence("Space"), self)
        shortcut.setAutoRepeat(False)
        shortcut.activated.connect(self.toggle_pause)
        self.shortcuts.append(shortcut)
        for key, factor in (("Ctrl++", 1.1), ("Ctrl+=", 1.1), ("Ctrl+-", 1 / 1.1)):
            shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.activated.connect(lambda factor=factor: self.zoom_image(factor))
            self.shortcuts.append(shortcut)
        for key in ("Q", "Esc"):
            shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(self.close)
            self.shortcuts.append(shortcut)

    def setWindowTitle(self, title):
        self._preview_title = title
        super().setWindowTitle(title + (" | PAUSED" if self.paused else ""))

    def toggle_pause(self):
        self.paused = not self.paused
        self.setWindowTitle(self._preview_title)
        self.pause_changed.emit(self.paused)

    def load_settings(self):
        window_size = [1600, 1000]
        try:
            settings = json.loads(self.settings_path.read_text()) if self.settings_path.exists() else {}
            image_scale = float(settings.get("image_scale", 1.0))
            scroll_position = [max(0, int(value)) for value in settings.get("scroll_position", [0, 0])]
            saved_size = [int(value) for value in settings.get("window_size", window_size)]
            if not math.isfinite(image_scale) or not 0.1 <= image_scale <= 4.0 or len(scroll_position) != 2:
                raise ValueError("Invalid image size or scroll position")
            if len(saved_size) != 2 or min(saved_size) <= 0:
                raise ValueError("Invalid window size")
            self.image_scale = image_scale
            self.saved_scroll = scroll_position
            self.saved_settings = settings
            window_size = saved_size
        except (OSError, ValueError, TypeError, AttributeError, OverflowError) as error:
            print(f"Cannot load {self.settings_path}: {error}", file=sys.stderr)
        return window_size

    def show_frame(self, frame):
        self._preview_frame = frame
        self.image.show_frame(frame, self.image_scale)
        if self.saved_scroll is not None:
            # The scroll ranges become available after Qt lays out the image.
            QtCore.QTimer.singleShot(0, self.restore_scroll)

    def zoom_image(self, factor):
        self.image_scale = min(4.0, max(0.1, self.image_scale * factor))
        if self._preview_frame is not None:
            self.show_frame(self._preview_frame)

    def restore_scroll(self):
        if self.saved_scroll is not None:
            self.scroll.horizontalScrollBar().setValue(self.saved_scroll[0])
            self.scroll.verticalScrollBar().setValue(self.saved_scroll[1])
            self.saved_scroll = None

    def closeEvent(self, event):
        settings = {**self.saved_settings,
                    "image_scale": self.image_scale,
                    "window_size": [self.width(), self.height()],
                    "scroll_position": self.saved_scroll if self.saved_scroll is not None else [
                        self.scroll.horizontalScrollBar().value(), self.scroll.verticalScrollBar().value()]}
        try:
            temporary = self.settings_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(settings, indent=2) + "\n")
            temporary.replace(self.settings_path)
        except OSError as error:
            print(f"Cannot save {self.settings_path}: {error}", file=sys.stderr)
        super().closeEvent(event)
