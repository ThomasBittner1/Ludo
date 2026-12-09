"""Shared camera capture and Qt image preview with pause, zoom and saved state.

Run: python game/preview_dialog.py
"""

import base64
import dataclasses
import http.client
import json
import logging
import math
import os
import pathlib
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import cv2
import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

LOG = logging.getLogger(__name__)
CAMERA_USERNAME = "tbittner"
CAMERA_PASSWORD = "eben55555"
IO_TIMEOUT = 5.0
RECONNECT_DELAY = 0.5
MAX_FRAME_AGE = 0.5
MAX_FRAME_BYTES = 8 * 1024 * 1024
STARTUP_TIMEOUT = 15.0
WINDOW_NAME = "GuardianEyeWebCamera"


@dataclasses.dataclass(frozen=True)
class CameraFrame:
    image: numpy.ndarray
    sequence: int
    received_timestamp: float


def approximate_camera_model(image_size):
    """Build a pinhole camera model from frame dimensions, with zero lens distortion."""
    width, height = image_size
    focal_length = float(max(image_size))
    matrix = numpy.array([[focal_length, 0, (width - 1) / 2],
                          [0, focal_length, (height - 1) / 2],
                          [0, 0, 1]], dtype=numpy.float64)
    return matrix, numpy.zeros(5)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args):
        return None


class _MJPEGError(ValueError):
    pass


def _connection_failure(error):
    if isinstance(error, urllib.error.HTTPError):
        return f"HTTP {error.code}"
    if isinstance(error, urllib.error.URLError):
        error = error.reason
    if isinstance(error, ConnectionRefusedError):
        return "Connection refused: check GuardianEyeWebCamera and the Wi-Fi connection"
    if isinstance(error, ConnectionResetError):
        return "Connection reset: check GuardianEyeWebCamera and the Wi-Fi connection"
    if isinstance(error, _MJPEGError):
        return str(error)
    return type(error).__name__ if isinstance(error, BaseException) else "Connection failed"


class _MultipartJPEG:
    def __init__(self, content_type, max_frame_bytes):
        if content_type.split(";", 1)[0].strip().lower() != "multipart/x-mixed-replace":
            raise _MJPEGError("Expected multipart/x-mixed-replace")
        self.limit = max_frame_bytes
        self.buffer = bytearray()
        self.boundary = None
        self.state = "boundary"
        self.length = None
        self.header_bytes = 0

    def feed(self, chunk):
        self.buffer.extend(chunk)
        while True:
            if self.state in ("boundary", "headers"):
                end = self.buffer.find(b"\n")
                limit = 2048 if self.state == "boundary" else 16384 - self.header_bytes
                if (len(self.buffer) if end < 0 else end + 1) > limit:
                    raise _MJPEGError("MJPEG boundary or headers too large")
                if end < 0:
                    return
                line = bytes(self.buffer[:end]).rstrip(b"\r")
                del self.buffer[:end + 1]
                if self.state == "boundary":
                    if not line:
                        continue
                    if self.boundary is None:
                        if not line.startswith(b"--"):
                            continue
                        self.boundary = line.rstrip(b" \t")  # Trust the wire, not the advertised boundary.
                    elif line == self.boundary + b"--":
                        raise EOFError("Stream ended")
                    elif line.rstrip(b" \t") != self.boundary:
                        raise _MJPEGError("Invalid MJPEG boundary")
                    self.state, self.length, self.header_bytes = "headers", None, 0
                elif line:
                    self.header_bytes += end + 1
                    key, separator, value = line.partition(b":")
                    if not separator:
                        raise _MJPEGError("Invalid MJPEG header")
                    if key.strip().lower() == b"content-length":
                        try:
                            self.length = int(value)
                        except ValueError:
                            raise _MJPEGError("Invalid JPEG length") from None
                        if not 0 < self.length <= self.limit:
                            raise _MJPEGError("JPEG exceeds size limit")
                else:
                    self.state = "body"
                continue
            end = self.length if self.length is not None else self.buffer.find(b"\n" + self.boundary)
            if end < 0 or len(self.buffer) < end:
                if len(self.buffer) > self.limit + len(self.boundary) + 2:
                    raise _MJPEGError("JPEG exceeds size limit")
                return
            size = end - int(self.length is None and end > 0 and self.buffer[end - 1] == 13)
            if size > self.limit:
                raise _MJPEGError("JPEG exceeds size limit")
            jpeg = bytes(self.buffer[:size])
            del self.buffer[:end]
            self.state = "boundary"
            yield jpeg


class IPhoneCamera:
    """Receive and decode the newest MJPEG frame without blocking the GUI."""

    def __init__(self, url=None):
        if url is None:
            # Resolve the shared default lazily because dice_preview imports this module.
            import dice_preview

            url = dice_preview.CAMERA_URL
        address = urllib.parse.urlsplit(url)
        if address.scheme not in ("http", "https") or not address.hostname or address.username is not None:
            raise ValueError("Use an HTTP(S) URL without credentials")
        self._request = urllib.request.Request(
            url, headers={"Cache-Control": "no-cache", "Accept-Encoding": "identity"})
        authorization = base64.b64encode(f"{CAMERA_USERNAME}:{CAMERA_PASSWORD}".encode()).decode()
        self._request.add_unredirected_header("Authorization", "Basic " + authorization)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        self._condition, self._stop = threading.Condition(), threading.Event()
        self._threads, self._pending, self._latest = (), None, None
        self._generation, self._sequence = 0, 0
        self._last_error = None

    def start(self):
        if self._stop.is_set():
            raise RuntimeError("Create a new camera after close()")
        if not self._threads:
            self._threads = tuple(threading.Thread(target=target, daemon=True)
                                  for target in (self._receive, self._decode))
            for worker in self._threads:
                worker.start()
        return self

    def close(self):
        self._stop.set()
        with self._condition:
            self._pending = self._latest = None
            self._condition.notify_all()
        deadline = time.monotonic() + IO_TIMEOUT + 1
        for worker in self._threads:
            worker.join(max(0, deadline - time.monotonic()))
        if any(worker.is_alive() for worker in self._threads):
            LOG.error("Camera worker did not stop within the I/O timeout")

    release = close

    def latest(self, *, after_sequence=0):
        if not self._threads:
            raise RuntimeError("Call start() before reading camera frames")
        with self._condition:
            sample = self._latest
            if (sample is None or sample.sequence <= after_sequence
                    or time.monotonic() - sample.received_timestamp > MAX_FRAME_AGE):
                return None
        return CameraFrame(sample.image.copy(), sample.sequence, sample.received_timestamp)

    @property
    def last_error(self):
        with self._condition:
            return self._last_error

    def _receive(self):
        while not self._stop.is_set():
            try:
                with self._opener.open(self._request, timeout=IO_TIMEOUT) as response:
                    parser = _MultipartJPEG(response.headers.get("Content-Type", ""), MAX_FRAME_BYTES)
                    with self._condition:
                        generation = self._generation
                    last_frame = time.monotonic()
                    while not self._stop.is_set():
                        chunk = response.read1(65536)  # Do not wait to fill a large read buffer.
                        if not chunk:
                            raise EOFError()
                        for jpeg in parser.feed(chunk):
                            last_frame = time.monotonic()
                            with self._condition:
                                self._sequence += 1
                                self._pending = (jpeg, self._sequence, last_frame, generation)
                                self._condition.notify()
                        if time.monotonic() - last_frame > IO_TIMEOUT:
                            raise TimeoutError()
            except (OSError, EOFError, http.client.HTTPException, ValueError) as error:
                reason = _connection_failure(error)
                if isinstance(error, urllib.error.HTTPError):
                    error.close()
                with self._condition:
                    if reason != self._last_error and not self._stop.is_set():
                        LOG.warning("%s; reconnecting", reason)
                    self._last_error = reason
            finally:
                with self._condition:
                    self._generation += 1
                    self._pending = self._latest = None
            self._stop.wait(RECONNECT_DELAY)

    def _decode(self):
        while not self._stop.is_set():
            with self._condition:
                self._condition.wait_for(lambda: self._pending is not None or self._stop.is_set())
                if self._stop.is_set():
                    return
                jpeg, sequence, received_timestamp, generation = self._pending
                self._pending = None
            if time.monotonic() - received_timestamp > MAX_FRAME_AGE:
                continue
            try:
                image = cv2.imdecode(numpy.frombuffer(jpeg, numpy.uint8), cv2.IMREAD_COLOR)
            except cv2.error:
                continue
            with self._condition:
                if (image is not None and generation == self._generation and not self._stop.is_set()
                        and time.monotonic() - received_timestamp <= MAX_FRAME_AGE):
                    self._latest = CameraFrame(image, sequence, received_timestamp)
                    self._last_error = None


def _configure_preview_fonts():
    if not os.path.isdir(os.environ.get("QT_QPA_FONTDIR", "")) and os.path.isdir("/usr/share/fonts/truetype/dejavu"):
        os.environ["QT_QPA_FONTDIR"] = "/usr/share/fonts/truetype/dejavu"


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
                self.capture = IPhoneCamera(url=self.url)
                self.capture.start()
            self.deadline = time.monotonic() + STARTUP_TIMEOUT
        except Exception:
            self.close()
            raise
        return self

    __enter__ = start

    def latest(self, *, after_sequence=0):
        self.start()
        now = time.monotonic()
        # Pausing before the first frame must not consume the startup timeout.
        if self.last_poll is None or now - self.last_poll > IO_TIMEOUT:
            self.deadline = now + STARTUP_TIMEOUT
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
            return CameraFrame(frame, self.sequence, now)
        sample = self.capture.latest(after_sequence=max(self.sequence, after_sequence))
        if sample is None:
            error = self.capture.last_error
            if error == "HTTP 401":
                raise RuntimeError("HTTP 401: check camera credentials in preview_dialog.py")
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
        return CameraFrame(frame, self.sequence, now)

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def __exit__(self, *_args):
        self.close()


def draw_label(image, text, position):
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.9
    (width, height), baseline = cv2.getTextSize(text, font, scale, 1)
    x = max(3, min(int(position[0]), image.shape[1] - width - 4))
    y = max(height + 3, min(int(position[1]), image.shape[0] - baseline - 4))
    cv2.rectangle(image, (x - 3, y - height - 3), (x + width + 3, y + baseline + 3), (0, 0, 0), -1)
    cv2.putText(image, text, (x, y), font, scale, (0, 255, 255), 1, cv2.LINE_AA)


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
    closed = QtCore.pyqtSignal()

    def __init__(self, title, settings_path, *, image=None, source=None):
        super().__init__()
        self.source = source
        self.sequence = 0
        self.frame = None
        self.frame_received_timestamp = None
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
        self.state_label = None
        layout.addLayout(self.controls_layout)
        layout.addWidget(self.scroll, 1)
        self.setCentralWidget(content)
        self.resize(*window_size)
        geometry = self.saved_settings.get("window_geometry")
        if isinstance(geometry, str):
            try:
                self.restoreGeometry(QtCore.QByteArray.fromBase64(geometry.encode("ascii")))
            except UnicodeError:
                print(f"Cannot restore window geometry from {self.settings_path}", file=sys.stderr)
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
        self.frame_shortcuts = []
        if source is not None and source.play_from_recording:
            for key, direction in (("Left", -1), ("Right", 1)):
                shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), self)
                shortcut.setAutoRepeat(False)
                shortcut.activated.connect(lambda direction=direction: self.step_frame(direction))
                self.frame_shortcuts.append(shortcut)
                self.shortcuts.append(shortcut)
        self.pause_changed.connect(self.update_frame_shortcuts)
        self.update_frame_shortcuts()

    def create_file_menu(self):
        for shortcut in self.shortcuts:
            if shortcut.key().toString() in ("Q", "Esc"):
                shortcut.setEnabled(False)
        menu = self.menuBar().addMenu("&File")
        action = menu.addAction("Quit")
        action.setShortcuts([QtGui.QKeySequence(key) for key in ("Esc", "Ctrl+Q", "Q")])
        action.setAutoRepeat(False)
        action.triggered.connect(self.close)
        self.quit_action = action
        return menu

    def create_view_menu(self, options):
        for shortcut in self.shortcuts:
            if shortcut.key().toString() in ("Ctrl++", "Ctrl+=", "Ctrl+-"):
                shortcut.setEnabled(False)
        menu = self.menuBar().addMenu("&View")
        self.display_actions = {}
        for label, attribute, key in options:
            action = menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(getattr(self, attribute))
            action.setAutoRepeat(False)
            if key is not None:
                action.setShortcut(QtGui.QKeySequence(key))
            action.toggled.connect(
                lambda checked, attribute=attribute: self.set_display_option(attribute, checked))
            self.display_actions[attribute] = action
        menu.addSeparator()
        for label, keys, factor in (("Zoom in", ("Ctrl++", "Ctrl+="), 1.1),
                                    ("Zoom out", ("Ctrl+-",), 1 / 1.1)):
            action = menu.addAction(label)
            action.setShortcuts([QtGui.QKeySequence(key) for key in keys])
            action.triggered.connect(lambda _checked=False, factor=factor: self.zoom_image(factor))
        return menu

    def update_frame_shortcuts(self):
        for shortcut in self.frame_shortcuts:
            shortcut.setEnabled(self.paused)

    def can_step_frame(self):
        return not getattr(self, "menu_open", False)

    def step_frame(self, direction):
        if (not self.paused or self.source is None or not self.source.play_from_recording
                or not self.can_step_frame()):
            return
        try:
            sample = self.source.step(direction, after_sequence=self.sequence)
            self.sequence, self.frame = sample.sequence, sample.image
            self.frame_received_timestamp = sample.received_timestamp
            self.on_frame_stepped()
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            self.statusBar().showMessage(str(error))

    def on_frame_stepped(self):
        self.show_frame(self.frame)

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
        self.image.show_frame(self.draw_model(frame), self.image_scale)
        if self.saved_scroll is not None:
            # The scroll ranges become available after Qt lays out the image.
            QtCore.QTimer.singleShot(0, self.restore_scroll)

    def draw_model(self, frame):
        return frame

    def set_game_state(self, state):
        if self.state_label is None:
            self.state_label = QtWidgets.QLabel()
            self.state_label.setMargin(6)
            font = self.state_label.font()
            font.setBold(True)
            self.state_label.setFont(font)
            self.controls_layout.insertWidget(0, self.state_label)
        self.state_label.setText(f"State: {state}")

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
                    "window_geometry": bytes(self.saveGeometry().toBase64()).decode("ascii"),
                    "scroll_position": self.saved_scroll if self.saved_scroll is not None else [
                        self.scroll.horizontalScrollBar().value(), self.scroll.verticalScrollBar().value()]}
        try:
            temporary = self.settings_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(settings, indent=2) + "\n")
            temporary.replace(self.settings_path)
        except OSError as error:
            print(f"Cannot save {self.settings_path}: {error}", file=sys.stderr)
        super().closeEvent(event)
        if event.isAccepted():
            self.closed.emit()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    _configure_preview_fonts()
    window_open = False
    try:
        with VideoSource() as source:
            size = None
            while True:
                sample = source.latest()
                if sample is not None:
                    frame = sample.image
                    if not window_open:
                        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
                        window_open = True
                    height, width = frame.shape[:2]
                    if size != (width, height):
                        size = width, height
                        LOG.info("Stream resolution: %dx%d", width, height)
                        cv2.setWindowTitle(WINDOW_NAME, f"{WINDOW_NAME} | {width}x{height}")
                    cv2.imshow(WINDOW_NAME, frame)
                else:
                    time.sleep(0.01)
                if (cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27)
                        or window_open and cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1):
                    break
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError) as error:
        LOG.error("%s", error)
        raise SystemExit(1)
    finally:
        if window_open:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
