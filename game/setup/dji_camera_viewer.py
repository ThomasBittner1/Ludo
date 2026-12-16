"""Show a DJI USB webcam at its highest advertised resolution.

From game/: .venv/bin/python setup/dji_camera_viewer.py
Select Webcam on the camera's USB connection screen. --list prints detected
DJI USB devices, video modes, and available pan/tilt controls without streaming.
Only DJI video devices are opened. The game configuration is not changed.
"""

import argparse
import logging
import os
import pathlib
import signal
import sys
import threading
import time

# Bound ordinary V4L2 select waits, including unplugging a streaming camera.
os.environ.setdefault("OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT", "1")

import cv2
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

import dji_camera_devices


def create_application():
    """Use PyQt's plugins when an OpenCV wheel installs its own Qt plugins."""
    previous_plugin_path = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH")
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QtCore.QLibraryInfo.location(QtCore.QLibraryInfo.PluginsPath)
    try:
        application = QtWidgets.QApplication(sys.argv[:1])
    finally:
        if previous_plugin_path is None:
            os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
        else:  # Restore the environment after Qt has selected the correct plugin.
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = previous_plugin_path
    return application


def describe_mode(mode):
    frame_rate_text = f" at {mode['max_fps']:g} fps" if mode["max_fps"] else ""
    return f"{mode['width_px']} × {mode['height_px']}{frame_rate_text} ({mode['pixel_format']})"


def capture_pixel_format(capture):
    fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
    return "".join(chr((fourcc >> (8 * index)) & 0xff) for index in range(4)).strip("\0")


def print_devices(discovery):
    for usb_device in discovery["usb_devices"]:
        print(f"DJI USB: {usb_device['product']} ({usb_device['vendor_id']}:{usb_device['product_id']})")
    for video_device in discovery["video_devices"]:
        print(f"Video: {video_device['device_path']} — {video_device['card_name']}")
        for mode in video_device["modes"]:
            print("  " + describe_mode(mode))
        for control in video_device["controls"]:
            print(f"  Control: {control['name']}")
    for error_message in discovery["errors"]:
        print("Device query: " + error_message)
    if not discovery["video_devices"]:
        print("No DJI webcam interface. On the camera's USB connection screen, select Webcam.")


class CameraWorker(QtCore.QThread):
    status_changed = QtCore.pyqtSignal(str)
    stream_changed = QtCore.pyqtSignal(str)

    def __init__(self, device_path=None, parent=None):
        super().__init__(parent)
        self.requested_device_path = str(pathlib.Path(device_path).resolve()) if device_path else None
        self.stop_event = threading.Event()
        self.reconnect_event = threading.Event()
        self.frame_lock = threading.Lock()
        self.latest_frame = None
        self.frame_sequence = 0
        self.latest_frame_timestamp = None
        self.capture_fps = 0.0
        self.last_status_message = None

    def report_status(self, message):
        if message != self.last_status_message:
            self.last_status_message = message
            logging.info(message)
            self.status_changed.emit(message)

    def take_latest_frame(self, previous_sequence):
        with self.frame_lock:
            latest_frame = None
            if self.frame_sequence != previous_sequence:
                latest_frame = (self.frame_sequence, self.latest_frame, self.latest_frame_timestamp, self.capture_fps)
        return latest_frame

    def store_frame(self, frame, capture_timestamp):
        with self.frame_lock:
            self.latest_frame = frame
            self.latest_frame_timestamp = capture_timestamp
            self.frame_sequence += 1

    def request_stop(self):
        self.stop_event.set()

    def request_reconnect(self):
        self.reconnect_event.set()

    def select_device(self, discovery):
        video_devices = discovery["video_devices"]
        if self.requested_device_path is not None:
            video_devices = [device for device in video_devices
                             if str(pathlib.Path(device["device_path"]).resolve()) == self.requested_device_path]
        devices_with_modes = [device for device in video_devices if device["modes"]]
        selected_device = None
        if devices_with_modes:
            selected_device = max(devices_with_modes, key=lambda device: (
                device["modes"][0]["width_px"] * device["modes"][0]["height_px"],
                device["modes"][0]["max_fps"]))
        return selected_device

    def open_mode(self, device_path, mode):
        capture = cv2.VideoCapture(device_path, cv2.CAP_V4L2)
        first_frame = None
        try:
            if capture.isOpened():
                capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*mode["pixel_format"]))
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, mode["width_px"])
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, mode["height_px"])
                if mode["max_fps"]:
                    capture.set(cv2.CAP_PROP_FPS, mode["max_fps"])
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                for attempt_counter in range(3):
                    if self.stop_event.is_set() or self.reconnect_event.is_set():
                        break
                    read_success, candidate_frame = capture.read()
                    if (read_success and candidate_frame is not None and candidate_frame.ndim == 3
                            and candidate_frame.shape[2] == 3):
                        first_frame = candidate_frame
                        break
        except Exception:
            capture.release()
            raise
        if first_frame is None:
            capture.release()
            capture = None
        return capture, first_frame

    def open_best_capture(self, device):
        accepted_capture = None
        accepted_frame = None
        accepted_mode = None
        fallback_mode = None
        fallback_area_px = 0
        for mode in device["modes"]:
            if self.stop_event.is_set() or self.reconnect_event.is_set():
                break
            self.report_status(f"Opening {device['device_path']}: {describe_mode(mode)}…")
            capture = None
            try:
                capture, first_frame = self.open_mode(device["device_path"], mode)
                if capture is not None:
                    actual_height_px, actual_width_px = first_frame.shape[:2]
                    actual_format = capture_pixel_format(capture)
                    format_matches = (not actual_format or actual_format == mode["pixel_format"]
                                      or {actual_format, mode["pixel_format"]} <= {"MJPG", "JPEG"})
                    if ((actual_width_px, actual_height_px) == (mode["width_px"], mode["height_px"])
                            and format_matches):
                        accepted_capture, accepted_frame, accepted_mode = capture, first_frame, mode
                        break
                    else:  # Try the other advertised modes if this request silently negotiated a smaller image.
                        logging.warning("Requested %s; received %s × %s (%s)", describe_mode(mode),
                                        actual_width_px, actual_height_px, actual_format or "unknown format")
                        actual_area_px = actual_width_px * actual_height_px
                        if actual_area_px > fallback_area_px:
                            fallback_mode, fallback_area_px = mode, actual_area_px
                        capture.release()
            except (cv2.error, OSError) as error:
                if capture is not None:
                    capture.release()
                logging.warning("Cannot open %s: %s", describe_mode(mode), error)
        if (accepted_capture is None and fallback_mode is not None
                and not self.stop_event.is_set() and not self.reconnect_event.is_set()):
            accepted_capture, accepted_frame = self.open_mode(device["device_path"], fallback_mode)
            accepted_mode = fallback_mode
        return accepted_capture, accepted_frame, accepted_mode

    def capture_stream(self, device):
        capture = None
        try:
            capture, first_frame, requested_mode = self.open_best_capture(device)
            if capture is not None:
                actual_height_px, actual_width_px = first_frame.shape[:2]
                reported_fps = capture.get(cv2.CAP_PROP_FPS)
                actual_format = capture_pixel_format(capture)
                stream_description = (
                    f"{device['card_name']} • {device['device_path']} • "
                    f"{actual_width_px} × {actual_height_px} • {actual_format or requested_mode['pixel_format']}"
                    + (f" • {reported_fps:g} fps requested/negotiated" if reported_fps > 0 else ""))
                self.stream_changed.emit(stream_description)
                position_control_text = ("USB pan/tilt controls are available."
                                         if device["supports_pan_tilt"] else "This driver does not expose USB pan/tilt controls.")
                self.report_status("Streaming at full capture resolution; preview scales to fit. " + position_control_text)
                self.store_frame(first_frame, time.monotonic())
                fps_window_start_timestamp = time.monotonic()
                captured_frame_counter = 0
                while not self.stop_event.is_set() and not self.reconnect_event.is_set():
                    read_success, frame = capture.read()
                    if read_success and frame is not None:
                        capture_timestamp = time.monotonic()
                        captured_frame_counter += 1
                        elapsed_seconds = capture_timestamp - fps_window_start_timestamp
                        if elapsed_seconds >= 1.0:
                            self.capture_fps = captured_frame_counter / elapsed_seconds
                            fps_window_start_timestamp, captured_frame_counter = capture_timestamp, 0
                        self.store_frame(frame, capture_timestamp)
                    else:  # Re-discover the device after an unplug or a stopped stream.
                        self.report_status("DJI stream stopped. Waiting to reconnect…")
                        break
            elif not self.stop_event.is_set():
                self.report_status("DJI webcam found, but no advertised mode produced an image. Close other camera apps and retry.")
        finally:
            if capture is not None:
                capture.release()
            with self.frame_lock:
                self.latest_frame = None
                self.frame_sequence += 1

    def run(self):
        while not self.stop_event.is_set():
            self.reconnect_event.clear()
            try:
                discovery = dji_camera_devices.discover_dji_cameras()
                device = self.select_device(discovery)
                if device is not None:
                    self.capture_stream(device)
                elif discovery["errors"]:
                    self.report_status("Cannot query DJI webcam: " + " ".join(discovery["errors"]))
                elif discovery["video_devices"]:
                    self.report_status("DJI webcam detected, but the selected device or its capture modes are unavailable.")
                elif discovery["usb_devices"]:
                    products = ", ".join(usb_device["product"] for usb_device in discovery["usb_devices"])
                    query_errors = " ".join(discovery["errors"])
                    self.report_status(
                        f"Connected: {products}. Select Webcam on the camera's USB connection screen. "
                        + (query_errors if query_errors else "Waiting for a DJI video interface…"))
                else:  # Keep watching for the camera without opening unrelated video devices.
                    self.report_status("No DJI USB camera found. Connect it, then select Webcam on its screen.")
            except Exception as error:
                self.report_status(f"Camera error: {error}")
                logging.exception("DJI camera discovery/capture failed")
            self.stop_event.wait(1.0)


class CameraPreview(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.preview_image = None
        self.setMinimumSize(320, 180)
        self.setStyleSheet("background: #151515;")

    def set_frame(self, frame):
        if frame is not None:
            preview_width_px = max(1, round(self.width() * self.devicePixelRatioF()))
            preview_height_px = max(1, round(self.height() * self.devicePixelRatioF()))
            frame_height_px, frame_width_px = frame.shape[:2]
            scale = min(1.0, preview_width_px / frame_width_px, preview_height_px / frame_height_px)
            if scale < 1.0:
                frame = cv2.resize(frame, (max(1, round(frame_width_px * scale)), max(1, round(frame_height_px * scale))),
                                   interpolation=cv2.INTER_AREA)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.preview_image = QtGui.QImage(rgb_frame.data, rgb_frame.shape[1], rgb_frame.shape[0],
                                              rgb_frame.strides[0], QtGui.QImage.Format_RGB888).copy()
        else:  # Clear the preview when the camera disconnects.
            self.preview_image = None
        self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor("#151515"))
        if self.preview_image is not None:
            image_size = self.preview_image.size().scaled(self.size(), QtCore.Qt.KeepAspectRatio)
            image_rectangle = QtCore.QRect(QtCore.QPoint(0, 0), image_size)
            image_rectangle.moveCenter(self.rect().center())
            painter.drawImage(image_rectangle, self.preview_image)
        else:  # Show a useful empty state while the USB mode is being selected.
            painter.setPen(QtGui.QColor("#dedede"))
            painter.drawText(self.rect(), QtCore.Qt.AlignCenter, "Waiting for DJI webcam…")


class CameraWindow(QtWidgets.QWidget):
    def __init__(self, device_path=None):
        super().__init__()
        self.setWindowTitle("DJI USB camera — maximum resolution")
        self.resize(1200, 800)
        self.worker = CameraWorker(device_path, self)
        self.last_frame_sequence = -1
        self.closing = False
        self.stream_description = "Detecting DJI USB camera…"
        layout = QtWidgets.QVBoxLayout(self)
        self.camera_label = QtWidgets.QLabel(self.stream_description)
        self.camera_label.setWordWrap(True)
        layout.addWidget(self.camera_label)
        self.preview = CameraPreview(self)
        layout.addWidget(self.preview, 1)
        self.status_label = QtWidgets.QLabel("Starting…")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        reconnect_button = QtWidgets.QPushButton("Reconnect / re-detect")
        reconnect_button.clicked.connect(self.worker.request_reconnect)
        layout.addWidget(reconnect_button)
        self.worker.status_changed.connect(self.status_label.setText)
        self.worker.stream_changed.connect(self.set_stream_description)
        self.worker.finished.connect(self.finish_close)
        self.preview_timer = QtCore.QTimer(self)
        self.preview_timer.setInterval(33)
        self.preview_timer.timeout.connect(self.refresh_preview)
        self.preview_timer.start()
        self.worker.start()

    def set_stream_description(self, description):
        self.stream_description = description
        self.camera_label.setText(description)

    def refresh_preview(self):
        latest_frame = self.worker.take_latest_frame(self.last_frame_sequence)
        if latest_frame is not None:
            self.last_frame_sequence, frame, capture_timestamp, capture_fps = latest_frame
            self.preview.set_frame(frame)
            if frame is not None:
                self.camera_label.setText(self.stream_description + f" • receiving {capture_fps:.1f} fps")

    def closeEvent(self, event):
        if self.worker.isRunning():
            self.closing = True
            self.worker.request_stop()
            self.preview_timer.stop()
            self.setEnabled(False)
            self.status_label.setText("Stopping camera…")
            event.ignore()
        else:  # The worker has released its capture device.
            event.accept()

    def finish_close(self):
        if self.closing:
            self.close()


def main():
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--list", action="store_true", help="Print DJI devices and supported modes without opening a stream.")
    argument_parser.add_argument("--device", help="Select a particular DJI /dev/video device when several are connected.")
    arguments = argument_parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if arguments.list:
        print_devices(dji_camera_devices.discover_dji_cameras())
        exit_code = 0
    else:  # Start the live viewer and watch for Webcam mode automatically.
        application = create_application()
        window = CameraWindow(arguments.device)
        signal.signal(signal.SIGINT, lambda _signal, _frame: window.close())
        signal.signal(signal.SIGTERM, lambda _signal, _frame: window.close())
        window.show()
        exit_code = application.exec_()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
