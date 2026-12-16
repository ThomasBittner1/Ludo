"""DJI camera recording and timestamp-based playback for Monitor."""

import csv
import pathlib
import threading
import time

import cv2
import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

import monitoring.recording_paths


MONITOR_VIDEO_FPS = 30.0
SOURCE_VIDEO_FPS = 15.0
VIDEO_WIDTH_PX = 1920
VIDEO_HEIGHT_PX = 1080
VIDEO_PART_DURATION_SECONDS = 30 * 60


def format_session_time(elapsed_seconds):
    total_milliseconds = round(max(0.0, elapsed_seconds) * 1000)
    total_seconds, milliseconds = divmod(total_milliseconds, 1000)
    total_minutes, seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(total_minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def video_part_path(video_path, part_number):
    video_path = pathlib.Path(video_path)
    if part_number == 1:
        part_path = video_path
    else:  # Later parts keep the session filename and add their sequence number.
        part_path = video_path.with_name(f"{video_path.stem}.part{part_number:03d}{video_path.suffix}")
    return part_path


def find_dji_camera():
    camera_paths = sorted(pathlib.Path("/dev/v4l/by-id").glob("usb-*-video-index0"))
    dji_camera_paths = [path for path in camera_paths if "dji" in path.name.casefold()]
    return dji_camera_paths[0] if dji_camera_paths else None


def load_frame_index(frame_index_path):
    elapsed_times_seconds = []
    part_first_frame_indices = []
    previous_part_number = 0
    with pathlib.Path(frame_index_path).open(newline="", encoding="utf-8") as index_file:
        reader = csv.DictReader(index_file)
        for expected_frame_index, row in enumerate(reader):
            elapsed_seconds = float(row["elapsed_seconds"])
            part_number = int(row.get("video_part", "1"))
            if part_number < 1:
                raise ValueError("Video part numbers must start at one.")
            if int(row["frame_index"]) != expected_frame_index:
                raise ValueError("Video frame indices must be consecutive, starting at zero.")
            if not numpy.isfinite(elapsed_seconds) or elapsed_seconds < 0:
                raise ValueError("Video frame times must be finite and nonnegative.")
            if elapsed_times_seconds and elapsed_seconds <= elapsed_times_seconds[-1]:
                raise ValueError("Video frame times must increase.")
            if part_number != previous_part_number:
                if part_number != previous_part_number + 1:
                    raise ValueError("Video part numbers must be consecutive, starting at one.")
                part_first_frame_indices.append(expected_frame_index)
                previous_part_number = part_number
            elapsed_times_seconds.append(elapsed_seconds)
    return (numpy.asarray(elapsed_times_seconds, dtype=float),
            numpy.asarray(part_first_frame_indices, dtype=int))


class FrameWorker(QtCore.QThread):
    message = QtCore.pyqtSignal(str)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.frame_lock = threading.Lock()
        self.latest_frame_data = None

    def publish_frame(self, frame_index, elapsed_seconds, frame):
        with self.frame_lock:
            self.latest_frame_data = (frame_index, elapsed_seconds, frame)

    def latest_frame(self):
        with self.frame_lock:
            frame_data = self.latest_frame_data
        return frame_data

    def stop(self):
        self.requestInterruption()
        return self.wait(2000)


class CameraRecorder(FrameWorker):
    def __init__(self, recording_path, recording_start_timestamp, camera_device, parent=None):
        super().__init__(parent)
        self.video_path = monitoring.recording_paths.resolve_camera_video_path(recording_path, "monitor")
        self.frame_index_path = monitoring.recording_paths.resolve_camera_frame_index_path(recording_path, "monitor")
        self.recording_start_timestamp = recording_start_timestamp
        self.camera_device = str(camera_device)

    def run(self):
        capture = None
        video_writer = None
        try:
            self.video_path.parent.mkdir(parents=True, exist_ok=True)
            if self.video_path.exists() or self.frame_index_path.exists():
                raise FileExistsError("A camera recording already exists for this session.")
            capture = cv2.VideoCapture(self.camera_device, cv2.CAP_V4L2)
            if not capture.isOpened():
                raise OSError(f"Cannot open DJI camera: {self.camera_device}")
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_WIDTH_PX)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_HEIGHT_PX)
            capture.set(cv2.CAP_PROP_FPS, MONITOR_VIDEO_FPS)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            with self.frame_index_path.open("x", newline="", encoding="utf-8") as index_file:
                index_writer = csv.writer(index_file)
                index_writer.writerow(("frame_index", "elapsed_seconds", "video_part"))
                index_file.flush()
                frame_index = 0
                part_number = 1
                part_frame_counter = 0
                part_start_timestamp = None
                maximum_part_frames = max(1, int(VIDEO_PART_DURATION_SECONDS * MONITOR_VIDEO_FPS))
                recording_size_px = None
                failed_read_counter = 0
                next_frame_timestamp = time.monotonic()
                last_flush_timestamp = next_frame_timestamp
                while not self.isInterruptionRequested():
                    success, frame = capture.read()
                    capture_timestamp = time.monotonic()
                    if success:
                        failed_read_counter = 0
                        if capture_timestamp >= next_frame_timestamp:
                            frame_size_px = frame.shape[1::-1]
                            if recording_size_px is None:
                                recording_size_px = frame_size_px
                            elif frame_size_px != recording_size_px:
                                raise OSError("DJI camera resolution changed during recording.")
                            if (video_writer is not None
                                    and (part_frame_counter >= maximum_part_frames
                                         or capture_timestamp - part_start_timestamp >= VIDEO_PART_DURATION_SECONDS)):
                                video_writer.release()
                                video_writer = None
                                part_number += 1
                                part_frame_counter = 0
                                index_file.flush()
                            if video_writer is None:
                                part_path = video_part_path(self.video_path, part_number)
                                if part_path.exists():
                                    raise FileExistsError(f"Camera recording already exists: {part_path.name}")
                                video_writer = cv2.VideoWriter(
                                    str(part_path), cv2.VideoWriter_fourcc(*"mp4v"), MONITOR_VIDEO_FPS, frame_size_px)
                                if not video_writer.isOpened():
                                    raise OSError("Cannot create the camera video recording.")
                                part_start_timestamp = capture_timestamp
                                self.message.emit(
                                    f"Recording DJI camera · {recording_size_px[0]}×{recording_size_px[1]} · part {part_number}")
                            elapsed_seconds = max(0.0, capture_timestamp - self.recording_start_timestamp)
                            frame = cv2.rotate(frame, cv2.ROTATE_180)
                            video_writer.write(frame)
                            index_writer.writerow((frame_index, elapsed_seconds, part_number))
                            self.publish_frame(frame_index, elapsed_seconds, frame)
                            frame_index += 1
                            part_frame_counter += 1
                            next_frame_timestamp = max(next_frame_timestamp + 1 / MONITOR_VIDEO_FPS,
                                                       capture_timestamp - 1 / MONITOR_VIDEO_FPS)
                            if capture_timestamp - last_flush_timestamp >= 1.0:
                                index_file.flush()
                                last_flush_timestamp = capture_timestamp
                    else:  # Brief read failures may recover; a disconnected camera ends this video.
                        failed_read_counter += 1
                        if failed_read_counter >= 5:
                            raise OSError("DJI camera stopped delivering frames; video recording stopped.")
                        self.msleep(20)
        except (OSError, ValueError, cv2.error) as error:
            self.failed.emit(str(error))
        finally:
            if capture is not None:
                capture.release()
            if video_writer is not None:
                video_writer.release()


class VideoReader(FrameWorker):
    def __init__(self, video_path, frame_times_seconds, part_first_frame_indices, parent=None):
        super().__init__(parent)
        self.video_path = pathlib.Path(video_path)
        self.frame_times_seconds = frame_times_seconds
        self.part_first_frame_indices = part_first_frame_indices
        self.seek_condition = threading.Condition()
        self.requested_frame_index = None
        self.requested_first_frame_index = None
        self.latest_frame_batch_data = None

    def request_frame(self, frame_index, *, first_frame_index=None):
        with self.seek_condition:
            self.requested_frame_index = frame_index
            self.requested_first_frame_index = frame_index if first_frame_index is None else first_frame_index
            with self.frame_lock:
                self.latest_frame_batch_data = None
            self.seek_condition.notify()

    def latest_frames(self):
        with self.frame_lock:
            frame_batch = self.latest_frame_batch_data
        return frame_batch

    def stop(self):
        self.requestInterruption()
        with self.seek_condition:
            self.seek_condition.notify()
        return self.wait(2000)

    def run(self):
        capture = None
        try:
            opened_part_number = None
            last_decoded_frame_index = -1
            while not self.isInterruptionRequested():
                with self.seek_condition:
                    self.seek_condition.wait_for(
                        lambda: self.requested_frame_index is not None or self.isInterruptionRequested())
                    target_frame_index = self.requested_frame_index
                    first_frame_index = self.requested_first_frame_index
                    self.requested_frame_index = None
                if target_frame_index is not None and not self.isInterruptionRequested():
                    decoded_frames = []
                    for frame_index in range(first_frame_index, target_frame_index + 1):
                        with self.seek_condition:
                            newer_request_pending = self.requested_frame_index is not None
                        if self.isInterruptionRequested() or newer_request_pending:
                            break
                        part_index = int(numpy.searchsorted(self.part_first_frame_indices, frame_index, side="right")) - 1
                        part_number = part_index + 1
                        if part_number != opened_part_number:
                            if capture is not None:
                                capture.release()
                            part_path = video_part_path(self.video_path, part_number)
                            capture = cv2.VideoCapture(str(part_path))
                            if not capture.isOpened():
                                raise OSError(
                                    f"Cannot open saved video {part_path.name}. Finish recording before opening it separately.")
                            opened_part_number = part_number
                            last_decoded_frame_index = -1
                        part_frame_index = frame_index - int(self.part_first_frame_indices[part_index])
                        if frame_index != last_decoded_frame_index + 1:
                            capture.set(cv2.CAP_PROP_POS_FRAMES, part_frame_index)
                        success, frame = capture.read()
                        if not success:
                            raise OSError(f"Cannot decode recorded video frame {frame_index}.")
                        last_decoded_frame_index = frame_index
                        decoded_frames.append((frame_index, self.frame_times_seconds[frame_index], frame))
                    with self.seek_condition:
                        if (self.requested_frame_index is None and decoded_frames
                                and decoded_frames[-1][0] == target_frame_index and not self.isInterruptionRequested()):
                            with self.frame_lock:
                                self.latest_frame_data = decoded_frames[-1]
                                self.latest_frame_batch_data = tuple(decoded_frames)
        except (OSError, cv2.error) as error:
            self.failed.emit(str(error))
        finally:
            if capture is not None:
                capture.release()


class VideoImage(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.frame_image = QtGui.QImage()
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

    def show_frame(self, frame):
        height_px, width_px = frame.shape[:2]
        self.frame_image = QtGui.QImage(frame.data, width_px, height_px, frame.strides[0],
                                       QtGui.QImage.Format_BGR888).copy()
        self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor("#151515"))
        if not self.frame_image.isNull():
            display_size = self.frame_image.size().scaled(self.size(), QtCore.Qt.KeepAspectRatio)
            display_rectangle = QtCore.QRect(QtCore.QPoint(), display_size)
            display_rectangle.moveCenter(self.rect().center())
            painter.drawImage(display_rectangle, self.frame_image)


class VideoPanel(QtWidgets.QGroupBox):
    time_selected = QtCore.pyqtSignal(float)
    playback_changed = QtCore.pyqtSignal(bool)
    recording_failed = QtCore.pyqtSignal(str)

    def __init__(self, recording_path, *, live, recording_start_timestamp=None, parent=None):
        super().__init__("Session camera", parent)
        self.live = live
        self.worker = None
        self.frame_times_seconds = numpy.empty(0, dtype=float)
        self.last_displayed_frame_index = -1
        self.last_requested_frame_index = -1
        self.playback_start_timestamp = 0.0
        self.playback_start_elapsed_seconds = 0.0
        self.current_elapsed_seconds = 0.0
        self.pending_seek_elapsed_seconds = None
        layout = QtWidgets.QVBoxLayout(self)
        self.image = VideoImage()
        layout.addWidget(self.image, 1)
        self.camera_status_label = QtWidgets.QLabel("Opening DJI camera…" if live else "No video recorded for this session.")
        self.camera_status_label.setWordWrap(True)
        layout.addWidget(self.camera_status_label)
        self.time_label = QtWidgets.QLabel("Session time: —")
        layout.addWidget(self.time_label)
        controls = QtWidgets.QHBoxLayout()
        self.play_button = QtWidgets.QPushButton("Play")
        self.play_button.setEnabled(False)
        self.play_button.setVisible(not live)
        self.play_button.clicked.connect(self.toggle_playback)
        controls.addWidget(self.play_button)
        self.seek_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.seek_slider.setEnabled(False)
        self.seek_slider.setVisible(not live)
        self.seek_slider.valueChanged.connect(self.seek_frame)
        controls.addWidget(self.seek_slider, 1)
        layout.addLayout(controls)
        self.frame_update_timer = QtCore.QTimer(self)
        self.frame_update_timer.setInterval(33)
        self.frame_update_timer.timeout.connect(self.update_frame)
        self.playback_timer = QtCore.QTimer(self)
        self.playback_timer.setInterval(33)
        self.playback_timer.timeout.connect(self.advance_playback)
        if live:
            camera_device = find_dji_camera()
            if camera_device is not None:
                if recording_start_timestamp is None:
                    recording_start_timestamp = time.monotonic()
                self.worker = CameraRecorder(recording_path, recording_start_timestamp, camera_device, self)
                self.worker.message.connect(self.camera_status_label.setText)
            else:  # Only the DJI camera supplies the live monitor video.
                self.camera_status_label.setText("No DJI camera found; select Webcam on its USB screen. Session log recording continues.")
        else:  # Playback uses recorded files only and never opens a USB device.
            self.load_video(recording_path)
        if self.worker is not None:
            self.worker.failed.connect(self.show_error)
            self.worker.start()
            self.frame_update_timer.start()
            if not live:
                self.request_frame(0)

    def load_video(self, recording_path):
        selected_camera_name = None
        for camera_name in ("monitor", "board", "dice"):
            video_path = monitoring.recording_paths.resolve_camera_video_path(recording_path, camera_name)
            index_path = monitoring.recording_paths.resolve_camera_frame_index_path(recording_path, camera_name)
            if video_path.exists() and index_path.exists():
                selected_camera_name = camera_name
                break
        if selected_camera_name is not None:
            self.setTitle(selected_camera_name.capitalize() + " camera")
            try:
                self.frame_times_seconds, part_first_frame_indices = load_frame_index(index_path)
            except (OSError, TypeError, ValueError, KeyError, csv.Error) as error:
                self.camera_status_label.setText(f"Cannot load video timing: {error}")
            else:  # Real frame timestamps keep video aligned when capture timing varies.
                if len(self.frame_times_seconds):
                    self.worker = VideoReader(video_path, self.frame_times_seconds, part_first_frame_indices, self)
                    self.seek_slider.setRange(0, len(self.frame_times_seconds) - 1)
                    self.seek_slider.setEnabled(True)
                    self.play_button.setEnabled(True)
                    self.camera_status_label.setText("Drag the video timeline or a plot cursor to seek.")
                else:  # A session may end before the camera produces its first frame.
                    self.camera_status_label.setText("The recording contains no video frames.")

    def request_frame(self, frame_index):
        if self.worker is not None and frame_index != self.last_requested_frame_index:
            self.worker.request_frame(frame_index)
            self.last_requested_frame_index = frame_index

    def seek_frame(self, frame_index, *, elapsed_seconds=None):
        self.pause_playback()
        self.pending_seek_elapsed_seconds = elapsed_seconds
        if elapsed_seconds is not None:
            self.current_elapsed_seconds = elapsed_seconds
            self.time_label.setText(
                f"Session time: {format_session_time(elapsed_seconds)} / "
                f"{format_session_time(self.frame_times_seconds[-1])}")
        self.request_frame(frame_index)

    def seek_time(self, elapsed_seconds):
        if not self.live and len(self.frame_times_seconds):
            frame_index = int(numpy.searchsorted(self.frame_times_seconds, elapsed_seconds, side="right")) - 1
            self.seek_frame(max(0, min(frame_index, len(self.frame_times_seconds) - 1)),
                            elapsed_seconds=float(elapsed_seconds))

    def update_frame(self):
        frame_data = self.worker.latest_frame() if self.worker is not None else None
        if (frame_data is not None and frame_data[0] != self.last_displayed_frame_index
                and (self.live or self.playback_timer.isActive()
                     or frame_data[0] == self.last_requested_frame_index)):
            frame_index, elapsed_seconds, frame = frame_data
            if not self.live and self.pending_seek_elapsed_seconds is not None:
                elapsed_seconds = self.pending_seek_elapsed_seconds
                self.pending_seek_elapsed_seconds = None
            self.last_displayed_frame_index = frame_index
            self.current_elapsed_seconds = elapsed_seconds
            self.image.show_frame(frame)
            if self.live:
                self.time_label.setText(f"Session time: {format_session_time(elapsed_seconds)}")
            else:  # Both values use the session clock, including the camera startup offset.
                self.time_label.setText(
                    f"Session time: {format_session_time(elapsed_seconds)} / "
                    f"{format_session_time(self.frame_times_seconds[-1])}")
            if not self.live and not self.seek_slider.isSliderDown():
                self.seek_slider.blockSignals(True)
                self.seek_slider.setValue(frame_index)
                self.seek_slider.blockSignals(False)
            self.time_selected.emit(elapsed_seconds)

    def toggle_playback(self):
        if self.playback_timer.isActive():
            self.pause_playback()
        elif len(self.frame_times_seconds):
            self.pending_seek_elapsed_seconds = None
            self.playback_start_elapsed_seconds = self.current_elapsed_seconds
            if self.last_displayed_frame_index == len(self.frame_times_seconds) - 1:
                self.playback_start_elapsed_seconds = self.frame_times_seconds[0]
                self.request_frame(0)
            self.playback_start_timestamp = time.monotonic()
            self.play_button.setText("Pause")
            self.playback_timer.start()
            self.playback_changed.emit(True)

    def pause_playback(self):
        playback_was_running = self.playback_timer.isActive()
        self.playback_timer.stop()
        self.play_button.setText("Play")
        if playback_was_running:
            self.playback_changed.emit(False)

    def advance_playback(self):
        elapsed_seconds = self.playback_start_elapsed_seconds + time.monotonic() - self.playback_start_timestamp
        frame_index = int(numpy.searchsorted(self.frame_times_seconds, elapsed_seconds, side="right")) - 1
        self.request_frame(max(0, min(frame_index, len(self.frame_times_seconds) - 1)))
        if elapsed_seconds >= self.frame_times_seconds[-1]:
            self.pause_playback()

    def show_error(self, message):
        self.pause_playback()
        self.play_button.setEnabled(False)
        self.seek_slider.setEnabled(False)
        self.camera_status_label.setText(message)
        self.camera_status_label.setStyleSheet("color: #b00020;")
        if self.live:
            self.recording_failed.emit(message)

    def stop(self):
        self.frame_update_timer.stop()
        self.pause_playback()
        return self.worker.stop() if self.worker is not None else True
