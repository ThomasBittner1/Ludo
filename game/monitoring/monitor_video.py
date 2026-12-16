"""DJI camera recording and timestamp-based playback for Monitor."""

import csv
import pathlib
import threading
import time

import av
import cv2
import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

import monitoring.recording_paths
import monitoring.dji_recording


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
        self.recording = None

    def stop(self):
        self.requestInterruption()
        if self.recording is not None:
            self.recording.request_stop()
        return self.wait(2000)

    def run(self):
        try:
            self.video_path.parent.mkdir(parents=True, exist_ok=True)
            if (self.video_path.exists() or self.frame_index_path.exists()
                    or any(self.video_path.parent.glob(f"{self.video_path.stem}.part*{self.video_path.suffix}"))):
                raise FileExistsError("A camera recording already exists for this session.")
            recording_start_wallclock_timestamp = (
                time.time() - time.monotonic() + self.recording_start_timestamp)
            segment_pattern = self.video_path.with_name(f"{self.video_path.stem}.part%03d{self.video_path.suffix}")
            self.recording = monitoring.dji_recording.DjiRecording(
                self.camera_device, segment_pattern, VIDEO_WIDTH_PX, VIDEO_HEIGHT_PX,
                MONITOR_VIDEO_FPS, VIDEO_PART_DURATION_SECONDS)
            if self.isInterruptionRequested():
                self.recording.request_stop()
            self.recording.open()
            with self.frame_index_path.open("x", newline="", encoding="utf-8") as index_file:
                index_writer = csv.writer(index_file)
                index_writer.writerow(("frame_index", "elapsed_seconds", "video_part"))
                index_file.flush()
                part_number = 1
                first_frame_time_seconds = None
                previous_elapsed_seconds = None
                last_reported_part_number = 0
                last_flush_timestamp = time.monotonic()
                for frame_index, decoded_frame in enumerate(self.recording.container.decode(video=0)):
                    if decoded_frame.pts is None:
                        raise OSError("DJI video frame has no capture timestamp.")
                    frame_time_seconds = decoded_frame.pts * decoded_frame.time_base
                    if first_frame_time_seconds is None:
                        first_frame_time_seconds = frame_time_seconds
                        first_part_path = self.video_path.with_name(
                            f"{self.video_path.stem}.part001{self.video_path.suffix}")
                        first_part_path.rename(self.video_path)
                    # Match FFmpeg's segment boundary: the first keyframe at or after each interval.
                    if (decoded_frame.key_frame and frame_index > 0
                            and frame_time_seconds >= first_frame_time_seconds + part_number * VIDEO_PART_DURATION_SECONDS):
                        part_number += 1
                        index_file.flush()
                    elapsed_seconds = float(frame_time_seconds) - recording_start_wallclock_timestamp
                    if (not numpy.isfinite(elapsed_seconds) or elapsed_seconds < 0
                            or (previous_elapsed_seconds is not None and elapsed_seconds <= previous_elapsed_seconds)):
                        raise OSError("DJI camera supplied invalid or non-increasing capture timestamps.")
                    frame = decoded_frame.to_ndarray(format="bgr24")
                    index_writer.writerow((frame_index, elapsed_seconds, part_number))
                    self.publish_frame(frame_index, elapsed_seconds, frame)
                    previous_elapsed_seconds = elapsed_seconds
                    if part_number != last_reported_part_number:
                        audio_status = "microphone on" if self.recording.audio_device is not None else "video only; DJI microphone unavailable"
                        self.message.emit(
                            f"Recording DJI · {frame.shape[1]}×{frame.shape[0]} · {audio_status} · part {part_number}")
                        last_reported_part_number = part_number
                    if time.monotonic() - last_flush_timestamp >= 1.0:
                        index_file.flush()
                        last_flush_timestamp = time.monotonic()
                    if self.isInterruptionRequested():
                        self.recording.request_stop()
            if not self.isInterruptionRequested():
                raise OSError("DJI camera stopped delivering audio/video; recording stopped.")
        except (OSError, ValueError, av.FFmpegError) as error:
            if not self.isInterruptionRequested():
                recording_error = self.recording.error_message() if self.recording is not None else ""
                self.failed.emit(str(error) + ("\n" + recording_error if recording_error else ""))
        finally:
            if self.recording is not None:
                self.recording.close()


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
                                capture.close()
                            part_path = video_part_path(self.video_path, part_number)
                            try:
                                capture = av.open(str(part_path))
                            except (OSError, av.FFmpegError) as error:
                                raise OSError(
                                    f"Cannot open saved video {part_path.name}. Finish recording before opening it separately.") from error
                            if not capture.streams.video:
                                raise OSError(f"Saved video {part_path.name} contains no video stream.")
                            video_stream = capture.streams.video[0]
                            video_stream.codec_context.thread_count = 2
                            frame_iterator = capture.decode(video=0)
                            timestamped_video = (
                                capture.metadata.get("comment") == monitoring.dji_recording.CAPTURE_TIMESTAMP_COMMENT
                                or (video_stream.codec_context.name == "h264"
                                    and video_stream.time_base.numerator == 1
                                    and video_stream.time_base.denominator == 1000000))
                            opened_part_number = part_number
                            last_decoded_frame_index = -1
                        part_frame_index = frame_index - int(self.part_first_frame_indices[part_index])
                        try:
                            if frame_index != last_decoded_frame_index + 1:
                                if timestamped_video:
                                    # New MP4s retain real capture intervals, including frame-rate changes.
                                    position_seconds = (self.frame_times_seconds[frame_index]
                                                        - self.frame_times_seconds[self.part_first_frame_indices[part_index]])
                                else:  # Older OpenCV files store constant-rate frames with separate session timestamps.
                                    if not video_stream.average_rate:
                                        raise OSError(f"Saved video {part_path.name} has no usable frame rate.")
                                    position_seconds = part_frame_index / float(video_stream.average_rate)
                                start_pts = video_stream.start_time or 0
                                target_pts = start_pts + round(position_seconds / video_stream.time_base)
                                capture.seek(target_pts, stream=video_stream, backward=True)
                                frame_iterator = capture.decode(video=0)
                                decoded_frame = next(frame_iterator)
                                while decoded_frame.pts is not None and decoded_frame.pts < target_pts - 2:
                                    decoded_frame = next(frame_iterator)
                            else:  # Consecutive requests can use the existing decoder without seeking.
                                decoded_frame = next(frame_iterator)
                        except StopIteration as error:
                            raise OSError(f"Cannot decode recorded video frame {frame_index}.") from error
                        frame = decoded_frame.to_ndarray(format="bgr24")
                        last_decoded_frame_index = frame_index
                        decoded_frames.append((frame_index, self.frame_times_seconds[frame_index], frame))
                    with self.seek_condition:
                        if (self.requested_frame_index is None and decoded_frames
                                and decoded_frames[-1][0] == target_frame_index and not self.isInterruptionRequested()):
                            with self.frame_lock:
                                self.latest_frame_data = decoded_frames[-1]
                                self.latest_frame_batch_data = tuple(decoded_frames)
        except (OSError, ValueError, av.FFmpegError) as error:
            self.failed.emit(str(error))
        finally:
            if capture is not None:
                capture.close()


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
