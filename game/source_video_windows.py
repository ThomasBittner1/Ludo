"""Run board and dice calibration on recordings using the Monitor session cursor."""

import csv
import time

import numpy
from PyQt5 import QtCore
from PyQt5 import QtWidgets

import board_calibrate
import dice_calibrate
import hough_preview
import monitor_video
import recording_paths
import ros_scene


class RecordedCalibrationControls:
    """Share Monitor playback controls while retaining the calibration tools."""

    def prepare_recorded_playback(self):
        self.setAttribute(QtCore.Qt.WA_QuitOnClose, False)
        self.paused = True
        self.setWindowTitle(self._preview_title)
        self.motion_safety_controls.hide()
        self.motion_safety_controls.update_timer.stop()
        self.offset_controls.setEnabled(False)
        for menu_action in self.menuBar().actions():
            if menu_action.text() == "&Actions":
                for action in menu_action.menu().actions():
                    if action != self.pause_action:
                        action.setEnabled(False)
        self.recording_time_label = QtWidgets.QLabel("Recorded session · loading frame…")
        self.controls_layout.addWidget(self.recording_time_label)
        self.update_frame_shortcuts()
        self.update_menu_state()

    def toggle_pause(self):
        self.source.playback_toggled.emit()

    def step_frame(self, direction):
        if self.paused and self.can_step_frame():
            self.source.request_adjacent_frame(direction)

    def update_robot_controls(self):
        """Recorded calibration uses no robot connection or startup movements."""

    def set_playback_running(self, playback_running):
        playback_paused = not playback_running
        if self.paused != playback_paused:
            self.paused = playback_paused
            self.setWindowTitle(self._preview_title)
            self.pause_changed.emit(self.paused)
            self.update_menu_state()

    def on_pause_changed(self, _paused):
        # Recorded observations keep their timestamps and detection history while paused.
        self.last_frame_timestamp = time.perf_counter()
        self.preview_dirty = True
        self.update_menu_state()

    def show_recorded_frame(self, frame, observation_sequence, observation_timestamp, *, reset_detection):
        self.sequence = observation_sequence
        self.frame = frame
        self.frame_received_timestamp = observation_timestamp
        if reset_detection:
            if isinstance(self, dice_calibrate.DiceCalibrationWindow):
                self.marker_image_corners.clear()
            self.on_frame_stepped()
        else:  # Consecutive playback frames retain detection and tracking history.
            self.preview_dirty = True
            self.tick()

    def closeEvent(self, event):
        if self.source.stop():
            self.sender.close()
            super().closeEvent(event)
        else:  # Keep the calibration window alive until its decoder has stopped.
            event.ignore()
            QtCore.QTimer.singleShot(100, self.close)


class RecordedBoardCalibrationWindow(RecordedCalibrationControls, board_calibrate.BoardCalibrationWindow):
    """The board calibration UI driven by saved camera frames."""


class RecordedDiceCalibrationWindow(RecordedCalibrationControls, dice_calibrate.DiceCalibrationWindow):
    """The dice calibration UI driven by saved camera frames."""

    def update_hough_preview(self):
        if (self.frame is not None and self.source.detection_settings_at_request is not None
                and self.hough_preview.settings != self.source.detection_settings_at_request):
            self.source.replay_detection_history()
            detection_updated = False
        else:  # Ordinary playback and redraws use the same detector as live calibration.
            detection_updated = super().update_hough_preview()
        return detection_updated


class RecordedCameraSource(QtCore.QObject):
    failed = QtCore.pyqtSignal(str)
    time_selected = QtCore.pyqtSignal(float)
    playback_toggled = QtCore.pyqtSignal()
    play_from_recording = True

    def __init__(self, recording_path, camera_name, parent=None):
        super().__init__(parent)
        self.camera_name = camera_name
        self.window = None
        self.closed = False
        self.playback_running = False
        self.playback_failed = False
        self.worker = None
        self.frame_times_seconds = numpy.empty(0, dtype=float)
        self.last_requested_frame_index = -1
        self.last_displayed_frame_index = -1
        self.observation_sequence = 0
        self.observation_clock_origin_timestamp = time.monotonic()
        self.requested_elapsed_seconds = 0.0
        self.reset_detection_before_frame = True
        self.detection_settings_at_request = None
        self.frame_update_timer = QtCore.QTimer(self)
        self.frame_update_timer.setInterval(33)
        self.frame_update_timer.timeout.connect(self.update_frame)
        video_path = recording_paths.camera_video_path(recording_path, camera_name)
        frame_index_path = recording_paths.camera_frame_index_path(recording_path, camera_name)
        self.frame_times_seconds, part_first_frame_indices = monitor_video.load_frame_index(frame_index_path)
        if len(self.frame_times_seconds):
            self.worker = monitor_video.VideoReader(
                video_path, self.frame_times_seconds, part_first_frame_indices, self)
            self.worker.failed.connect(self.show_error)

    def latest(self, *, after_sequence=0):
        """The decoder delivers frames explicitly, including while playback is paused."""
        return None

    def start(self):
        if self.worker is not None:
            self.worker.start()
            self.frame_update_timer.start()
            self.seek_time(0.0)
        else:  # This session ended before the camera recorded any frames.
            self.window.recording_time_label.setText("No camera frames recorded for this session.")

    def seek_time(self, elapsed_seconds):
        if not self.closed and not self.playback_failed and len(self.frame_times_seconds) and numpy.isfinite(elapsed_seconds):
            self.requested_elapsed_seconds = max(0.0, float(elapsed_seconds))
            frame_index = int(numpy.searchsorted(
                self.frame_times_seconds, self.requested_elapsed_seconds, side="right")) - 1
            frame_index = max(0, min(frame_index, len(self.frame_times_seconds) - 1))
            if frame_index != self.last_requested_frame_index:
                if (frame_index != self.last_requested_frame_index + 1
                        or (self.last_requested_frame_index >= 0
                            and self.frame_times_seconds[frame_index]
                            - self.frame_times_seconds[self.last_requested_frame_index] > hough_preview.MAX_FRAME_GAP_SECONDS)):
                    self.reset_detection_before_frame = True
                self.last_requested_frame_index = frame_index
                self.request_selected_frame()
            self.update_time_label()

    def request_selected_frame(self):
        first_frame_index = self.last_requested_frame_index
        if self.camera_name == "dice":
            settings = self.window.hough_preview.settings
            self.detection_settings_at_request = dict(settings)
            if self.reset_detection_before_frame:
                history_duration_seconds = ((settings["blob_stable_time_ms"] + settings["dice_count_lookback_ms"]) / 1000
                                            + hough_preview.MAX_FRAME_GAP_SECONDS)
                history_cutoff_timestamp = self.frame_times_seconds[self.last_requested_frame_index] - history_duration_seconds
                first_frame_index = max(0, int(numpy.searchsorted(
                    self.frame_times_seconds, history_cutoff_timestamp, side="right")) - 1)
        self.worker.request_frame(self.last_requested_frame_index, first_frame_index=first_frame_index)

    def replay_detection_history(self):
        if not self.closed and not self.playback_failed and self.last_requested_frame_index >= 0:
            self.reset_detection_before_frame = True
            self.last_displayed_frame_index = -1
            self.request_selected_frame()

    def request_adjacent_frame(self, direction):
        if direction not in (-1, 1):
            raise ValueError("Frame direction must be -1 or 1.")
        if len(self.frame_times_seconds) and not self.closed:
            frame_index = max(0, min(self.last_requested_frame_index + direction, len(self.frame_times_seconds) - 1))
            self.time_selected.emit(float(self.frame_times_seconds[frame_index]))

    def set_playback_running(self, playback_running):
        self.playback_running = playback_running
        if not self.closed:
            self.window.set_playback_running(playback_running)

    def update_time_label(self):
        requested_time = monitor_video.format_session_time(self.requested_elapsed_seconds)
        if self.last_displayed_frame_index == self.last_requested_frame_index:
            frame_time = monitor_video.format_session_time(self.frame_times_seconds[self.last_displayed_frame_index])
            status = f"Session time: {requested_time} · Frame: {frame_time}"
            if self.requested_elapsed_seconds < self.frame_times_seconds[0]:
                status += " · Before this camera recording"
            elif self.requested_elapsed_seconds > self.frame_times_seconds[-1]:
                status += " · After this camera recording"
            self.window.recording_time_label.setText(status)
        else:  # Keep the previous image visible while the requested frame decodes.
            self.window.recording_time_label.setText(f"Session time: {requested_time} · Loading frame…")

    def update_frame(self):
        frame_batch = self.worker.latest_frames() if self.worker is not None else None
        if (not self.closed and frame_batch
                and frame_batch[-1][0] == self.last_requested_frame_index
                and frame_batch[-1][0] != self.last_displayed_frame_index):
            for frame_index, elapsed_seconds, frame in frame_batch:
                self.observation_sequence += 1
                self.window.show_recorded_frame(
                    frame, self.observation_sequence, self.observation_clock_origin_timestamp + elapsed_seconds,
                    reset_detection=self.reset_detection_before_frame and frame_index == frame_batch[0][0])
            self.last_displayed_frame_index = frame_batch[-1][0]
            self.reset_detection_before_frame = False
            self.update_time_label()

    def show_error(self, message):
        self.playback_failed = True
        self.frame_update_timer.stop()
        self.window.recording_time_label.setText(message)
        self.window.recording_time_label.setStyleSheet("color: #b00020;")
        self.failed.emit(f"{self.camera_name.capitalize()} video: {message}")

    def stop(self):
        self.closed = True
        self.frame_update_timer.stop()
        return self.worker.stop() if self.worker is not None and self.worker.isRunning() else True


class SourceVideoWindows(QtCore.QObject):
    failed = QtCore.pyqtSignal(str)
    time_selected = QtCore.pyqtSignal(float)
    playback_toggled = QtCore.pyqtSignal()

    def __init__(self, recording_path, parent=None):
        super().__init__(parent)
        self.windows = []
        self.sources = []
        for camera_name in ("board", "dice"):
            video_path = recording_paths.camera_video_path(recording_path, camera_name)
            frame_index_path = recording_paths.camera_frame_index_path(recording_path, camera_name)
            if video_path.exists() and frame_index_path.exists():
                try:
                    source = RecordedCameraSource(recording_path, camera_name, self)
                    sender = ros_scene.PieceSender(connect_to_ros=False)
                    session_name = recording_paths.telemetry_path(recording_path).parent.name
                    title = f"{camera_name.capitalize()} calibration — {session_name}"
                    if camera_name == "board":
                        window = RecordedBoardCalibrationWindow(source, sender, title=title)
                    else:  # The dice recording uses the normal HSV, blob, and pip calibration tools.
                        window = RecordedDiceCalibrationWindow(source, sender, title=title)
                    window.setParent(parent, QtCore.Qt.Window)
                    source.window = window
                    window.prepare_recorded_playback()
                    source.failed.connect(self.failed.emit)
                    source.time_selected.connect(self.time_selected.emit)
                    source.playback_toggled.connect(self.playback_toggled.emit)
                    self.sources.append(source)
                    self.windows.append(window)
                    window.show()
                    source.start()
                except (OSError, TypeError, ValueError, KeyError, csv.Error) as error:
                    QtCore.QTimer.singleShot(0, lambda camera_name=camera_name, error_message=str(error):
                                            self.failed.emit(f"{camera_name.capitalize()} calibration: {error_message}"))

    def seek_time(self, elapsed_seconds):
        for source in self.sources:
            source.seek_time(elapsed_seconds)

    def set_playback_running(self, playback_running):
        for source in self.sources:
            source.set_playback_running(playback_running)

    def close(self):
        all_decoders_stopped = True
        for source in self.sources:
            if source.stop():
                source.window.close()
            else:  # The Monitor retries closing while a decoder finishes its current frame.
                all_decoders_stopped = False
        return all_decoders_stopped
