"""Record session logs and view graphs, events, and synchronized calibration playback.

Run: python game/monitor.py [session-directory-or-recording.csv]
"""

import argparse
import collections
import csv
import datetime
import queue
import sys
import time

import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets
import pyqtgraph

from helpers import has_value
import robot.robot_client
import camera.preview_dialog
import monitoring.monitor_video
import monitoring.recording_paths
import board_calibrate
import dice_calibrate
import camera.dice_detection


CURRENT_COLUMNS = tuple(f"{joint}_current_ma" for joint, _label in robot.robot_client.MOTOR_LABELS)
TEMPERATURE_COLUMNS = tuple(f"{joint}_temperature_celsius" for joint, _label in robot.robot_client.MOTOR_LABELS)
CSV_COLUMNS = ("timestamp_utc", "elapsed_seconds", "game_state", "current_player", *CURRENT_COLUMNS,
               *TEMPERATURE_COLUMNS, "record_type", "event_type", "event_description", "piece_count")
EVENT_LABELS = {"dice_roll_completed": "Dice roll completed", "piece_move_completed": "Piece move completed",
                "pieces_fixed": "Pieces fixed"}
EVENT_COLORS = {"dice_roll_completed": "#0072b2", "piece_move_completed": "#d55e00", "pieces_fixed": "#009e73"}
MOTOR_COLORS = ("#0072b2", "#d55e00", "#009e73", "#cc79a7", "#8c6500")
LIVE_SAMPLE_LIMIT = 6000  # About ten minutes at the game's 100 ms feedback interval.
LIVE_VIEW_SECONDS = 120.0
LIVE_EVENT_LIMIT = 200
SESSION_TOTALS_TOOLTIP = (
    "Counts cover the entire session, including events outside the visible graph. "
    "Piece moves include game moves, reset moves and correction attempts. "
    "Fixed pieces count corrections confirmed by the camera and are included in piece moves.")


def create_recording_path():
    session_timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    session_directory = monitoring.recording_paths.RECORDED_SESSIONS_DIRECTORY / f"session_{session_timestamp}"
    session_directory.mkdir(parents=True, exist_ok=False)
    return session_directory / "main.csv"


def numeric_reading(reading):
    return float(reading) if has_value(reading) and numpy.isfinite(reading) else numpy.nan


class SessionLogRecorder(QtCore.QThread):
    """Write queued session records off the UI thread, flushing at least once per second."""

    recording_failed = QtCore.pyqtSignal(str)

    def __init__(self, recording_path, parent=None):
        super().__init__(parent)
        self.recording_path = monitoring.recording_paths.resolve_session_log_path(recording_path)
        self.recording_start_timestamp = time.monotonic()
        self.record_queue = queue.Queue()
        self.accepting_records = True

    def record_sample(self, motor_currents_ma, motor_temperatures_celsius, *, game_state, current_player):
        elapsed_seconds = time.monotonic() - self.recording_start_timestamp
        current_readings_ma = [numeric_reading(motor_currents_ma.get(joint)) for joint, _label in robot.robot_client.MOTOR_LABELS]
        temperature_readings_celsius = [numeric_reading(motor_temperatures_celsius.get(joint))
                                        for joint, _label in robot.robot_client.MOTOR_LABELS]
        graph_sample = (elapsed_seconds, *current_readings_ma, *temperature_readings_celsius)
        if self.accepting_records:
            timestamp_utc = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")
            csv_readings = [reading if numpy.isfinite(reading) else "" for reading in graph_sample[1:]]
            self.record_queue.put((timestamp_utc, elapsed_seconds, game_state, current_player or "", *csv_readings,
                                   "sample", "", "", ""))
        return graph_sample

    def record_event(self, event_type, *, event_description, game_state, current_player, event_timestamp, timestamp_utc,
                     piece_count=None):
        if has_value(piece_count) and (type(piece_count) is not int or piece_count < 0):
            raise ValueError("Piece count must be a nonnegative integer when provided.")
        elapsed_seconds = max(0.0, event_timestamp - self.recording_start_timestamp)
        event = {"timestamp_utc": timestamp_utc, "elapsed_seconds": elapsed_seconds,
                 "current_player": current_player or "",
                 "event_type": event_type, "event_description": event_description, "piece_count": piece_count}
        if self.accepting_records:
            empty_readings = ("",) * (len(CURRENT_COLUMNS) + len(TEMPERATURE_COLUMNS))
            self.record_queue.put((timestamp_utc, elapsed_seconds, game_state, current_player or "", *empty_readings,
                                   "event", event_type, event_description, piece_count if has_value(piece_count) else ""))
        return event

    def stop_recording(self):
        if self.accepting_records:
            self.accepting_records = False
            self.record_queue.put(None)
        return self.wait(2000)

    def run(self):
        try:
            self.recording_path.parent.mkdir(parents=True, exist_ok=True)
            with self.recording_path.open("x", newline="", encoding="utf-8") as recording_file:
                csv_writer = csv.writer(recording_file)
                csv_writer.writerow(CSV_COLUMNS)
                recording_file.flush()
                last_flush_timestamp = time.monotonic()
                recording_complete = False
                while not recording_complete:
                    try:
                        csv_row = self.record_queue.get(timeout=0.5)
                    except queue.Empty:
                        csv_row = ()
                    if has_value(csv_row):
                        if csv_row:
                            csv_writer.writerow(csv_row)
                    else:  # The stop marker follows all queued samples and events.
                        recording_complete = True
                    if time.monotonic() - last_flush_timestamp >= 1.0:
                        recording_file.flush()
                        last_flush_timestamp = time.monotonic()
        except (OSError, csv.Error) as error:
            self.accepting_records = False
            self.recording_failed.emit(f"Session log recording failed: {error}")


def load_recording(recording_path):
    """Read a snapshot of a CSV file; this never starts a robot connection."""
    samples = []
    events = []
    numeric_columns = ("elapsed_seconds", *CURRENT_COLUMNS, *TEMPERATURE_COLUMNS)
    with monitoring.recording_paths.resolve_session_log_path(recording_path).open(newline="", encoding="utf-8") as recording_file:
        csv_reader = csv.DictReader(recording_file)
        if csv_reader.fieldnames is None or not set(numeric_columns).issubset(csv_reader.fieldnames):
            raise ValueError("The file does not contain the session log columns.")
        for line_number, csv_row in enumerate(csv_reader, start=2):
            try:
                elapsed_seconds = float(csv_row["elapsed_seconds"])
                if not numpy.isfinite(elapsed_seconds) or elapsed_seconds < 0:
                    raise ValueError("Elapsed time must be finite and nonnegative.")
                record_type = csv_row.get("record_type", "sample")
                if record_type == "sample":
                    sample = [elapsed_seconds, *(float(csv_row[column]) if csv_row[column] else numpy.nan
                                                  for column in numeric_columns[1:])]
                    if samples and elapsed_seconds < samples[-1][0]:
                        raise ValueError("Sample times must increase through the recording.")
                    samples.append(sample)
                elif record_type == "event":
                    if not csv_row.get("event_type"):
                        raise ValueError("A completion event needs an event type.")
                    piece_count_text = csv_row.get("piece_count", "")
                    piece_count = int(piece_count_text) if piece_count_text else None
                    if has_value(piece_count) and piece_count < 0:
                        raise ValueError("Piece count must be a nonnegative integer when provided.")
                    events.append({"elapsed_seconds": elapsed_seconds, "piece_count": piece_count,
                                   **{column: csv_row.get(column, "") for column in
                                      ("timestamp_utc", "current_player", "event_type", "event_description")}})
                else:  # Reject unrecognized records instead of silently losing data.
                    raise ValueError(f"Unknown record type: {record_type}")
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid session log on line {line_number}: {error}") from error
    return numpy.asarray(samples, dtype=float).reshape(-1, len(numeric_columns)), events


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
        self.process_frame(frame, observation_sequence, observation_timestamp, reset_detection=reset_detection)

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

    def update_dice_detection(self):
        if (self.frame is not None and self.source.detection_settings_at_request is not None
                and self.dice_detector.settings != self.source.detection_settings_at_request):
            self.source.replay_detection_history()
            detection_updated = False
        else:  # Ordinary playback and redraws use the same detector as live calibration.
            detection_updated = super().update_dice_detection()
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
        video_path = monitoring.recording_paths.resolve_camera_video_path(recording_path, camera_name)
        frame_index_path = monitoring.recording_paths.resolve_camera_frame_index_path(recording_path, camera_name)
        self.frame_times_seconds, part_first_frame_indices = monitoring.monitor_video.load_frame_index(frame_index_path)
        if len(self.frame_times_seconds):
            self.worker = monitoring.monitor_video.VideoReader(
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
                            - self.frame_times_seconds[self.last_requested_frame_index] > camera.dice_detection.MAX_FRAME_GAP_SECONDS)):
                    self.reset_detection_before_frame = True
                self.last_requested_frame_index = frame_index
                self.request_selected_frame()
            self.update_time_label()

    def request_selected_frame(self):
        first_frame_index = self.last_requested_frame_index
        if self.camera_name == "dice":
            settings = self.window.dice_detector.settings
            self.detection_settings_at_request = dict(settings)
            if self.reset_detection_before_frame:
                history_duration_seconds = ((settings["blob_stable_time_ms"] + settings["dice_count_stable_time_ms"]) / 1000
                                            + camera.dice_detection.MAX_FRAME_GAP_SECONDS)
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
        if not self.closed:
            self.window.set_playback_running(playback_running)

    def update_time_label(self):
        requested_time = monitoring.monitor_video.format_session_time(self.requested_elapsed_seconds)
        if self.last_displayed_frame_index == self.last_requested_frame_index:
            frame_time = monitoring.monitor_video.format_session_time(self.frame_times_seconds[self.last_displayed_frame_index])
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
        self.sources = []
        for camera_name in ("board", "dice"):
            video_path = monitoring.recording_paths.resolve_camera_video_path(recording_path, camera_name)
            frame_index_path = monitoring.recording_paths.resolve_camera_frame_index_path(recording_path, camera_name)
            if (monitoring.recording_paths.resolve_video_part_path(video_path, 1).is_file()
                    and frame_index_path.exists()):
                try:
                    source = RecordedCameraSource(recording_path, camera_name, self)
                    sender = robot.robot_client.RobotClient(connect_to_ros=False)
                    session_name = monitoring.recording_paths.resolve_session_log_path(recording_path).parent.name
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


class MonitorWindow(QtWidgets.QWidget):
    def __init__(self, recording_path, *, live=False, recording_start_timestamp=None):
        super().__init__()
        self.recording_path = monitoring.recording_paths.resolve_session_log_path(recording_path)
        self.live = live
        if live:
            self.samples = collections.deque(maxlen=LIVE_SAMPLE_LIMIT)
            recorded_events = []
        else:  # Load a static snapshot, including events when present in the CSV.
            self.samples, recorded_events = load_recording(self.recording_path)
        self.events = collections.deque()
        self.event_markers = collections.deque()
        self.completed_piece_move_counter = 0
        self.completed_dice_roll_counter = 0
        self.fixed_piece_counter = 0
        self.has_piece_moves_without_counts = False
        self.plots_dirty = True
        self.saved_recording_windows = []
        self.source_video_windows = None
        if self.recording_path.name in ("main.csv", "telemetry.csv"):
            session_name = self.recording_path.parent.name
        else:  # Older recordings keep the session timestamp in the log filename.
            session_name = self.recording_path.stem
        self.setWindowTitle("Monitor — " + ("Live" if live else session_name))
        self.setAttribute(QtCore.Qt.WA_QuitOnClose, not live)
        self.quit_shortcut = QtWidgets.QShortcut(QtGui.QKeySequence("Q"), self)
        self.quit_shortcut.setAutoRepeat(False)
        self.quit_shortcut.activated.connect(self.close)
        self.resize(1550, 950)
        layout = QtWidgets.QVBoxLayout(self)
        self.recording_label = QtWidgets.QLabel(str(self.recording_path))
        self.recording_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.recording_label.setWordWrap(True)
        layout.addWidget(self.recording_label)
        self.session_totals_label = QtWidgets.QLabel("Piece moves: 0    Dice rolls: 0    Fixed pieces: 0")
        self.session_totals_label.setToolTip(SESSION_TOTALS_TOOLTIP)
        layout.addWidget(self.session_totals_label)
        controls = QtWidgets.QHBoxLayout()
        open_button = QtWidgets.QPushButton("Open saved recording…")
        open_button.clicked.connect(self.open_saved_recording)
        controls.addWidget(open_button)
        self.follow_latest_checkbox = QtWidgets.QCheckBox("Follow latest 2 minutes")
        self.follow_latest_checkbox.setChecked(live)
        self.follow_latest_checkbox.setVisible(live)
        self.follow_latest_checkbox.toggled.connect(self.invalidate_plots)
        controls.addWidget(self.follow_latest_checkbox)
        controls.addStretch()
        self.cursor_time_label = QtWidgets.QLabel("Cursor time: —")
        controls.addWidget(self.cursor_time_label)
        layout.addLayout(controls)
        self.status_label = QtWidgets.QLabel(
            "Live · graph keeps the last 10 minutes; CSV records the full session."
            if live else "Saved session · drag the video timeline or black plot cursors to inspect time.")
        layout.addWidget(self.status_label)
        media_layout = QtWidgets.QHBoxLayout()
        self.video_panel = monitoring.monitor_video.VideoPanel(
            self.recording_path, live=live,
            recording_start_timestamp=recording_start_timestamp if has_value(recording_start_timestamp) else time.monotonic())
        self.video_panel.time_selected.connect(self.set_time_cursor)
        media_layout.addWidget(self.video_panel, 1)
        plots_layout = QtWidgets.QVBoxLayout()
        media_layout.addLayout(plots_layout, 2)
        layout.addLayout(media_layout, 1)
        self.current_plot = pyqtgraph.PlotWidget(background="w")
        self.temperature_plot = pyqtgraph.PlotWidget(background="w")
        self.temperature_plot.setXLink(self.current_plot)
        self.current_curves_by_joint_name = {}
        self.temperature_curves_by_joint_name = {}
        self.time_cursors = []
        self.updating_time_cursor = False
        for plot, title, unit, curves_by_joint_name in (
                (self.current_plot, "Current", "mA", self.current_curves_by_joint_name),
                (self.temperature_plot, "Temperature", "°C", self.temperature_curves_by_joint_name)):
            plot.setLabel("left", title, units=unit)
            plot.setLabel("bottom", "Elapsed time", units="s")
            for axis_name in ("left", "bottom"):
                plot.getAxis(axis_name).enableAutoSIPrefix(False)
                plot.getAxis(axis_name).setTextPen("#333333")
            plot.showGrid(x=True, y=True, alpha=0.2)
            plot.addLegend(labelTextColor="#333333")
            plot.setClipToView(True)
            for (joint, label), color in zip(robot.robot_client.MOTOR_LABELS, MOTOR_COLORS):
                curves_by_joint_name[joint] = plot.plot(name=label, pen=pyqtgraph.mkPen(color, width=2), connect="finite")
                curves_by_joint_name[joint].setDownsampling(auto=True, method="peak")
            cursor = pyqtgraph.InfiniteLine(pos=0.0, angle=90, movable=not live,
                                            pen=pyqtgraph.mkPen("#222222", width=1))
            cursor.setZValue(20)
            cursor.sigPositionChanged.connect(self.seek_from_plot_cursor)
            plot.addItem(cursor, ignoreBounds=True)
            self.time_cursors.append(cursor)
            plots_layout.addWidget(plot, 1)
        layout.addWidget(QtWidgets.QLabel(
            "Completed actions · dashed markers: blue = dice roll, orange = piece move, green = pieces fixed"))
        self.event_table = QtWidgets.QTableWidget(0, 6)
        self.event_table.setHorizontalHeaderLabels(("Time (UTC)", "Session time", "Event", "Player", "Pieces", "Details"))
        self.event_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.event_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.event_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.event_table.horizontalHeader().setSectionResizeMode(5, QtWidgets.QHeaderView.Stretch)
        self.event_table.setMaximumHeight(200)
        self.event_table.cellClicked.connect(self.focus_event)
        layout.addWidget(self.event_table)
        for event in recorded_events:
            self.append_event(event)
        self.graph_update_timer = QtCore.QTimer(self)
        self.graph_update_timer.setInterval(500)
        self.graph_update_timer.timeout.connect(self.refresh_plots)
        if live:
            self.graph_update_timer.start()
        else:  # Saved files are loaded once and never refreshed from disk.
            self.source_video_windows = SourceVideoWindows(self.recording_path, self)
            self.source_video_windows.failed.connect(self.show_video_recording_error)
            self.source_video_windows.time_selected.connect(self.seek_from_calibration)
            self.source_video_windows.playback_toggled.connect(self.video_panel.toggle_playback)
            self.video_panel.playback_changed.connect(self.source_video_windows.set_playback_running)
            self.refresh_plots()

    def append_sample(self, sample):
        if self.live:
            self.samples.append(sample)
            if len(self.samples) == LIVE_SAMPLE_LIMIT:
                while self.events and self.events[0]["elapsed_seconds"] < self.samples[0][0]:
                    self.remove_oldest_event()
            self.plots_dirty = True
            if self.video_panel.worker is None:
                self.set_time_cursor(sample[0])

    def append_event(self, event):
        if self.live and len(self.events) >= LIVE_EVENT_LIMIT:
            self.remove_oldest_event()
        self.events.append(event)
        self.update_session_totals(event)
        event_label = EVENT_LABELS.get(event["event_type"], event["event_type"])
        event_color = EVENT_COLORS.get(event["event_type"], "#666666")
        piece_count_text = str(event["piece_count"]) if has_value(event.get("piece_count")) else ""
        session_time = monitoring.monitor_video.format_session_time(event["elapsed_seconds"])
        event_tooltip = (f"{event_label} · {event['timestamp_utc']} · {session_time}"
                         f" · {event['current_player']}")
        if piece_count_text:
            event_tooltip += f" · {piece_count_text} piece(s)"
        if event["event_description"]:
            event_tooltip += "\n" + event["event_description"]
        markers = []
        for plot in (self.current_plot, self.temperature_plot):
            marker = pyqtgraph.InfiniteLine(
                pos=event["elapsed_seconds"], angle=90, movable=False,
                pen=pyqtgraph.mkPen(event_color, width=1, style=QtCore.Qt.DashLine))
            marker.setToolTip(event_tooltip)
            plot.addItem(marker, ignoreBounds=True)
            markers.append(marker)
        self.event_markers.append(markers)
        row_index = self.event_table.rowCount()
        self.event_table.insertRow(row_index)
        for column_index, text in enumerate((event["timestamp_utc"], session_time, event_label,
                                             event["current_player"].capitalize(), piece_count_text,
                                             event["event_description"])):
            item = QtWidgets.QTableWidgetItem(text)
            item.setToolTip(text)
            if column_index == 2:
                item.setForeground(QtGui.QBrush(QtGui.QColor(event_color)))
            self.event_table.setItem(row_index, column_index, item)
        if self.live:
            self.event_table.scrollToBottom()

    def update_session_totals(self, event):
        piece_count = event.get("piece_count")
        if event["event_type"] == "piece_move_completed":
            if has_value(piece_count):
                self.completed_piece_move_counter += piece_count
            else:  # Older move events guarantee at least one transfer but omit the batch size.
                self.completed_piece_move_counter += 1
                self.has_piece_moves_without_counts = True
        elif event["event_type"] == "dice_roll_completed":
            self.completed_dice_roll_counter += 1
        elif event["event_type"] == "pieces_fixed" and has_value(piece_count):
            self.fixed_piece_counter += piece_count
        piece_move_count_text = str(self.completed_piece_move_counter)
        totals_tooltip = SESSION_TOTALS_TOOLTIP
        if self.has_piece_moves_without_counts:
            piece_move_count_text = "≥" + piece_move_count_text
            totals_tooltip += (
                " Some older move events omit their piece count, so piece moves show a lower bound "
                "with at least one transfer per such event.")
        self.session_totals_label.setText(
            f"Piece moves: {piece_move_count_text}    Dice rolls: {self.completed_dice_roll_counter}"
            f"    Fixed pieces: {self.fixed_piece_counter}")
        self.session_totals_label.setToolTip(totals_tooltip)

    def remove_oldest_event(self):
        self.events.popleft()
        for plot, marker in zip((self.current_plot, self.temperature_plot), self.event_markers.popleft()):
            plot.removeItem(marker)
        self.event_table.removeRow(0)

    def focus_event(self, row_index, _column_index):
        elapsed_seconds = self.events[row_index]["elapsed_seconds"]
        self.follow_latest_checkbox.setChecked(False)
        self.current_plot.setXRange(max(0.0, elapsed_seconds - 10.0), elapsed_seconds + 10.0, padding=0.02)
        self.set_time_cursor(elapsed_seconds)
        self.video_panel.seek_time(elapsed_seconds)

    def set_time_cursor(self, elapsed_seconds):
        self.updating_time_cursor = True
        for cursor in self.time_cursors:
            cursor.setValue(elapsed_seconds)
        self.cursor_time_label.setText("Cursor time: " + monitoring.monitor_video.format_session_time(elapsed_seconds))
        if self.source_video_windows is not None:
            self.source_video_windows.seek_time(elapsed_seconds)
        if not self.live:
            start_seconds, end_seconds = self.current_plot.viewRange()[0]
            if elapsed_seconds < start_seconds or elapsed_seconds > end_seconds:
                visible_duration_seconds = max(1.0, end_seconds - start_seconds)
                start_seconds = max(0.0, elapsed_seconds - visible_duration_seconds / 2)
                self.current_plot.setXRange(start_seconds, start_seconds + visible_duration_seconds, padding=0.02)
        self.updating_time_cursor = False

    def seek_from_calibration(self, elapsed_seconds):
        self.video_panel.pause_playback()
        self.set_time_cursor(elapsed_seconds)
        self.video_panel.seek_time(elapsed_seconds)

    def seek_from_plot_cursor(self, cursor):
        if not self.updating_time_cursor:
            elapsed_seconds = max(0.0, float(cursor.value()))
            self.follow_latest_checkbox.setChecked(False)
            self.set_time_cursor(elapsed_seconds)
            self.video_panel.seek_time(elapsed_seconds)

    def invalidate_plots(self, _checked):
        self.plots_dirty = True

    def refresh_plots(self):
        if self.plots_dirty:
            sample_array = numpy.asarray(self.samples, dtype=float).reshape(-1, 1 + 2 * len(robot.robot_client.MOTOR_LABELS))
            elapsed_seconds = sample_array[:, 0]
            for motor_index, (joint, _label) in enumerate(robot.robot_client.MOTOR_LABELS):
                self.current_curves_by_joint_name[joint].setData(elapsed_seconds, sample_array[:, 1 + motor_index])
                self.temperature_curves_by_joint_name[joint].setData(
                    elapsed_seconds, sample_array[:, 1 + len(robot.robot_client.MOTOR_LABELS) + motor_index])
            if self.follow_latest_checkbox.isChecked() and len(elapsed_seconds):
                latest_elapsed_seconds = elapsed_seconds[-1]
                self.current_plot.setXRange(max(0.0, latest_elapsed_seconds - LIVE_VIEW_SECONDS),
                                           max(1.0, latest_elapsed_seconds), padding=0.02)
            elif not len(elapsed_seconds) and self.events:
                self.current_plot.setXRange(max(0.0, self.events[0]["elapsed_seconds"] - 1.0),
                                           self.events[-1]["elapsed_seconds"] + 1.0, padding=0.02)
            self.plots_dirty = False

    def show_recording_error(self, message):
        self.status_label.setText(message + " · graphs continue without saving.")
        self.status_label.setStyleSheet("color: #b00020;")

    def show_video_recording_error(self, message):
        status_detail = "Other recordings continue." if self.live else "Other views remain available."
        self.status_label.setText(message + " · " + status_detail)
        self.status_label.setStyleSheet("color: #b00020;")

    def finish_recording(self):
        self.live = False
        self.graph_update_timer.stop()
        self.refresh_plots()
        return self.video_panel.stop()

    def closeEvent(self, event):
        if self.live:
            super().closeEvent(event)
        else:  # A saved viewer owns a decoder thread; stop it before closing.
            main_video_stopped = self.video_panel.stop()
            source_videos_stopped = self.source_video_windows.close() if self.source_video_windows is not None else True
            if main_video_stopped and source_videos_stopped:
                for saved_window in self.saved_recording_windows:
                    saved_window.close()
                super().closeEvent(event)
            else:  # Let a pending camera read or video seek finish before teardown.
                event.ignore()
                QtCore.QTimer.singleShot(500, self.close)

    def open_saved_recording(self):
        recording_path, _selected_filter = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open session log", str(self.recording_path.parent), "Session logs (*.csv)")
        if recording_path:
            try:
                saved_window = MonitorWindow(recording_path)
            except (OSError, ValueError, csv.Error) as error:
                QtWidgets.QMessageBox.warning(self, "Cannot open recording", str(error))
            else:  # Keep a separate, static viewer while the live recording continues.
                self.saved_recording_windows.append(saved_window)
                saved_window.show()


def main():
    parser = argparse.ArgumentParser(description="View saved game session logs without connecting to the robot.")
    parser.add_argument("recording", nargs="?", help="Session directory or session log CSV; omit to choose a file.")
    arguments = parser.parse_args()
    application = camera.preview_dialog.create_application()
    recording_path = arguments.recording
    if not recording_path:
        recording_path, _selected_filter = QtWidgets.QFileDialog.getOpenFileName(
            None, "Open session log", str(monitoring.recording_paths.RECORDED_SESSIONS_DIRECTORY),
            "Session logs (*.csv)")
    exit_code = 0
    if recording_path:
        try:
            window = MonitorWindow(recording_path)
        except (OSError, ValueError, csv.Error) as error:
            QtWidgets.QMessageBox.critical(None, "Cannot open recording", str(error))
            exit_code = 1
        else:  # The standalone viewer has no acquisition or refresh timers.
            window.show()
            exit_code = application.exec_()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
