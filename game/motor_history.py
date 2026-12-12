"""Record motor feedback and display live or saved graphs.

Run: python game/motor_history.py [recording.csv]
"""

import argparse
import collections
import csv
import datetime
import pathlib
import queue
import sys
import time

import numpy
from PyQt5 import QtCore
from PyQt5 import QtWidgets
import pyqtgraph

from helpers import has_value
import ros_scene


RECORDING_DIRECTORY = pathlib.Path(__file__).resolve().parent / "logs" / "motors"
CURRENT_COLUMNS = tuple(f"{joint}_current_ma" for joint, _label in ros_scene.MOTOR_LABELS)
TEMPERATURE_COLUMNS = tuple(f"{joint}_temperature_celsius" for joint, _label in ros_scene.MOTOR_LABELS)
CSV_COLUMNS = ("timestamp_utc", "elapsed_seconds", "game_state", "current_player", *CURRENT_COLUMNS, *TEMPERATURE_COLUMNS)
MOTOR_COLORS = ("#0072b2", "#d55e00", "#009e73", "#cc79a7", "#8c6500")
LIVE_SAMPLE_LIMIT = 6000  # About ten minutes at the game's 100 ms feedback interval.
LIVE_VIEW_SECONDS = 120.0


def create_recording_path():
    filename_timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    return RECORDING_DIRECTORY / f"motors_{filename_timestamp}.csv"


def numeric_reading(reading):
    return float(reading) if has_value(reading) and numpy.isfinite(reading) else numpy.nan


class MotorRecorder(QtCore.QThread):
    """Write queued feedback off the UI thread, flushing at least once per second."""

    recording_failed = QtCore.pyqtSignal(str)

    def __init__(self, recording_path, parent=None):
        super().__init__(parent)
        self.recording_path = pathlib.Path(recording_path)
        self.recording_start_timestamp = time.monotonic()
        self.sample_queue = queue.Queue()
        self.accepting_samples = True

    def record_sample(self, motor_currents_ma, motor_temperatures_celsius, *, game_state, current_player):
        elapsed_seconds = time.monotonic() - self.recording_start_timestamp
        current_readings_ma = [numeric_reading(motor_currents_ma.get(joint)) for joint, _label in ros_scene.MOTOR_LABELS]
        temperature_readings_celsius = [numeric_reading(motor_temperatures_celsius.get(joint))
                                        for joint, _label in ros_scene.MOTOR_LABELS]
        graph_sample = (elapsed_seconds, *current_readings_ma, *temperature_readings_celsius)
        if self.accepting_samples:
            timestamp_utc = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")
            csv_readings = [reading if numpy.isfinite(reading) else "" for reading in graph_sample[1:]]
            self.sample_queue.put((timestamp_utc, elapsed_seconds, game_state, current_player or "", *csv_readings))
        return graph_sample

    def stop_recording(self):
        if self.accepting_samples:
            self.accepting_samples = False
            self.sample_queue.put(None)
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
                        csv_row = self.sample_queue.get(timeout=0.5)
                    except queue.Empty:
                        csv_row = ()
                    if has_value(csv_row):
                        if csv_row:
                            csv_writer.writerow(csv_row)
                    else:  # The stop marker follows all queued samples.
                        recording_complete = True
                    if time.monotonic() - last_flush_timestamp >= 1.0:
                        recording_file.flush()
                        last_flush_timestamp = time.monotonic()
        except (OSError, csv.Error) as error:
            self.accepting_samples = False
            self.recording_failed.emit(f"Motor recording failed: {error}")


def load_recording(recording_path):
    """Read a snapshot of a CSV file; this never starts a robot connection."""
    samples = []
    numeric_columns = ("elapsed_seconds", *CURRENT_COLUMNS, *TEMPERATURE_COLUMNS)
    with pathlib.Path(recording_path).open(newline="", encoding="utf-8") as recording_file:
        csv_reader = csv.DictReader(recording_file)
        if csv_reader.fieldnames is None or not set(numeric_columns).issubset(csv_reader.fieldnames):
            raise ValueError("The file does not contain the motor recording columns.")
        for line_number, csv_row in enumerate(csv_reader, start=2):
            try:
                sample = [float(csv_row[column]) if csv_row[column] else numpy.nan for column in numeric_columns]
                if not numpy.isfinite(sample[0]) or sample[0] < 0:
                    raise ValueError("Elapsed time must be finite and nonnegative.")
                if samples and sample[0] < samples[-1][0]:
                    raise ValueError("Elapsed time must increase through the recording.")
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid motor recording on line {line_number}: {error}") from error
            samples.append(sample)
    return numpy.asarray(samples, dtype=float).reshape(-1, len(numeric_columns))


class MotorGraphWindow(QtWidgets.QWidget):
    def __init__(self, recording_path, *, live=False):
        super().__init__()
        self.recording_path = pathlib.Path(recording_path)
        self.live = live
        self.samples = collections.deque(maxlen=LIVE_SAMPLE_LIMIT) if live else load_recording(self.recording_path)
        self.plots_dirty = True
        self.saved_recording_windows = []
        self.setWindowTitle("Motor currents and temperatures — " + ("Live" if live else self.recording_path.name))
        self.setAttribute(QtCore.Qt.WA_QuitOnClose, not live)
        self.resize(1100, 800)
        layout = QtWidgets.QVBoxLayout(self)
        self.recording_label = QtWidgets.QLabel(str(self.recording_path))
        self.recording_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.recording_label.setWordWrap(True)
        layout.addWidget(self.recording_label)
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
        layout.addLayout(controls)
        self.status_label = QtWidgets.QLabel(
            "Live · graph keeps the last 10 minutes; CSV records the full session."
            if live else "Saved recording · static snapshot, no live updates.")
        layout.addWidget(self.status_label)
        self.current_plot = pyqtgraph.PlotWidget(background="w")
        self.temperature_plot = pyqtgraph.PlotWidget(background="w")
        self.temperature_plot.setXLink(self.current_plot)
        self.current_curves_by_joint_name = {}
        self.temperature_curves_by_joint_name = {}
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
            for (joint, label), color in zip(ros_scene.MOTOR_LABELS, MOTOR_COLORS):
                curves_by_joint_name[joint] = plot.plot(name=label, pen=pyqtgraph.mkPen(color, width=1), connect="finite")
                curves_by_joint_name[joint].setDownsampling(auto=True, method="peak")
            layout.addWidget(plot, 1)
        self.graph_update_timer = QtCore.QTimer(self)
        self.graph_update_timer.setInterval(500)
        self.graph_update_timer.timeout.connect(self.refresh_plots)
        if live:
            self.graph_update_timer.start()
        else:  # Saved files are loaded once and never refreshed from disk.
            self.refresh_plots()

    def append_sample(self, sample):
        if self.live:
            self.samples.append(sample)
            self.plots_dirty = True

    def invalidate_plots(self, _checked):
        self.plots_dirty = True

    def refresh_plots(self):
        if self.plots_dirty:
            sample_array = numpy.asarray(self.samples, dtype=float).reshape(-1, 1 + 2 * len(ros_scene.MOTOR_LABELS))
            elapsed_seconds = sample_array[:, 0]
            for motor_index, (joint, _label) in enumerate(ros_scene.MOTOR_LABELS):
                self.current_curves_by_joint_name[joint].setData(elapsed_seconds, sample_array[:, 1 + motor_index])
                self.temperature_curves_by_joint_name[joint].setData(
                    elapsed_seconds, sample_array[:, 1 + len(ros_scene.MOTOR_LABELS) + motor_index])
            if self.follow_latest_checkbox.isChecked() and len(elapsed_seconds):
                latest_elapsed_seconds = elapsed_seconds[-1]
                self.current_plot.setXRange(max(0.0, latest_elapsed_seconds - LIVE_VIEW_SECONDS),
                                           max(1.0, latest_elapsed_seconds), padding=0.02)
            self.plots_dirty = False

    def show_recording_error(self, message):
        self.status_label.setText(message + " · graphs continue without saving.")
        self.status_label.setStyleSheet("color: #b00020;")

    def finish_recording(self):
        self.live = False
        self.graph_update_timer.stop()
        self.refresh_plots()

    def open_saved_recording(self):
        recording_path, _selected_filter = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open motor recording", str(self.recording_path.parent), "Motor recordings (*.csv)")
        if recording_path:
            try:
                saved_window = MotorGraphWindow(recording_path)
            except (OSError, ValueError, csv.Error) as error:
                QtWidgets.QMessageBox.warning(self, "Cannot open recording", str(error))
            else:  # Keep a separate, static viewer while the live recording continues.
                self.saved_recording_windows.append(saved_window)
                saved_window.show()


def main():
    parser = argparse.ArgumentParser(description="View a saved motor recording without connecting to the robot.")
    parser.add_argument("recording", nargs="?", help="CSV recording; omit to choose a file.")
    arguments = parser.parse_args()
    application = QtWidgets.QApplication(sys.argv[:1])
    recording_path = arguments.recording
    if not recording_path:
        recording_path, _selected_filter = QtWidgets.QFileDialog.getOpenFileName(
            None, "Open motor recording", str(RECORDING_DIRECTORY), "Motor recordings (*.csv)")
    exit_code = 0
    if recording_path:
        try:
            window = MotorGraphWindow(recording_path)
        except (OSError, ValueError, csv.Error) as error:
            QtWidgets.QMessageBox.critical(None, "Cannot open recording", str(error))
            exit_code = 1
        else:  # The standalone viewer has no acquisition or refresh timers.
            window.show()
            exit_code = application.exec_()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
