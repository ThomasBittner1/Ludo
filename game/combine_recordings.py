"""Combine a session's monitor video, dice grids, summary and temperature graph.

Run from any directory: python /path/to/game/combine_recordings.py
Requires FFmpeg and the Python packages from game/requirements.txt.
"""

import csv
import datetime
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy
import pyqtgraph
import pyqtgraph.exporters
from PyQt5 import QtCore
from PyQt5 import QtWidgets

import camera.preview_dialog
import monitoring.recording_paths
import robot.robot_client
from helpers import has_no_value
from helpers import has_value


GRID_WIDTH_PX = 2024
GRID_COLUMNS = 16
GRID_PADDING_PX = 4
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
TEMPERATURE_COLUMNS = tuple(f"{joint}_temperature_celsius" for joint, _label in robot.robot_client.MOTOR_LABELS)
MOTOR_COLORS = ("#0072b2", "#d55e00", "#009e73", "#cc79a7", "#8c6500")
TEMPERATURE_BIN_SECONDS = 60.0


def collect_monitor_parts(session_directory):
    """Use numeric order and reject missing or ambiguous recording parts."""
    video_paths_by_part_number = {}
    for video_path in session_directory.iterdir():
        part_match = re.fullmatch(r"monitor(?:\.part(\d+))?\.mp4", video_path.name)
        if video_path.is_file() and part_match:
            part_number = int(part_match.group(1) or "1")
            if part_number in video_paths_by_part_number:
                raise ValueError(f"Multiple monitor files identify part {part_number} in {session_directory}.")
            video_paths_by_part_number[part_number] = video_path
    part_numbers = sorted(video_paths_by_part_number)
    if not part_numbers:
        raise FileNotFoundError(f"No monitor recording found in {session_directory}.")
    if part_numbers != list(range(1, part_numbers[-1] + 1)):
        raise ValueError(f"Monitor parts are not consecutive starting at 001: {part_numbers}.")
    frame_index_path = session_directory / "monitor.frames.csv"
    if frame_index_path.is_file():
        indexed_part_numbers = set()
        with frame_index_path.open(newline="", encoding="utf-8") as index_file:
            for frame_row in csv.DictReader(index_file):
                indexed_part_numbers.add(int(frame_row.get("video_part", "1")))
        if indexed_part_numbers != set(part_numbers):
            raise ValueError("Monitor files do not match the parts listed in monitor.frames.csv.")
    return [video_paths_by_part_number[part_number] for part_number in part_numbers]


def concatenate_monitor_parts(video_paths, output_path, ffmpeg_path):
    """Remux every video/audio stream; keep incomplete output in a temporary directory."""
    with tempfile.TemporaryDirectory(prefix=".monitor_combination_", dir=output_path.parent) as temporary_directory:
        temporary_path = pathlib.Path(temporary_directory)
        concat_path = temporary_path / "parts.ffconcat"
        with concat_path.open("w", encoding="utf-8") as concat_file:
            concat_file.write("ffconcat version 1.0\n")
            for video_path in video_paths:
                escaped_path = str(video_path.resolve()).replace("'", "'\\''")
                if "\n" in escaped_path or "\r" in escaped_path:
                    raise ValueError("FFmpeg input paths must not contain line breaks.")
                concat_file.write(f"file '{escaped_path}'\n")
        temporary_video_path = temporary_path / "monitor.mp4"
        subprocess.run(
            [ffmpeg_path, "-hide_banner", "-loglevel", "warning", "-nostdin", "-n",
             "-f", "concat", "-safe", "0", "-i", str(concat_path),
             "-map", "0", "-c", "copy", str(temporary_video_path)],
            check=True)
        temporary_video_path.replace(output_path)


def write_dice_grid(image_paths, output_path):
    """Fit each complete image into a square cell, preserving its aspect ratio."""
    cell_height_px = GRID_WIDTH_PX // GRID_COLUMNS
    grid_rows = max(1, (len(image_paths) + GRID_COLUMNS - 1) // GRID_COLUMNS)
    grid_height_px = grid_rows * cell_height_px
    grid_image = numpy.full((grid_height_px, GRID_WIDTH_PX, 3), 32, dtype=numpy.uint8)
    for image_index, image_path in enumerate(image_paths):
        dice_image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if dice_image is None:
            raise OSError(f"Cannot read dice-check image: {image_path}")
        row_index, column_index = divmod(image_index, GRID_COLUMNS)
        cell_left_px = column_index * GRID_WIDTH_PX // GRID_COLUMNS
        cell_right_px = (column_index + 1) * GRID_WIDTH_PX // GRID_COLUMNS
        image_height_px, image_width_px = dice_image.shape[:2]
        image_scale = min((cell_right_px - cell_left_px - 2 * GRID_PADDING_PX) / image_width_px,
                          (cell_height_px - 2 * GRID_PADDING_PX) / image_height_px)
        resized_width_px = max(1, round(image_width_px * image_scale))
        resized_height_px = max(1, round(image_height_px * image_scale))
        interpolation = cv2.INTER_AREA if image_scale < 1 else cv2.INTER_CUBIC
        resized_image = cv2.resize(dice_image, (resized_width_px, resized_height_px), interpolation=interpolation)
        image_left_px = cell_left_px + (cell_right_px - cell_left_px - resized_width_px) // 2
        image_top_px = row_index * cell_height_px + (cell_height_px - resized_height_px) // 2
        grid_image[image_top_px:image_top_px + resized_height_px,
                   image_left_px:image_left_px + resized_width_px] = resized_image
    with tempfile.TemporaryDirectory(prefix=".dice_grid_", dir=output_path.parent) as temporary_directory:
        temporary_image_path = pathlib.Path(temporary_directory) / output_path.name
        if not cv2.imwrite(str(temporary_image_path), grid_image):
            raise OSError(f"Cannot write dice-check grid: {output_path}")
        temporary_image_path.replace(output_path)
    print(f"{output_path.name}: {len(image_paths)} images, {GRID_WIDTH_PX}×{grid_height_px} px", flush=True)


def collect_session_dice_images(session_summary):
    """Match the dice writer's local filename timestamps to the selected session."""
    image_paths_by_dice_value = {}
    session_start_timestamp = session_summary["session_start_timestamp"]
    session_end_timestamp = session_summary["session_end_timestamp"]
    for dice_value in range(1, 7):
        dice_directory = monitoring.recording_paths.DICE_CHECKS_DIRECTORY / str(dice_value)
        image_paths = []
        if has_value(session_start_timestamp) and has_value(session_end_timestamp):
            candidate_image_paths = sorted(dice_directory.rglob("*"))
        else:  # An empty session log provides no capture interval to match.
            candidate_image_paths = []
        for image_path in candidate_image_paths:
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES:
                timestamp_text = image_path.stem.split("_dice_", 1)[0]
                try:
                    image_timestamp = datetime.datetime.strptime(timestamp_text, "%Y_%m_%d__%H_%M_%S_%f")
                except ValueError:
                    try:
                        image_timestamp = datetime.datetime.strptime(timestamp_text, "%Y_%m_%d__%H_%M_%S")
                    except ValueError:
                        raise ValueError(f"Dice-check image has no recognized capture timestamp: {image_path}") from None
                image_timestamp = image_timestamp.astimezone(datetime.timezone.utc)
                if session_start_timestamp <= image_timestamp <= session_end_timestamp:
                    image_paths.append(image_path)
        image_paths_by_dice_value[dice_value] = image_paths
    return image_paths_by_dice_value


def format_duration(duration_seconds):
    total_seconds = round(duration_seconds)
    hours, remaining_seconds = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remaining_seconds, 60)
    return f"{hours} hours, {minutes} minutes, {seconds} seconds"


def read_session_summary(session_directory):
    """Count recorded completions and retain temperature samples without ROS access."""
    session_log_path = monitoring.recording_paths.resolve_session_log_path(session_directory)
    session_summary = {
        "session_log_path": session_log_path,
        "session_start_timestamp": None,
        "session_end_timestamp": None,
        "duration_seconds": 0.0,
        "completed_game_counter": 0,
        "completed_dice_roll_counter": 0,
        "completed_piece_transfer_counter": 0,
        "has_piece_transfers_without_counts": False,
        "minimum_temperature_celsius": None,
        "maximum_temperature_celsius": None,
        "last_temperature_elapsed_seconds": None,
    }
    temperature_samples = []
    previous_game_state = None
    with session_log_path.open(newline="", encoding="utf-8") as session_file:
        session_reader = csv.DictReader(session_file)
        required_columns = {"timestamp_utc", "elapsed_seconds", "game_state"}
        if has_no_value(session_reader.fieldnames) or not required_columns.issubset(session_reader.fieldnames):
            raise ValueError(f"Missing session log columns in {session_log_path}.")
        for line_number, session_row in enumerate(session_reader, start=2):
            try:
                elapsed_seconds = float(session_row["elapsed_seconds"])
                if not numpy.isfinite(elapsed_seconds) or elapsed_seconds < 0:
                    raise ValueError("Elapsed time must be finite and nonnegative.")
                record_timestamp = datetime.datetime.fromisoformat(session_row["timestamp_utc"])
                if has_no_value(record_timestamp.tzinfo):
                    raise ValueError("Session timestamps need a UTC offset.")
                record_timestamp = record_timestamp.astimezone(datetime.timezone.utc)
                if has_no_value(session_summary["session_start_timestamp"]):
                    session_summary["session_start_timestamp"] = (
                        record_timestamp - datetime.timedelta(seconds=elapsed_seconds))
                if (has_no_value(session_summary["session_end_timestamp"])
                        or record_timestamp > session_summary["session_end_timestamp"]):
                    session_summary["session_end_timestamp"] = record_timestamp
                session_summary["duration_seconds"] = max(session_summary["duration_seconds"], elapsed_seconds)
                game_state = session_row["game_state"]
                if game_state == "game_over" and previous_game_state != "game_over":
                    session_summary["completed_game_counter"] += 1
                previous_game_state = game_state
                record_type = session_row.get("record_type", "sample")
                if record_type == "sample":
                    temperatures_celsius = [float(session_row[column]) if session_row.get(column) else numpy.nan
                                            for column in TEMPERATURE_COLUMNS]
                    temperature_samples.append((elapsed_seconds, *temperatures_celsius))
                elif record_type == "event":
                    if session_row.get("event_type") == "dice_roll_completed":
                        session_summary["completed_dice_roll_counter"] += 1
                    elif session_row.get("event_type") == "piece_move_completed":
                        if session_row.get("piece_count"):
                            piece_count = int(session_row["piece_count"])
                            if piece_count < 0:
                                raise ValueError("Completed piece counts must be nonnegative.")
                            session_summary["completed_piece_transfer_counter"] += piece_count
                        else:  # Older move events guarantee at least one completed transfer.
                            session_summary["completed_piece_transfer_counter"] += 1
                            session_summary["has_piece_transfers_without_counts"] = True
                else:  # Unknown records would make the reported totals incomplete.
                    raise ValueError(f"Unknown record type: {record_type}")
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid session log on line {line_number}: {error}") from error
    temperature_samples = numpy.asarray(temperature_samples, dtype=float).reshape(-1, len(TEMPERATURE_COLUMNS) + 1)
    temperature_readings_celsius = temperature_samples[:, 1:]
    finite_temperature_mask = numpy.isfinite(temperature_readings_celsius)
    if finite_temperature_mask.any():
        finite_temperatures_celsius = temperature_readings_celsius[finite_temperature_mask]
        session_summary["minimum_temperature_celsius"] = float(finite_temperatures_celsius.min())
        session_summary["maximum_temperature_celsius"] = float(finite_temperatures_celsius.max())
        session_summary["last_temperature_elapsed_seconds"] = float(
            temperature_samples[finite_temperature_mask.any(axis=1), 0].max())
    session_summary["temperature_samples"] = temperature_samples
    return session_summary


def format_session_report(session_summary):
    session_log_path = session_summary["session_log_path"]
    report_lines = [f"Session: {session_log_path.parent.name}", f"Source: {session_log_path.resolve()}"]
    for label, timestamp_key in (("Recording start (UTC)", "session_start_timestamp"),
                                 ("Last record (UTC)", "session_end_timestamp")):
        timestamp = session_summary[timestamp_key]
        report_lines.append(f"{label}: {timestamp.isoformat() if has_value(timestamp) else 'No records'}")
    duration_seconds = session_summary["duration_seconds"]
    report_lines.extend((f"Recorded duration: {format_duration(duration_seconds)} ({duration_seconds:.3f} seconds)",
                         f"Completed games: {session_summary['completed_game_counter']}",
                         f"Completed dice rolls: {session_summary['completed_dice_roll_counter']}"))
    transfer_count_prefix = "at least " if session_summary["has_piece_transfers_without_counts"] else ""
    report_lines.extend((
        f"Completed piece transfers: {transfer_count_prefix}{session_summary['completed_piece_transfer_counter']}",
        "Transfers include game moves, captures, resets and correction attempts.",
        "Completed games count transitions into the game_over state."))
    if session_summary["has_piece_transfers_without_counts"]:
        report_lines.append("Older move events omit their batch size; each contributes at least one transfer.")
    if has_value(session_summary["minimum_temperature_celsius"]):
        report_lines.append(
            f"Motor temperature range: {session_summary['minimum_temperature_celsius']:g} to "
            f"{session_summary['maximum_temperature_celsius']:g} °C")
        last_temperature_elapsed_seconds = session_summary["last_temperature_elapsed_seconds"]
        report_lines.append("Last motor temperature reading: " + format_duration(last_temperature_elapsed_seconds))
        missing_tail_seconds = duration_seconds - last_temperature_elapsed_seconds
        if missing_tail_seconds >= TEMPERATURE_BIN_SECONDS:
            report_lines.append("Recording continues without motor temperature readings for the final "
                                + format_duration(missing_tail_seconds) + ".")
    else:  # A session can end before any motor telemetry arrives.
        report_lines.append("Motor temperature range: no finite readings recorded.")
    report_lines.extend((
        "Temperature graph: one-minute means with shaded minimum–maximum ranges; missing minutes remain blank.",
        "Dice accuracy: visually inspect the saved dice grids."))
    return "\n".join(report_lines) + "\n"


def temperature_statistics_by_minute(session_summary):
    """Leave empty minute bins as NaN so plots never connect across missing telemetry."""
    temperature_samples = session_summary["temperature_samples"]
    duration_seconds = session_summary["duration_seconds"]
    bin_count = int(duration_seconds // TEMPERATURE_BIN_SECONDS) + 1
    bin_centers_hours = numpy.minimum(
        (numpy.arange(bin_count) + 0.5) * TEMPERATURE_BIN_SECONDS, duration_seconds) / 3600
    means_celsius = numpy.full((bin_count, len(TEMPERATURE_COLUMNS)), numpy.nan)
    minima_celsius = numpy.full_like(means_celsius, numpy.nan)
    maxima_celsius = numpy.full_like(means_celsius, numpy.nan)
    for motor_index in range(len(TEMPERATURE_COLUMNS)):
        finite_mask = numpy.isfinite(temperature_samples[:, motor_index + 1])
        bin_indices = (temperature_samples[finite_mask, 0] // TEMPERATURE_BIN_SECONDS).astype(int)
        readings_celsius = temperature_samples[finite_mask, motor_index + 1]
        reading_counts = numpy.bincount(bin_indices, minlength=bin_count)
        reading_sums_celsius = numpy.bincount(bin_indices, weights=readings_celsius, minlength=bin_count)
        populated_bins = reading_counts > 0
        means_celsius[populated_bins, motor_index] = (
            reading_sums_celsius[populated_bins] / reading_counts[populated_bins])
        minimum_readings_celsius = numpy.full(bin_count, numpy.inf)
        maximum_readings_celsius = numpy.full(bin_count, -numpy.inf)
        numpy.minimum.at(minimum_readings_celsius, bin_indices, readings_celsius)
        numpy.maximum.at(maximum_readings_celsius, bin_indices, readings_celsius)
        minima_celsius[populated_bins, motor_index] = minimum_readings_celsius[populated_bins]
        maxima_celsius[populated_bins, motor_index] = maximum_readings_celsius[populated_bins]
    return bin_centers_hours, means_celsius, minima_celsius, maxima_celsius


def write_temperature_graph(session_summary, output_path):
    application = QtWidgets.QApplication.instance()
    if has_no_value(application):
        application = QtWidgets.QApplication([])
    graph_widget = pyqtgraph.GraphicsLayoutWidget()
    graph_widget.resize(1600, 900)
    graph_widget.ci.setGeometry(QtCore.QRectF(0, 0, 1600, 900))
    graph_widget.scene().setSceneRect(0, 0, 1600, 900)
    graph_widget.setBackground("w")
    graph_widget.addLabel("Motor temperatures", color="#222222", size="20pt")
    graph_widget.nextRow()
    graph_widget.addLabel(
        f"{session_summary['session_log_path'].parent.name} · "
        f"{format_duration(session_summary['duration_seconds'])}", color="#444444", size="12pt")
    graph_widget.nextRow()
    temperature_plot = graph_widget.addPlot()
    temperature_plot.setLabel("left", "Temperature", units="°C", color="#333333")
    temperature_plot.setLabel("bottom", "Elapsed time", units="hours", color="#333333")
    for axis_name in ("left", "bottom"):
        temperature_plot.getAxis(axis_name).enableAutoSIPrefix(False)
        temperature_plot.getAxis(axis_name).setTextPen("#333333")
        temperature_plot.getAxis(axis_name).setPen("#777777")
    temperature_plot.showGrid(x=True, y=True, alpha=0.15)
    temperature_plot.setXRange(0, max(session_summary["duration_seconds"] / 3600, 1 / 60), padding=0)
    if has_value(session_summary["minimum_temperature_celsius"]):
        temperature_plot.addLegend(labelTextColor="#333333", offset=(15, 15))
        bin_centers_hours, means_celsius, minima_celsius, maxima_celsius = temperature_statistics_by_minute(session_summary)
        for motor_index, ((_joint, motor_label), motor_color) in enumerate(
                zip(robot.robot_client.MOTOR_LABELS, MOTOR_COLORS)):
            if numpy.isfinite(means_celsius[:, motor_index]).any():
                minimum_curve = pyqtgraph.PlotCurveItem(
                    bin_centers_hours, minima_celsius[:, motor_index], pen=None, connect="finite")
                maximum_curve = pyqtgraph.PlotCurveItem(
                    bin_centers_hours, maxima_celsius[:, motor_index], pen=None, connect="finite")
                temperature_plot.addItem(minimum_curve)
                temperature_plot.addItem(maximum_curve)
                band_color = pyqtgraph.mkColor(motor_color)
                band_color.setAlpha(40)
                temperature_plot.addItem(pyqtgraph.FillBetweenItem(minimum_curve, maximum_curve, brush=band_color))
                temperature_plot.plot(bin_centers_hours, means_celsius[:, motor_index],
                                      pen=pyqtgraph.mkPen(motor_color, width=2), name=motor_label, connect="finite")
        temperature_plot.setYRange(session_summary["minimum_temperature_celsius"] - 1,
                                   session_summary["maximum_temperature_celsius"] + 2, padding=0)
    else:  # Empty recordings still produce an explicit, useful graph artifact.
        temperature_plot.getAxis("left").setStyle(showValues=False)
        missing_telemetry_label = pyqtgraph.TextItem("No motor temperature readings recorded.", color="#333333")
        temperature_plot.addItem(missing_telemetry_label)
        missing_telemetry_label.setPos(0, 0)
    graph_widget.nextRow()
    graph_widget.addLabel("One-minute mean (line) and minimum–maximum (shade); missing minutes remain blank.",
                          color="#444444", size="11pt")
    graph_widget.nextRow()
    temperature_range_text = (
        f"Recorded range: {session_summary['minimum_temperature_celsius']:g}–"
        f"{session_summary['maximum_temperature_celsius']:g} °C. "
        if has_value(session_summary["minimum_temperature_celsius"]) else "")
    graph_widget.addLabel(temperature_range_text + f"Source: {session_summary['session_log_path'].name}",
                          color="#444444", size="11pt")
    application.processEvents()
    graph_exporter = pyqtgraph.exporters.ImageExporter(graph_widget.scene())
    graph_exporter.parameters()["width"] = 1600
    graph_exporter.export(str(output_path))
    graph_widget.close()


def write_session_report(session_directory, output_directory, *, session_summary=None):
    """Write summary.txt and motor-temperatures.png beside the combined video."""
    if has_no_value(session_summary):
        session_summary = read_session_summary(session_directory)
    output_directory = pathlib.Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".session_report_", dir=output_directory) as temporary_directory:
        temporary_path = pathlib.Path(temporary_directory)
        temporary_summary_path = temporary_path / "summary.txt"
        temporary_summary_path.write_text(format_session_report(session_summary), encoding="utf-8")
        temporary_graph_path = temporary_path / "motor-temperatures.png"
        write_temperature_graph(session_summary, temporary_graph_path)
        temporary_summary_path.replace(output_directory / temporary_summary_path.name)
        temporary_graph_path.replace(output_directory / temporary_graph_path.name)
    return session_summary


def choose_session_directory():
    session_directories = sorted(
        (session_path for session_path in monitoring.recording_paths.RECORDED_SESSIONS_DIRECTORY.glob("session_*")
         if session_path.is_dir()), reverse=True)
    if not session_directories:
        raise FileNotFoundError("No recorded sessions found.")
    session_dialog = QtWidgets.QInputDialog()
    session_dialog.setWindowTitle("Combine recordings")
    session_dialog.setLabelText("Choose a session (newest first):")
    session_dialog.setComboBoxItems([session_path.name for session_path in session_directories])
    session_dialog.setComboBoxEditable(False)
    session_dialog.setOption(QtWidgets.QInputDialog.UseListViewForComboBoxItems)
    session_dialog.setTextValue(session_directories[0].name)
    session_dialog.setOkButtonText("Combine")
    session_dialog.resize(520, 360)
    selected_session_directory = None
    if session_dialog.exec_() == QtWidgets.QDialog.Accepted:
        selected_session_directory = monitoring.recording_paths.RECORDED_SESSIONS_DIRECTORY / session_dialog.textValue()
    return selected_session_directory


def confirm_output_replacement(output_directory):
    output_paths = [output_directory / filename for filename in
                    ("monitor.mp4", "summary.txt", "motor-temperatures.png")]
    output_paths.extend(output_directory / f"dice_check_{dice_value}.png" for dice_value in range(1, 7))
    if any(output_path.exists() for output_path in output_paths):
        replacement_choice = QtWidgets.QMessageBox.question(
            None, "Replace combined recordings?",
            f"Combined files already exist in:\n{output_directory}\n\nReplace them?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
        replace_outputs = replacement_choice == QtWidgets.QMessageBox.Yes
    else:  # This session has no existing combinations.
        replace_outputs = True
    return replace_outputs


def combine_session_recordings(session_directory, output_directory):
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise FileNotFoundError("FFmpeg is required; install the ffmpeg system package.")
    session_summary = read_session_summary(session_directory)
    video_paths = collect_monitor_parts(session_directory)
    image_paths_by_dice_value = collect_session_dice_images(session_summary)
    required_video_bytes = sum(video_path.stat().st_size for video_path in video_paths)
    output_directory.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output_directory).free < required_video_bytes + 100_000_000:
        raise OSError(f"Need at least {required_video_bytes / 1e9:.1f} GB free for the combined monitor video.")
    print(f"Session: {session_directory}\nOutput: {output_directory}", flush=True)
    for dice_value, image_paths in image_paths_by_dice_value.items():
        write_dice_grid(image_paths, output_directory / f"dice_check_{dice_value}.png")
    write_session_report(
        session_directory, output_directory, session_summary=session_summary)
    print("Saved summary.txt and motor-temperatures.png", flush=True)
    print(f"Combining {len(video_paths)} monitor parts ({required_video_bytes / 1e9:.1f} GB), including audio…", flush=True)
    concatenate_monitor_parts(video_paths, output_directory / "monitor.mp4", ffmpeg_path)
    print(f"Saved {output_directory / 'monitor.mp4'}", flush=True)


def main():
    application = camera.preview_dialog.create_application()
    application.setApplicationName("Combine recordings")
    exit_code = 0
    try:
        session_directory = choose_session_directory()
        if has_value(session_directory):
            output_directory = monitoring.recording_paths.RECORDED_COMBINATIONS_DIRECTORY / session_directory.name
            if confirm_output_replacement(output_directory):
                combine_session_recordings(session_directory, output_directory)
                QtWidgets.QMessageBox.information(
                    None, "Recordings combined",
                    f"Combined video, dice grids, summary and temperature graph saved to:\n{output_directory}")
    except (OSError, ValueError, csv.Error, subprocess.CalledProcessError, cv2.error) as error:
        QtWidgets.QMessageBox.critical(None, "Cannot combine recordings", str(error))
        exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
