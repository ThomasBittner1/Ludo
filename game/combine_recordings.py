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
from PyQt5 import QtWidgets

import camera.preview_dialog
import monitoring.recording_paths
import monitoring.session_report
from helpers import has_value


GRID_WIDTH_PX = 2024
GRID_COLUMNS = 16
GRID_PADDING_PX = 4
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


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
    session_summary = monitoring.session_report.read_session_summary(session_directory)
    video_paths = collect_monitor_parts(session_directory)
    image_paths_by_dice_value = collect_session_dice_images(session_summary)
    required_video_bytes = sum(video_path.stat().st_size for video_path in video_paths)
    output_directory.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output_directory).free < required_video_bytes + 100_000_000:
        raise OSError(f"Need at least {required_video_bytes / 1e9:.1f} GB free for the combined monitor video.")
    print(f"Session: {session_directory}\nOutput: {output_directory}", flush=True)
    for dice_value, image_paths in image_paths_by_dice_value.items():
        write_dice_grid(image_paths, output_directory / f"dice_check_{dice_value}.png")
    monitoring.session_report.write_session_report(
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
