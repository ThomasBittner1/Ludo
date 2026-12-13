"""Resolve session recordings and older flat recording filenames."""

import pathlib


def telemetry_path(recording_path):
    recording_path = pathlib.Path(recording_path)
    if recording_path.is_dir():
        resolved_recording_path = recording_path / "main.csv"
        if not resolved_recording_path.exists() and (recording_path / "telemetry.csv").is_file():
            resolved_recording_path = recording_path / "telemetry.csv"
    else:  # Existing callers and older sessions identify their telemetry CSV directly.
        resolved_recording_path = recording_path
    return resolved_recording_path


def camera_video_path(recording_path, camera_name):
    if camera_name not in ("monitor", "board", "dice"):
        raise ValueError("Recording cameras must identify the monitor, board, or dice camera.")
    recording_path = telemetry_path(recording_path)
    if recording_path.name in ("main.csv", "telemetry.csv"):
        video_path = recording_path.with_name(f"{camera_name}.mp4")
    else:  # Flat sessions put every camera beside the timestamped telemetry CSV.
        camera_suffix = ".mp4" if camera_name == "monitor" else f".{camera_name}.mp4"
        video_path = recording_path.with_suffix(camera_suffix)
    return video_path


def camera_frame_index_path(recording_path, camera_name):
    return camera_video_path(recording_path, camera_name).with_suffix(".frames.csv")
