"""Locate recorded images, session recordings, and older flat recording filenames."""

import pathlib


RECORDED_CAMERA_SAMPLES_DIRECTORY = pathlib.Path(__file__).resolve().parents[1] / "recorded_camera_samples"
RECORDED_SESSIONS_DIRECTORY = pathlib.Path(__file__).resolve().parents[1] / "recorded_sessions"
CLEAR_BOARD_IMAGES_DIRECTORY = RECORDED_CAMERA_SAMPLES_DIRECTORY / "clear_board_images"
CLEAR_DICE_IMAGES_DIRECTORY = RECORDED_CAMERA_SAMPLES_DIRECTORY / "clear_dice_images"
DICE_CHECKS_DIRECTORY = RECORDED_CAMERA_SAMPLES_DIRECTORY / "dice_checks"
RECORDED_COMBINATIONS_DIRECTORY = pathlib.Path(__file__).resolve().parents[1] / "recorded_combinations"


def video_part_path(video_path, part_number):
    """Name every new recording part explicitly, including part 001."""
    if part_number < 1:
        raise ValueError("Video part numbers must start at one.")
    video_path = pathlib.Path(video_path)
    return video_path.with_name(f"{video_path.stem}.part{part_number:03d}{video_path.suffix}")


def resolve_video_part_path(video_path, part_number):
    """Read numbered parts and the unnumbered first part of older recordings."""
    part_path = video_part_path(video_path, part_number)
    if part_number == 1 and not part_path.is_file():
        part_path = pathlib.Path(video_path)
    return part_path


def resolve_session_log_path(recording_path):
    recording_path = pathlib.Path(recording_path)
    if recording_path.is_dir():
        session_log_path = recording_path / "main.csv"
        if not session_log_path.exists() and (recording_path / "telemetry.csv").is_file():
            session_log_path = recording_path / "telemetry.csv"
    else:  # Existing callers and older sessions identify their session log CSV directly.
        session_log_path = recording_path
    return session_log_path


def resolve_camera_video_path(recording_path, camera_name):
    if camera_name not in ("monitor", "board", "dice"):
        raise ValueError("Recording cameras must identify the monitor, board, or dice camera.")
    session_log_path = resolve_session_log_path(recording_path)
    if session_log_path.name in ("main.csv", "telemetry.csv"):
        video_path = session_log_path.with_name(f"{camera_name}.mp4")
    else:  # Flat sessions put every camera beside the timestamped session log CSV.
        camera_suffix = ".mp4" if camera_name == "monitor" else f".{camera_name}.mp4"
        video_path = session_log_path.with_suffix(camera_suffix)
    return video_path


def resolve_camera_frame_index_path(recording_path, camera_name):
    return resolve_camera_video_path(recording_path, camera_name).with_suffix(".frames.csv")
