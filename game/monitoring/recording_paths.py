"""Locate recorded images, session recordings, and older flat recording filenames."""

import pathlib


RECORDED_TRAINING_IMAGES_DIRECTORY = pathlib.Path(__file__).resolve().parents[1] / "recorded_training_images"
RECORDED_SESSIONS_DIRECTORY = pathlib.Path(__file__).resolve().parents[1] / "recorded_sessions"
CLEAR_BOARD_IMAGES_DIRECTORY = RECORDED_TRAINING_IMAGES_DIRECTORY / "clear_board_images"
CLEAR_DICE_IMAGES_DIRECTORY = RECORDED_TRAINING_IMAGES_DIRECTORY / "clear_dice_images"
DICE_CHECKS_DIRECTORY = RECORDED_TRAINING_IMAGES_DIRECTORY / "dice_checks"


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
