"""Extract dice training images from Monitor's recorded piece-moving periods.

Run: game/.venv/bin/python game/extract_dice_images.py
Exports recorded frames from the first three seconds of each period.
"""

import argparse
import bisect
import concurrent.futures
import csv
import datetime
import json
import math
import pathlib
import shutil
import threading
import zoneinfo

import cv2

import monitor_video
import recording_paths


GAME_DIRECTORY = pathlib.Path(__file__).resolve().parent
MANIFEST_FILENAME = ".monitor_dice_extraction.json"
MANIFEST_LOCK = threading.RLock()


def load_moving_piece_periods(session_log_path):
    periods = []
    current_period = None
    previous_elapsed_seconds = -1.0
    with session_log_path.open(newline="", encoding="utf-8") as session_log_file:
        for row in csv.DictReader(session_log_file):
            # Completion events can be delivered later with older timestamps.
            if row.get("record_type", "sample") == "sample":
                elapsed_seconds = float(row["elapsed_seconds"])
                if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0 or elapsed_seconds <= previous_elapsed_seconds:
                    raise ValueError("Session log sample times must be finite and increasing.")
                if row["game_state"] == "moving_piece":
                    if current_period is None:
                        current_period = {"start_seconds": elapsed_seconds,
                                          "start_timestamp_utc": row["timestamp_utc"]}
                elif current_period is not None:
                    current_period["end_seconds"] = elapsed_seconds
                    periods.append(current_period)
                    current_period = None
                previous_elapsed_seconds = elapsed_seconds
    if current_period is not None and previous_elapsed_seconds > current_period["start_seconds"]:
        # A stopped recording only confirms the final state through its last sample.
        current_period["end_seconds"] = previous_elapsed_seconds
        periods.append(current_period)
    return periods


def write_manifest(manifest_path, manifest):
    with MANIFEST_LOCK:
        temporary_path = manifest_path.with_suffix(".tmp")
        temporary_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temporary_path.replace(manifest_path)


def create_image_directory(output_directory, start_timestamp_utc, local_timezone):
    start_timestamp = datetime.datetime.fromisoformat(start_timestamp_utc)
    if start_timestamp.tzinfo is None:
        raise ValueError("Session log timestamps must include their timezone.")
    local_timestamp = start_timestamp.astimezone(local_timezone)
    image_directory = output_directory / local_timestamp.strftime("%Y_%m_%d__%H_%M_%S")
    directory_created = False
    while not directory_created:
        try:
            image_directory.mkdir(exist_ok=False)
        except FileExistsError:
            image_directory = output_directory / local_timestamp.strftime("%Y_%m_%d__%H_%M_%S_%f")
            local_timestamp += datetime.timedelta(microseconds=1)
        else:  # Existing live recordings and previous exports keep their own folders.
            directory_created = True
    return image_directory


def extract_session(session_log_path, output_directory, manifest, local_timezone, period_duration_seconds):
    periods = load_moving_piece_periods(session_log_path)
    frames_path = recording_paths.resolve_camera_frame_index_path(session_log_path, "dice")
    elapsed_times_seconds, part_first_frame_indices = monitor_video.load_frame_index(frames_path)
    video_path = recording_paths.resolve_camera_video_path(session_log_path, "dice")
    capture = None
    current_part_index = None
    next_part_frame_index = None
    session_summary = {"periods": 0, "written_images": 0, "existing_images": 0, "periods_without_frames": 0}
    try:
        for period in periods:
            first_frame_index = bisect.bisect_left(elapsed_times_seconds, period["start_seconds"])
            selected_end_seconds = min(period["end_seconds"], period["start_seconds"] + period_duration_seconds)
            end_frame_index = bisect.bisect_left(elapsed_times_seconds, selected_end_seconds)
            if first_frame_index < end_frame_index:
                session_summary["periods"] += 1
                period_key = f"{session_log_path.resolve()}:{period['start_seconds']:.9f}"
                exported_period = manifest["periods"].get(period_key)
                for frame_index in range(first_frame_index, end_frame_index):
                    output_frame_index = frame_index - first_frame_index
                    image_path = None
                    if exported_period is not None:
                        image_directory = output_directory / exported_period["directory"]
                        image_path = image_directory / f"{image_directory.name}_{output_frame_index}.png"
                    if image_path is not None and image_path.is_file():
                        session_summary["existing_images"] += 1
                        with MANIFEST_LOCK:
                            exported_period["exported_images"] = max(
                                exported_period["exported_images"], output_frame_index + 1)
                    else:  # Decode only frames that have not already been exported.
                        part_index = bisect.bisect_right(part_first_frame_indices, frame_index) - 1
                        if part_index != current_part_index:
                            if capture is not None:
                                capture.release()
                            part_path = monitor_video.video_part_path(video_path, part_index + 1)
                            capture = cv2.VideoCapture(str(part_path))
                            if not capture.isOpened():
                                raise OSError(f"Cannot decode {part_path.name}; it may be unfinished or damaged.")
                            current_part_index = part_index
                            next_part_frame_index = 0
                        part_frame_index = frame_index - int(part_first_frame_indices[part_index])
                        if part_frame_index != next_part_frame_index:
                            if not capture.set(cv2.CAP_PROP_POS_FRAMES, part_frame_index):
                                raise OSError(f"Cannot seek to frame {frame_index} in {video_path.name}.")
                        success, frame = capture.read()
                        if not success:
                            raise OSError(f"Cannot decode indexed frame {frame_index} in {video_path.name}.")
                        next_part_frame_index = part_frame_index + 1
                        if shutil.disk_usage(output_directory).free < max(1024 ** 3, frame.nbytes * 2):
                            raise OSError("Less than 1 GiB of free disk space remains; extraction stopped.")
                        if exported_period is None:
                            image_directory = create_image_directory(
                                output_directory, period["start_timestamp_utc"], local_timezone)
                            exported_period = {
                                **period, "session": str(session_log_path.parent.resolve()),
                                "directory": image_directory.name, "first_source_frame_index": first_frame_index,
                                "selected_end_seconds": selected_end_seconds,
                                "exported_images": 0,
                            }
                            with MANIFEST_LOCK:
                                manifest["periods"][period_key] = exported_period
                                write_manifest(output_directory / MANIFEST_FILENAME, manifest)
                        image_directory.mkdir(parents=True, exist_ok=True)
                        image_path = image_directory / f"{image_directory.name}_{output_frame_index}.png"
                        temporary_image_path = image_path.with_suffix(".tmp.png")
                        if not cv2.imwrite(str(temporary_image_path), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                            raise OSError(f"Cannot save {image_path}.")
                        temporary_image_path.replace(image_path)
                        session_summary["written_images"] += 1
                        with MANIFEST_LOCK:
                            exported_period["exported_images"] = max(
                                exported_period["exported_images"], output_frame_index + 1)
                with MANIFEST_LOCK:
                    exported_period["selected_end_seconds"] = selected_end_seconds
                    write_manifest(output_directory / MANIFEST_FILENAME, manifest)
            else:  # The dice camera supplied no frames during this observed period.
                session_summary["periods_without_frames"] += 1
    finally:
        if capture is not None:
            capture.release()
    return session_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=pathlib.Path, default=GAME_DIRECTORY / "monitor")
    parser.add_argument("--output", type=pathlib.Path, default=GAME_DIRECTORY / "clear_dice_images")
    parser.add_argument("--seconds-per-period", type=float, default=3.0,
                        help="Export this many seconds from the beginning of each period (default: 3).")
    parser.add_argument("--timezone", default="Europe/Vienna", help="Timezone for output folder names.")
    parser.add_argument("--workers", type=int, default=3, help="Number of sessions to process in parallel (default: 3).")
    arguments = parser.parse_args()
    if not math.isfinite(arguments.seconds_per_period) or arguments.seconds_per_period <= 0:
        parser.error("Seconds per period must be positive and finite.")
    if arguments.workers < 1:
        parser.error("Workers must be at least one.")
    if not arguments.recordings.is_dir():
        parser.error(f"Recording root does not exist: {arguments.recordings}")
    arguments.output.mkdir(parents=True, exist_ok=True)
    local_timezone = zoneinfo.ZoneInfo(arguments.timezone)
    manifest_path = arguments.output / MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {
        "version": 1, "periods": {}}
    session_summaries = []
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=arguments.workers) as executor:
        session_directories_by_future = {
            executor.submit(extract_session, recording_paths.resolve_session_log_path(session_directory), arguments.output,
                            manifest, local_timezone, arguments.seconds_per_period): session_directory
            for session_directory in sorted(path for path in arguments.recordings.iterdir() if path.is_dir())
        }
        for extraction_future in concurrent.futures.as_completed(session_directories_by_future):
            session_directory = session_directories_by_future[extraction_future]
            try:
                session_summary = extraction_future.result()
            except (OSError, ValueError, KeyError, csv.Error, cv2.error) as error:
                errors.append({"session": session_directory.name, "error": str(error)})
                print(f"{session_directory.name}: skipped — {error}", flush=True)
            else:  # One unreadable session does not discard the other recordings.
                session_summaries.append({"session": session_directory.name, **session_summary})
                print(f"{session_directory.name}: {session_summary}", flush=True)
    report = {"mode": "first_seconds_per_period", "seconds_per_period": arguments.seconds_per_period,
              "output_directory": str(arguments.output.resolve()), "sessions": session_summaries, "errors": errors}
    report_path = arguments.output / ".monitor_dice_extraction_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Finished: {sum(item['written_images'] for item in session_summaries)} images written, "
          f"{len(errors)} session(s) skipped. Report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
