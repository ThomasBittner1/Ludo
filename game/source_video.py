"""Record existing board and dice camera streams on the monitor's session clock."""

import csv
import math
import time

import cv2

import monitor_video
import recording_paths


class SourceVideoRecorder(monitor_video.FrameWorker):
    def __init__(self, recording_path, recording_start_timestamp, camera_source, camera_name, parent=None):
        super().__init__(parent)
        if camera_name not in ("board", "dice"):
            raise ValueError("Source recordings must identify the board or dice camera.")
        self.video_path = recording_paths.camera_video_path(recording_path, camera_name)
        self.frame_index_path = recording_paths.camera_frame_index_path(recording_path, camera_name)
        self.recording_start_timestamp = recording_start_timestamp
        self.camera_source = camera_source
        self.camera_name = camera_name

    def run(self):
        video_writer = None
        try:
            self.video_path.parent.mkdir(parents=True, exist_ok=True)
            if self.video_path.exists() or self.frame_index_path.exists():
                raise FileExistsError(f"A {self.camera_name} recording already exists for this session.")
            with self.frame_index_path.open("x", newline="", encoding="utf-8") as index_file:
                index_writer = csv.writer(index_file)
                index_writer.writerow(("frame_index", "elapsed_seconds", "video_part"))
                index_file.flush()
                frame_index = 0
                last_checked_frame_sequence = 0
                part_number = 1
                part_frame_counter = 0
                part_start_timestamp = None
                maximum_part_frames = max(1, int(monitor_video.VIDEO_PART_DURATION_SECONDS * monitor_video.VIDEO_FPS))
                recording_size_px = None
                next_frame_timestamp = self.recording_start_timestamp
                last_recorded_frame_timestamp = None
                last_flush_timestamp = time.monotonic()
                while not self.isInterruptionRequested():
                    camera_frame = self.camera_source.latest(after_sequence=last_checked_frame_sequence)
                    if camera_frame is not None and camera_frame.sequence > last_checked_frame_sequence:
                        last_checked_frame_sequence = camera_frame.sequence
                        capture_timestamp = camera_frame.received_timestamp
                        if not math.isfinite(capture_timestamp):
                            raise ValueError(f"The {self.camera_name} camera supplied an invalid frame timestamp.")
                        if (capture_timestamp >= self.recording_start_timestamp
                                and capture_timestamp + 1e-9 >= next_frame_timestamp
                                and (last_recorded_frame_timestamp is None
                                     or capture_timestamp > last_recorded_frame_timestamp)):
                            frame = camera_frame.image
                            frame_size_px = frame.shape[1::-1]
                            if recording_size_px is None:
                                recording_size_px = frame_size_px
                            elif frame_size_px != recording_size_px:
                                raise OSError(f"The {self.camera_name} camera resolution changed during recording.")
                            if (video_writer is not None
                                    and (part_frame_counter >= maximum_part_frames
                                         or capture_timestamp - part_start_timestamp >= monitor_video.VIDEO_PART_DURATION_SECONDS)):
                                video_writer.release()
                                video_writer = None
                                part_number += 1
                                part_frame_counter = 0
                                index_file.flush()
                            if video_writer is None:
                                part_path = monitor_video.video_part_path(self.video_path, part_number)
                                if part_path.exists():
                                    raise FileExistsError(f"Camera recording already exists: {part_path.name}")
                                video_writer = cv2.VideoWriter(
                                    str(part_path), cv2.VideoWriter_fourcc(*"mp4v"), monitor_video.VIDEO_FPS,
                                    frame_size_px)
                                if not video_writer.isOpened():
                                    raise OSError(f"Cannot create the {self.camera_name} camera video recording.")
                                part_start_timestamp = capture_timestamp
                                self.message.emit(
                                    f"Recording {self.camera_name} camera · {recording_size_px[0]}×{recording_size_px[1]} "
                                    f"· part {part_number}")
                            elapsed_seconds = capture_timestamp - self.recording_start_timestamp
                            video_writer.write(frame)
                            index_writer.writerow((frame_index, elapsed_seconds, part_number))
                            self.publish_frame(frame_index, elapsed_seconds, frame)
                            frame_index += 1
                            part_frame_counter += 1
                            last_recorded_frame_timestamp = capture_timestamp
                            next_frame_timestamp = capture_timestamp + 1 / monitor_video.VIDEO_FPS
                    if time.monotonic() - last_flush_timestamp >= 1.0:
                        index_file.flush()
                        last_flush_timestamp = time.monotonic()
                    self.msleep(5)
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            self.failed.emit(f"{self.camera_name.capitalize()} camera recording: {error}")
        finally:
            if video_writer is not None:
                video_writer.release()
