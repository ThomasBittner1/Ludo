"""Record camera streams, training sequences, and accepted dice snapshots."""

import csv
import datetime
import math
import pathlib
import time

import cv2

import camera.board_window
import monitoring.monitor_video
import monitoring.recording_paths


class DiceCheckImageWriter(monitoring.monitor_video.FrameWorker):
    """Save the accepted die crop and its exact camera frame for calibration."""

    def __init__(self, recording_directory, snapshot_frame, dice_value, parent=None,
                 *, checked_camera_frame, crop_geometry):
        super().__init__(parent)
        self.recording_directory = pathlib.Path(recording_directory) / str(dice_value)
        self.snapshot_frame = snapshot_frame
        self.checked_camera_frame = checked_camera_frame.copy()
        self.crop_geometry = crop_geometry
        self.dice_value = dice_value
        self.local_capture_timestamp = datetime.datetime.now()

    def run(self):
        try:
            self.recording_directory.mkdir(parents=True, exist_ok=True)
            encoded_successfully, encoded_image = cv2.imencode(
                ".png", self.snapshot_frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not encoded_successfully:
                raise OSError("Cannot encode the dice check image.")
            image_timestamp = self.local_capture_timestamp
            image_saved = False
            while not image_saved:
                image_path = self.recording_directory / (
                    f"{image_timestamp.strftime('%Y_%m_%d__%H_%M_%S_%f')}_dice_{self.dice_value}.png")
                try:
                    with image_path.open("xb") as image_file:
                        image_file.write(encoded_image.tobytes())
                except FileExistsError:
                    image_timestamp += datetime.timedelta(microseconds=1)
                else:  # This accepted reading now has its own uniquely named image.
                    image_saved = True
            self.message.emit(f"Saved dice check ({self.dice_value} pips): {image_path}")
            self.save_checked_calibration_frame(image_path)
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            self.failed.emit(f"Dice check image: {error}")

    def save_checked_calibration_frame(self, dice_check_image_path):
        image_directory = monitoring.recording_paths.CLEAR_DICE_IMAGES_DIRECTORY / dice_check_image_path.stem
        image_directory.mkdir(parents=True, exist_ok=False)
        if self.crop_geometry is not None:
            calibration_frame = self.crop_geometry.extract(self.checked_camera_frame)
            self.crop_geometry.save_metadata(image_directory / "crop.json")
        else:  # Keep the full checked frame when no fixed camera crop has been established.
            calibration_frame = self.checked_camera_frame
        image_path = image_directory / f"{image_directory.name}_0.png"
        if not cv2.imwrite(str(image_path), calibration_frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"Cannot save the checked dice frame for calibration: {image_path}")
        self.message.emit(f"Saved checked dice frame for calibration: {image_path}")


class TrainingImageRecorder(monitoring.monitor_video.FrameWorker):
    """Save cropped frames with four visible markers during one game phase."""

    def __init__(self, recording_directory, recording_start_timestamp, camera_source, parent=None,
                 *, camera_name, activity_description, crop_snapshot_provider, maximum_duration_seconds=None):
        super().__init__(parent)
        if camera_name not in ("board", "dice"):
            raise ValueError("Training images must identify the board or dice camera.")
        if maximum_duration_seconds is not None and (
                not math.isfinite(maximum_duration_seconds) or maximum_duration_seconds <= 0):
            raise ValueError("The training-image duration must be positive and finite.")
        self.camera_name = camera_name
        self.activity_description = activity_description
        self.recording_directory = pathlib.Path(recording_directory)
        self.recording_start_timestamp = recording_start_timestamp
        self.recording_end_timestamp = (None if maximum_duration_seconds is None else
                                        recording_start_timestamp + maximum_duration_seconds)
        self.local_start_timestamp = datetime.datetime.now()
        self.image_directory = self.recording_directory / self.local_start_timestamp.strftime("%Y_%m_%d__%H_%M_%S")
        self.camera_source = camera_source
        self.crop_snapshot_provider = crop_snapshot_provider
        self.crop_geometry = None
        self.waiting_for_crop = False
        self.saved_frame_counter = 0
        marker_configuration_path = (pathlib.Path(__file__).resolve().parents[1] / "config"
                                     / ("board.yaml" if camera_name == "board" else "bowl.yaml"))
        self.marker_detectors = camera.board_window.load_detectors(marker_configuration_path)
        if camera_name == "dice":
            for _dictionary_name, detector, _marker_ids in self.marker_detectors:
                detector_parameters = detector.getDetectorParameters()
                detector_parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
                detector_parameters.cornerRefinementWinSize = 3
                detector.setDetectorParameters(detector_parameters)

    def create_image_directory(self):
        self.recording_directory.mkdir(parents=True, exist_ok=True)
        collision_timestamp = self.local_start_timestamp
        image_directory_created = False
        while not image_directory_created:
            try:
                self.image_directory.mkdir(exist_ok=False)
            except FileExistsError:
                self.image_directory = self.recording_directory / collision_timestamp.strftime("%Y_%m_%d__%H_%M_%S_%f")
                collision_timestamp += datetime.timedelta(microseconds=1)
            else:  # This recording exclusively owns the new timestamped directory.
                image_directory_created = True

    def save_training_frame(self, frame):
        crop_geometry = self.crop_snapshot_provider()
        image_saved = False
        if crop_geometry is not None and frame.shape[1::-1] == crop_geometry.source_size_px:
            self.waiting_for_crop = False
            if self.crop_geometry is None or crop_geometry == self.crop_geometry:
                cropped_frame = crop_geometry.extract(frame)
                marker_matches = camera.board_window.detect_markers(cropped_frame, self.marker_detectors)
                visible_markers = {(dictionary_name, marker_id)
                                   for dictionary_name, marker_id, _corners in marker_matches}
                if len(visible_markers) >= 4:
                    if self.crop_geometry is None:
                        crop_geometry.save_metadata(self.image_directory / "crop.json")
                        self.crop_geometry = crop_geometry
                    image_path = self.image_directory / f"{self.image_directory.name}_{self.saved_frame_counter}.png"
                    if not cv2.imwrite(str(image_path), cropped_frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                        raise OSError(f"Cannot save {self.camera_name} training image: {image_path}")
                    self.saved_frame_counter += 1
                    image_saved = True
            else:  # A sequence must keep the same crop and metadata for every image.
                raise ValueError("Camera crop changed during training image recording.")
        else:  # Wait for the preview to publish a crop for this camera resolution.
            if not self.waiting_for_crop:
                self.message.emit(f"Waiting for the {self.camera_name} crop before saving training images.")
                self.waiting_for_crop = True
        return image_saved

    def run(self):
        try:
            self.create_image_directory()
            self.message.emit(
                f"Recording {self.camera_name} training images during {self.activity_description} to {self.image_directory}.")
            last_checked_frame_sequence = 0
            next_frame_timestamp = self.recording_start_timestamp
            while (not self.isInterruptionRequested()
                   and (self.recording_end_timestamp is None or time.monotonic() < self.recording_end_timestamp)):
                camera_frame = self.camera_source.latest(after_sequence=last_checked_frame_sequence)
                if camera_frame is not None and camera_frame.sequence > last_checked_frame_sequence:
                    last_checked_frame_sequence = camera_frame.sequence
                    capture_timestamp = camera_frame.received_timestamp
                    if not math.isfinite(capture_timestamp):
                        raise ValueError(f"The {self.camera_name} camera supplied an invalid frame timestamp.")
                    if (capture_timestamp + 1e-9 >= next_frame_timestamp
                            and (self.recording_end_timestamp is None or capture_timestamp < self.recording_end_timestamp)):
                        if self.save_training_frame(camera_frame.image):
                            next_frame_timestamp = capture_timestamp + 1 / monitoring.monitor_video.SOURCE_VIDEO_FPS
                self.msleep(5)
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            self.failed.emit(f"{self.camera_name.capitalize()} training images during {self.activity_description}: {error}")


class SourceVideoRecorder(monitoring.monitor_video.FrameWorker):
    def __init__(self, recording_path, recording_start_timestamp, camera_source, camera_name, parent=None):
        super().__init__(parent)
        if camera_name not in ("board", "dice"):
            raise ValueError("Source recordings must identify the board or dice camera.")
        self.video_path = monitoring.recording_paths.resolve_camera_video_path(recording_path, camera_name)
        self.frame_index_path = monitoring.recording_paths.resolve_camera_frame_index_path(recording_path, camera_name)
        self.recording_start_timestamp = recording_start_timestamp
        self.camera_source = camera_source
        self.camera_name = camera_name

    def run(self):
        video_writer = None
        try:
            self.video_path.parent.mkdir(parents=True, exist_ok=True)
            if (self.video_path.exists() or self.frame_index_path.exists()
                    or any(self.video_path.parent.glob(f"{self.video_path.stem}.part*{self.video_path.suffix}"))):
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
                maximum_part_frames = max(1, int(monitoring.monitor_video.VIDEO_PART_DURATION_SECONDS * monitoring.monitor_video.SOURCE_VIDEO_FPS))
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
                                         or capture_timestamp - part_start_timestamp >= monitoring.monitor_video.VIDEO_PART_DURATION_SECONDS)):
                                video_writer.release()
                                video_writer = None
                                part_number += 1
                                part_frame_counter = 0
                                index_file.flush()
                            if video_writer is None:
                                part_path = monitoring.recording_paths.video_part_path(self.video_path, part_number)
                                if part_path.exists():
                                    raise FileExistsError(f"Camera recording already exists: {part_path.name}")
                                video_writer = cv2.VideoWriter(
                                    str(part_path), cv2.VideoWriter_fourcc(*"mp4v"), monitoring.monitor_video.SOURCE_VIDEO_FPS,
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
                            frame_index += 1
                            part_frame_counter += 1
                            last_recorded_frame_timestamp = capture_timestamp
                            next_frame_timestamp = capture_timestamp + 1 / monitoring.monitor_video.SOURCE_VIDEO_FPS
                    if time.monotonic() - last_flush_timestamp >= 1.0:
                        index_file.flush()
                        last_flush_timestamp = time.monotonic()
                    self.msleep(5)
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            self.failed.emit(f"{self.camera_name.capitalize()} camera recording: {error}")
        finally:
            if video_writer is not None:
                video_writer.release()
