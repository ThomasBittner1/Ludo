"""DJI USB camera and microphone recording for the live monitor."""

import csv
import math
import pathlib
import shutil
import signal
import subprocess
import tempfile
import threading
import time

import av
from PyQt5 import QtCore

import monitoring.recording_paths


VIDEO_FPS = 30.0
VIDEO_WIDTH_PX = 1920
VIDEO_HEIGHT_PX = 1080
CAPTURE_TIMESTAMP_COMMENT = "ludo_capture_timestamps_v1"


def find_dji_camera():
    camera_paths = sorted(pathlib.Path("/dev/v4l/by-id").glob("usb-*-video-index0"))
    dji_camera_paths = [path for path in camera_paths if "dji" in path.name.casefold()]
    return dji_camera_paths[0] if dji_camera_paths else None


def parent_usb_device(device_path):
    resolved_path = pathlib.Path(device_path).resolve()
    usb_device_path = None
    for parent_path in (resolved_path, *resolved_path.parents):
        if (parent_path / "idVendor").is_file():
            usb_device_path = parent_path
            break
    return usb_device_path


def find_dji_microphone(camera_device):
    """Use only the microphone belonging to the selected camera's USB device."""
    camera_name = pathlib.Path(camera_device).resolve().name
    camera_usb_path = parent_usb_device(pathlib.Path("/sys/class/video4linux") / camera_name)
    audio_device = None
    if camera_usb_path is not None:
        for card_path in sorted(pathlib.Path("/sys/class/sound").glob("card[0-9]*")):
            if parent_usb_device(card_path) == camera_usb_path:
                card_number = card_path.name.removeprefix("card")
                capture_paths = sorted(pathlib.Path("/sys/class/sound").glob(f"pcmC{card_number}D*c"))
                if capture_paths:
                    card_id = (card_path / "id").read_text(encoding="utf-8").strip()
                    device_number = capture_paths[0].name.split("D", 1)[1].removesuffix("c")
                    audio_device = f"hw:CARD={card_id},DEV={device_number}"
                    break
    return audio_device


def recording_command(camera_device, audio_device, segment_pattern, part_duration_seconds):
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise OSError("DJI recording needs FFmpeg. Install the ffmpeg system package.")
    command = [ffmpeg_path, "-hide_banner", "-loglevel", "warning", "-nostdin", "-copyts",
               "-thread_queue_size", "512", "-f", "v4l2", "-timestamps", "abs",
               "-input_format", "mjpeg", "-video_size", f"{VIDEO_WIDTH_PX}x{VIDEO_HEIGHT_PX}",
               "-framerate", str(VIDEO_FPS), "-i", str(camera_device)]
    if audio_device is not None:
        command.extend(["-thread_queue_size", "512", "-f", "alsa", "-sample_rate", "48000",
                        "-channels", "2", "-i", audio_device])
    command.extend(["-map", "0:v:0"])
    if audio_device is not None:
        command.extend(["-map", "1:a:0", "-c:a", "aac", "-b:a", "160k",
                        "-af", "aresample=async=1000"])
    # Keep real capture timestamps even when the camera delivers fewer frames than requested.
    command.extend(["-vf", "hflip,vflip", "-c:v", "libx264", "-preset", "ultrafast",
                    "-tune", "zerolatency", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-threads:v", "2", "-g", str(round(VIDEO_FPS)), "-bf", "0",
                    "-enc_time_base:v", "1:1000000", "-fps_mode", "passthrough",
                    "-flags", "+global_header", "-metadata", f"comment={CAPTURE_TIMESTAMP_COMMENT}",
                    "-shortest", "-f", "tee"])
    # The preview receives the same encoded frames and timestamps as the MP4 files.
    # Each MP4 starts near zero; the NUT preview retains absolute timestamps.
    segment_filename = str(segment_pattern).replace("'", "'\\''")
    command.append(
        f"[f=segment:segment_time={part_duration_seconds}:segment_start_number=1:reset_timestamps=1:"
        "segment_format_options=avoid_negative_ts=make_zero]"
        f"'{segment_filename}'|[f=nut:select=v:flush_packets=1]pipe:1")
    return command


class CameraRecorder(QtCore.QThread):
    message = QtCore.pyqtSignal(str)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, recording_path, recording_start_timestamp, camera_device, parent=None, *, part_duration_seconds):
        super().__init__(parent)
        self.video_path = monitoring.recording_paths.resolve_camera_video_path(recording_path, "monitor")
        self.frame_index_path = monitoring.recording_paths.resolve_camera_frame_index_path(recording_path, "monitor")
        self.recording_start_timestamp = recording_start_timestamp
        self.camera_device = str(camera_device)
        self.part_duration_seconds = part_duration_seconds
        self.frame_lock = threading.Lock()
        self.latest_frame_data = None
        self.audio_device = None
        self.process = None
        self.container = None
        self.error_log = None
        self.stop_signal_timestamp = None

    def publish_frame(self, frame_index, elapsed_seconds, frame):
        with self.frame_lock:
            self.latest_frame_data = (frame_index, elapsed_seconds, frame)

    def latest_frame(self):
        with self.frame_lock:
            frame_data = self.latest_frame_data
        return frame_data

    def stop(self):
        self.request_stop()
        return self.wait(2000)

    def request_stop(self):
        self.requestInterruption()
        if self.process is not None and self.process.poll() is None:
            try:
                if self.stop_signal_timestamp is None:
                    self.stop_signal_timestamp = time.monotonic()
                    self.process.send_signal(signal.SIGINT)
                elif time.monotonic() - self.stop_signal_timestamp > 10.0:
                    self.process.kill()
            except ProcessLookupError:
                pass

    def run(self):
        try:
            self.video_path.parent.mkdir(parents=True, exist_ok=True)
            if (self.video_path.exists() or self.frame_index_path.exists()
                    or any(self.video_path.parent.glob(f"{self.video_path.stem}.part*{self.video_path.suffix}"))):
                raise FileExistsError("A camera recording already exists for this session.")
            recording_start_wallclock_timestamp = (
                time.time() - time.monotonic() + self.recording_start_timestamp)
            segment_pattern = self.video_path.with_name(f"{self.video_path.stem}.part%03d{self.video_path.suffix}")
            self.audio_device = find_dji_microphone(self.camera_device)
            command = recording_command(self.camera_device, self.audio_device, segment_pattern, self.part_duration_seconds)
            self.error_log = tempfile.TemporaryFile()
            self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=self.error_log)
            if self.isInterruptionRequested():
                self.request_stop()
            self.container = av.open(self.process.stdout, format="nut",
                                     options={"probesize": "32", "analyzeduration": "0"})
            self.container.streams.video[0].codec_context.thread_count = 2
            with self.frame_index_path.open("x", newline="", encoding="utf-8") as index_file:
                index_writer = csv.writer(index_file)
                index_writer.writerow(("frame_index", "elapsed_seconds", "video_part"))
                index_file.flush()
                part_number = 1
                first_frame_wallclock_timestamp = None
                previous_elapsed_seconds = None
                last_reported_part_number = 0
                last_flush_timestamp = time.monotonic()
                for frame_index, decoded_frame in enumerate(self.container.decode(video=0)):
                    if decoded_frame.pts is None:
                        raise OSError("DJI video frame has no capture timestamp.")
                    frame_wallclock_timestamp = decoded_frame.pts * decoded_frame.time_base
                    if first_frame_wallclock_timestamp is None:
                        first_frame_wallclock_timestamp = frame_wallclock_timestamp
                        first_part_path = self.video_path.with_name(
                            f"{self.video_path.stem}.part001{self.video_path.suffix}")
                        first_part_path.rename(self.video_path)
                    # Match FFmpeg's segment boundary: the first keyframe at or after each interval.
                    if (decoded_frame.key_frame and frame_index > 0
                            and frame_wallclock_timestamp >= first_frame_wallclock_timestamp + part_number * self.part_duration_seconds):
                        part_number += 1
                        index_file.flush()
                    elapsed_seconds = float(frame_wallclock_timestamp) - recording_start_wallclock_timestamp
                    if (not math.isfinite(elapsed_seconds) or elapsed_seconds < 0
                            or (previous_elapsed_seconds is not None and elapsed_seconds <= previous_elapsed_seconds)):
                        raise OSError("DJI camera supplied invalid or non-increasing capture timestamps.")
                    frame = decoded_frame.to_ndarray(format="bgr24")
                    index_writer.writerow((frame_index, elapsed_seconds, part_number))
                    self.publish_frame(frame_index, elapsed_seconds, frame)
                    previous_elapsed_seconds = elapsed_seconds
                    if part_number != last_reported_part_number:
                        audio_status = "microphone on" if self.audio_device is not None else "video only; DJI microphone unavailable"
                        self.message.emit(
                            f"Recording DJI · {frame.shape[1]}×{frame.shape[0]} · {audio_status} · part {part_number}")
                        last_reported_part_number = part_number
                    if time.monotonic() - last_flush_timestamp >= 1.0:
                        index_file.flush()
                        last_flush_timestamp = time.monotonic()
                    if self.isInterruptionRequested():
                        self.request_stop()
            if not self.isInterruptionRequested():
                raise OSError("DJI camera stopped delivering audio/video; recording stopped.")
        except (OSError, ValueError, av.FFmpegError) as error:
            if not self.isInterruptionRequested():
                recording_error = self.error_message() if self.error_log is not None else ""
                self.failed.emit(str(error) + ("\n" + recording_error if recording_error else ""))
        finally:
            self.close_capture()

    def error_message(self):
        self.error_log.flush()
        self.error_log.seek(0, 2)
        self.error_log.seek(max(0, self.error_log.tell() - 4000))
        return self.error_log.read().decode("utf-8", errors="replace").strip()

    def close_capture(self):
        self.request_stop()
        if self.container is not None:
            self.container.close()
        if self.process is not None:
            self.process.stdout.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3)
        if self.error_log is not None:
            self.error_log.close()
