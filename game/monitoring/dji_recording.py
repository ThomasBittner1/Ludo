"""Capture DJI video and its USB microphone with a shared wall-clock timeline."""

import pathlib
import shutil
import signal
import subprocess
import tempfile
import time

import av


CAPTURE_TIMESTAMP_COMMENT = "ludo_capture_timestamps_v1"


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


def recording_command(camera_device, audio_device, segment_pattern, width_px, height_px, fps, part_duration_seconds):
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise OSError("DJI recording needs FFmpeg. Install the ffmpeg system package.")
    command = [ffmpeg_path, "-hide_banner", "-loglevel", "warning", "-nostdin", "-copyts",
               "-thread_queue_size", "512", "-f", "v4l2", "-timestamps", "abs",
               "-input_format", "mjpeg", "-video_size", f"{width_px}x{height_px}",
               "-framerate", str(fps), "-i", str(camera_device)]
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
                    "-threads:v", "2", "-g", str(round(fps)), "-bf", "0",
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


class DjiRecording:
    def __init__(self, camera_device, segment_pattern, width_px, height_px, fps, part_duration_seconds):
        self.audio_device = find_dji_microphone(camera_device)
        self.command = recording_command(camera_device, self.audio_device, segment_pattern,
                                         width_px, height_px, fps, part_duration_seconds)
        self.process = None
        self.container = None
        self.error_log = tempfile.TemporaryFile()
        self.stop_requested = False
        self.stop_signal_timestamp = None

    def open(self):
        self.process = subprocess.Popen(self.command, stdout=subprocess.PIPE, stderr=self.error_log)
        if self.stop_requested:
            self.request_stop()
        self.container = av.open(self.process.stdout, format="nut",
                                 options={"probesize": "32", "analyzeduration": "0"})
        self.container.streams.video[0].codec_context.thread_count = 2

    def request_stop(self):
        self.stop_requested = True
        if self.process is not None and self.process.poll() is None:
            try:
                if self.stop_signal_timestamp is None:
                    self.stop_signal_timestamp = time.monotonic()
                    self.process.send_signal(signal.SIGINT)
                elif time.monotonic() - self.stop_signal_timestamp > 10.0:
                    self.process.kill()
            except ProcessLookupError:
                pass

    def error_message(self):
        self.error_log.flush()
        self.error_log.seek(0, 2)
        self.error_log.seek(max(0, self.error_log.tell() - 4000))
        return self.error_log.read().decode("utf-8", errors="replace").strip()

    def close(self):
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
        self.error_log.close()
