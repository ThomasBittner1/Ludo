"""Latest-only iPhone MJPEG capture, decoded to OpenCV BGR images.

Credentials come from arguments or IPHONE_CAMERA_USERNAME / IPHONE_CAMERA_PASSWORD.
IPHONE_CAMERA_URL defaults to http://127.0.0.1:8081/video. Basic and Digest HTTP
authentication are supported. Do not put credentials in the URL.

Example (the context manager starts and stops both background workers)::

    with IPhoneCamera(expected_fps=30) as camera:  # use the app's actual FPS
        sequence = 0
        while True:
            sample = camera.latest(after_sequence=sequence, timeout=1.0)
            if sample is None:  # reconnecting, timed out, or no fresh frame
                continue
            sequence = sample.sequence
            process(sample.image)  # caller owns this copy; drawing is safe

Run ``python game/iphone_camera.py --fps 30`` for a preview and periodic stats.
The preview prompts for missing credentials. Use --username NAME --ask-password
to override old environment settings. For servers with a missing/malformed HTTP
authentication challenge, --auth basic sends Basic credentials on the first
request. The default --auth auto negotiates Basic or Digest from the challenge.

For rear-camera-only video, disable Multi-Cam / PiP in IP Camera Lite, select
the rear lens, and choose the desired stream resolution in the app. /video
contains the image already composed by the phone; this reader cannot recover
a separate rear-camera image from a front/rear composite. Frames are decoded
at their original dimensions without cropping or resizing. The preview title
shows the received resolution; --native-size keeps the window at image size.

Why HTTP + cv2.imdecode instead of cv2.VideoCapture(CAP_FFMPEG)?
OpenCV's FFmpeg backend calls av_read_frame sequentially and has no supported
CAP_PROP_BUFFERSIZE setter. A latest-only slot AFTER read() cannot discard work
waiting BEFORE decode (demux/AVIO/TCP buffers). This module bypasses FFmpeg:
one worker drains HTTP into one replaceable JPEG slot, and another decodes into
one replaceable BGR slot. Slow processing never stops capture; slow decoding
discards pending JPEGs. No global FFmpeg environment settings are changed.

Stats measure local receive/decode times, NOT exposure-to-display latency.
MJPEG usually has no trustworthy capture timestamps. Upstream app/iproxy/TCP
backlog cannot be measured conclusively here; compare a filmed clock to a local
clock. Set expected_fps to detect receive shortfalls, and lower the app's FPS,
resolution or JPEG quality if transport/decoding cannot keep up.

Failures report the HTTP stage, status and body byte count. HTTP=None means no
response headers arrived. HTTP=200 with body_bytes=0 means the body stalled;
arriving bytes with no JPEGs points to incomplete/malformed multipart data.
Use --io-timeout to adjust the socket timeout independently of frame freshness.

References:
https://github.com/opencv/opencv/blob/4.x/modules/videoio/src/cap_ffmpeg_impl.hpp
https://docs.opencv.org/4.x/d4/d15/group__videoio__flags__base.html
https://github.com/FFmpeg/FFmpeg/blob/master/libavformat/mpjpegdec.c
"""

import argparse
import base64
from dataclasses import dataclass
from email.message import Message
from getpass import getpass
from http.client import HTTPException
import logging
import math
import os
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import (
    HTTPBasicAuthHandler, HTTPDigestAuthHandler, HTTPPasswordMgrWithDefaultRealm,
    HTTPRedirectHandler, ProxyHandler, Request, build_opener,
)

import cv2
import numpy as np


LOG = logging.getLogger(__name__)
DEFAULT_URL = "http://127.0.0.1:8081/video"


@dataclass(frozen=True)
class CameraFrame:
    """received_at/decoded_at are local time.monotonic() values, not camera PTS."""

    image: np.ndarray
    sequence: int
    received_at: float
    decoded_at: float


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Keep authentication scoped to the configured endpoint.
        return None


class _MJPEGError(ValueError):
    """Parser errors with fixed, credential-free diagnostic messages."""


def _connection_failure(error):
    """Describe transport failures without including URLs, tokens or passwords."""
    if isinstance(error, HTTPError):
        return f"HTTP {error.code}"
    if isinstance(error, URLError):
        error = error.reason
    if isinstance(error, ConnectionRefusedError):
        return "Connection refused: check that iproxy 8081 8081 is running"
    if isinstance(error, ConnectionResetError):
        return "Connection reset: check the iPhone server and USB tunnel"
    if isinstance(error, TimeoutError):
        return "TimeoutError"
    if isinstance(error, _MJPEGError):
        return str(error)  # Only fixed messages from our parser.
    if isinstance(error, BaseException):
        return type(error).__name__
    return "HTTP connection failed"


class _MultipartJPEG:
    """Bounded incremental MIME parser; supports parts with/without Content-Length."""

    def __init__(self, content_type, max_frame_bytes):
        message = Message()
        message["content-type"] = content_type
        boundary = message.get_param("boundary")
        if message.get_content_type() != "multipart/x-mixed-replace":
            raise _MJPEGError("Expected multipart/x-mixed-replace response")
        try:
            self.declared_boundary = b"--" + boundary.encode("ascii") if boundary else None
        except UnicodeError:
            raise _MJPEGError("Invalid MJPEG boundary") from None
        if self.declared_boundary is not None and (
                len(self.declared_boundary) > 202 or b"\r" in self.declared_boundary
                or b"\n" in self.declared_boundary):
            raise _MJPEGError("Invalid MJPEG boundary")
        # Learn the delimiter from the first body line. Some camera servers
        # include the leading '--' in the advertised parameter, or omit it.
        # FFmpeg's default mpjpeg demuxer also tolerates mismatched parameters.
        self.boundary = None
        self.limit = max_frame_bytes
        self.buffer = bytearray()
        self.state = "boundary"
        self.length = None
        self.headers = {}
        self.header_bytes = 0

    def feed(self, chunk):
        self.buffer.extend(chunk)
        while True:
            if self.state == "boundary":
                end = self.buffer.find(b"\n")
                if end < 0:
                    if len(self.buffer) > 2048:
                        raise _MJPEGError("MJPEG boundary line too large")
                    return
                if end > 2048:
                    raise _MJPEGError("MJPEG boundary line too large")
                line = bytes(self.buffer[:end]).rstrip(b"\r \t")
                del self.buffer[:end + 1]
                if not line:
                    continue
                if self.boundary is None:
                    if not line.startswith(b"--"):
                        continue  # Ignore bounded MIME preamble lines.
                    if not 2 < len(line) <= 202:
                        raise _MJPEGError("Invalid MJPEG boundary line")
                    if self.declared_boundary is not None and line == self.declared_boundary + b"--":
                        raise EOFError("MJPEG stream ended")
                    self.boundary = line
                    if self.boundary != self.declared_boundary:
                        LOG.info("Using MJPEG boundary from stream body (header differs or omits it)")
                elif line == self.boundary + b"--":
                    raise EOFError("MJPEG stream ended")
                elif line != self.boundary:
                    raise _MJPEGError("Invalid MJPEG boundary line")
                self.headers = {}
                self.header_bytes = 0
                self.state = "headers"
            if self.state == "headers":
                end = self.buffer.find(b"\n")
                if end < 0:
                    if self.header_bytes + len(self.buffer) > 16384:
                        raise _MJPEGError("MJPEG part headers too large")
                    return
                self.header_bytes += end + 1
                if self.header_bytes > 16384:
                    raise _MJPEGError("MJPEG part headers too large")
                line = bytes(self.buffer[:end]).rstrip(b"\r")
                del self.buffer[:end + 1]
                if line:
                    key, separator, value = line.partition(b":")
                    if not separator:
                        raise _MJPEGError("Invalid MJPEG part header")
                    self.headers[key.strip().lower()] = value.strip()
                    continue
                length = self.headers.get(b"content-length")
                try:
                    self.length = int(length) if length is not None else None
                except ValueError:
                    raise _MJPEGError("Invalid MJPEG Content-Length") from None
                if self.length is not None and not 0 < self.length <= self.limit:
                    raise _MJPEGError("MJPEG frame exceeds size limit")
                self.state = "body"
            if self.state == "body":
                if self.length is None:
                    end = self.buffer.find(b"\n" + self.boundary)
                    if end < 0:
                        if len(self.buffer) > self.limit + len(self.boundary) + 2:
                            raise _MJPEGError("MJPEG frame exceeds size limit")
                        return
                    # Leave the delimiter and its leading newline for the next
                    # state, and strip only framing CR/LF, never JPEG bytes.
                    consumed = end
                    if end and self.buffer[end - 1] == 13:
                        end -= 1
                    if end > self.limit:
                        raise _MJPEGError("MJPEG frame exceeds size limit")
                else:
                    end = self.length
                    if len(self.buffer) < end:
                        return
                    consumed = end
                jpeg = bytes(self.buffer[:end])
                del self.buffer[:consumed]
                self.state = "boundary"
                yield jpeg


class IPhoneCamera:
    """Two workers, two single-frame slots, no frame queues.

    Call start() or use ``with`` before latest()/read(). latest() can wait for a
    sequence newer than the caller's last frame. read() returns (success, image)
    like OpenCV, but is nonblocking by default and may repeat the current frame.
    Frames older than max_frame_age (since local receipt) are never returned.
    Configure FPS/resolution in IP Camera Lite, not through OpenCV properties.
    """

    def __init__(self, url=None, *, username=None, password=None, expected_fps=None,
                 io_timeout=5.0, reconnect_delay=0.5, max_frame_age=0.5,
                 report_interval=5.0, max_frame_bytes=8 * 1024 * 1024, auth="auto"):
        self._url = url if url is not None else os.environ.get("IPHONE_CAMERA_URL", DEFAULT_URL)
        parts = urlsplit(self._url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("Camera URL must use HTTP or HTTPS")
        if parts.username is not None or parts.password is not None:
            raise ValueError("Use username/password arguments or environment variables, not URL credentials")
        username = username if username is not None else os.environ.get("IPHONE_CAMERA_USERNAME")
        password = password if password is not None else os.environ.get("IPHONE_CAMERA_PASSWORD")
        if (username is None) != (password is None):
            raise ValueError("Both camera username and password must be supplied")
        if auth not in ("auto", "basic", "digest"):
            raise ValueError("auth must be auto, basic, or digest")
        if auth != "auto" and username is None:
            raise ValueError("The selected authentication mode needs a username and password")
        self._basic_authorization = None
        if auth == "basic":
            if ":" in username:
                raise ValueError("A Basic-auth username cannot contain ':'")
            token = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
            self._basic_authorization = "Basic " + token
        for name, value in (("io_timeout", io_timeout), ("reconnect_delay", reconnect_delay),
                            ("max_frame_age", max_frame_age), ("report_interval", report_interval)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if expected_fps is not None and (not math.isfinite(expected_fps) or expected_fps <= 0):
            raise ValueError("expected_fps must be finite and positive")
        if not isinstance(max_frame_bytes, int) or max_frame_bytes <= 0:
            raise ValueError("max_frame_bytes must be a positive integer")
        self.expected_fps = expected_fps
        self.io_timeout = io_timeout
        self.reconnect_delay = reconnect_delay
        self.max_frame_age = max_frame_age
        self.report_interval = report_interval
        self.max_frame_bytes = max_frame_bytes
        # iproxy is local: never route this request through HTTP_PROXY.
        handlers = [ProxyHandler({}), _NoRedirect()]
        if username is not None:
            manager = HTTPPasswordMgrWithDefaultRealm()
            manager.add_password(None, self._url, username, password)
            if auth in ("auto", "digest"):
                handlers.append(HTTPDigestAuthHandler(manager))
            if auth in ("auto", "basic"):
                handlers.append(HTTPBasicAuthHandler(manager))
        self._opener = build_opener(*handlers)
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._threads = ()
        self._started = False
        self._connected = False
        self._generation = 0
        self._pending = None
        self._latest = None
        self._sequence = 0
        self._received = self._decoded = self._dropped = self._stale = self._decode_errors = 0
        self._reconnects = 0
        self._last_error = None
        self._last_error_detail = None
        self._stage = "not started"
        self._http_status = None
        self._content_type = None
        self._bytes_received = self._connection_bytes = 0
        self._parser_state = None
        self._receive_fps = self._decode_ms = 0.0
        self._last_warning = {}

    def start(self):
        with self._condition:
            if self._stop.is_set():
                raise RuntimeError("A stopped camera cannot be restarted; create a new instance")
            if self._started:
                return self
            self._started = True
            self._threads = (
                threading.Thread(target=self._receive, name="iphone-http", daemon=True),
                threading.Thread(target=self._decode, name="iphone-decode", daemon=True),
            )
            for worker in self._threads:
                worker.start()
        return self

    def close(self):
        self._stop.set()
        with self._condition:
            self._pending = self._latest = None
            self._condition.notify_all()
        # The receiver owns/closes HTTPResponse. Cross-thread close() can block
        # on its buffered-reader lock. Finite socket timeouts let it exit itself.
        deadline = time.monotonic() + self.io_timeout + 1.0
        for worker in self._threads:
            worker.join(max(0.0, deadline - time.monotonic()))
        if any(worker.is_alive() for worker in self._threads):
            LOG.error("Camera worker did not stop within the I/O timeout")

    release = close

    def __enter__(self):
        return self.start()

    def __exit__(self, *_args):
        self.close()

    def latest(self, *, after_sequence=0, timeout=0.0):
        """Return a fresh CameraFrame copy, or None; waits use a monotonic deadline."""
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout must be finite and nonnegative")
        deadline = time.monotonic() + timeout
        with self._condition:
            if not self._started:
                raise RuntimeError("Call start() or use the camera as a context manager")
            while not self._stop.is_set():
                sample = self._latest
                if (sample is not None and sample.sequence > after_sequence
                        and time.monotonic() - sample.received_at <= self.max_frame_age):
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)
            else:
                return None
        # Large image copies must not hold the lock needed by the receiver.
        return CameraFrame(sample.image.copy(), sample.sequence, sample.received_at, sample.decoded_at)

    def read(self, *, timeout=0.0):
        sample = self.latest(timeout=timeout)
        return (False, None) if sample is None else (True, sample.image)

    def stats(self):
        """Thread-safe counters; latest_age_s excludes all upstream transport delay."""
        with self._condition:
            return {
                "connected": self._connected,
                "received": self._received, "decoded": self._decoded,
                "dropped_before_decode": self._dropped, "stale_dropped": self._stale,
                "decode_errors": self._decode_errors, "reconnects": self._reconnects,
                "receive_fps": self._receive_fps, "decode_ms": self._decode_ms,
                "latest_age_s": (None if self._latest is None else
                                 time.monotonic() - self._latest.received_at),
                "last_error": self._last_error,
                "last_error_detail": self._last_error_detail,
                "stage": self._stage, "http_status": self._http_status,
                "content_type": self._content_type, "parser_state": self._parser_state,
                "bytes_received": self._bytes_received, "connection_bytes": self._connection_bytes,
                "workers_alive": tuple(worker.is_alive() for worker in self._threads),
            }

    def _warn(self, key, message, *args):
        # Only the receiver/decoder that owns a key writes that key.
        now = time.monotonic()
        if now - self._last_warning.get(key, -math.inf) >= self.report_interval:
            self._last_warning[key] = now
            LOG.warning(message, *args)

    def _receive(self):
        while not self._stop.is_set():
            parser = None
            try:
                with self._condition:
                    self._stage = "opening HTTP connection / waiting for response headers"
                    self._http_status = self._content_type = self._parser_state = None
                    self._connection_bytes = 0
                request = Request(self._url, headers={
                    "Accept": "multipart/x-mixed-replace", "Cache-Control": "no-cache",
                    "Pragma": "no-cache", "Accept-Encoding": "identity",
                })
                if self._basic_authorization is not None:
                    request.add_unredirected_header("Authorization", self._basic_authorization)
                with self._opener.open(request, timeout=self.io_timeout) as response:
                    content_type = response.headers.get("Content-Type", "")
                    mime = Message()
                    mime["content-type"] = content_type
                    with self._condition:
                        self._http_status = response.status
                        self._content_type = mime.get_content_type()
                        self._stage = "checking MJPEG response format"
                    LOG.info("Camera HTTP %s, Content-Type %s; starting MJPEG receive", response.status,
                             mime.get_content_type())
                    parser = _MultipartJPEG(content_type, self.max_frame_bytes)
                    with self._condition:
                        self._connected = True
                        generation = self._generation
                    interval_start = last_frame = time.monotonic()
                    interval_frames = 0
                    while not self._stop.is_set():
                        with self._condition:
                            self._stage = "reading MJPEG body"
                            self._parser_state = parser.state
                        # read(n) can wait to fill n bytes. read1(n) performs at
                        # most one underlying read and returns available data.
                        chunk = response.read1(64 * 1024)
                        if not chunk:
                            raise EOFError("Camera disconnected")
                        with self._condition:
                            self._bytes_received += len(chunk)
                            self._connection_bytes += len(chunk)
                            self._stage = "parsing MJPEG body"
                        for jpeg in parser.feed(chunk):
                            last_frame = time.monotonic()
                            interval_frames += 1
                            with self._condition:
                                self._received += 1
                                self._sequence += 1
                                if self._pending is not None:
                                    self._dropped += 1
                                self._pending = (jpeg, self._sequence, last_frame, generation)
                                self._condition.notify_all()
                        with self._condition:
                            self._parser_state = parser.state
                        now = time.monotonic()
                        if now - last_frame > self.io_timeout:
                            raise TimeoutError("No complete MJPEG frame within I/O timeout")
                        elapsed = now - interval_start
                        if elapsed >= self.report_interval:
                            rate = interval_frames / elapsed
                            with self._condition:
                                self._receive_fps = rate
                            if self.expected_fps is not None and rate < self.expected_fps * 0.95:
                                self._warn("receive", "Capture receives %.1f FPS, below expected %.1f; "
                                           "capture/transport may not keep up. Upstream backlog is "
                                           "unknown; check the app/iproxy and lower FPS/resolution/quality.",
                                           rate, self.expected_fps)
                            LOG.info("Camera stats: %s", self.stats())
                            interval_start, interval_frames = now, 0
            except (OSError, EOFError, HTTPException, ValueError) as error:
                # Exception messages/URLs can contain credentials or tokens.
                reason = _connection_failure(error)
                if isinstance(error, HTTPError):
                    with self._condition:
                        self._http_status = error.code
                    error.close()
                with self._condition:
                    self._last_error = reason
                    if parser is not None:
                        self._parser_state = parser.state
                    detail = (f"{reason}; stage={self._stage}; HTTP={self._http_status}; "
                              f"body_bytes={self._connection_bytes}; parser={self._parser_state}")
                    self._last_error_detail = detail
                if not self._stop.is_set():
                    if reason == "HTTP 401":
                        self._warn("connection", "Camera returned HTTP 401: authentication failed. "
                                   "Check the username and password in the iPhone app's server settings; "
                                   "use --username NAME --ask-password to override environment credentials. "
                                   "If those credentials work in a browser, try --auth basic.")
                    else:
                        self._warn("connection", "Camera stream unavailable (%s); reconnecting", detail)
            finally:
                with self._condition:
                    self._connected = False
                    self._generation += 1
                    self._pending = self._latest = None
                    self._condition.notify_all()
            if not self._stop.wait(self.reconnect_delay):
                with self._condition:
                    self._reconnects += 1

    def _decode(self):
        previous_dropped = 0
        while not self._stop.is_set():
            with self._condition:
                self._condition.wait_for(lambda: self._pending is not None or self._stop.is_set())
                if self._stop.is_set():
                    return
                jpeg, sequence, received_at, generation = self._pending
                self._pending = None
            started = time.monotonic()
            if started - received_at > self.max_frame_age:
                with self._condition:
                    self._stale += 1
                self._warn("stale", "Capture/decode worker cannot keep up: dropping stale JPEGs")
                continue
            try:
                image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            except cv2.error:
                image = None
            finished = time.monotonic()
            duration = finished - started
            with self._condition:
                self._decode_ms = duration * 1000
                if image is None:
                    self._decode_errors += 1
                elif not self._stop.is_set() and generation == self._generation:
                    if finished - received_at <= self.max_frame_age:
                        self._latest = CameraFrame(image, sequence, received_at, finished)
                        self._decoded += 1
                        self._last_error = None
                        self._last_error_detail = None
                        self._condition.notify_all()
                    else:
                        self._stale += 1
                rate = self.expected_fps or self._receive_fps
                dropped = self._dropped > previous_dropped
                previous_dropped = self._dropped
            if image is None:
                self._warn("jpeg", "OpenCV could not decode a JPEG; dropping it")
            if (rate > 0 and duration * rate >= 1) or dropped or duration > self.max_frame_age:
                self._warn("decode", "Decode worker cannot keep up (%.1f ms/frame, %.1f FPS input); "
                           "keeping only the newest JPEG. Lower app FPS/resolution/quality.",
                           duration * 1000, rate)


def _configure_preview_fonts():
    """Some OpenCV wheels point Qt at a fonts directory they do not ship."""
    if os.path.isdir(os.environ.get("QT_QPA_FONTDIR", "")):
        return
    for directory in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype",
                      "/usr/share/fonts"):
        if os.path.isdir(directory):
            os.environ["QT_QPA_FONTDIR"] = directory
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", help="Stream URL without credentials (or IPHONE_CAMERA_URL)")
    parser.add_argument("--fps", type=float, help="Actual FPS configured in IP Camera Lite, for diagnostics")
    parser.add_argument("--username", help="Username from the iPhone app's server settings; overrides the environment")
    parser.add_argument("--ask-password", action="store_true", help="Prompt for a fresh password, ignoring the environment")
    parser.add_argument("--auth", choices=("auto", "basic", "digest"), default="auto",
                        help="auto negotiates; basic sends credentials immediately (default: auto)")
    parser.add_argument("--startup-timeout", type=float, default=15.0,
                        help="Seconds to wait for the first decoded frame (default: 15)")
    parser.add_argument("--io-timeout", type=float, default=5.0,
                        help="HTTP/socket timeout in seconds (default: 5)")
    parser.add_argument("--native-size", action="store_true",
                        help="Show the preview at native image size; large frames may exceed the screen")
    args = parser.parse_args()
    if not math.isfinite(args.startup_timeout) or args.startup_timeout <= 0:
        parser.error("--startup-timeout must be finite and positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    window_open = False
    try:
        username = args.username if args.username is not None else os.environ.get("IPHONE_CAMERA_USERNAME")
        if username is None:
            username = input("Camera username (blank for no authentication): ") or None
        password = (None if args.ask_password or args.username is not None else
                    os.environ.get("IPHONE_CAMERA_PASSWORD"))
        if username is not None and password is None:
            password = getpass(f"Camera password for {username!r}: ")
        if username is None:
            password = None
        with IPhoneCamera(args.url, username=username, password=password, expected_fps=args.fps,
                          auth=args.auth, io_timeout=args.io_timeout) as camera:
            sequence = 0
            deadline = time.monotonic() + args.startup_timeout
            last_status = 0.0
            preview_size = None
            LOG.info("Waiting for the first camera frame (authentication: %s)", args.auth)
            while True:
                sample = camera.latest(after_sequence=sequence, timeout=0.02)
                stats = camera.stats()
                if stats["last_error"] == "HTTP 401":
                    raise PermissionError(
                        "HTTP 401: the camera did not accept authentication. Check the exact username/password "
                        "in the iPhone app's server settings, then rerun with --username NAME --ask-password. "
                        "If the same credentials work in a browser, retry with --auth basic.")
                if not window_open:
                    if sample is None:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"No decoded frame within {args.startup_timeout:g}s "
                                f"(last error: {stats['last_error_detail'] or 'none'}; "
                                f"current stage: {stats['stage']}; HTTP: {stats['http_status']}; "
                                f"body bytes: {stats['bytes_received']}; "
                                f"JPEGs received: {stats['received']}; decode errors: {stats['decode_errors']}). "
                                "Check iproxy, the iPhone server, and the stream URL.")
                        continue
                    _configure_preview_fonts()
                    cv2.namedWindow("iPhone camera", cv2.WINDOW_AUTOSIZE if args.native_size else cv2.WINDOW_NORMAL)
                    window_open = True
                if sample is not None:
                    sequence = sample.sequence
                    height, width = sample.image.shape[:2]
                    if preview_size != (width, height):
                        preview_size = (width, height)
                        LOG.info("Stream resolution: %dx%d (full decoded frame)", width, height)
                        cv2.setWindowTitle("iPhone camera", f"iPhone camera | {width}x{height}")
                    cv2.imshow("iPhone camera", sample.image)
                elif ((not stats["connected"] or stats["latest_age_s"] is None
                       or stats["latest_age_s"] > camera.max_frame_age)
                      and time.monotonic() - last_status >= 0.2):
                    status = np.zeros((120, 720, 3), dtype=np.uint8)
                    cv2.putText(status, "Waiting for camera frames / reconnecting...", (16, 45),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(status, stats["last_error"] or "No fresh decoded frame", (16, 85),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.imshow("iPhone camera", status)
                    last_status = time.monotonic()
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                if cv2.getWindowProperty("iPhone camera", cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    finally:
        if window_open:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
