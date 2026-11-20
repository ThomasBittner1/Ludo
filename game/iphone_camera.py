"""GuardianEyeWebCamera MJPEG stream over Wi-Fi.

Run: python iphone_camera.py
"""

import base64
import dataclasses
import http.client
import logging
import math
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import cv2
import numpy

LOG = logging.getLogger(__name__)
DEFAULT_URL = "http://192.168.178.103:8080/mjpeg"
CAMERA_USERNAME = "tbittner"
CAMERA_PASSWORD = "eben55555"
AUTH_MODE = "basic"
EXPECTED_FPS = None
IO_TIMEOUT = 5.0
RECONNECT_DELAY = 0.5
MAX_FRAME_AGE = 0.5
REPORT_INTERVAL = 5.0
MAX_FRAME_BYTES = 8 * 1024 * 1024
STARTUP_TIMEOUT = 15.0
WINDOW_NAME = "GuardianEyeWebCamera"


@dataclasses.dataclass(frozen=True)
class CameraFrame:
    image: numpy.ndarray
    sequence: int
    received_at: float
    decoded_at: float


def approximate_camera_model(image_size):
    """Build a pinhole camera model from frame dimensions, with zero lens distortion."""
    width, height = image_size
    focal_length = float(max(image_size))
    matrix = numpy.array([[focal_length, 0, (width - 1) / 2],
                          [0, focal_length, (height - 1) / 2],
                          [0, 0, 1]], dtype=numpy.float64)
    return matrix, numpy.zeros(5)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class _MJPEGError(ValueError):
    pass


def _connection_failure(error):
    if isinstance(error, urllib.error.HTTPError):
        return f"HTTP {error.code}"
    if isinstance(error, urllib.error.URLError):
        error = error.reason
    if isinstance(error, ConnectionRefusedError):
        return "Connection refused: check GuardianEyeWebCamera and the Wi-Fi connection"
    if isinstance(error, ConnectionResetError):
        return "Connection reset: check GuardianEyeWebCamera and the Wi-Fi connection"
    if isinstance(error, _MJPEGError):
        return str(error)
    return type(error).__name__ if isinstance(error, BaseException) else "Connection failed"


class _MultipartJPEG:
    def __init__(self, content_type, max_frame_bytes):
        if content_type.split(";", 1)[0].strip().lower() != "multipart/x-mixed-replace":
            raise _MJPEGError("Expected multipart/x-mixed-replace")
        self.limit = max_frame_bytes
        self.buffer = bytearray()
        self.boundary = None
        self.state = "boundary"
        self.length = None
        self.header_bytes = 0

    def feed(self, chunk):
        self.buffer.extend(chunk)
        while True:
            if self.state in ("boundary", "headers"):
                end = self.buffer.find(b"\n")
                limit = 2048 if self.state == "boundary" else 16384 - self.header_bytes
                if (len(self.buffer) if end < 0 else end + 1) > limit:
                    raise _MJPEGError("MJPEG boundary or headers too large")
                if end < 0:
                    return
                line = bytes(self.buffer[:end]).rstrip(b"\r")
                del self.buffer[:end + 1]
                if self.state == "boundary":
                    if not line:
                        continue
                    if self.boundary is None:
                        if not line.startswith(b"--"):
                            continue
                        self.boundary = line.rstrip(b" \t")  # Trust the wire, not the advertised boundary.
                    elif line == self.boundary + b"--":
                        raise EOFError("Stream ended")
                    elif line.rstrip(b" \t") != self.boundary:
                        raise _MJPEGError("Invalid MJPEG boundary")
                    self.state, self.length, self.header_bytes = "headers", None, 0
                elif line:
                    self.header_bytes += end + 1
                    key, separator, value = line.partition(b":")
                    if not separator:
                        raise _MJPEGError("Invalid MJPEG header")
                    if key.strip().lower() == b"content-length":
                        try:
                            self.length = int(value)
                        except ValueError:
                            raise _MJPEGError("Invalid JPEG length") from None
                        if not 0 < self.length <= self.limit:
                            raise _MJPEGError("JPEG exceeds size limit")
                else:
                    self.state = "body"
                continue
            end = self.length if self.length is not None else self.buffer.find(b"\n" + self.boundary)
            if end < 0 or len(self.buffer) < end:
                if len(self.buffer) > self.limit + len(self.boundary) + 2:
                    raise _MJPEGError("JPEG exceeds size limit")
                return
            size = end - int(self.length is None and end > 0 and self.buffer[end - 1] == 13)
            if size > self.limit:
                raise _MJPEGError("JPEG exceeds size limit")
            jpeg = bytes(self.buffer[:size])
            del self.buffer[:end]
            self.state = "boundary"
            yield jpeg


class IPhoneCamera:
    """Access GuardianEyeWebCamera using the existing camera interface.

    Example:
        with IPhoneCamera() as camera:
            ok, image = camera.read(timeout=1)
    """

    def __init__(self, url=None, *, username=None, password=None, expected_fps=EXPECTED_FPS,
                 io_timeout=IO_TIMEOUT, reconnect_delay=RECONNECT_DELAY, max_frame_age=MAX_FRAME_AGE,
                 report_interval=REPORT_INTERVAL, max_frame_bytes=MAX_FRAME_BYTES,
                 auth=AUTH_MODE):
        self._url = url if url is not None else DEFAULT_URL
        address = urllib.parse.urlsplit(self._url)
        if address.scheme not in ("http", "https") or not address.hostname or address.username is not None:
            raise ValueError("Use an HTTP(S) URL without credentials")
        username = username if username is not None else CAMERA_USERNAME
        password = password if password is not None else CAMERA_PASSWORD
        if (username is None) != (password is None):
            raise ValueError("Supply both camera username and password")
        if auth not in ("auto", "basic", "digest") or (auth != "auto" and username is None):
            raise ValueError("Invalid authentication mode or missing credentials")
        for value in (io_timeout, reconnect_delay, max_frame_age, report_interval,
                      1 if expected_fps is None else expected_fps, max_frame_bytes):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Timeouts, FPS and frame size must be positive and finite")
        self.expected_fps, self.io_timeout = expected_fps, io_timeout
        self.reconnect_delay, self.max_frame_age = reconnect_delay, max_frame_age
        self.report_interval, self.max_frame_bytes = report_interval, max_frame_bytes
        self._authorization = None
        handlers = [urllib.request.ProxyHandler({}), _NoRedirect()]
        if username is not None:
            manager = urllib.request.HTTPPasswordMgrWithDefaultRealm()
            manager.add_password(None, self._url, username, password)
            if auth in ("auto", "digest"):
                handlers.append(urllib.request.HTTPDigestAuthHandler(manager))
            if auth in ("auto", "basic"):
                handlers.append(urllib.request.HTTPBasicAuthHandler(manager))
            if auth == "basic":
                if ":" in username:
                    raise ValueError("A Basic-auth username cannot contain ':'")
                self._authorization = "Basic " + base64.b64encode(f"{username}:{password}".encode()).decode()
        self._opener = urllib.request.build_opener(*handlers)
        self._condition, self._stop = threading.Condition(), threading.Event()
        self._threads, self._pending, self._latest = (), None, None
        self._generation, self._sequence, self._warnings = 0, 0, {}
        self._status = dict(connected=False, received=0, decoded=0, dropped_before_decode=0,
                            stale_dropped=0, decode_errors=0, reconnects=0,
                            receive_fps=0.0, decode_ms=0.0, last_error=None)

    def start(self):
        if self._stop.is_set():
            raise RuntimeError("Create a new camera after close()")
        if not self._threads:
            self._threads = tuple(threading.Thread(target=target, daemon=True)
                                  for target in (self._receive, self._decode))
            for worker in self._threads:
                worker.start()
        return self

    def close(self):
        self._stop.set()
        with self._condition:
            self._pending = self._latest = None
            self._condition.notify_all()
        deadline = time.monotonic() + self.io_timeout + 1
        for worker in self._threads:
            worker.join(max(0, deadline - time.monotonic()))
        if any(worker.is_alive() for worker in self._threads):
            LOG.error("Camera worker did not stop within the I/O timeout")

    release = close
    __enter__ = start

    def __exit__(self, *args):
        self.close()

    def latest(self, *, after_sequence=0, timeout=0.0):
        if not self._threads:
            raise RuntimeError("Call start() or use 'with IPhoneCamera(...)'")
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout must be finite and nonnegative")
        deadline = time.monotonic() + timeout
        with self._condition:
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
        return CameraFrame(sample.image.copy(), sample.sequence, sample.received_at, sample.decoded_at)

    def read(self, *, timeout=0.0):
        sample = self.latest(timeout=timeout)
        return (False, None) if sample is None else (True, sample.image)

    def frames(self):
        """Yield fresh preview frames, waiting through reconnects until Q/Esc."""
        if not math.isfinite(STARTUP_TIMEOUT) or STARTUP_TIMEOUT <= 0:
            raise ValueError("STARTUP_TIMEOUT must be positive and finite")
        _configure_preview_fonts()
        self.start()
        sequence = 0
        deadline = time.monotonic() + STARTUP_TIMEOUT
        while not self._stop.is_set():
            sample = self.latest(after_sequence=sequence, timeout=0.05)
            if sample is not None:
                sequence = sample.sequence
                yield sample.image
                continue
            error = self.stats()["last_error"]
            if error == "HTTP 401":
                raise RuntimeError("HTTP 401: check CAMERA_USERNAME and CAMERA_PASSWORD in iphone_camera.py")
            if sequence == 0 and time.monotonic() >= deadline:
                raise RuntimeError(f"No GuardianEyeWebCamera frame: {error or 'stream stalled'}")
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                return

    def stats(self):
        with self._condition:
            return dict(self._status, workers_alive=tuple(t.is_alive() for t in self._threads),
                        latest_age_s=None if self._latest is None else time.monotonic() - self._latest.received_at)

    def _warn(self, key, message, *args):
        now = time.monotonic()
        if now - self._warnings.get(key, -math.inf) >= self.report_interval:
            self._warnings[key] = now
            LOG.warning(message, *args)

    def _receive(self):
        while not self._stop.is_set():
            try:
                request = urllib.request.Request(self._url, headers={"Cache-Control": "no-cache", "Accept-Encoding": "identity"})
                if self._authorization:
                    request.add_unredirected_header("Authorization", self._authorization)
                with self._opener.open(request, timeout=self.io_timeout) as response:
                    parser = _MultipartJPEG(response.headers.get("Content-Type", ""), self.max_frame_bytes)
                    with self._condition:
                        self._status["connected"] = True
                        generation = self._generation
                    started = last_frame = time.monotonic()
                    frames = 0
                    while not self._stop.is_set():
                        chunk = response.read1(65536)  # Avoid waiting to fill a large read buffer.
                        if not chunk:
                            raise EOFError()
                        for jpeg in parser.feed(chunk):
                            last_frame = time.monotonic()
                            frames += 1
                            with self._condition:
                                self._sequence += 1
                                self._status["received"] += 1
                                self._status["dropped_before_decode"] += self._pending is not None
                                self._pending = (jpeg, self._sequence, last_frame, generation)
                                self._condition.notify_all()
                        now = time.monotonic()
                        if now - last_frame > self.io_timeout:
                            raise TimeoutError()
                        if now - started >= self.report_interval:
                            rate = frames / (now - started)
                            with self._condition:
                                self._status["receive_fps"] = rate
                            if self.expected_fps and rate < self.expected_fps * 0.95:
                                self._warn("capture", "Capture receives %.1f FPS, below expected %.1f", rate, self.expected_fps)
                            started, frames = now, 0
            except (OSError, EOFError, http.client.HTTPException, ValueError) as error:
                reason = _connection_failure(error)
                if isinstance(error, urllib.error.HTTPError):
                    error.close()
                with self._condition:
                    self._status["last_error"] = reason
                if not self._stop.is_set():
                    self._warn("connection", "%s; reconnecting", reason)
            finally:
                with self._condition:
                    self._generation += 1
                    self._pending = self._latest = None
                    self._status["connected"] = False
                    self._condition.notify_all()
            if not self._stop.wait(self.reconnect_delay):
                with self._condition:
                    self._status["reconnects"] += 1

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
            image = None
            try:
                if started - received_at <= self.max_frame_age:
                    image = cv2.imdecode(numpy.frombuffer(jpeg, numpy.uint8), cv2.IMREAD_COLOR)
            except cv2.error:
                pass
            finished = time.monotonic()
            duration = finished - started
            stale = finished - received_at > self.max_frame_age
            with self._condition:
                self._status["decode_ms"] = duration * 1000
                if stale:
                    self._status["stale_dropped"] += 1
                elif image is None:
                    self._status["decode_errors"] += 1
                elif generation == self._generation and not self._stop.is_set():
                    self._latest = CameraFrame(image, sequence, received_at, finished)
                    self._status.update(decoded=self._status["decoded"] + 1, last_error=None)
                    self._condition.notify_all()
                dropped = self._status["dropped_before_decode"]
                rate = self.expected_fps or self._status["receive_fps"]
            if stale or dropped > previous_dropped or (rate and duration * rate >= 1):
                self._warn("decode", "Decode cannot keep up (%.1f ms/frame); dropping older JPEGs", duration * 1000)
            previous_dropped = dropped


def _configure_preview_fonts():
    if not os.path.isdir(os.environ.get("QT_QPA_FONTDIR", "")) and os.path.isdir("/usr/share/fonts/truetype/dejavu"):
        os.environ["QT_QPA_FONTDIR"] = "/usr/share/fonts/truetype/dejavu"


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    window_open = False
    try:
        with IPhoneCamera() as camera:
            size = None
            for frame in camera.frames():
                if not window_open:
                    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
                    window_open = True
                height, width = frame.shape[:2]
                if size != (width, height):
                    size = width, height
                    LOG.info("Stream resolution: %dx%d", width, height)
                    cv2.setWindowTitle(WINDOW_NAME, f"{WINDOW_NAME} | {width}x{height}")
                cv2.imshow(WINDOW_NAME, frame)
                if (cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27)
                        or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1):
                    break
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError) as error:
        LOG.error("%s", error)
        raise SystemExit(1)
    finally:
        if window_open:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
