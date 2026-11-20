"""Show the iPhone camera feed with detected ArUco markers.

Run: python game/dice.py
"""

import logging
import pathlib
import sys
import time

import cv2
from PyQt5 import QtCore
from PyQt5 import QtWidgets

import iphone_camera
import preview_dialog


DICE_JSON = pathlib.Path(__file__).resolve().parent / "_dice.json"
ARUCO_DICTIONARY = cv2.aruco.DICT_4X4_50


def draw_markers(preview, corners, ids):
    cv2.aruco.drawDetectedMarkers(preview, corners, ids)
    height, width = preview.shape[:2]
    for marker in corners:
        points = marker.reshape(4, 2)
        center = points.mean(axis=0)
        for corner_id, point in enumerate(points):
            x, y = (int(round(value)) for value in point)
            cv2.circle(preview, (x, y), 4, (0, 255, 255), -1, cv2.LINE_AA)
            label = str(corner_id)
            (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            label_x = x - text_width - 10 if point[0] < center[0] else x + 10
            label_y = y - 10 if point[1] < center[1] else y + text_height + 10
            position = (max(3, min(label_x, width - text_width - 4)),
                        max(text_height + 3, min(label_y, height - baseline - 4)))
            cv2.putText(preview, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(preview, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 255), 1, cv2.LINE_AA)


class DiceWindow(preview_dialog.PreviewWindow):
    def __init__(self, source):
        super().__init__("Dice", DICE_JSON)
        self.source = source
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICTIONARY))
        self.sequence = 0
        self.startup_deadline = time.monotonic() + iphone_camera.STARTUP_TIMEOUT
        controls = QtWidgets.QLabel("Space: pause/resume | Ctrl+ / Ctrl-: zoom | Q / Esc: quit")
        controls.setWordWrap(True)
        controls.setMargin(8)
        self.controls_layout.addWidget(controls)
        self.statusBar().showMessage("Waiting for iPhone camera…")
        self.pause_changed.connect(self.on_pause_changed)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self.tick)
        self.timer.start()

    def on_pause_changed(self, paused):
        if not paused:
            self.startup_deadline = time.monotonic() + iphone_camera.STARTUP_TIMEOUT

    def tick(self):
        if self.paused:
            return
        try:
            sample = self.source.latest(after_sequence=self.sequence)
            if sample is None:
                error = self.source.stats()["last_error"]
                if error == "HTTP 401":
                    raise RuntimeError("HTTP 401: check credentials in iphone_camera.py")
                if self.sequence == 0 and time.monotonic() >= self.startup_deadline:
                    raise RuntimeError(f"No GuardianEyeWebCamera frame: {error or 'stream stalled'}")
                if error:
                    self.statusBar().showMessage(f"Waiting for camera: {error}")
                return
            self.sequence = sample.sequence
            gray = cv2.cvtColor(sample.image, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = self.detector.detectMarkers(gray)
            preview = sample.image.copy()
            if ids is not None:
                draw_markers(preview, corners, ids)
            self.show_frame(preview)
            self.statusBar().showMessage(f"Live | ArUco markers: {0 if ids is None else len(ids)}")
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            logging.error("%s", error)
            self.timer.stop()
            self.statusBar().showMessage(str(error))

    def closeEvent(self, event):
        self.timer.stop()
        super().closeEvent(event)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app = preview_dialog.create_application()
    with iphone_camera.IPhoneCamera() as camera:
        window = DiceWindow(camera)
        window.show()
        return app.exec_()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        logging.error("%s", error)
        sys.exit(1)
