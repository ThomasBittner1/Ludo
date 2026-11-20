"""Show the iPhone camera feed for dice detection.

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
import preview_window


DICE_JSON = pathlib.Path(__file__).resolve().parent / "_dice.json"


class DiceWindow(preview_window.PreviewWindow):
    def __init__(self, source):
        super().__init__("Dice", DICE_JSON)
        self.source = source
        self.sequence = 0
        self.startup_deadline = time.monotonic() + iphone_camera.STARTUP_TIMEOUT
        controls = QtWidgets.QLabel("Ctrl+ / Ctrl-: zoom | Q / Esc: quit")
        controls.setWordWrap(True)
        controls.setMargin(8)
        self.controls_layout.addWidget(controls)
        self.statusBar().showMessage("Waiting for iPhone camera…")
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self.tick)
        self.timer.start()

    def tick(self):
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
            self.show_frame(sample.image)
            self.statusBar().showMessage("Live")
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            logging.error("%s", error)
            self.timer.stop()
            self.statusBar().showMessage(str(error))

    def closeEvent(self, event):
        self.timer.stop()
        super().closeEvent(event)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app = preview_window.create_application()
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
