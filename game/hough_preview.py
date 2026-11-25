"""Interactive Hough-circle candidates for dice pips in the selected rectangle."""

import cv2
import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

import canny_preview


class _PreviewImage(QtWidgets.QLabel):
    def __init__(self):
        super().__init__()
        self.source = QtGui.QPixmap()
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setMinimumSize(1, 1)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.setStyleSheet("background: black;")

    def show_image(self, image):
        height, width = image.shape[:2]
        image_format = QtGui.QImage.Format_Grayscale8 if image.ndim == 2 else QtGui.QImage.Format_BGR888
        qimage = QtGui.QImage(image.data, width, height, image.strides[0], image_format)
        self.source = QtGui.QPixmap.fromImage(qimage.copy())
        self.update_pixmap()

    def update_pixmap(self):
        if not self.source.isNull():
            self.setPixmap(self.source.scaled(self.size(), QtCore.Qt.KeepAspectRatio,
                                             QtCore.Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_pixmap()


class _PreviewWindow(QtWidgets.QWidget):
    def __init__(self, title, parent=None):
        super().__init__(parent, QtCore.Qt.Window)
        self.setAttribute(QtCore.Qt.WA_QuitOnClose, False)
        self.setWindowTitle(title)
        self.resize(600, 500)
        layout = QtWidgets.QVBoxLayout(self)
        self.controls = QtWidgets.QFormLayout()
        layout.addLayout(self.controls)
        self.image = _PreviewImage()
        layout.addWidget(self.image, 1)
        self.show()

    def add_slider(self, label, value, maximum, callback):
        row = QtWidgets.QHBoxLayout()
        slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slider.setRange(0, maximum)
        slider.setValue(value)
        number = QtWidgets.QSpinBox()
        number.setRange(0, maximum)
        number.setValue(value)
        slider.valueChanged.connect(number.setValue)
        number.valueChanged.connect(slider.setValue)
        slider.valueChanged.connect(callback)
        row.addWidget(slider, 1)
        row.addWidget(number)
        self.controls.addRow(label, row)

    def show_image(self, image):
        self.image.show_image(image)


def detect_circles(crop, blur, distance, edge, votes, min_radius, max_radius):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if blur:
        kernel = 2 * blur + 1
        gray = cv2.GaussianBlur(gray, (kernel, kernel), 0)
    minimum, maximum = sorted((max(1, min_radius), max(1, max_radius)))
    # Hough uses its own Canny step, so pass grayscale rather than the Canny preview.
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1, minDist=max(1, distance),
        param1=max(1, edge), param2=max(1, votes),
        minRadius=minimum, maxRadius=max(minimum + 1, maximum))
    return gray, numpy.empty((0, 3), dtype=float) if circles is None else circles[0]


class HoughPreview:
    GRAY_WINDOW = "Dice - Hough grayscale"
    CIRCLE_WINDOW = "Dice - Hough circles"

    def __init__(self, parent=None):
        self.settings = {"blur": 1, "distance": 8, "edge": 100, "votes": 8,
                         "min_radius": 2, "max_radius": 15}
        self.dirty = True
        self.frame = None
        self.region = None
        self.windows = {name: _PreviewWindow(name, parent)
                        for name in (self.GRAY_WINDOW, self.CIRCLE_WINDOW)}
        for window, label, key, maximum in (
                (self.GRAY_WINDOW, "Blur radius (0=off)", "blur", 10),
                (self.CIRCLE_WINDOW, "Min center distance (px)", "distance", 100),
                (self.CIRCLE_WINDOW, "Canny high threshold", "edge", 500),
                (self.CIRCLE_WINDOW, "Circle votes (lower=more)", "votes", 100),
                (self.CIRCLE_WINDOW, "Min radius (px)", "min_radius", 100),
                (self.CIRCLE_WINDOW, "Max radius (px)", "max_radius", 100)):
            self.windows[window].add_slider(label, self.settings[key], maximum,
                                            lambda value, key=key: self.set_setting(key, value))

    def set_setting(self, key, value):
        self.settings[key] = value
        self.dirty = True

    def update(self, frame, points, reference_size):
        region = (tuple(tuple(point) for point in points), tuple(reference_size))
        if frame is self.frame and region == self.region and not self.dirty:
            return
        self.frame, self.region, self.dirty = frame, region, False
        crop = None if frame is None else canny_preview.crop_rectangle(frame, points, reference_size)
        if crop is None:
            gray = numpy.zeros((200, 500), dtype=numpy.uint8)
            message = "Waiting for camera frame" if frame is None else "D: use four corners in order"
            cv2.putText(gray, message, (15, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 1, cv2.LINE_AA)
            overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        else:
            gray, circles = detect_circles(crop, **self.settings)
            overlay = crop.copy()
            for index, (x, y, radius) in enumerate(numpy.rint(circles).astype(int), 1):
                cv2.circle(overlay, (x, y), radius, (0, 255, 0), 1, cv2.LINE_AA)
                cv2.circle(overlay, (x, y), 1, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.putText(overlay, str(index), (x + radius + 2, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)
            label = f"Circle candidates: {len(circles)}"
            (width, height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(overlay, (4, 22 - height - 4), (12 + width, 26 + baseline), (0, 0, 0), -1)
            cv2.putText(overlay, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 1, cv2.LINE_AA)
        for name, image in ((self.GRAY_WINDOW, gray), (self.CIRCLE_WINDOW, overlay)):
            self.windows[name].show_image(image)

    def close(self):
        for window in self.windows.values():
            window.close()
