"""OpenCV controls and edge previews for a four-corner camera region."""

import cv2
import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets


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
    def __init__(self, title, parent=None, *, show_preview=True):
        super().__init__(parent, QtCore.Qt.Window)
        self.setAttribute(QtCore.Qt.WA_QuitOnClose, False)
        self.setWindowTitle(title)
        self.resize(600, 500)
        layout = QtWidgets.QVBoxLayout(self)
        self.controls = QtWidgets.QFormLayout()
        layout.addLayout(self.controls)
        self.image = _PreviewImage()
        layout.addWidget(self.image, 1)
        if show_preview:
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
        return slider

    def show_image(self, image):
        self.image.show_image(image)


def crop_rectangle(frame, points, reference_size, mask_points=None):
    """Return a masked color crop, its mask, and the frame-to-crop transform."""
    if len(points) != 4:
        return None
    scale = (numpy.asarray(frame.shape[1::-1], dtype=numpy.float32)
             / numpy.asarray(reference_size, dtype=numpy.float32))
    corners = (numpy.asarray(points, dtype=numpy.float32) + 0.5) * scale - 0.5
    if not numpy.isfinite(corners).all() or not cv2.isContourConvex(corners) or cv2.contourArea(corners) < 4:
        return None
    width = round(max(numpy.linalg.norm(corners[1] - corners[0]), numpy.linalg.norm(corners[2] - corners[3]))) + 1
    height = round(max(numpy.linalg.norm(corners[3] - corners[0]), numpy.linalg.norm(corners[2] - corners[1]))) + 1
    if min(width, height) < 2:
        return None
    target = numpy.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=numpy.float32)
    transform = cv2.getPerspectiveTransform(corners, target)
    mask = numpy.full((height, width), 255, dtype=numpy.uint8)
    if mask_points is not None:
        boundary = numpy.asarray(mask_points, dtype=numpy.float32)
        if (boundary.ndim != 2 or boundary.shape[1] != 2 or len(boundary) < 3
                or not numpy.isfinite(boundary).all()):
            return None
        boundary = (boundary + 0.5) * scale - 0.5
        boundary = cv2.perspectiveTransform(boundary.reshape(-1, 1, 2), transform)
        if not numpy.isfinite(boundary).all() or cv2.contourArea(boundary) < 1:
            return None
        mask.fill(0)
        cv2.fillPoly(mask, [boundary.round().astype(numpy.int32)], 255)
        if not mask.any():
            return None
    crop = cv2.warpPerspective(frame, transform, (width, height))
    return cv2.bitwise_and(crop, crop, mask=mask), mask, transform


def detect_edges(crop, low, high, blur_radius, aperture, mask=None):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if mask is not None:
        gray = cv2.bitwise_and(gray, gray, mask=mask)
    if blur_radius:
        kernel = 2 * blur_radius + 1
        gray = cv2.GaussianBlur(gray, (kernel, kernel), 0)
    if mask is not None:
        gray = cv2.bitwise_and(gray, gray, mask=mask)
    low, high = sorted((low, high))
    edges = cv2.Canny(gray, low, high, apertureSize=aperture, L2gradient=True)
    if mask is not None:
        edges = cv2.bitwise_and(edges, edges, mask=mask)
    return gray, edges


class CannyPreview:
    GRAY_WINDOW = "Dice - rectangle grayscale"
    EDGE_WINDOW = "Dice - Canny edges"

    def __init__(self, parent=None, *, show_preview=True):
        self.show_preview = show_preview
        self.settings = {"low": 50, "high": 150, "blur": 1, "aperture": 0}
        self.sliders = {}
        self.dirty = True
        self.frame = None
        self.region = None
        self.gray = None
        self.edges = None
        self.windows = {name: _PreviewWindow(name, parent, show_preview=show_preview)
                        for name in (self.GRAY_WINDOW, self.EDGE_WINDOW)}
        for window, label, key, maximum in (
                (self.GRAY_WINDOW, "Blur radius (0=off)", "blur", 10),
                (self.EDGE_WINDOW, "Low threshold", "low", 500),
                (self.EDGE_WINDOW, "High threshold", "high", 500),
                (self.EDGE_WINDOW, "Sobel: 0=3, 1=5, 2=7", "aperture", 2)):
            self.sliders[key] = self.windows[window].add_slider(
                label, self.settings[key], maximum,
                lambda value, key=key: self.set_setting(key, value))

    def set_setting(self, key, value):
        self.settings[key] = value
        self.dirty = True

    def update(self, frame, points, reference_size, mask_points=None):
        region = (tuple(tuple(point) for point in points), tuple(reference_size),
                  None if mask_points is None else tuple(tuple(point) for point in mask_points))
        if frame is self.frame and region == self.region and not self.dirty:
            return False
        self.frame, self.region, self.dirty = frame, region, False
        region_crop = None if frame is None else crop_rectangle(frame, points, reference_size, mask_points)
        if region_crop is None:
            gray = numpy.zeros((200, 500), dtype=numpy.uint8)
            message = "Waiting for camera frame" if frame is None else "D: use four corners in order"
            cv2.putText(gray, message, (15, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 1, cv2.LINE_AA)
            edges = gray
        else:
            crop, mask, _transform = region_crop
            gray, edges = detect_edges(crop, self.settings["low"], self.settings["high"],
                                       self.settings["blur"], 3 + 2 * self.settings["aperture"], mask=mask)
        self.gray, self.edges = gray, edges
        if self.show_preview:
            for name, image in ((self.GRAY_WINDOW, gray), (self.EDGE_WINDOW, edges)):
                self.windows[name].show_image(image)
        return True

    def close(self):
        for window in self.windows.values():
            window.close()
