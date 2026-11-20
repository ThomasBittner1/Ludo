"""OpenCV controls and edge previews for a four-corner camera region."""

import cv2
import numpy


def crop_rectangle(frame, points, reference_size):
    """Rectify the selected quadrilateral, excluding everything outside it."""
    if len(points) != 4:
        return None
    corners = (numpy.asarray(points, dtype=numpy.float32) + 0.5) * (
        numpy.asarray(frame.shape[1::-1], dtype=numpy.float32)
        / numpy.asarray(reference_size, dtype=numpy.float32)) - 0.5
    if not numpy.isfinite(corners).all() or not cv2.isContourConvex(corners) or cv2.contourArea(corners) < 4:
        return None
    width = round(max(numpy.linalg.norm(corners[1] - corners[0]), numpy.linalg.norm(corners[2] - corners[3]))) + 1
    height = round(max(numpy.linalg.norm(corners[3] - corners[0]), numpy.linalg.norm(corners[2] - corners[1]))) + 1
    if min(width, height) < 2:
        return None
    target = numpy.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=numpy.float32)
    transform = cv2.getPerspectiveTransform(corners, target)
    return cv2.warpPerspective(frame, transform, (width, height))


def detect_edges(crop, low, high, blur_radius, aperture):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if blur_radius:
        kernel = 2 * blur_radius + 1
        gray = cv2.GaussianBlur(gray, (kernel, kernel), 0)
    low, high = sorted((low, high))
    return gray, cv2.Canny(gray, low, high, apertureSize=aperture, L2gradient=True)


class CannyPreview:
    GRAY_WINDOW = "Dice - rectangle grayscale"
    EDGE_WINDOW = "Dice - Canny edges"

    def __init__(self):
        self.settings = {"low": 50, "high": 150, "blur": 1, "aperture": 0}
        self.dirty = True
        self.frame = None
        self.region = None
        self.windows = {self.GRAY_WINDOW: True, self.EDGE_WINDOW: True}
        for name in self.windows:
            cv2.namedWindow(name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(name, 600, 500)
        for window, label, key, maximum in (
                (self.GRAY_WINDOW, "Blur radius (0=off)", "blur", 10),
                (self.EDGE_WINDOW, "Low threshold", "low", 500),
                (self.EDGE_WINDOW, "High threshold", "high", 500),
                (self.EDGE_WINDOW, "Sobel: 0=3, 1=5, 2=7", "aperture", 2)):
            cv2.createTrackbar(label, window, self.settings[key], maximum,
                              lambda value, key=key: self.set_setting(key, value))

    def set_setting(self, key, value):
        self.settings[key] = value
        self.dirty = True

    def poll(self):
        return cv2.waitKey(1) & 0xFF

    def update(self, frame, points, reference_size):
        region = (tuple(tuple(point) for point in points), tuple(reference_size))
        if frame is self.frame and region == self.region and not self.dirty:
            return
        self.frame, self.region, self.dirty = frame, region, False
        crop = None if frame is None else crop_rectangle(frame, points, reference_size)
        if crop is None:
            gray = numpy.zeros((200, 500), dtype=numpy.uint8)
            message = "Waiting for camera frame" if frame is None else "D: use four corners in order"
            cv2.putText(gray, message, (15, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 1, cv2.LINE_AA)
            edges = gray
        else:
            gray, edges = detect_edges(crop, self.settings["low"], self.settings["high"],
                                       self.settings["blur"], 3 + 2 * self.settings["aperture"])
        for name, image in ((self.GRAY_WINDOW, gray), (self.EDGE_WINDOW, edges)):
            if self.windows[name]:
                try:
                    self.windows[name] = cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1
                except cv2.error:
                    self.windows[name] = False
                if self.windows[name]:
                    cv2.imshow(name, image)

    def close(self):
        for name, opened in self.windows.items():
            if opened:
                try:
                    cv2.destroyWindow(name)
                except cv2.error:
                    pass
        self.windows = dict.fromkeys(self.windows, False)
