"""Interactive Hough-circle candidates for dice pips in the selected rectangle."""

import cv2
import numpy

import canny_preview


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

    def __init__(self):
        self.settings = {"blur": 1, "distance": 8, "edge": 100, "votes": 8,
                         "min_radius": 2, "max_radius": 15}
        self.dirty = True
        self.frame = None
        self.region = None
        self.windows = {self.GRAY_WINDOW: True, self.CIRCLE_WINDOW: True}
        for name in self.windows:
            cv2.namedWindow(name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(name, 600, 500)
        for window, label, key, maximum in (
                (self.GRAY_WINDOW, "Blur radius (0=off)", "blur", 10),
                (self.CIRCLE_WINDOW, "Min center distance (px)", "distance", 100),
                (self.CIRCLE_WINDOW, "Canny high threshold", "edge", 500),
                (self.CIRCLE_WINDOW, "Circle votes (lower=more)", "votes", 100),
                (self.CIRCLE_WINDOW, "Min radius (px)", "min_radius", 100),
                (self.CIRCLE_WINDOW, "Max radius (px)", "max_radius", 100)):
            cv2.createTrackbar(label, window, self.settings[key], maximum,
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
            for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(overlay, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, color, thickness, cv2.LINE_AA)
        for name, image in ((self.GRAY_WINDOW, gray), (self.CIRCLE_WINDOW, overlay)):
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
