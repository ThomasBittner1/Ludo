"""Map the mirrored board annotations onto an original, unmirrored camera frame."""

import json
import pathlib

import cv2
import numpy


class BoardMapping:
    def __init__(self, path):
        data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        self.reference_width = data["image_size"][0]
        self.field_points = self._unmirror(data["field_points"])
        self.rectangle_points = self._unmirror(data["rectangle_points"])
        if self.rectangle_points.shape != (4, 2) or not cv2.isContourConvex(self.rectangle_points):
            raise ValueError("Board rectangle needs four corners in perimeter order.")
        self.marker_corners = {}
        for marker in data["aruco_markers"]:
            corners = self._unmirror(marker["corners"])
            if corners.shape != (4, 2):
                raise ValueError("Each saved ArUco marker needs four corners.")
            self.marker_corners[(marker["dictionary"], marker["id"])] = corners

    def _unmirror(self, points):
        points = numpy.asarray(points, dtype=numpy.float32).reshape(-1, 2).copy()
        if not numpy.isfinite(points).all():
            raise ValueError("Board coordinates must be finite.")
        points[:, 0] = self.reference_width - 1 - points[:, 0]
        return points

    def map_to_frame(self, matches):
        """Return (field_points, rectangle_points), or None without a valid live mapping."""
        reference, live = [], []
        for name, marker_id, corners in matches:
            saved = self.marker_corners.get((name, marker_id))
            if saved is not None:
                reference.append(saved)
                live.append(corners.reshape(4, 2))
        if not reference:
            return None
        transform, inliers = cv2.findHomography(
            numpy.concatenate(reference), numpy.concatenate(live), cv2.RANSAC, 3.0)
        if transform is None or not numpy.isfinite(transform).all() or inliers.sum() < 4:
            return None

        points = numpy.vstack((self.field_points, self.rectangle_points))
        # A board crossing the transform's horizon cannot form a finite rectangle.
        depth = points @ transform[2, :2] + transform[2, 2]
        if not (numpy.all(depth > 1e-6) or numpy.all(depth < -1e-6)):
            return None
        mapped = cv2.perspectiveTransform(points.reshape(-1, 1, 2), transform).reshape(-1, 2)
        rectangle = mapped[-4:]
        if (not numpy.isfinite(mapped).all() or numpy.abs(mapped).max() > 1e7
                or not cv2.isContourConvex(rectangle) or cv2.contourArea(rectangle) < 1):
            return None
        return mapped[:-4], rectangle


def mask_rectangle(image, rectangle):
    """Keep only the mapped rectangle, including clipping any overlays at its boundary."""
    mask = numpy.zeros(image.shape[:2], dtype=numpy.uint8)
    if rectangle is not None:
        cv2.fillConvexPoly(mask, numpy.asarray(rectangle).round().astype(numpy.int32), 255)
    return cv2.bitwise_and(image, image, mask=mask)
