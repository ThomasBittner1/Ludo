"""Map saved board geometry onto an original, unmirrored camera frame."""

import cv2
import numpy

import board_config


def project_points(positions, pose, camera_matrix, distortion):
    """Project world XYZ through the shared pose, rejecting points behind the camera."""
    if pose is None:
        return None
    positions = numpy.asarray(positions, dtype=numpy.float64).reshape(-1, 3)
    rotation, translation, _error = pose
    matrix, _ = cv2.Rodrigues(rotation)
    if numpy.any((positions @ matrix.T + translation.reshape(1, 3))[:, 2] <= 0):
        return None
    pixels, _ = cv2.projectPoints(positions, rotation, translation, camera_matrix, distortion)
    pixels = pixels.reshape(-1, 2)
    return pixels if numpy.isfinite(pixels).all() and numpy.abs(pixels).max() < 1e8 else None


def draw_pose_overlay(image, base_corners, pose, camera_matrix, distortion, axis_length=0.05):
    """Draw the robot base, RGB axes, and the plane normal's direction toward the camera."""
    rotation, translation, _error = pose
    axes = numpy.array([(0, 0, 0), (axis_length, 0, 0), (0, axis_length, 0),
                        (0, 0, axis_length)], dtype=numpy.float64)
    geometry = numpy.vstack((base_corners, axes))
    rotation_matrix, _ = cv2.Rodrigues(rotation)
    if numpy.any((geometry @ rotation_matrix.T + translation.reshape(1, 3))[:, 2] <= 0):
        return
    points, _ = cv2.projectPoints(geometry, rotation, translation, camera_matrix, distortion)
    if not numpy.isfinite(points).all() or numpy.abs(points).max() > 1e7:
        return
    cv2.polylines(image, [points[:4].reshape(4, 2).round().astype(numpy.int32)],
                  True, (0, 255, 0), 3, cv2.LINE_AA)
    cv2.drawFrameAxes(image, camera_matrix, distortion, rotation, translation, axis_length, 3)
    # Positive means the camera is on the +Z side of the robot's XY plane.
    camera_height = -float(rotation_matrix[:, 2] @ translation.reshape(3))
    if camera_height > 1e-6:
        label, color = "+Z UP (toward camera)", (80, 220, 80)
    elif camera_height < -1e-6:
        label, color = "+Z DOWN (away from camera)", (80, 80, 255)
    else:
        label, color = "+Z EDGE-ON", (0, 220, 255)
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.6
    (width, height), baseline = cv2.getTextSize(label, font, scale, 1)
    endpoint = points[-1].reshape(2)
    x = max(4, min(round(endpoint[0]) + 12, image.shape[1] - width - 5))
    y = max(height + 5, min(round(endpoint[1]) - 12, image.shape[0] - baseline - 5))
    cv2.rectangle(image, (x - 4, y - height - 4), (x + width + 4, y + baseline + 4), (20, 20, 20), -1)
    cv2.putText(image, label, (x, y), font, scale, color, 1, cv2.LINE_AA)


def position_on_plane(center, pose, camera_matrix, distortion, height):
    """Intersect an original-frame pixel ray with a horizontal plane, in world metres."""
    if pose is None:
        return None
    rotation, translation, _error = pose
    rotation_matrix, _ = cv2.Rodrigues(rotation)
    pixel = numpy.asarray(center, dtype=numpy.float64).reshape(1, 1, 2)
    normalized = cv2.undistortPoints(pixel, camera_matrix, distortion).reshape(2)
    camera_origin = -rotation_matrix.T @ numpy.asarray(translation).reshape(3)
    direction = rotation_matrix.T @ numpy.array([*normalized, 1.0])
    if not numpy.isfinite(direction).all() or abs(direction[2]) < 1e-9:
        return None
    distance = (height - camera_origin[2]) / direction[2]
    if not numpy.isfinite(distance) or distance <= 0:
        return None
    position = camera_origin + distance * direction
    if not numpy.isfinite(position).all():
        return None
    position[2] = height
    return position


class BoardMapping:
    def __init__(self, path):
        data = board_config.load(path)
        self.reference_width = data["image_size"][0]
        robot_coordinates = data.get("robot_coordinates")
        if robot_coordinates is None:
            self.field_points = self._unmirror(data["field_points"])
            self.rectangle_points = self._unmirror(data["rectangle_points"])
            markers = data["aruco_markers"]
            marker_points = self._unmirror
        else:
            if not isinstance(robot_coordinates, dict) or robot_coordinates.get("units") != "m":
                raise ValueError("Robot board coordinates must use metres.")
            self.field_points = self._robot_xy(robot_coordinates["field_positions"])
            self.rectangle_points = self._robot_xy(robot_coordinates["rectangle_points"])
            markers = robot_coordinates["aruco_markers"]
            marker_points = self._robot_xy
        if self.rectangle_points.shape != (4, 2) or not cv2.isContourConvex(self.rectangle_points):
            raise ValueError("Board rectangle needs four corners in perimeter order.")
        self.marker_corners = {}
        for marker in markers:
            corners = marker_points(marker["corners"])
            if corners.shape != (4, 2):
                raise ValueError("Each saved ArUco marker needs four corners.")
            self.marker_corners[(marker["dictionary"], marker["id"])] = corners

    @staticmethod
    def _robot_xy(points):
        points = numpy.asarray(points, dtype=numpy.float32)
        if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
                or not numpy.isfinite(points).all()):
            raise ValueError("Robot board coordinates need finite XYZ positions in metres.")
        return points[:, :2].copy()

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
