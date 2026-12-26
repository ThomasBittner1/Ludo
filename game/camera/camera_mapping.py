"""Map board and bowl geometry between world coordinates and unmirrored camera frames."""

import cv2
import numpy

import helpers
from helpers import has_value


def project_points(positions, robot_to_camera_pose, camera_matrix, distortion):
    """Project robot-world XYZ through the robot-to-camera pose, rejecting points behind the camera."""
    if has_value(robot_to_camera_pose):
        positions = numpy.asarray(positions, dtype=numpy.float64).reshape(-1, 3)
        rotation_vector, translation_vector_m, _error = robot_to_camera_pose
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        if not numpy.any((positions @ rotation_matrix.T + translation_vector_m.reshape(1, 3))[:, 2] <= 0):
            projected_pixels, _ = cv2.projectPoints(positions, rotation_vector, translation_vector_m, camera_matrix, distortion)
            projected_pixels = projected_pixels.reshape(-1, 2)
            return projected_pixels if numpy.isfinite(projected_pixels).all() and numpy.abs(projected_pixels).max() < 1e8 else None
        else:  # At least one point lies behind the camera.
            return None
    else:  # There is no robot-to-camera pose for this projection.
        return None


def draw_robot_to_camera_pose_overlay(image, base_corners, robot_to_camera_pose, camera_matrix, distortion, axis_length=0.05):
    """Draw the robot base and RGB axes using the robot-to-camera pose."""
    axes = numpy.array([(0, 0, 0), (axis_length, 0, 0), (0, axis_length, 0),
                        (0, 0, axis_length)], dtype=numpy.float64)
    world_geometry_m = numpy.vstack((base_corners, axes))
    projected_pixels = project_points(world_geometry_m, robot_to_camera_pose, camera_matrix, distortion)
    if has_value(projected_pixels) and (numpy.abs(projected_pixels).max() <= 10000000.0):
        cv2.polylines(image, [projected_pixels[:4].reshape(4, 2).round().astype(numpy.int32)],
                      True, (0, 255, 0), 3, cv2.LINE_AA)
        height_px, width_px = image.shape[:2]
        axis_origin_px = tuple(projected_pixels[4].round().astype(int))
        for axis_endpoint_px, axis_color in zip(projected_pixels[5:], ((0, 0, 255), (0, 255, 0), (255, 0, 0))):
            axis_endpoint_px = tuple(axis_endpoint_px.round().astype(int))
            axis_visible, clipped_origin_px, clipped_endpoint_px = cv2.clipLine(
                (0, 0, width_px, height_px), axis_origin_px, axis_endpoint_px)
            if axis_visible:
                cv2.line(image, clipped_origin_px, clipped_endpoint_px, axis_color, 3, cv2.LINE_AA)


def position_on_plane(center, robot_to_camera_pose, camera_matrix, distortion, height):
    """Use the robot-to-camera pose to intersect a pixel ray with a plane in robot-world metres."""
    if has_value(robot_to_camera_pose):
        rotation_vector, translation_vector_m, _error = robot_to_camera_pose
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        image_pixel = numpy.asarray(center, dtype=numpy.float64).reshape(1, 1, 2)
        normalized_pixel = cv2.undistortPoints(image_pixel, camera_matrix, distortion).reshape(2)
        camera_origin_m = -rotation_matrix.T @ numpy.asarray(translation_vector_m).reshape(3)
        ray_direction = rotation_matrix.T @ numpy.array([*normalized_pixel, 1.0])
        if numpy.isfinite(ray_direction).all() and (abs(ray_direction[2]) >= 1e-09):
            ray_distance_m = (height - camera_origin_m[2]) / ray_direction[2]
            if numpy.isfinite(ray_distance_m) and (ray_distance_m > 0):
                world_position_m = camera_origin_m + ray_distance_m * ray_direction
                if numpy.isfinite(world_position_m).all():
                    world_position_m[2] = height
                    return world_position_m
                else:  # The intersection produced nonfinite world coordinates.
                    return None
            else:  # The plane intersection is nonfinite or behind the camera.
                return None
        else:  # The ray is nonfinite or nearly parallel to the plane.
            return None
    else:  # There is no robot-to-camera pose for this intersection.
        return None


class BoardMapping:
    def __init__(self, path):
        board_configuration = helpers.load_yaml(path)
        self.reference_width = board_configuration["image_size"][0]
        robot_coordinates = board_configuration.get("robot_coordinates")
        if has_value(robot_coordinates):
            if not isinstance(robot_coordinates, dict) or robot_coordinates.get("units") != "m":
                raise ValueError("Robot board coordinates must use metres.")
            self.field_points = self._robot_xy(robot_coordinates["field_positions"])
            self.rectangle_points = self._robot_xy(robot_coordinates["rectangle_points"])
            saved_markers = robot_coordinates["aruco_markers"]
            convert_marker_points = self._robot_xy
        else:  # Legacy image coordinates need unmirroring.
            self.field_points = self._unmirror(board_configuration["field_points"])
            self.rectangle_points = self._unmirror(board_configuration["rectangle_points"])
            saved_markers = board_configuration["aruco_markers"]
            convert_marker_points = self._unmirror
        if self.rectangle_points.shape != (4, 2) or not cv2.isContourConvex(self.rectangle_points):
            raise ValueError("Board rectangle needs four corners in perimeter order.")
        self.marker_corners = {}
        for marker in saved_markers:
            corners = convert_marker_points(marker["corners"])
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
        reference_marker_points, detected_marker_points = [], []
        for dictionary_name, marker_id, corners in matches:
            saved_marker_corners = self.marker_corners.get((dictionary_name, marker_id))
            if has_value(saved_marker_corners):
                reference_marker_points.append(saved_marker_corners)
                detected_marker_points.append(corners.reshape(4, 2))
        if reference_marker_points:
            homography_matrix, homography_inliers = cv2.findHomography(
                numpy.concatenate(reference_marker_points), numpy.concatenate(detected_marker_points), cv2.RANSAC, 3.0)
            if (has_value(homography_matrix) and
                    numpy.isfinite(homography_matrix).all() and
                    homography_inliers.sum() >= 4):

                reference_geometry_points = numpy.vstack((self.field_points, self.rectangle_points))
                # A board crossing the transform's horizon cannot form a finite rectangle.
                projective_depths = reference_geometry_points @ homography_matrix[2, :2] + homography_matrix[2, 2]
                if numpy.all(projective_depths > 1e-06) or numpy.all(projective_depths < -1e-06):
                    mapped_geometry_pixels = cv2.perspectiveTransform(reference_geometry_points.reshape(-1, 1, 2), homography_matrix).reshape(-1, 2)
                    mapped_rectangle_pixels = mapped_geometry_pixels[-4:]
                    if (numpy.isfinite(mapped_geometry_pixels).all() and
                            numpy.abs(mapped_geometry_pixels).max() <= 10000000.0 and
                            cv2.isContourConvex(mapped_rectangle_pixels) and
                            cv2.contourArea(mapped_rectangle_pixels) >= 1):
                        return mapped_geometry_pixels[:-4], mapped_rectangle_pixels
                    else:  # The mapped rectangle is invalid or too small.
                        return None
                else:  # The geometry crosses the homography horizon.
                    return None
            else:  # No finite homography with enough inliers was found.
                return None
        else:  # No detected markers match the saved board geometry.
            return None


def create_piece_detection_region(frame_shape, board_rectangle_px, marker_matches):
    """Keep the board interior while excluding the detected ArUco marker polygons."""
    detection_region = numpy.zeros(frame_shape[:2], dtype=numpy.uint8)
    cv2.fillConvexPoly(detection_region, numpy.asarray(board_rectangle_px).round().astype(numpy.int32), 255)
    for _dictionary_name, _marker_id, marker_corners_px in marker_matches:
        cv2.fillConvexPoly(detection_region, marker_corners_px.reshape(-1, 2).round().astype(numpy.int32), 0)
    return detection_region


def mask_rectangle(image, rectangle):
    """Keep only the mapped rectangle, including clipping any overlays at its boundary."""
    mask = numpy.zeros(image.shape[:2], dtype=numpy.uint8)
    if has_value(rectangle):
        cv2.fillConvexPoly(mask, numpy.asarray(rectangle).round().astype(numpy.int32), 255)
    return cv2.bitwise_and(image, image, mask=mask)
