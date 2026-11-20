"""Interpolate saved position calibration into joint1–joint4 offsets in degrees."""

import cv2
import numpy
import scipy.spatial

ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4")

FORCE_CLOSEST = False


class OffsetMap:
    """Cache offsets at field IDs or, without field_positions, saved XYZ positions."""

    def __init__(self, records, field_positions=None):
        # The most recent record wins if a position has been saved twice.
        unique = {}
        for record in records:
            if field_positions is None:
                position = numpy.asarray(record["position"], dtype=float)
                if position.shape != (3,) or not numpy.isfinite(position).all():
                    raise ValueError("Offset markers need three finite world coordinates in metres.")
            else:
                field_id = record["field_id"]
                if type(field_id) is not int or not 0 <= field_id < len(field_positions):
                    raise ValueError("Offset markers need a valid field ID.")
                position = numpy.asarray(field_positions[field_id], dtype=float)
            point = position[:2]
            values = numpy.asarray([record["joint_offsets_deg"][joint] for joint in ARM_JOINTS], dtype=float)
            if (point.shape != (2,) or values.shape != (4,)
                    or not numpy.isfinite(point).all() or not numpy.isfinite(values).all()):
                raise ValueError("Offset markers need finite world XY and four joint angles in degrees.")
            unique[tuple(point)] = values
        self.points = numpy.asarray(list(unique), dtype=float).reshape(-1, 2)
        self.values = numpy.asarray(list(unique.values()), dtype=float).reshape(-1, 4)
        self.triangles = numpy.empty((0, 3), dtype=int)
        self.edges = numpy.empty((0, 2), dtype=int)
        self.boundary_edges = self.edges
        self.inverse_triangles = numpy.empty((0, 2, 2))
        count = len(self.points)
        if count < 2:
            return
        centered = self.points - self.points.mean(axis=0)
        _left, singular_values, axes = numpy.linalg.svd(centered, full_matrices=False)
        if count == 2 or singular_values[1] <= singular_values[0] * 1e-10:
            order = numpy.argsort(centered @ axes[0])
            self.edges = numpy.column_stack((order[:-1], order[1:]))
            self.boundary_edges = self.edges
            return
        if count == 3:
            self.triangles = numpy.array([[0, 1, 2]])
        else:
            try:
                self.triangles = scipy.spatial.Delaunay(self.points).simplices.copy()
            except scipy.spatial.QhullError as error:
                raise ValueError("Could not triangulate the saved offset markers.") from error
        corners = self.points[self.triangles]
        self.inverse_triangles = numpy.linalg.inv(numpy.stack(
            (corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=-1))
        edges = numpy.sort(numpy.concatenate((self.triangles[:, [0, 1]],
                                             self.triangles[:, [1, 2]],
                                             self.triangles[:, [2, 0]])), axis=1)
        self.edges, counts = numpy.unique(edges, axis=0, return_counts=True)
        self.boundary_edges = self.edges[counts == 1]


def interpolate(position, offset_map):
    """Return four degree offsets for world XY (or XYZ), clamped to the saved area.

    FORCE_CLOSEST returns the nearest marker's saved offsets using world XY.
    Otherwise, zero markers return zeros, one returns its saved offsets, two use the closest
    point on their segment, and triangles use barycentric coordinates. Outside a
    triangulation, use the closest outer edge. Collinear markers form a chain.
    """
    point = numpy.asarray(position, dtype=float)
    if point.shape not in ((2,), (3,)) or not numpy.isfinite(point).all():
        raise ValueError("Interpolation needs a finite world XY or XYZ position.")
    point = point[:2]
    count = len(offset_map.points)
    if count == 0:
        return numpy.zeros(4)
    if count == 1:
        return offset_map.values[0].copy()
    distances = numpy.sum((offset_map.points - point) ** 2, axis=1)
    nearest = int(numpy.argmin(distances))
    if FORCE_CLOSEST or distances[nearest] <= 1e-24:
        return offset_map.values[nearest].copy()
    if len(offset_map.triangles):
        origins = offset_map.points[offset_map.triangles[:, 0]]
        tail = numpy.einsum("nij,nj->ni", offset_map.inverse_triangles, point - origins)
        weights = numpy.column_stack((1.0 - tail.sum(axis=1), tail))
        inside = numpy.flatnonzero(numpy.all(weights >= -1e-10, axis=1))
        if len(inside):
            index = int(inside[0])
            barycentric = numpy.clip(weights[index], 0.0, 1.0)
            barycentric /= barycentric.sum()
            return barycentric @ offset_map.values[offset_map.triangles[index]]
    edges = offset_map.boundary_edges
    starts = offset_map.points[edges[:, 0]]
    directions = offset_map.points[edges[:, 1]] - starts
    fractions = numpy.clip(numpy.sum((point - starts) * directions, axis=1) /
                           numpy.sum(directions * directions, axis=1), 0.0, 1.0)
    closest = starts + fractions[:, None] * directions
    index = int(numpy.argmin(numpy.sum((closest - point) ** 2, axis=1)))
    first, second = edges[index]
    fraction = fractions[index]
    return (1.0 - fraction) * offset_map.values[first] + fraction * offset_map.values[second]


def draw(image, offset_map, project, board_height):
    """Draw cached segments or triangle edges onto the current camera preview.

    project maps world XYZ to preview pixels, or returns None behind the camera.
    The camera projection can change every frame without rebuilding the mesh.
    """
    projected = [project([*point, board_height]) for point in offset_map.points]
    height, width = image.shape[:2]
    for first, second in offset_map.edges:
        start, end = projected[first], projected[second]
        if start is None or end is None:
            continue
        points = numpy.asarray([start, end], dtype=float)
        if not numpy.isfinite(points).all() or numpy.abs(points).max() > 1e8:
            continue
        start, end = (tuple(map(int, point)) for point in points.round())
        visible, start, end = cv2.clipLine((0, 0, width, height), start, end)
        if visible:
            cv2.line(image, start, end, (0, 0, 0), 1, cv2.LINE_AA)
    return image
