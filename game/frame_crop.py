"""Keep a native-resolution camera crop fixed after its geometry is acquired."""

import numpy


class FixedFrameCrop:
    def __init__(self):
        self.reset()

    def reset(self):
        self.source_size_px = None
        self.bounds_px = None

    @property
    def origin_px(self):
        return (0, 0) if self.bounds_px is None else self.bounds_px[:2]

    def extract(self, frame):
        source_size_px = frame.shape[1::-1]
        if source_size_px != self.source_size_px:
            self.reset()
            self.source_size_px = source_size_px
        if self.bounds_px is not None:
            left_px, top_px, right_px, bottom_px = self.bounds_px
            cropped_frame = frame[top_px:bottom_px, left_px:right_px]
        else:  # Marker geometry has not established a crop for this input yet.
            cropped_frame = frame
        return cropped_frame

    def establish(self, frame, geometry_points_px, marker_corners_px):
        self.extract(frame)
        if self.bounds_px is None:
            geometry_points_px = numpy.asarray(geometry_points_px, dtype=float).reshape(-1, 2)
            marker_points_px = [numpy.asarray(corners_px, dtype=float).reshape(-1, 2)
                                for corners_px in marker_corners_px]
            if len(geometry_points_px) >= 4 and len(marker_points_px) >= 4:
                boundary_points_px = numpy.concatenate([geometry_points_px, *marker_points_px])
                if numpy.isfinite(boundary_points_px).all():
                    lower_boundary_px = boundary_points_px.min(axis=0)
                    upper_boundary_px = boundary_points_px.max(axis=0)
                    margin_xy_px = (upper_boundary_px - lower_boundary_px) * 0.05
                    lower_bounds_px = numpy.floor(lower_boundary_px - margin_xy_px)
                    upper_bounds_px = numpy.ceil(upper_boundary_px + margin_xy_px) + 1
                    source_size_px = numpy.asarray(self.source_size_px)
                    lower_bounds_px = numpy.maximum(0, numpy.minimum(lower_bounds_px, source_size_px)).astype(int)
                    upper_bounds_px = numpy.maximum(0, numpy.minimum(upper_bounds_px, source_size_px)).astype(int)
                    if numpy.all(upper_bounds_px - lower_bounds_px >= 2):
                        self.bounds_px = tuple(int(coordinate_px) for coordinate_px in (
                            *lower_bounds_px, *upper_bounds_px))

    def to_source_points(self, points_px):
        return numpy.asarray(points_px) + numpy.asarray(self.origin_px, dtype=numpy.float32)

    def to_crop_points(self, points_px):
        return numpy.asarray(points_px) - numpy.asarray(self.origin_px, dtype=numpy.float32)
