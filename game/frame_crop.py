"""Keep a native-resolution camera crop fixed after its geometry is acquired."""

import dataclasses
import json
import pathlib

import cv2
import numpy


@dataclasses.dataclass(frozen=True)
class CropGeometry:
    """Immutable crop coordinates shared with background image writers."""

    source_size_px: tuple[int, int]
    crop_bounds_px: tuple[int, int, int, int]

    def __post_init__(self):
        if (not isinstance(self.source_size_px, tuple) or len(self.source_size_px) != 2
                or not isinstance(self.crop_bounds_px, tuple) or len(self.crop_bounds_px) != 4
                or any(type(coordinate_px) is not int
                       for coordinate_px in (*self.source_size_px, *self.crop_bounds_px))):
            raise ValueError("Crop dimensions and bounds must be integer pixel coordinates.")
        source_width_px, source_height_px = self.source_size_px
        left_px, top_px, right_px, bottom_px = self.crop_bounds_px
        if not (0 <= left_px < right_px <= source_width_px and 0 <= top_px < bottom_px <= source_height_px):
            raise ValueError("Crop bounds must lie inside the original camera image.")

    @property
    def origin_px(self):
        return self.crop_bounds_px[:2]

    @property
    def cropped_size_px(self):
        left_px, top_px, right_px, bottom_px = self.crop_bounds_px
        return right_px - left_px, bottom_px - top_px

    def extract(self, frame):
        if frame.shape[1::-1] != self.source_size_px:
            raise ValueError("Camera resolution changed during cropped image recording.")
        left_px, top_px, right_px, bottom_px = self.crop_bounds_px
        return frame[top_px:bottom_px, left_px:right_px]

    def restore_frame(self, cropped_frame):
        if cropped_frame.shape[1::-1] != self.cropped_size_px:
            raise ValueError("Saved PNG dimensions do not match its crop metadata.")
        source_width_px, source_height_px = self.source_size_px
        restored_frame = numpy.zeros(
            (source_height_px, source_width_px, *cropped_frame.shape[2:]), dtype=cropped_frame.dtype)
        self.extract(restored_frame)[:] = cropped_frame
        return restored_frame

    def save_metadata(self, metadata_path):
        with pathlib.Path(metadata_path).open("x", encoding="utf-8") as metadata_file:
            json.dump({"source_size_px": self.source_size_px, "crop_bounds_px": self.crop_bounds_px}, metadata_file)
            metadata_file.write("\n")

    @classmethod
    def load_metadata(cls, metadata_path):
        try:
            metadata = json.loads(pathlib.Path(metadata_path).read_text(encoding="utf-8"))
            crop_geometry = cls(tuple(metadata["source_size_px"]), tuple(metadata["crop_bounds_px"]))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid crop metadata: {metadata_path}") from error
        return crop_geometry


def load_image(image_path):
    """Restore cropped PNG coordinates while leaving legacy full frames alone."""
    image_path = pathlib.Path(image_path)
    frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Cannot decode image: {image_path}")
    metadata_path = image_path.with_suffix(".crop.json")
    if not metadata_path.exists():
        metadata_path = image_path.parent / "crop.json"
    crop_geometry = None
    if metadata_path.exists():
        crop_geometry = CropGeometry.load_metadata(metadata_path)
        frame = crop_geometry.restore_frame(frame)
    return frame, crop_geometry


class FixedFrameCrop:
    def __init__(self):
        self.reset()

    def reset(self):
        self.source_size_px = None
        self.bounds_px = None
        self._recording_geometry = None

    def snapshot(self):
        # Publish one immutable object; workers never read the mutable fields separately.
        return self._recording_geometry

    def restore(self, crop_geometry):
        self.source_size_px = crop_geometry.source_size_px
        self.bounds_px = crop_geometry.crop_bounds_px
        self._recording_geometry = crop_geometry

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
                        self._recording_geometry = CropGeometry(self.source_size_px, self.bounds_px)

    def to_source_points(self, points_px):
        return numpy.asarray(points_px) + numpy.asarray(self.origin_px, dtype=numpy.float32)

    def to_crop_points(self, points_px):
        return numpy.asarray(points_px) - numpy.asarray(self.origin_px, dtype=numpy.float32)
