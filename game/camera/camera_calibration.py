"""Read and save the intrinsics used by the camera previews."""

import json
import logging
import pathlib
import tempfile

import numpy

import camera.preview_dialog


CALIBRATION_FILE = pathlib.Path(__file__).resolve().parents[1] / "config" / "camera_calibration.json"


def save(data, path=None):
    path = pathlib.Path(CALIBRATION_FILE if path is None else path)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as calibration_file:
            temporary_path = pathlib.Path(calibration_file.name)
            json.dump(data, calibration_file, indent=2, allow_nan=False)
            calibration_file.write("\n")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


class CameraModel:
    def __init__(self, path=None):
        path = pathlib.Path(CALIBRATION_FILE if path is None else path)
        self.calibrated = path.exists()
        self.description = "Calibrated camera" if self.calibrated else "Approximate camera (no calibration)"
        if self.calibrated:
            try:
                calibration_data = json.loads(path.read_text(encoding="utf-8"))
                self.image_size = numpy.asarray(calibration_data["image_size"], dtype=float)
                self.matrix = numpy.asarray(calibration_data["camera_matrix"], dtype=float)
                self.distortion = numpy.asarray(calibration_data["distortion_coefficients"], dtype=float).reshape(-1)
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError(f"Invalid camera calibration in {path}: {error}") from error
            if (self.image_size.shape != (2,) or not numpy.isfinite(self.image_size).all()
                    or numpy.any(self.image_size <= 0) or self.matrix.shape != (3, 3)
                    or not numpy.isfinite(self.matrix).all() or self.matrix[0, 0] <= 0 or self.matrix[1, 1] <= 0
                    or not numpy.allclose(self.matrix[2], [0, 0, 1])
                    or self.distortion.size not in (4, 5, 8, 12, 14) or not numpy.isfinite(self.distortion).all()):
                raise ValueError(f"Invalid camera matrix, image size or distortion coefficients in {path}.")
        else:  # No calibration file exists; use approximate camera intrinsics.
            logging.warning("No calibration at %s; using approximate camera intrinsics.", path)

    def for_size(self, image_size):
        if self.calibrated:
            image_scale_xy = numpy.asarray(image_size, dtype=float) / self.image_size
            if not numpy.isclose(image_scale_xy[0], image_scale_xy[1], rtol=1e-3):
                raise ValueError("Stream aspect ratio differs from calibration. Calibrate the current stream again.")
            scaled_camera_matrix = self.matrix.copy()
            scaled_camera_matrix[:2] *= image_scale_xy[:, None]
            scaled_camera_matrix[0, 2] = (self.matrix[0, 2] + 0.5) * image_scale_xy[0] - 0.5
            scaled_camera_matrix[1, 2] = (self.matrix[1, 2] + 0.5) * image_scale_xy[1] - 0.5
            camera_model = scaled_camera_matrix, self.distortion.copy()
        else:  # No saved calibration is available; estimate pinhole intrinsics.
            camera_model = camera.preview_dialog.approximate_camera_model(image_size)
        return camera_model
