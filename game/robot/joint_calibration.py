"""Persist calibration samples and their mesh; C++ owns interpolation."""

import os
import pathlib
import tempfile
import uuid

import numpy
import scipy.spatial
import yaml

import helpers


DEFAULT_CONFIGURATION_PATH = pathlib.Path(__file__).resolve().parents[2] / "src/ludo_player/config/joint_calibration.yaml"
DUPLICATE_POSITION_DISTANCE_M = 1e-12
COLLINEAR_SINGULAR_VALUE_RATIO = 1e-10
SAMPLE_ID_CHARACTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.:"


def validate_samples(samples):
    if not isinstance(samples, list):
        raise ValueError("Joint calibration must contain a samples list.")
    sample_ids = set()
    positions_xy_m = []
    for sample in samples:
        if (not isinstance(sample, dict) or not isinstance(sample.get("sample_id"), str)
                or not sample["sample_id"] or len(sample["sample_id"]) > 128
                or any(character not in SAMPLE_ID_CHARACTERS for character in sample["sample_id"])
                or sample["sample_id"] in sample_ids
                or sample.get("calibration_group") not in ("board", "bowl")
                or type(sample.get("field_index")) is not int or sample["field_index"] < -1
                or (sample["calibration_group"] == "bowl" and sample["field_index"] != -1)
                or not helpers.is_finite_vector(sample.get("position_m"), 3)
                or not helpers.is_finite_vector(sample.get("joint_offsets_degrees"), 4)
                or numpy.max(numpy.abs(sample["joint_offsets_degrees"])) > 5.0 + numpy.rad2deg(1e-12)):
            raise ValueError("Every calibration sample needs a unique ID, board/bowl group, field index, XYZ and four offsets within ±5°.")
        position_xy_m = numpy.asarray(sample["position_m"][:2], dtype=float)
        if any(numpy.sum(numpy.square(position_xy_m - earlier_position_xy_m)) <= DUPLICATE_POSITION_DISTANCE_M ** 2
               for earlier_position_xy_m in positions_xy_m):
            raise ValueError("Calibration samples cannot share the same world XY position; update the existing sample.")
        sample_ids.add(sample["sample_id"])
        positions_xy_m.append(position_xy_m)
    return numpy.asarray(positions_xy_m, dtype=float).reshape((-1, 2))


def collinear_sample_indices(positions_xy_m):
    centered_positions_xy_m = positions_xy_m - positions_xy_m.mean(axis=0)
    _left_axes, singular_values, right_axes = numpy.linalg.svd(centered_positions_xy_m, full_matrices=False)
    if len(positions_xy_m) == 2 or singular_values[1] <= singular_values[0] * COLLINEAR_SINGULAR_VALUE_RATIO:
        projections_m = centered_positions_xy_m @ right_axes[0]
        sample_indices = sorted(range(len(positions_xy_m)), key=lambda sample_index: projections_m[sample_index])
    else:  # These anchors span a two-dimensional calibration mesh.
        sample_indices = None
    return sample_indices


def build_topology(samples):
    positions_xy_m = validate_samples(samples)
    triangles = []
    segments = []
    if len(samples) >= 2:
        ordered_sample_indices = collinear_sample_indices(positions_xy_m)
        if ordered_sample_indices is not None:
            segments = sorted(sorted([first_index, second_index]) for first_index, second_index in zip(
                ordered_sample_indices[:-1], ordered_sample_indices[1:]))
        else:  # Delaunay triangles cover the noncollinear calibration anchors.
            if len(samples) == 3:
                triangles = [[0, 1, 2]]
            else:  # SciPy's default two-dimensional options match the previous C++ triangulation.
                try:
                    triangulation = scipy.spatial.Delaunay(positions_xy_m)
                except scipy.spatial.QhullError as error:
                    raise ValueError(f"Could not triangulate the calibration samples: {error}") from error
                triangles = sorted(sorted(int(sample_index) for sample_index in triangle)
                                   for triangle in triangulation.simplices)
    return triangles, segments


def validate_topology(configuration, positions_xy_m):
    triangles = configuration.get("triangles")
    segments = configuration.get("segments")
    for elements, vertex_count in ((triangles, 3), (segments, 2)):
        if not isinstance(elements, list):
            raise ValueError("Joint calibration needs triangles and segments lists.")
        unique_elements = set()
        for element in elements:
            if (not isinstance(element, list) or len(element) != vertex_count
                    or any(type(sample_index) is not int or not 0 <= sample_index < len(positions_xy_m)
                           for sample_index in element)
                    or len(set(element)) != vertex_count):
                raise ValueError("Calibration topology needs distinct valid sample indices.")
            canonical_element = tuple(sorted(element))
            if canonical_element in unique_elements:
                raise ValueError("Calibration topology cannot contain duplicate triangles or segments.")
            unique_elements.add(canonical_element)
    if len(positions_xy_m) < 2:
        if triangles or segments:
            raise ValueError("Zero or one calibration sample cannot have triangles or segments.")
    else:  # Larger maps store either triangles or segments generated from their anchors.
        if bool(triangles) == bool(segments):
            raise ValueError("Calibration samples need either triangles or segments.")


class JointCalibrationSettings:
    def __init__(self, configuration_path=None):
        self.configuration_path = pathlib.Path(configuration_path or DEFAULT_CONFIGURATION_PATH).resolve()
        self.original_settings_text = None
        self.settings_changed = False

    def set_configuration_path(self, configuration_path):
        configuration_path = pathlib.Path(configuration_path).resolve()
        if configuration_path != self.configuration_path:
            if self.settings_changed:
                raise ValueError("The robot calibration path changed after editing. Restore settings before changing files.")
            self.original_settings_text = None
            self.configuration_path = configuration_path

    def read(self):
        try:
            configuration = yaml.safe_load(self.configuration_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as error:
            raise ValueError(f"Invalid joint calibration YAML: {error}") from error
        if (not isinstance(configuration, dict) or type(configuration.get("schema_version")) is not int
                or configuration["schema_version"] != 2):
            raise ValueError("Expected joint calibration schema_version 2.")
        positions_xy_m = validate_samples(configuration.get("samples"))
        validate_topology(configuration, positions_xy_m)
        return configuration

    def write_text_atomically(self, settings_text):
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=self.configuration_path.parent,
                    prefix=self.configuration_path.name + ".", suffix=".tmp", delete=False) as temporary_file:
                temporary_path = pathlib.Path(temporary_file.name)
                os.fchmod(temporary_file.fileno(), self.configuration_path.stat().st_mode & 0o777)
                temporary_file.write(settings_text)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            temporary_path.replace(self.configuration_path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    def save(self, configuration):
        configuration["triangles"], configuration["segments"] = build_topology(configuration["samples"])
        settings_text = yaml.safe_dump(configuration, sort_keys=False)
        if self.original_settings_text is None:
            self.original_settings_text = self.configuration_path.read_text(encoding="utf-8")
        self.write_text_atomically(settings_text)
        self.settings_changed = True

    def upsert(self, *, sample_id, calibration_group, field_index, position_m, joint_offsets_degrees):
        if (not helpers.is_finite_vector(position_m, 3)
                or not helpers.is_finite_vector(joint_offsets_degrees, 4)):
            raise ValueError("Calibration needs three finite coordinates and four finite offsets.")
        configuration = self.read()
        existing_sample_index = next(
            (index for index, sample in enumerate(configuration["samples"])
             if sample["sample_id"] == sample_id), None)
        if not sample_id:
            sample_id = (f"board-field-{field_index}" if calibration_group == "board" and field_index >= 0
                         else f"{calibration_group}-sample-{uuid.uuid4().hex}")
            existing_sample_index = next(
                (index for index, sample in enumerate(configuration["samples"])
                 if sample["sample_id"] == sample_id), None)
        sample = {"sample_id": sample_id, "calibration_group": calibration_group, "field_index": int(field_index),
                  "position_m": [float(coordinate_m) for coordinate_m in position_m],
                  "joint_offsets_degrees": [float(offset_degrees) for offset_degrees in joint_offsets_degrees]}
        if existing_sample_index is not None:
            configuration["samples"][existing_sample_index] = sample
        else:  # This coordinate has no saved calibration sample yet.
            configuration["samples"].append(sample)
        self.save(configuration)
        return sample_id

    def delete(self, sample_id):
        configuration = self.read()
        sample_index = next(
            (index for index, sample in enumerate(configuration["samples"]) if sample["sample_id"] == sample_id), None)
        if sample_index is None:
            raise ValueError("This calibration sample no longer exists.")
        del configuration["samples"][sample_index]
        self.save(configuration)

    def restore(self):
        if self.original_settings_text is not None:
            self.write_text_atomically(self.original_settings_text)
            self.settings_changed = False

    def records(self, calibration_group, configuration=None):
        if configuration is None:
            configuration = self.read()
        records = []
        for sample in configuration["samples"]:
            if sample["calibration_group"] == calibration_group:
                records.append({"sample_id": sample["sample_id"], "field_index": sample["field_index"],
                                "position": sample["position_m"],
                                "joint_offsets_deg": dict(zip(
                                    ("joint1", "joint2", "joint3", "joint4"), sample["joint_offsets_degrees"]))})
        return records

    def get_mesh(self, configuration=None):
        if configuration is None:
            configuration = self.read()
        positions_m = [sample["position_m"][:] for sample in configuration["samples"]]
        edges = {tuple(sorted(segment)) for segment in configuration["segments"]}
        for triangle in configuration["triangles"]:
            edges.update(tuple(sorted((first_index, second_index)))
                         for first_index, second_index in zip(triangle, triangle[1:] + triangle[:1]))
        edge_indices = [sample_index for edge in sorted(edges) for sample_index in edge]
        return positions_m, edge_indices
