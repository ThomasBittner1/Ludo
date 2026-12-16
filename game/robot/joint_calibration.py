"""Read and atomically edit calibration samples; C++ owns interpolation."""

import os
import pathlib
import tempfile
import uuid

import yaml

import helpers


DEFAULT_CONFIGURATION_PATH = pathlib.Path(__file__).resolve().parents[2] / "src/ludo_player/config/joint_calibration.yaml"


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
        if not isinstance(configuration, dict) or configuration.get("schema_version") != 1:
            raise ValueError("Expected joint calibration schema_version 1.")
        samples = configuration.get("samples")
        if not isinstance(samples, list):
            raise ValueError("Joint calibration must contain a samples list.")
        sample_ids = set()
        for sample in samples:
            if (not isinstance(sample, dict) or not isinstance(sample.get("sample_id"), str)
                    or not sample["sample_id"] or sample["sample_id"] in sample_ids
                    or not isinstance(sample.get("calibration_group"), str)
                    or type(sample.get("field_index")) is not int or sample["field_index"] < -1
                    or not helpers.is_finite_vector(sample.get("position_m"), 3)
                    or not helpers.is_finite_vector(sample.get("joint_offsets_degrees"), 4)):
                raise ValueError("Every calibration sample needs a unique ID, group, field index, XYZ and four offsets.")
            sample_ids.add(sample["sample_id"])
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
        if self.original_settings_text is None:
            self.original_settings_text = self.configuration_path.read_text(encoding="utf-8")
        self.write_text_atomically(yaml.safe_dump(configuration, sort_keys=False))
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

    def records(self, calibration_group):
        records = []
        for sample in self.read()["samples"]:
            if sample["calibration_group"] == calibration_group:
                records.append({"sample_id": sample["sample_id"], "field_index": sample["field_index"],
                                "position": sample["position_m"],
                                "joint_offsets_deg": dict(zip(
                                    ("joint1", "joint2", "joint3", "joint4"), sample["joint_offsets_degrees"]))})
        return records
