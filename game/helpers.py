"""Shared value and timestamp checks, plus YAML configuration loading and saving."""

import pathlib
import tempfile
import time

import numpy
import yaml


def has_value(value):
    return value is not None


def has_no_value(value):
    return value is None


def is_finite_vector(value, length):
    """Return whether value is a numeric vector of the given length with finite entries."""
    valid = False
    if has_value(value):
        try:
            vector = numpy.asarray(value)
            valid = vector.shape == (length,) and bool(numpy.isfinite(vector).all())
        except (TypeError, ValueError):
            valid = False
    return valid


def is_timestamp_recent(timestamp, max_age_seconds):
    """Check a monotonic timestamp's age; a missing timestamp is not recent."""
    return has_value(timestamp) and time.monotonic() - timestamp <= max_age_seconds


def has_timed_out(deadline_timestamp):
    """Check a monotonic deadline; a missing deadline has not timed out."""
    return has_value(deadline_timestamp) and time.monotonic() >= deadline_timestamp


class _CompactYamlDumper(yaml.SafeDumper):
    def represent_sequence(self, tag, sequence, flow_style=None):
        compact = all(not isinstance(value, (list, tuple, dict)) for value in sequence)
        return super().represent_sequence(tag, sequence, flow_style=compact)

    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow, indentless=False)


def load_yaml(path):
    """Read a YAML configuration mapping."""
    path = pathlib.Path(path)
    try:
        configuration = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML configuration in {path}: {error}") from error
    if not isinstance(configuration, dict):
        raise ValueError(f"Expected a YAML configuration mapping in {path}.")
    return configuration


def save_yaml(path, data):
    """Save a YAML configuration atomically, keeping scalar lists compact."""
    path = pathlib.Path(path)
    yaml_text = yaml.dump(data, Dumper=_CompactYamlDumper, sort_keys=False, allow_unicode=True, width=120)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as configuration_file:
            temporary_path = pathlib.Path(configuration_file.name)
            configuration_file.write(yaml_text)
        if path.exists():
            temporary_path.chmod(path.stat().st_mode & 0o777)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
