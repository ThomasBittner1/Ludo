"""Read and write YAML configurations with compact scalar lists."""

import pathlib
import tempfile

import yaml


class _CompactDumper(yaml.SafeDumper):
    def represent_sequence(self, tag, sequence, flow_style=None):
        compact = all(not isinstance(value, (list, tuple, dict)) for value in sequence)
        return super().represent_sequence(tag, sequence, flow_style=compact)

    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow, indentless=False)


def load(path):
    path = pathlib.Path(path)
    try:
        configuration = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML configuration in {path}: {error}") from error
    if not isinstance(configuration, dict):
        raise ValueError(f"Expected a YAML configuration mapping in {path}.")
    return configuration


def save(path, data):
    path = pathlib.Path(path)
    yaml_text = yaml.dump(data, Dumper=_CompactDumper, sort_keys=False, allow_unicode=True, width=120)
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
