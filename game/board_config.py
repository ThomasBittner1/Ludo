"""Read and write board YAML with one coordinate vector per line."""

import pathlib
import tempfile

import yaml


class _BoardDumper(yaml.SafeDumper):
    def represent_sequence(self, tag, sequence, flow_style=None):
        compact = all(not isinstance(value, (list, tuple, dict)) for value in sequence)
        return super().represent_sequence(tag, sequence, flow_style=compact)

    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow, indentless=False)


def load(path):
    path = pathlib.Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid board YAML in {path}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"Expected a board mapping in {path}.")
    return data


def save(path, data):
    path = pathlib.Path(path)
    text = yaml.dump(data, Dumper=_BoardDumper, sort_keys=False, allow_unicode=True, width=120)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as file:
            temporary = pathlib.Path(file.name)
            file.write(text)
        if path.exists():
            temporary.chmod(path.stat().st_mode & 0o777)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
