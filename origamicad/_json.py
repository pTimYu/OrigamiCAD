"""JSON data and text for the 2D and 3D file formats."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def json_ready(value: Any, where: str) -> Any:
    """Return ``value`` as JSON data, refusing what a JSON file would change.

    JSON data is dictionaries with string keys, lists, strings, numbers,
    booleans, and None. Tuples and NumPy arrays become lists and NumPy
    scalars numbers, as JSON has no other form for them. Anything else, and
    dictionary keys that are not strings, which JSON would turn into
    strings, raise TypeError naming ``where`` the value is.
    """
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        data = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"{where} has the key {key!r}; JSON keys must be strings."
                )
            data[key] = json_ready(item, f"{where}[{key!r}]")
        return data
    if isinstance(value, (list, tuple)):
        return [json_ready(item, f"{where}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist(), where)
    if isinstance(value, np.generic):
        return json_ready(value.item(), where)
    raise TypeError(f"{where} is a {type(value).__name__}, which JSON cannot store.")


def write_json(data: dict, filename) -> Path:
    """Write ``data`` as indented JSON text.

    The whole text is made first, so data that cannot be written, such as
    NaN or infinity, raises ValueError and leaves an existing file as it was.
    """
    try:
        text = json.dumps(data, indent=2, allow_nan=False)
    except ValueError as exc:
        raise ValueError(f"Cannot write the JSON file: {exc}.") from None
    path = Path(filename)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def read_json(filename) -> Any:
    """Read a JSON file."""
    with open(filename, "r", encoding="utf-8") as file:
        return json.load(file)
