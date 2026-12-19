"""JSON output shared by the result classes."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np


def _plain(obj: Any) -> Any:
    """Turn NumPy scalars and arrays into Python numbers and lists for ``json``."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"{type(obj).__name__} is not JSON serializable")


def dump_json(data: Any, path: str | os.PathLike[str] | None = None) -> str:
    """Return ``data`` as indented JSON and, if ``path`` is given, also write it there."""
    text = json.dumps(data, indent=2, default=_plain)
    if path is not None:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return text
