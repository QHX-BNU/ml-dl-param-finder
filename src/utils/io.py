"""File I/O helpers: JSON, directory creation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if it does not exist.

    Parameters
    ----------
    path : str or Path
        Directory path to create.

    Returns
    -------
    Path
        The created (or existing) directory as a ``Path`` object.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: Any, path: str | Path, indent: int = 2) -> None:
    """Serialize *data* to a JSON file.

    Parameters
    ----------
    data : Any
        JSON-serializable object.
    path : str or Path
        Destination file path.
    indent : int
        Indentation level (default 2).
    """
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=indent, ensure_ascii=False, default=str)


def load_json(path: str | Path) -> Any:
    """Load and return data from a JSON file.

    Parameters
    ----------
    path : str or Path
        Source file path.

    Returns
    -------
    Any
        Parsed JSON data.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"JSON file not found: {p}")
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)
