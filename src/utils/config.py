"""YAML config loading with defaults and nested access."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


_DEFAULTS: dict[str, Any] = {
    "data": {
        "path": "data/sample_classification.csv",
        "target": "target",
    },
    "task": {
        "type": "classification",
        "metric": "accuracy",
    },
    "model": {
        "family": "ml",
        "name": "random_forest",
    },
    "search": {
        "algorithm": "optuna",
        "n_trials": 20,
    },
    "split": {
        "train_size": 0.7,
        "val_size": 0.15,
        "test_size": 0.15,
    },
    "runtime": {
        "seed": 42,
        "output_dir": "outputs",
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base* (non-destructive)."""
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file and merge with defaults.

    Parameters
    ----------
    path : str or Path
        Path to the YAML configuration file.

    Returns
    -------
    dict
        Merged configuration dictionary.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as fh:
        user_cfg = yaml.safe_load(fh) or {}

    return _deep_merge(_DEFAULTS, user_cfg)


def get_nested(cfg: dict, dotpath: str, default: Any = None) -> Any:
    """Access a nested config value using dot notation.

    Examples
    --------
    >>> cfg = {"a": {"b": {"c": 42}}}
    >>> get_nested(cfg, "a.b.c")
    42
    """
    keys = dotpath.split(".")
    current: Any = cfg
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return default
    return current
