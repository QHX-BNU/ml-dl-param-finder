"""Optuna search space definitions for ML models."""

from __future__ import annotations

from typing import Any

import optuna


# Registry of search spaces: model_name -> suggest function
_SEARCH_SPACES: dict[str, dict[str, Any]] = {
    "random_forest": {
        "n_estimators": {"type": "int", "low": 50, "high": 500},
        "max_depth": {"type": "int", "low": 3, "high": 20, "none_prob": 0.2},
        "min_samples_split": {"type": "int", "low": 2, "high": 20},
        "min_samples_leaf": {"type": "int", "low": 1, "high": 10},
    },
}


def suggest_params(trial: optuna.Trial, model_name: str) -> dict[str, Any]:
    """Suggest hyperparameters for *model_name* using an Optuna trial.

    Parameters
    ----------
    trial : optuna.Trial
        The Optuna trial object.
    model_name : str
        Registered model name (e.g. ``'random_forest'``).

    Returns
    -------
    dict
        Suggested hyperparameter dictionary.

    Raises
    ------
    ValueError
        If *model_name* has no registered search space.
    """
    if model_name not in _SEARCH_SPACES:
        raise ValueError(
            f"No search space registered for '{model_name}'. "
            f"Available: {list(_SEARCH_SPACES.keys())}"
        )

    space = _SEARCH_SPACES[model_name]
    params: dict[str, Any] = {}

    for name, spec in space.items():
        ptype = spec["type"]

        if ptype == "int":
            low, high = spec["low"], spec["high"]
            # Special handling: allow None with some probability
            if spec.get("none_prob", 0) > 0:
                include_none = trial.suggest_categorical(
                    f"{name}_none", [True, False]
                )
                if include_none:
                    params[name] = None
                else:
                    params[name] = trial.suggest_int(name, low, high)
            else:
                params[name] = trial.suggest_int(name, low, high)

        elif ptype == "float":
            params[name] = trial.suggest_float(
                name, spec["low"], spec["high"],
                log=spec.get("log", False),
            )

        elif ptype == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])

        else:
            raise ValueError(f"Unknown param type '{ptype}' for '{name}'")

    return params


def get_search_space(model_name: str) -> dict[str, Any]:
    """Return the raw search space definition for a model.

    Parameters
    ----------
    model_name : str
        Registered model name.

    Returns
    -------
    dict
        Search space specification.

    Raises
    ------
    ValueError
        If *model_name* has no registered search space.
    """
    if model_name not in _SEARCH_SPACES:
        raise ValueError(
            f"No search space registered for '{model_name}'. "
            f"Available: {list(_SEARCH_SPACES.keys())}"
        )
    return _SEARCH_SPACES[model_name]
