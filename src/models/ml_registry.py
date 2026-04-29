"""ML model registry: factory for sklearn models and their search spaces."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier

from src.models.search_spaces import get_search_space as _get_search_space


# Model factory: name -> callable returning an unfitted model instance
_MODEL_REGISTRY: dict[str, type] = {
    "random_forest": RandomForestClassifier,
}


def get_model(name: str) -> Any:
    """Return an unfitted sklearn model instance by *name*.

    Parameters
    ----------
    name : str
        Model identifier (e.g. ``'random_forest'``).

    Returns
    -------
    object
        An unfitted scikit-learn estimator.

    Raises
    ------
    ValueError
        If *name* is not in the registry.
    """
    if name not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available: {list(_MODEL_REGISTRY.keys())}"
        )
    return _MODEL_REGISTRY[name]()


def get_search_space(name: str) -> dict[str, Any]:
    """Return the Optuna search space for model *name*.

    Parameters
    ----------
    name : str
        Model identifier.

    Returns
    -------
    dict
        Search space specification from :mod:`src.models.search_spaces`.
    """
    return _get_search_space(name)
