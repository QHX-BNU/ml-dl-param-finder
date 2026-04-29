"""ML training and evaluation utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


def train_ml_model(
    model: Any,
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    params: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, float]]:
    """Train an sklearn model with given params and evaluate on validation data.

    Parameters
    ----------
    model : sklearn estimator
        An unfitted (or reinitialised) model instance.
    X_train, y_train : array-like
        Training features and labels.
    X_val, y_val : array-like
        Validation features and labels.
    params : dict, optional
        Hyperparameters to set on the model before fitting via ``set_params``.

    Returns
    -------
    model : sklearn estimator
        The fitted model.
    metrics : dict
        Validation metrics (accuracy, precision, recall, f1).
    """
    if params:
        # Filter out helper parameters (e.g. 'max_depth_none') that are
        # used by Optuna search spaces but are not valid sklearn params.
        valid_params = {k: v for k, v in params.items() if not k.endswith("_none")}
        model.set_params(**valid_params)

    model.fit(X_train, y_train)

    metrics = evaluate_model(model, X_val, y_val)

    return model, metrics


def evaluate_model(model: Any, X: Any, y: Any) -> dict[str, float]:
    """Compute classification metrics for *model* on (X, y).

    Parameters
    ----------
    model : sklearn estimator
        A fitted model with a ``predict`` method.
    X : array-like
        Features.
    y : array-like
        Ground-truth labels.

    Returns
    -------
    dict
        Dictionary with keys: accuracy, precision, recall, f1.
    """
    y_pred = model.predict(X)

    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y, y_pred, average="weighted", zero_division=0)),
    }
