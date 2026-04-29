"""Optuna hyperparameter search for scikit-learn models."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import optuna

from src.models.ml_registry import get_model
from src.models.search_spaces import suggest_params as suggest_ml_params
from src.optimization.optuna_search import OptunaSearcher, get_direction
from src.training.ml_train import train_ml_model


def run_ml_search(
    config: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Run Optuna hyperparameter search for an ML model.

    Parameters
    ----------
    config : dict
        Full configuration dictionary (loaded from YAML).
    X_train, y_train, X_val, y_val : array-like
        Train/validation splits.
    logger : logging.Logger, optional
        Logger instance.

    Returns
    -------
    dict
        Keys: ``best_params``, ``best_model``, ``trials_df``, ``best_metrics``.
    """
    logger = logger or logging.getLogger(__name__)

    model_name: str = config["model"]["name"]
    metric: str = config.get("task", {}).get("metric", "accuracy")
    n_trials: int = config.get("search", {}).get("n_trials", 20)

    direction = get_direction(metric)

    logger.info(
        "ML search | model=%s | metric=%s | direction=%s | n_trials=%d",
        model_name, metric, direction, n_trials,
    )

    # Use a minimal searcher for study creation; param suggestion delegates
    # to the models-layer ``suggest_params`` which knows the real search space.
    searcher = OptunaSearcher(search_space={}, direction=direction)
    study = searcher.create_study(
        n_trials=n_trials,
        study_name=f"ml_{model_name}",
    )

    # ---- objective closure ---------------------------------------------------

    def objective(trial: optuna.Trial) -> float:
        params = suggest_ml_params(trial, model_name)
        logger.debug("Trial %d params: %s", trial.number, params)

        model = get_model(model_name)
        _model, metrics = train_ml_model(
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            params=params,
        )

        score = metrics.get(metric, metrics.get("accuracy", 0.0))
        logger.debug("Trial %d -> %s=%.4f", trial.number, metric, score)

        trial.set_user_attr("metrics", {k: float(v) for k, v in metrics.items()})
        return score

    # ---- run search ----------------------------------------------------------

    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    elapsed = time.perf_counter() - t0
    logger.info(
        "ML search finished in %.1fs | best %s=%.4f",
        elapsed, metric, study.best_value,
    )

    # ---- collect results ------------------------------------------------------

    results = OptunaSearcher.get_results(study)

    # Re-train the best model so it is fully fitted for downstream use
    best_params = results["best_params"]
    best_model = get_model(model_name)
    best_model, best_metrics = train_ml_model(
        model=best_model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        params=best_params,
    )

    return {
        "best_params": best_params,
        "best_model": best_model,
        "trials_df": results["trials_df"],
        "best_metrics": best_metrics,
    }
