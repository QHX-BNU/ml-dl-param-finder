"""Top-level search dispatcher: routes to ML or DL search pipelines."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import numpy as np
import optuna
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data.loader import load_csv
from src.data.preprocessing import build_preprocessor, apply_preprocessor
from src.data.splitter import split_data
from src.models.dl_registry import get_model as get_dl_model
from src.models.dl_registry import get_search_space as get_dl_search_space
from src.optimization.optuna_search import OptunaSearcher, get_direction
from src.optimization.optuna_search import suggest_params_from_space
from src.optimization.sklearn_search import run_ml_search
from src.training.dl_train import train_dl_model
from src.utils.device import get_device
from src.utils.logging import setup_logger
from src.utils.seed import set_seed


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _deserialize_params(params: dict[str, Any]) -> dict[str, Any]:
    """Convert JSON-serialized string values back to Python objects.

    When categorical choices contain lists, ``suggest_params_from_space``
    serializes them as JSON strings for Optuna.  This function reverses
    that so callers get the original Python objects.
    """
    out: dict[str, Any] = {}
    for key, val in params.items():
        if isinstance(val, str) and val.startswith("["):
            try:
                out[key] = json.loads(val)
            except (json.JSONDecodeError, ValueError):
                out[key] = val
        else:
            out[key] = val
    return out


# ---------------------------------------------------------------------------
# DL search
# ---------------------------------------------------------------------------

def _run_dl_search(
    config: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Run Optuna hyperparameter search for a PyTorch model.

    Parameters
    ----------
    config : dict
        Full configuration dictionary.
    X_train, y_train, X_val, y_val : np.ndarray
        Train/validation splits (NumPy arrays).
    device : torch.device
        Target device for training.
    logger : logging.Logger
        Logger instance.

    Returns
    -------
    dict
        Keys: ``best_params``, ``best_model``, ``trials_df``, ``best_metrics``.
    """
    model_name: str = config["model"]["name"]
    metric: str = config.get("task", {}).get("metric", "accuracy")
    n_trials: int = config.get("search", {}).get("n_trials", 20)

    input_dim: int = X_train.shape[1]
    n_classes: int = len(np.unique(y_train))
    output_dim: int = 1 if n_classes == 2 else n_classes

    direction = get_direction(metric)
    search_space = get_dl_search_space(model_name)

    logger.info(
        "DL search | model=%s | metric=%s | direction=%s | n_trials=%d | device=%s",
        model_name, metric, direction, n_trials, device,
    )

    searcher = OptunaSearcher(search_space, direction=direction)
    study = searcher.create_study(
        n_trials=n_trials,
        study_name=f"dl_{model_name}",
    )

    # ---- helper: build DataLoaders from numpy arrays -------------------------

    def _make_loaders(
        batch_size: int,
    ) -> tuple[DataLoader, DataLoader]:
        """Convert numpy arrays to PyTorch DataLoaders."""
        import numpy as _np

        X_tr_np = X_train.values if hasattr(X_train, "values") else _np.asarray(X_train)
        y_tr_np = y_train.values if hasattr(y_train, "values") else _np.asarray(y_train)
        X_v_np = X_val.values if hasattr(X_val, "values") else _np.asarray(X_val)
        y_v_np = y_val.values if hasattr(y_val, "values") else _np.asarray(y_val)

        X_tr = torch.tensor(X_tr_np, dtype=torch.float32)
        y_tr = torch.tensor(
            y_tr_np,
            dtype=torch.float32 if output_dim == 1 else torch.long,
        )
        X_v = torch.tensor(X_v_np, dtype=torch.float32)
        y_v = torch.tensor(
            y_v_np,
            dtype=torch.float32 if output_dim == 1 else torch.long,
        )

        train_ds = TensorDataset(X_tr, y_tr)
        val_ds = TensorDataset(X_v, y_v)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        return train_loader, val_loader

    # ---- objective -----------------------------------------------------------

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params_from_space(trial, search_space)
        logger.debug("Trial %d params: %s", trial.number, params)

        # Extract model-construction kwargs from suggested params
        model_kwargs: dict[str, Any] = {}
        if "hidden_dims" in params:
            model_kwargs["hidden_dims"] = params["hidden_dims"]
        if "dropout" in params:
            model_kwargs["dropout"] = params["dropout"]

        model = get_dl_model(model_name, input_dim, output_dim, **model_kwargs)
        batch_size = int(params.pop("batch_size", 64))
        train_loader, val_loader = _make_loaders(batch_size)

        _model, history = train_dl_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            params=params,
            device=device,
        )

        # Extract final-epoch metric value
        val_metric_key = "val_accuracy" if direction == "maximize" else "val_loss"
        if val_metric_key in history and len(history[val_metric_key]) > 0:
            score = float(history[val_metric_key][-1])
        elif "val_loss" in history and len(history["val_loss"]) > 0:
            score = float(history["val_loss"][-1])
        else:
            score = 0.0

        logger.debug("Trial %d -> %s=%.4f", trial.number, val_metric_key, score)
        return score

    # ---- run -----------------------------------------------------------------

    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    elapsed = time.perf_counter() - t0
    logger.info(
        "DL search finished in %.1fs | best %s=%.4f",
        elapsed, metric, study.best_value,
    )

    # ---- final model with best params ----------------------------------------

    results = OptunaSearcher.get_results(study)
    best_params = _deserialize_params(results["best_params"])

    best_model_kwargs: dict[str, Any] = {}
    if "hidden_dims" in best_params:
        best_model_kwargs["hidden_dims"] = best_params["hidden_dims"]
    if "dropout" in best_params:
        best_model_kwargs["dropout"] = best_params["dropout"]

    best_model = get_dl_model(model_name, input_dim, output_dim, **best_model_kwargs)
    best_batch = int(best_params.pop("batch_size", 64))
    best_train_loader, best_val_loader = _make_loaders(best_batch)
    best_model, best_history = train_dl_model(
        model=best_model,
        train_loader=best_train_loader,
        val_loader=best_val_loader,
        params=best_params,
        device=device,
    )

    best_metrics: dict[str, float] = {}
    for key, values in best_history.items():
        if isinstance(values, list) and len(values) > 0:
            best_metrics[key] = float(values[-1])

    return {
        "best_params": best_params,
        "best_model": best_model,
        "trials_df": results["trials_df"],
        "best_metrics": best_metrics,
    }


# ---------------------------------------------------------------------------
# Top-level dispatcher
# ---------------------------------------------------------------------------

def run_search(config: dict[str, Any]) -> dict[str, Any]:
    """Load data, dispatch to ML or DL search, return unified results.

    Parameters
    ----------
    config : dict
        Full configuration dictionary (loaded from YAML).

    Returns
    -------
    dict
        Keys: ``best_params``, ``best_model``, ``trials_df``, ``metrics``,
        ``model_family``.
    """
    model_family: str = config["model"]["family"]
    seed: int = config.get("runtime", {}).get("seed", 42)
    set_seed(seed)

    log_file = config.get("_log_file")  # injected by experiment tracker
    logger = setup_logger("search_runner", log_file=log_file)

    # ---- data ----------------------------------------------------------------
    data_path = config["data"]["path"]
    target = config["data"]["target"]
    X, y = load_csv(data_path, target)

    split_cfg = config.get("split", {})
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        X, y,
        train_size=split_cfg.get("train_size", 0.7),
        val_size=split_cfg.get("val_size", 0.15),
        test_size=split_cfg.get("test_size", 0.15),
        seed=seed,
    )

    logger.info("Data loaded | train=%d | val=%d | test=%d", len(X_train), len(X_val), len(X_test))

    # ---- preprocess ----------------------------------------------------------
    # Build preprocessor on training data only (no leakage), then transform all splits.
    preprocessor = build_preprocessor(X_train)
    X_train_arr = apply_preprocessor(preprocessor, X_train, fit=True)
    X_val_arr = apply_preprocessor(preprocessor, X_val)
    X_test_arr = apply_preprocessor(preprocessor, X_test)

    logger.info("Preprocessed | features=%d", X_train_arr.shape[1])

    # ---- dispatch ------------------------------------------------------------

    if model_family == "ml":
        results = run_ml_search(config, X_train_arr, y_train, X_val_arr, y_val, logger)

    elif model_family == "dl":
        device_cfg = config.get("runtime", {}).get("device", "auto")
        if device_cfg == "auto":
            device = get_device()
        else:
            device = torch.device(device_cfg)

        results = _run_dl_search(
            config, X_train_arr, y_train, X_val_arr, y_val, device, logger,
        )

    else:
        raise ValueError(
            f"Unknown model family: {model_family!r} (expected 'ml' or 'dl')"
        )

    # ---- unified output ------------------------------------------------------

    return {
        "best_params": results["best_params"],
        "best_model": results["best_model"],
        "trials_df": results["trials_df"],
        "metrics": results.get("best_metrics", {}),
        "model_family": model_family,
    }
