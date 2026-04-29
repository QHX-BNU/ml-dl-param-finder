"""Optuna-based hyperparameter search utilities."""

from __future__ import annotations

import json
from typing import Any

import optuna
import pandas as pd


# ---------------------------------------------------------------------------
# Metric direction helper
# ---------------------------------------------------------------------------

def get_direction(metric: str) -> str:
    """Return Optuna direction for a given metric name.

    Parameters
    ----------
    metric : str
        Metric name (e.g. ``'accuracy'``, ``'val_loss'``).

    Returns
    -------
    str
        ``'maximize'`` or ``'minimize'``.
    """
    maximize_metrics = {
        "accuracy", "f1", "f1_macro", "f1_weighted",
        "precision", "recall", "auc", "roc_auc",
    }
    minimize_metrics = {"loss", "val_loss", "mse", "mae", "rmse", "log_loss"}

    metric_lower = metric.lower()
    if metric_lower in maximize_metrics:
        return "maximize"
    if metric_lower in minimize_metrics:
        return "minimize"
    return "maximize"


# ---------------------------------------------------------------------------
# Search-space parsing (dict-based format from models/search_spaces.py)
# ---------------------------------------------------------------------------

def suggest_params_from_space(
    trial: optuna.Trial,
    search_space: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Suggest parameters from a search-space definition dict.

    Each entry in *search_space* has the form::

        {"type": "int",   "low": 10, "high": 500}
        {"type": "float", "low": 0.0, "high": 1.0, "log": False}
        {"type": "categorical", "choices": [...]}

    Parameters
    ----------
    trial : optuna.Trial
        Current Optuna trial.
    search_space : dict
        Mapping ``{param_name: spec_dict, ...}``.

    Returns
    -------
    dict
        ``{param_name: suggested_value, ...}``.

    Raises
    ------
    ValueError
        If a spec type is unknown.
    """
    params: dict[str, Any] = {}
    for name, spec in search_space.items():
        ptype = spec["type"]

        if ptype == "int":
            low, high = spec["low"], spec["high"]
            step = spec.get("step", 1)
            if spec.get("none_prob", 0) > 0:
                include_none = trial.suggest_categorical(f"{name}_none", [True, False])
                if include_none:
                    params[name] = None
                else:
                    params[name] = trial.suggest_int(name, low, high, step=step)
            else:
                params[name] = trial.suggest_int(name, low, high, step=step)

        elif ptype == "float":
            low, high = spec["low"], spec["high"]
            log = spec.get("log", False)
            step = spec.get("step", None)
            if step is not None:
                params[name] = trial.suggest_float(name, low, high, step=step)
            else:
                params[name] = trial.suggest_float(name, low, high, log=log)

        elif ptype == "categorical":
            choices = spec["choices"]
            # Optuna requires categorical choices to be simple scalars.
            # If choices contain lists/tuples, serialize them to JSON strings.
            has_complex = any(isinstance(c, (list, tuple)) for c in choices)
            if has_complex:
                str_choices = [json.dumps(c) for c in choices]
                chosen = trial.suggest_categorical(name, str_choices)
                params[name] = json.loads(chosen)
            else:
                params[name] = trial.suggest_categorical(name, choices)

        else:
            raise ValueError(f"Unknown search-space type '{ptype}' for param '{name}'")

    return params


# ---------------------------------------------------------------------------
# OptunaSearcher
# ---------------------------------------------------------------------------

class OptunaSearcher:
    """Thin wrapper around Optuna studies with search-space awareness.

    Parameters
    ----------
    search_space : dict
        Mapping ``{param_name: spec_dict}`` — see
        :func:`suggest_params_from_space` for the expected format.
    direction : str
        ``'maximize'`` or ``'minimize'``.
    """

    def __init__(
        self,
        search_space: dict[str, dict[str, Any]],
        direction: str = "maximize",
    ) -> None:
        self.search_space = search_space
        self.direction = direction

    # ------------------------------------------------------------------
    # Study creation
    # ------------------------------------------------------------------

    def create_study(
        self,
        n_trials: int = 20,
        study_name: str | None = None,
        pruner: optuna.pruners.BasePruner | None = None,
    ) -> optuna.Study:
        """Create and return an Optuna study.

        Parameters
        ----------
        n_trials : int
            Maximum number of trials (stored for reference; does not
            limit the study object itself).
        study_name : str, optional
            Human-readable study name.
        pruner : optuna.pruners.BasePruner, optional
            Pruning algorithm.  Defaults to :class:`MedianPruner`.

        Returns
        -------
        optuna.Study
            Ready-to-use Optuna study.
        """
        if pruner is None:
            pruner = optuna.pruners.MedianPruner()

        study = optuna.create_study(
            direction=self.direction,
            study_name=study_name,
            pruner=pruner,
        )
        return study

    # ------------------------------------------------------------------
    # Parameter suggestion
    # ------------------------------------------------------------------

    def suggest_params(self, trial: optuna.Trial) -> dict[str, Any]:
        """Suggest all parameters for one trial.

        Parameters
        ----------
        trial : optuna.Trial
            Current Optuna trial.

        Returns
        -------
        dict
            ``{param_name: suggested_value, ...}``.
        """
        return suggest_params_from_space(trial, self.search_space)

    # ------------------------------------------------------------------
    # Results extraction
    # ------------------------------------------------------------------

    @staticmethod
    def get_results(study: optuna.Study) -> dict[str, Any]:
        """Extract key results from a finished study.

        Parameters
        ----------
        study : optuna.Study
            Completed Optuna study.

        Returns
        -------
        dict
            Keys: ``best_params``, ``best_value``, ``trials_df``.
        """
        trials_df = study.trials_dataframe()
        return {
            "best_params": study.best_params,
            "best_value": study.best_value,
            "trials_df": trials_df,
        }
