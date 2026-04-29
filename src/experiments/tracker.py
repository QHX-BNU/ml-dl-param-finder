"""ExperimentTracker: organises all artefacts for a single experiment run.

Each run writes to ``outputs/{experiment_id}/`` and produces:

- config.yaml
- run.log
- trials.csv
- best_params.json
- metrics.json
- best_model.joblib or best_model.pt
- training_history.csv (optional, for DL)
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from src.experiments.artifacts import save_model_artifact
from src.utils.io import ensure_dir, save_json
from src.utils.logging import setup_logger


def generate_experiment_id(model_name: str) -> str:
    """Create an experiment id in the form ``{model_name}_{YYYYMMDD}_{HHMMSS}``.

    Parameters
    ----------
    model_name : str
        Short identifier for the model (e.g. ``'random_forest'``).

    Returns
    -------
    str
        Unique experiment identifier.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{model_name}_{timestamp}"


class ExperimentTracker:
    """Manages the output directory and all artefacts for one run.

    Parameters
    ----------
    experiment_id : str
        Unique identifier for this run (e.g. ``'random_forest_20260429_143000'``).
    output_dir : str
        Root output directory (default ``'outputs'``).
    """

    def __init__(self, experiment_id: str, output_dir: str = "outputs") -> None:
        self.experiment_id: str = experiment_id
        self.output_dir: Path = ensure_dir(Path(output_dir) / experiment_id)
        self._logger: logging.Logger | None = None

    # ── config ──────────────────────────────────────────────────────────

    def save_config(self, config: dict[str, Any]) -> None:
        """Save the run configuration as ``config.yaml``."""
        import yaml

        config_path = self.output_dir / "config.yaml"
        with open(config_path, "w", encoding="utf-8") as fh:
            yaml.dump(config, fh, default_flow_style=False, allow_unicode=True)

    # ── logging ─────────────────────────────────────────────────────────

    def setup_logger(self) -> logging.Logger:
        """Create (or return existing) logger that writes to ``run.log``.

        Returns
        -------
        logging.Logger
            Configured logger instance.
        """
        if self._logger is None:
            log_path = self.output_dir / "run.log"
            self._logger = setup_logger(self.experiment_id, log_file=log_path)
        return self._logger

    # ── trial data ──────────────────────────────────────────────────────

    def save_trials(self, trials_df: Any) -> None:
        """Save Optuna trial history as ``trials.csv``.

        Parameters
        ----------
        trials_df : pandas.DataFrame
            DataFrame of trial results.
        """
        path = self.output_dir / "trials.csv"
        trials_df.to_csv(path, index=False)

    # ── best params ─────────────────────────────────────────────────────

    def save_best_params(self, params: dict[str, Any]) -> None:
        """Save the best hyperparameters as ``best_params.json``."""
        save_json(params, self.output_dir / "best_params.json")

    # ── metrics ─────────────────────────────────────────────────────────

    def save_metrics(self, metrics: dict[str, Any]) -> None:
        """Save evaluation metrics as ``metrics.json``."""
        save_json(metrics, self.output_dir / "metrics.json")

    # ── training history (DL) ───────────────────────────────────────────

    def save_training_history(self, history: dict[str, list[float]]) -> None:
        """Save per-epoch training history as ``training_history.csv``.

        Parameters
        ----------
        history : dict[str, list[float]]
            Keys are column names (e.g. ``train_loss``, ``val_loss``),
            values are lists of per-epoch values.
        """
        import pandas as pd

        path = self.output_dir / "training_history.csv"
        pd.DataFrame(history).to_csv(path, index_label="epoch")

    # ── model saving ────────────────────────────────────────────────────

    def save_model(self, model: Any, filename: str, model_type: str = "sklearn") -> None:
        """Save a trained model to the experiment output directory.

        Parameters
        ----------
        model : Any
            The model instance to save.
        filename : str
            Filename for the model (e.g. ``'best_model.joblib'`` or ``'best_model.pt'``).
        model_type : str
            ``'sklearn'`` for joblib, ``'torch'`` for PyTorch state_dict.
        """
        path = self.output_dir / filename
        save_model_artifact(model, path, model_type=model_type)

    # ── accessors ───────────────────────────────────────────────────────

    def get_output_dir(self) -> str:
        """Return the experiment output directory path.

        Returns
        -------
        str
            Absolute path to the output directory.
        """
        return str(self.output_dir.resolve())
