"""CLI entry point for ml-dl-param-finder.

Orchestrates the full pipeline:
  1. Load config
  2. Set seed for reproducibility
  3. Create experiment tracker
  4. Run hyperparameter search (ML or DL)
  5. Save all experiment artifacts

Usage::

    python -m src.main --config configs/ml_random_forest.yaml
    python -m src.main --config configs/dl_mlp.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import load_config
from src.utils.logging import setup_logger
from src.utils.seed import set_seed


def _build_experiment_id(config: dict[str, Any]) -> str:
    """Create a unique experiment identifier from config and timestamp.

    Parameters
    ----------
    config : dict
        Configuration dictionary.

    Returns
    -------
    str
        Experiment identifier like ``ml_random_forest_20260429_143000``.
    """
    from src.experiments.tracker import generate_experiment_id

    model_name = config.get("model", {}).get("name", "unknown")
    family = config.get("model", {}).get("family", "unknown")
    return generate_experiment_id(f"{family}_{model_name}")


def _save_results(
    tracker: Any,
    search_result: dict[str, Any],
    config: dict[str, Any],
    logger: Any,
) -> None:
    """Save all experiment artifacts using the tracker.

    Parameters
    ----------
    tracker : ExperimentTracker
        Tracker instance for this experiment.
    search_result : dict
        Results from ``run_search``.
    config : dict
        Original configuration dictionary.
    logger : logging.Logger
        Logger instance.
    """
    # Filter out Optuna helper params (e.g. 'max_depth_none') that are
    # used internally by search spaces but not real model parameters.
    raw_params = search_result.get("best_params", {})
    best_params = {k: v for k, v in raw_params.items() if not k.endswith("_none")}

    best_model = search_result.get("best_model")
    trials_df = search_result.get("trials_df", pd.DataFrame())
    metrics = search_result.get("metrics", {})
    model_family = search_result.get("model_family", "ml")

    # Save config
    tracker.save_config(config)

    # Save search results
    tracker.save_best_params(best_params)
    if isinstance(trials_df, pd.DataFrame) and not trials_df.empty:
        tracker.save_trials(trials_df)
    tracker.save_metrics(metrics)

    # Save best model
    if best_model is not None:
        if model_family == "ml":
            tracker.save_model(best_model, "best_model.joblib", model_type="sklearn")
            logger.info("Saved best model: best_model.joblib")
        else:
            tracker.save_model(best_model, "best_model.pt", model_type="torch")
            logger.info("Saved best model: best_model.pt")

    logger.info("Best parameters: %s", best_params)
    logger.info("Metrics: %s", metrics)


def _print_summary(
    experiment_id: str,
    config: dict[str, Any],
    search_result: dict[str, Any],
    output_dir: Path,
) -> None:
    """Print a human-readable summary of the experiment.

    Parameters
    ----------
    experiment_id : str
        Experiment identifier.
    config : dict
        Configuration dictionary.
    search_result : dict
        Results from ``run_search``.
    output_dir : Path
        Experiment output directory.
    """
    best_params = search_result.get("best_params", {})
    metrics = search_result.get("metrics", {})
    trials_df = search_result.get("trials_df", pd.DataFrame())
    n_trials = len(trials_df) if isinstance(trials_df, pd.DataFrame) else 0

    print("\n" + "=" * 60)
    print(f"  Experiment : {experiment_id}")
    print(f"  Model      : {config['model']['name']} ({config['model']['family']})")
    print(f"  Trials     : {n_trials}")
    print(f"  Best params: {best_params}")
    print(f"  Metrics    : {metrics}")
    print(f"  Output     : {output_dir}")
    print("=" * 60 + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Parameters
    ----------
    argv : list[str], optional
        Argument list (defaults to ``sys.argv[1:]``).

    Returns
    -------
    argparse.Namespace
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="ml-dl-param-finder: Automatic hyperparameter search.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML configuration file.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Main entry point.

    Parameters
    ----------
    argv : list[str], optional
        Command-line arguments. Defaults to ``sys.argv[1:]``.
    """
    from src.experiments.tracker import ExperimentTracker
    from src.optimization.search_runner import run_search

    args = parse_args(argv)

    # Load config
    config = load_config(args.config)

    # Set seed
    seed = config["runtime"]["seed"]
    set_seed(seed)

    # Create experiment ID and output directory
    experiment_id = _build_experiment_id(config)
    output_base = config["runtime"]["output_dir"]

    # Set up logger
    output_dir = Path(output_base) / experiment_id
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / "run.log"
    logger = setup_logger("ml_dl_param_finder", log_file=log_file)
    logger.info("Starting experiment: %s", experiment_id)
    logger.info("Config: %s", args.config)
    logger.info("Seed: %d", seed)

    try:
        # Inject log file path for search runner
        config["_log_file"] = str(log_file)

        # Run hyperparameter search (handles data loading, splitting, etc.)
        logger.info("Running hyperparameter search...")
        search_result = run_search(config)

        # Create tracker and save all artifacts
        tracker = ExperimentTracker(experiment_id, output_base)
        _save_results(tracker, search_result, config, logger)

        # Print summary
        _print_summary(experiment_id, config, search_result, output_dir)

    except Exception:
        logger.exception("Pipeline failed")
        sys.exit(1)

    logger.info("Experiment completed: %s", experiment_id)


if __name__ == "__main__":
    main()
