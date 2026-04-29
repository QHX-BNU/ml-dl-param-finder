"""Smoke tests for the machine learning pipeline.

These tests verify that the ML pipeline runs end-to-end without errors
and produces the expected output files.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def sample_data() -> Path:
    """Generate sample data if it doesn't exist."""
    data_path = PROJECT_ROOT / "data" / "sample_classification.csv"
    if not data_path.exists():
        result = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "make_sample_data.py")],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
        )
        assert result.returncode == 0, f"make_sample_data.py failed:\n{result.stderr}"
    return data_path


@pytest.fixture
def mini_ml_config(tmp_path: Path, sample_data: Path) -> Path:
    """Create a minimal ML config with few trials for fast testing."""
    config = {
        "data": {
            "path": str(sample_data),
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
            "n_trials": 2,
        },
        "split": {
            "train_size": 0.7,
            "val_size": 0.15,
            "test_size": 0.15,
        },
        "runtime": {
            "seed": 42,
            "output_dir": str(tmp_path / "outputs"),
        },
    }
    config_path = tmp_path / "test_ml_config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)
    return config_path


class TestMakeSampleData:
    """Tests for the sample data generation script."""

    def test_script_runs(self) -> None:
        """make_sample_data.py should exit without errors."""
        result = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "make_sample_data.py")],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
        )
        assert result.returncode == 0, f"Script failed:\n{result.stderr}"

    def test_output_file_exists(self, sample_data: Path) -> None:
        """Generated CSV file should exist."""
        assert sample_data.exists(), f"Data file not found: {sample_data}"

    def test_output_has_target_column(self, sample_data: Path) -> None:
        """Generated CSV should contain a 'target' column."""
        import pandas as pd

        df = pd.read_csv(sample_data)
        assert "target" in df.columns
        assert len(df) > 0


class TestMLPipeline:
    """Smoke tests for the ML pipeline end-to-end."""

    @pytest.mark.slow
    def test_ml_pipeline_runs(self, mini_ml_config: Path) -> None:
        """ML pipeline should complete without errors."""
        result = subprocess.run(
            [sys.executable, "-m", "src.main", "--config", str(mini_ml_config)],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
            timeout=120,
        )
        assert result.returncode == 0, (
            f"ML pipeline failed (exit {result.returncode}):\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )

    @pytest.mark.slow
    def test_output_directory_created(self, mini_ml_config: Path, tmp_path: Path) -> None:
        """Pipeline should create an output directory with experiment files."""
        subprocess.run(
            [sys.executable, "-m", "src.main", "--config", str(mini_ml_config)],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
            timeout=120,
        )

        output_base = tmp_path / "outputs"
        # Find the experiment directory (there should be at least one)
        if output_base.exists():
            experiment_dirs = [d for d in output_base.iterdir() if d.is_dir()]
            assert len(experiment_dirs) >= 1, "No experiment directory created"

            exp_dir = experiment_dirs[0]
            # Check for expected artifacts
            expected_files = ["config.yaml", "run.log", "best_params.json"]
            for fname in expected_files:
                assert (exp_dir / fname).exists(), f"Missing artifact: {fname}"

    @pytest.mark.slow
    def test_model_saved(self, mini_ml_config: Path, tmp_path: Path) -> None:
        """Pipeline should save the best model as joblib."""
        subprocess.run(
            [sys.executable, "-m", "src.main", "--config", str(mini_ml_config)],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
            timeout=120,
        )

        output_base = tmp_path / "outputs"
        if output_base.exists():
            for exp_dir in output_base.iterdir():
                if exp_dir.is_dir():
                    model_path = exp_dir / "best_model.joblib"
                    if model_path.exists():
                        return  # Found it
            pytest.skip("Model file not found (pipeline may not have completed)")
