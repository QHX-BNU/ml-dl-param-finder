"""Tests for configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.utils.config import load_config, get_nested


@pytest.fixture
def sample_config_path(tmp_path: Path) -> Path:
    """Create a minimal YAML config for testing."""
    cfg = {
        "data": {"path": "data/test.csv", "target": "label"},
        "task": {"type": "classification", "metric": "accuracy"},
        "model": {"family": "ml", "name": "random_forest"},
        "search": {"algorithm": "optuna", "n_trials": 5},
        "split": {"train_size": 0.7, "val_size": 0.15, "test_size": 0.15},
        "runtime": {"seed": 42, "output_dir": "outputs"},
    }
    path = tmp_path / "test_config.yaml"
    with open(path, "w") as f:
        yaml.dump(cfg, f)
    return path


class TestLoadConfig:
    """Tests for load_config."""

    def test_returns_dict(self, sample_config_path: Path) -> None:
        """load_config should return a dictionary."""
        result = load_config(sample_config_path)
        assert isinstance(result, dict)

    def test_has_required_keys(self, sample_config_path: Path) -> None:
        """Config should contain all required top-level keys."""
        result = load_config(sample_config_path)
        required_keys = ["data", "task", "model", "search", "split", "runtime"]
        for key in required_keys:
            assert key in result, f"Missing required key: {key}"

    def test_data_section(self, sample_config_path: Path) -> None:
        """Data section should have path and target."""
        result = load_config(sample_config_path)
        assert "path" in result["data"]
        assert "target" in result["data"]

    def test_model_section(self, sample_config_path: Path) -> None:
        """Model section should have family and name."""
        result = load_config(sample_config_path)
        assert "family" in result["model"]
        assert "name" in result["model"]

    def test_defaults_applied(self, sample_config_path: Path) -> None:
        """Default values should be merged for missing fields."""
        result = load_config(sample_config_path)
        # These should come from defaults if not in the file
        assert "seed" in result["runtime"]
        assert isinstance(result["runtime"]["seed"], int)

    def test_file_not_found(self) -> None:
        """Should raise FileNotFoundError for missing config."""
        with pytest.raises(FileNotFoundError):
            load_config("nonexistent_config.yaml")

    def test_real_config_ml(self) -> None:
        """Should load the actual ML config file if it exists."""
        path = Path("configs/ml_random_forest.yaml")
        if path.exists():
            result = load_config(path)
            assert result["model"]["family"] == "ml"
            assert result["model"]["name"] == "random_forest"

    def test_real_config_dl(self) -> None:
        """Should load the actual DL config file if it exists."""
        path = Path("configs/dl_mlp.yaml")
        if path.exists():
            result = load_config(path)
            assert result["model"]["family"] == "dl"
            assert result["model"]["name"] == "tabular_mlp"


class TestGetNested:
    """Tests for get_nested dot-notation access."""

    def test_simple_path(self) -> None:
        cfg = {"a": {"b": {"c": 42}}}
        assert get_nested(cfg, "a.b.c") == 42

    def test_missing_key_returns_default(self) -> None:
        cfg = {"a": 1}
        assert get_nested(cfg, "a.b.c", default=None) is None

    def test_missing_key_returns_specified_default(self) -> None:
        cfg = {"a": 1}
        assert get_nested(cfg, "x", default="fallback") == "fallback"

    def test_top_level_key(self) -> None:
        cfg = {"name": "test"}
        assert get_nested(cfg, "name") == "test"
