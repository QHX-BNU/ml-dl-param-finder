"""Three-way data splitting: train / validation / test."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def split_data(
    X: Any,
    y: Any,
    train_size: float = 0.7,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Split features and target into train / validation / test sets.

    The split is performed in two stages to guarantee exact ratios:
    1. ``(train_size + val_size)`` vs ``test_size``
    2. ``train_size`` vs ``val_size`` (relative to the first split)

    Parameters
    ----------
    X : array-like or pd.DataFrame
        Feature matrix.
    y : array-like or pd.Series
        Target vector.
    train_size : float
        Fraction of data for training (default 0.7).
    val_size : float
        Fraction of data for validation (default 0.15).
    test_size : float
        Fraction of data for testing (default 0.15).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    X_train, X_val, X_test, y_train, y_val, y_test
        The six split partitions.
    """
    assert abs(train_size + val_size + test_size - 1.0) < 1e-6, (
        f"Sizes must sum to 1.0, got {train_size + val_size + test_size}"
    )

    relative_val = val_size / (train_size + val_size)

    # Stage 1: separate out the test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    # Stage 2: split remaining into train and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=relative_val,
        random_state=seed,
        stratify=y_temp,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test
