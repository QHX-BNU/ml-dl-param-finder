"""CSV data loading with automatic feature / target separation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_csv(path: str | Path, target: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load a CSV file and separate features from the target column.

    Parameters
    ----------
    path : str or Path
        Path to the CSV file.
    target : str
        Name of the target column.

    Returns
    -------
    X : pd.DataFrame
        Feature dataframe (all columns except *target*).
    y : pd.Series
        Target series.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If *target* is not found in the CSV columns.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(path)

    if target not in df.columns:
        raise ValueError(
            f"Target column '{target}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    X = df.drop(columns=[target])
    y = df[target]

    return X, y
