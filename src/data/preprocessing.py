"""Feature preprocessing with automatic column type detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build a ColumnTransformer that handles numerical and categorical features.

    Detection rules:
    - Numerical: columns with ``np.number`` dtype.
    - Categorical: all other columns (object, category, bool, etc.).

    Processing pipelines:
    - Numerical: SimpleImputer(median) → StandardScaler
    - Categorical: SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown='ignore')

    Parameters
    ----------
    X : pd.DataFrame
        Feature dataframe used to detect column types.

    Returns
    -------
    ColumnTransformer
        An *unfitted* ColumnTransformer ready for ``fit_transform`` / ``transform``.
    """
    num_cols: list[str] = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols: list[str] = X.select_dtypes(exclude=[np.number]).columns.tolist()

    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if num_cols:
        num_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num", num_pipeline, num_cols))

    if cat_cols:
        cat_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipeline, cat_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    return preprocessor


def apply_preprocessor(
    preprocessor: ColumnTransformer,
    X: pd.DataFrame,
    *,
    fit: bool = False,
) -> np.ndarray:
    """Apply a preprocessor to feature data.

    Parameters
    ----------
    preprocessor : ColumnTransformer
        The preprocessor (fitted or unfitted).
    X : pd.DataFrame
        Features to transform.
    fit : bool
        If ``True``, call ``fit_transform``; otherwise call ``transform``.

    Returns
    -------
    np.ndarray
        Transformed feature matrix.
    """
    if fit:
        return preprocessor.fit_transform(X)
    return preprocessor.transform(X)
