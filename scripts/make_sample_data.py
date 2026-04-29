"""Generate a synthetic classification dataset for testing.

Creates a CSV file with a mix of numerical and categorical-like features
suitable for both ML and DL pipelines.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification


def make_sample_data(
    n_samples: int = 1000,
    n_features: int = 10,
    n_informative: int = 6,
    n_classes: int = 3,
    seed: int = 42,
    output_path: str = "data/sample_classification.csv",
) -> Path:
    """Generate a synthetic classification dataset and save as CSV.

    Parameters
    ----------
    n_samples : int
        Number of samples to generate.
    n_features : int
        Total number of features (numerical + categorical).
    n_informative : int
        Number of informative features.
    n_classes : int
        Number of target classes.
    seed : int
        Random seed for reproducibility.
    output_path : str
        Path where the CSV file will be saved.

    Returns
    -------
    Path
        Path to the saved CSV file.
    """
    rng = np.random.RandomState(seed)

    # Generate base features (all numerical)
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=2,
        n_classes=n_classes,
        random_state=seed,
    )

    # Create DataFrame with descriptive column names
    feature_names = [f"num_{i}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_names)

    # Convert some features to categorical-like (ordinal encoded as strings)
    n_categorical = min(3, n_features // 3)
    categorical_cols = []
    for i in range(n_categorical):
        col_name = f"cat_{i}"
        # Bin numerical feature into 3-5 categories
        n_bins = rng.choice([3, 4, 5])
        binned = pd.qcut(df[feature_names[i]], q=n_bins, labels=False, duplicates="drop")
        # Map to category labels
        categories = [f"cat_{i}_level_{j}" for j in range(n_bins)]
        df[col_name] = binned.map(lambda x, cats=categories: cats[int(x)])
        categorical_cols.append(col_name)

    # Drop original numerical columns that were converted to categorical
    df = df.drop(columns=[feature_names[i] for i in range(n_categorical)])

    # Add target column
    df["target"] = y

    # Add some missing values (5%) to make it more realistic
    mask = rng.random(df.shape) < 0.05
    # Don't add missing values to target
    mask[:, -1] = False
    # Don't add missing values to categorical columns
    for col in categorical_cols:
        col_idx = df.columns.get_loc(col)
        mask[:, col_idx] = False
    df = df.mask(pd.DataFrame(mask, columns=df.columns))

    # Save to CSV
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"Generated dataset: {df.shape[0]} samples, {df.shape[1] - 1} features")
    print(f"  - Numerical features: {n_features - n_categorical}")
    print(f"  - Categorical features: {n_categorical}")
    print(f"  - Classes: {n_classes}")
    print(f"  - Target distribution: {dict(df['target'].value_counts().sort_index())}")
    print(f"  - Saved to: {out}")

    return out


def main() -> None:
    """CLI entry point for sample data generation."""
    parser = argparse.ArgumentParser(
        description="Generate a synthetic classification dataset.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=1000,
        help="Number of samples (default: 1000)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/sample_classification.csv",
        help="Output CSV path (default: data/sample_classification.csv)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    args = parser.parse_args()

    make_sample_data(
        n_samples=args.n_samples,
        seed=args.seed,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
