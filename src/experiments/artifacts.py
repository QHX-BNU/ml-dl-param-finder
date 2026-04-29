"""Model artifact saving and loading utilities.

Supports sklearn (.joblib) and PyTorch (.pt) model formats.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib


def save_model_artifact(
    model: Any,
    path: str | Path,
    model_type: str = "sklearn",
) -> None:
    """Save a trained model to disk.

    Parameters
    ----------
    model : Any
        The model to save. For sklearn, any estimator. For PyTorch, an nn.Module.
    path : str or Path
        Destination file path (should end in .joblib or .pt).
    model_type : str
        Either ``'sklearn'`` or ``'torch'``.

    Raises
    ------
    ValueError
        If *model_type* is not ``'sklearn'`` or ``'torch'``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if model_type == "sklearn":
        joblib.dump(model, path)
    elif model_type == "torch":
        import torch

        torch.save(model.state_dict(), path)
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}. Use 'sklearn' or 'torch'.")


def load_model_artifact(
    path: str | Path,
    model_class: Any | None = None,
    model_type: str = "sklearn",
) -> Any:
    """Load a saved model from disk.

    Parameters
    ----------
    path : str or Path
        Path to the saved model file.
    model_class : type, optional
        For PyTorch models, the ``nn.Module`` class to instantiate.
        Ignored for sklearn models.
    model_type : str
        Either ``'sklearn'`` or ``'torch'``.

    Returns
    -------
    Any
        The loaded model.

    Raises
    ------
    ValueError
        If *model_type* is not ``'sklearn'`` or ``'torch'``.
    FileNotFoundError
        If the model file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    if model_type == "sklearn":
        return joblib.load(path)
    elif model_type == "torch":
        import torch

        if model_class is None:
            raise ValueError("model_class is required for loading PyTorch models.")
        model = model_class()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        return model
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}. Use 'sklearn' or 'torch'.")
