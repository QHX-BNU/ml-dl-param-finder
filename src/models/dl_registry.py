"""Deep learning model registry and search-space definitions."""

from __future__ import annotations

import torch.nn as nn

from src.models.torch_models import TabularMLP


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

_MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "tabular_mlp": TabularMLP,
}


def get_model(
    name: str,
    input_dim: int,
    output_dim: int,
    **kwargs,
) -> nn.Module:
    """Instantiate a registered PyTorch model.

    Parameters
    ----------
    name : str
        Model name (currently ``'tabular_mlp'``).
    input_dim : int
        Number of input features.
    output_dim : int
        Number of output classes.
    **kwargs
        Extra keyword arguments forwarded to the model constructor
        (e.g. ``hidden_dims``, ``dropout``).

    Returns
    -------
    nn.Module
        Instantiated model.

    Raises
    ------
    ValueError
        If *name* is not in the registry.
    """
    if name not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unknown DL model '{name}'. Available: {list(_MODEL_REGISTRY)}"
        )
    return _MODEL_REGISTRY[name](
        input_dim=input_dim, output_dim=output_dim, **kwargs
    )


# ---------------------------------------------------------------------------
# Search spaces for Optuna
# ---------------------------------------------------------------------------

def get_search_space(name: str) -> dict:
    """Return a descriptor dict for the Optuna search space.

    The caller (optimization layer) interprets this dict to call the
    appropriate ``trial.suggest_*`` methods.

    Parameters
    ----------
    name : str
        Model name.

    Returns
    -------
    dict
        Mapping from parameter name to its search specification.

    Raises
    ------
    ValueError
        If *name* has no defined search space.
    """
    if name == "tabular_mlp":
        return {
            "hidden_dims": {
                "type": "categorical",
                "choices": [
                    [64],
                    [128, 64],
                    [128, 64, 32],
                    [256, 128, 64],
                ],
            },
            "dropout": {
                "type": "float",
                "low": 0.1,
                "high": 0.5,
                "step": 0.1,
            },
            "lr": {
                "type": "float",
                "low": 1e-4,
                "high": 1e-2,
                "log": True,
            },
            "batch_size": {
                "type": "categorical",
                "choices": [16, 32, 64, 128],
            },
            "weight_decay": {
                "type": "float",
                "low": 1e-6,
                "high": 1e-3,
                "log": True,
            },
        }

    raise ValueError(f"No search space defined for DL model '{name}'")
