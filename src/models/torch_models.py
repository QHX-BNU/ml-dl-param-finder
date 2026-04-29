"""PyTorch model definitions for tabular data."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class TabularMLP(nn.Module):
    """Configurable multi-layer perceptron for tabular classification.

    Architecture per hidden layer: ``Linear -> BatchNorm -> ReLU -> Dropout``.
    Final layer: ``Linear -> output``.

    Parameters
    ----------
    input_dim : int
        Number of input features.
    hidden_dims : sequence of int
        Sizes of hidden layers, e.g. ``[128, 64, 32]``.
    output_dim : int
        Number of output classes.
    dropout : float
        Dropout probability (default 0.3).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        output_dim: int,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        prev_dim = input_dim

        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(p=dropout),
            ])
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(batch_size, input_dim)``.

        Returns
        -------
        torch.Tensor
            Logits of shape ``(batch_size, output_dim)``.
        """
        return self.network(x)
