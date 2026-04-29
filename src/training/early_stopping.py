"""Early stopping utility for PyTorch training."""

from __future__ import annotations

import copy

import torch.nn as nn


class EarlyStopping:
    """Stop training when validation loss stops improving.

    Parameters
    ----------
    patience : int
        Number of epochs with no improvement before stopping (default 10).
    min_delta : float
        Minimum decrease in loss to qualify as an improvement (default 0.001).
    """

    def __init__(self, patience: int = 10, min_delta: float = 0.001) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.counter: int = 0
        self.best_loss: float | None = None
        self.should_stop: bool = False
        self._best_state: dict | None = None

    def __call__(self, val_loss: float) -> bool:
        """Update state with a new validation loss and return whether to stop.

        Parameters
        ----------
        val_loss : float
            Current epoch's validation loss.

        Returns
        -------
        bool
            ``True`` if training should stop.
        """
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop

    def save_checkpoint(self, model: nn.Module) -> None:
        """Save the model's current state dict as the best checkpoint.

        Parameters
        ----------
        model : nn.Module
            The model whose weights to snapshot.
        """
        self._best_state = copy.deepcopy(model.state_dict())

    def load_checkpoint(self, model: nn.Module) -> None:
        """Load the best checkpoint back into *model*.

        Parameters
        ----------
        model : nn.Module
            The model to restore.

        Raises
        ------
        RuntimeError
            If ``save_checkpoint`` was never called.
        """
        if self._best_state is None:
            raise RuntimeError("No checkpoint available – save_checkpoint() was never called.")
        model.load_state_dict(self._best_state)
