"""Training and evaluation loops for deep learning models."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.training.early_stopping import EarlyStopping


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_dl_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    params: dict[str, Any],
    device: torch.device,
    logger: logging.Logger | None = None,
) -> tuple[nn.Module, dict[str, list[float]]]:
    """Train a PyTorch model with early stopping.

    Parameters
    ----------
    model : nn.Module
        Model to train (will be moved to *device*).
    train_loader : DataLoader
        Training data loader.
    val_loader : DataLoader
        Validation data loader.
    params : dict
        Training hyper-parameters.  Expected keys (all optional with defaults):

        - ``epochs`` (int, default 100)
        - ``lr`` (float, default 1e-3)
        - ``weight_decay`` (float, default 1e-4)
        - ``patience`` (int, default 10)
        - ``min_delta`` (float, default 0.001)
    device : torch.device
        Device to train on.
    logger : logging.Logger, optional
        Logger for progress messages.

    Returns
    -------
    tuple[nn.Module, dict]
        The trained model (with best weights restored) and a history dict
        containing lists: ``train_loss``, ``val_loss``, ``val_accuracy``.
    """
    epochs = params.get("epochs", 100)
    lr = params.get("lr", 1e-3)
    weight_decay = params.get("weight_decay", 1e-4)
    patience = params.get("patience", 10)
    min_delta = params.get("min_delta", 0.001)

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    early_stopping = EarlyStopping(patience=patience, min_delta=min_delta)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
    }

    _log = logger or logging.getLogger(__name__)

    for epoch in range(1, epochs + 1):
        # ---- train ----
        model.train()
        running_loss = 0.0
        n_samples = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * X_batch.size(0)
            n_samples += X_batch.size(0)

        train_loss = running_loss / n_samples

        # ---- validate ----
        val_loss, val_acc = _evaluate_on_loader(
            model, val_loader, criterion, device
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        _log.info(
            "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_acc=%.4f",
            epoch, epochs, train_loss, val_loss, val_acc,
        )

        # ---- early stopping ----
        if early_stopping(val_loss):
            _log.info("Early stopping triggered at epoch %d", epoch)
            break

        early_stopping.save_checkpoint(model)

    # Restore best weights
    early_stopping.load_checkpoint(model)
    return model, history


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_dl_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Compute classification metrics on a test set.

    Parameters
    ----------
    model : nn.Module
        Trained model.
    test_loader : DataLoader
        Test data loader.
    device : torch.device
        Device for inference.

    Returns
    -------
    dict[str, float]
        Dictionary with keys ``accuracy``, ``precision``, ``recall``, ``f1``.
    """
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            logits = model(X_batch)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(y_batch.numpy().tolist())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)

    accuracy = float(np.mean(y_true == y_pred))

    # Per-class metrics (macro-averaged, handles binary & multi-class)
    classes = np.unique(y_true)
    precisions, recalls, f1s = [], [], []

    for cls in classes:
        tp = int(np.sum((y_pred == cls) & (y_true == cls)))
        fp = int(np.sum((y_pred == cls) & (y_true != cls)))
        fn = int(np.sum((y_pred != cls) & (y_true == cls)))

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    return {
        "accuracy": accuracy,
        "precision": float(np.mean(precisions)),
        "recall": float(np.mean(recalls)),
        "f1": float(np.mean(f1s)),
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _evaluate_on_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Return (loss, accuracy) on a DataLoader."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            running_loss += loss.item() * X_batch.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            total += y_batch.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy
