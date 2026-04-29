"""Classification evaluation metrics and formatting utilities."""

from __future__ import annotations

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def compute_classification_metrics(y_true, y_pred) -> dict[str, float]:
    """Compute standard classification metrics (weighted averages).

    Parameters
    ----------
    y_true : array-like
        Ground-truth labels.
    y_pred : array-like
        Predicted labels.

    Returns
    -------
    dict[str, float]
        Dictionary with keys ``accuracy``, ``precision``, ``recall``, ``f1``.
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def format_metrics(metrics: dict[str, float]) -> str:
    """Pretty-print a metrics dictionary for logging.

    Parameters
    ----------
    metrics : dict[str, float]
        Metric name → value mapping.

    Returns
    -------
    str
        Formatted multi-line string, e.g.::

            accuracy : 0.9500
            precision: 0.9512
            recall   : 0.9500
            f1       : 0.9498
    """
    max_key_len = max(len(k) for k in metrics) if metrics else 0
    lines = [f"{k:<{max_key_len}}: {v:.4f}" for k, v in metrics.items()]
    return "\n".join(lines)
