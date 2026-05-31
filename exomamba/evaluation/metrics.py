"""Evaluation metrics for ExoMamba.

Classification metrics: AUC-ROC, Precision, Recall, F1, Average Precision
Calibration metrics: ECE, MCE, Brier Score, Reliability Diagram data
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Compute all classification metrics.

    Args:
        y_true: Ground truth labels (0 or 1).
        y_pred_proba: Predicted probabilities.
        threshold: Classification threshold.

    Returns:
        Dictionary of metric name → value.
    """
    y_pred = (y_pred_proba >= threshold).astype(int)

    metrics = {
        "auc_roc": roc_auc_score(y_true, y_pred_proba),
        "average_precision": average_precision_score(y_true, y_pred_proba),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "threshold": threshold,
        "n_samples": len(y_true),
        "n_positive": int(y_true.sum()),
        "n_negative": int((1 - y_true).sum()),
    }

    return metrics


def find_optimal_threshold(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    metric: str = "f1",
) -> float:
    """Find the threshold that maximizes a given metric.

    Args:
        y_true: Ground truth labels.
        y_pred_proba: Predicted probabilities.
        metric: Metric to optimize ("f1", "precision", "recall").

    Returns:
        Optimal threshold value.
    """
    thresholds = np.linspace(0.01, 0.99, 99)
    best_score = -1
    best_threshold = 0.5

    for t in thresholds:
        y_pred = (y_pred_proba >= t).astype(int)

        if metric == "f1":
            score = f1_score(y_true, y_pred, zero_division=0)
        elif metric == "precision":
            score = precision_score(y_true, y_pred, zero_division=0)
        elif metric == "recall":
            score = recall_score(y_true, y_pred, zero_division=0)
        else:
            raise ValueError(f"Unknown metric: {metric}")

        if score > best_score:
            best_score = score
            best_threshold = t

    return best_threshold


def compute_ece(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    n_bins: int = 15,
) -> tuple[float, dict]:
    """Compute Expected Calibration Error.

    Args:
        y_true: Ground truth labels.
        y_pred_proba: Predicted probabilities.
        n_bins: Number of calibration bins.

    Returns:
        Tuple of (ECE value, bin_data dict for reliability diagrams).
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_data = {
        "bin_centers": [],
        "bin_accuracies": [],
        "bin_confidences": [],
        "bin_counts": [],
    }

    ece = 0.0
    total = len(y_true)

    for i in range(n_bins):
        mask = (y_pred_proba >= bin_edges[i]) & (y_pred_proba < bin_edges[i + 1])
        count = mask.sum()

        if count == 0:
            continue

        bin_acc = y_true[mask].mean()
        bin_conf = y_pred_proba[mask].mean()

        ece += (count / total) * abs(bin_acc - bin_conf)

        bin_data["bin_centers"].append((bin_edges[i] + bin_edges[i + 1]) / 2)
        bin_data["bin_accuracies"].append(bin_acc)
        bin_data["bin_confidences"].append(bin_conf)
        bin_data["bin_counts"].append(count)

    return ece, bin_data


def compute_brier_score(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
) -> float:
    """Compute Brier score (mean squared error of probabilities)."""
    return np.mean((y_pred_proba - y_true) ** 2)


def compute_selective_prediction(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    uncertainty: np.ndarray,
    n_points: int = 50,
) -> dict:
    """Compute selective prediction curve (accuracy vs coverage).

    Rank predictions by uncertainty (low → high), progressively include
    more predictions. Accuracy should decrease as we include more
    uncertain predictions.

    Args:
        y_true: Ground truth labels.
        y_pred_proba: Predicted probabilities.
        uncertainty: Uncertainty scores (lower = more confident).
        n_points: Number of coverage levels to evaluate.

    Returns:
        Dictionary with 'coverages' and 'accuracies' arrays.
    """
    # Sort by uncertainty (ascending = most confident first)
    sorted_idx = np.argsort(uncertainty)
    y_true_sorted = y_true[sorted_idx]
    y_pred_sorted = (y_pred_proba[sorted_idx] >= 0.5).astype(int)

    coverages = np.linspace(0.1, 1.0, n_points)
    accuracies = []

    for cov in coverages:
        n_include = max(1, int(cov * len(y_true)))
        acc = accuracy_score(y_true_sorted[:n_include], y_pred_sorted[:n_include])
        accuracies.append(acc)

    return {
        "coverages": coverages,
        "accuracies": np.array(accuracies),
    }
