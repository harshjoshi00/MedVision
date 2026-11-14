"""
Medical-specific evaluation metrics.

Implements clinically relevant metrics beyond simple accuracy:
- AUROC (the gold standard for medical imaging)
- Sensitivity/Specificity at optimal operating points
- F1 with threshold optimization
- Cohen's Kappa for ordinal tasks
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import Tensor


def compute_medical_metrics(
    predictions: Tensor,
    labels: Tensor,
    task_type: str = "multilabel",
    threshold: float = 0.5,
    class_names: Optional[list[str]] = None,
) -> Dict[str, float]:
    """Compute comprehensive medical imaging metrics.

    Args:
        predictions: Model output logits (B, C)
        labels: Ground truth (B, C) for multilabel or (B,) for multiclass
        task_type: 'multilabel', 'multiclass', or 'binary'
        threshold: Decision threshold for binary metrics
        class_names: Optional names for per-class reporting

    Returns:
        Dict of metric_name → value
    """
    preds_np = predictions.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()

    metrics = {}

    if labels_np.ndim == 2 and labels_np.shape[1] > 1:
        task_type = "multilabel"

    if task_type == "multilabel":
        metrics.update(_multilabel_metrics(preds_np, labels_np, threshold, class_names))
    elif task_type == "multiclass":
        metrics.update(_multiclass_metrics(preds_np, labels_np, class_names))
    elif task_type == "binary":
        metrics.update(_binary_metrics(preds_np, labels_np, threshold))

    return metrics


def _multilabel_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
    class_names: Optional[list[str]] = None,
) -> Dict[str, float]:
    """Metrics for multi-label classification (e.g., chest X-ray)."""
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        roc_auc_score,
    )

    probs = _sigmoid(logits)
    num_classes = logits.shape[1]
    metrics = {}

    # Per-class AUROC
    aurocs = []
    for i in range(num_classes):
        if labels[:, i].sum() > 0 and labels[:, i].sum() < len(labels):
            try:
                auroc = roc_auc_score(labels[:, i], probs[:, i])
                aurocs.append(auroc)
                name = class_names[i] if class_names else f"class_{i}"
                metrics[f"auroc/{name}"] = auroc
            except ValueError:
                pass

    # Macro-averaged AUROC
    if aurocs:
        metrics["auroc_mean"] = np.mean(aurocs)
        metrics["auroc_std"] = np.std(aurocs)

    # Average Precision
    try:
        metrics["mAP"] = average_precision_score(labels, probs, average="macro")
    except ValueError:
        pass

    # Threshold-based metrics
    preds_binary = (probs >= threshold).astype(np.float32)
    metrics["f1_macro"] = f1_score(labels, preds_binary, average="macro", zero_division=0)
    metrics["f1_micro"] = f1_score(labels, preds_binary, average="micro", zero_division=0)

    # Sensitivity and Specificity (averaged across classes)
    sensitivities = []
    specificities = []
    for i in range(num_classes):
        tp = ((preds_binary[:, i] == 1) & (labels[:, i] == 1)).sum()
        fn = ((preds_binary[:, i] == 0) & (labels[:, i] == 1)).sum()
        tn = ((preds_binary[:, i] == 0) & (labels[:, i] == 0)).sum()
        fp = ((preds_binary[:, i] == 1) & (labels[:, i] == 0)).sum()

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        sensitivities.append(sens)
        specificities.append(spec)

    metrics["sensitivity_mean"] = np.mean(sensitivities)
    metrics["specificity_mean"] = np.mean(specificities)

    return metrics


def _multiclass_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    class_names: Optional[list[str]] = None,
) -> Dict[str, float]:
    """Metrics for multi-class classification (e.g., retinal OCT)."""
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        cohen_kappa_score,
        f1_score,
        roc_auc_score,
    )

    probs = _softmax(logits)
    preds = np.argmax(probs, axis=1)
    metrics = {}

    metrics["accuracy"] = accuracy_score(labels, preds)
    metrics["balanced_accuracy"] = balanced_accuracy_score(labels, preds)
    metrics["f1_weighted"] = f1_score(labels, preds, average="weighted", zero_division=0)
    metrics["f1_macro"] = f1_score(labels, preds, average="macro", zero_division=0)

    # Cohen's Kappa (measures agreement beyond chance)
    metrics["cohen_kappa"] = cohen_kappa_score(labels, preds)

    # Multi-class AUROC (one-vs-rest across valid classes)
    try:
        num_classes = logits.shape[1]
        aurocs = []
        for c in range(num_classes):
            y_c = (labels.astype(int) == c).astype(int)
            if len(np.unique(y_c)) == 2:
                aurocs.append(roc_auc_score(y_c, probs[:, c]))
        if aurocs:
            metrics["auroc_mean"] = float(np.mean(aurocs))
    except (ValueError, IndexError):
        pass

    return metrics


def _binary_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Metrics for binary classification (e.g., pneumonia detection)."""
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    if logits.ndim == 2 and logits.shape[1] == 2:
        probs = _softmax(logits)[:, 1]
    elif logits.ndim == 2 and logits.shape[1] == 1:
        probs = _sigmoid(logits.squeeze())
    else:
        probs = _sigmoid(logits)

    preds = (probs >= threshold).astype(np.int64)
    labels = labels.astype(np.int64)

    metrics = {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, zero_division=0),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),  # = sensitivity
    }

    try:
        metrics["auroc"] = roc_auc_score(labels, probs)
    except ValueError:
        pass

    # Specificity
    tn = ((preds == 0) & (labels == 0)).sum()
    fp = ((preds == 1) & (labels == 0)).sum()
    metrics["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return metrics


def find_optimal_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    metric: str = "f1",
) -> Tuple[float, float]:
    """Find the optimal decision threshold for binary classification.

    Searches thresholds from 0.1 to 0.9 and returns the one that
    maximizes the specified metric.

    Returns:
        (best_threshold, best_metric_value)
    """
    from sklearn.metrics import f1_score

    best_threshold = 0.5
    best_score = 0.0

    for t in np.arange(0.1, 0.91, 0.05):
        preds = (probs >= t).astype(np.int64)
        if metric == "f1":
            score = f1_score(labels, preds, zero_division=0)
        elif metric == "youden":
            # Youden's J statistic = sensitivity + specificity - 1
            tp = ((preds == 1) & (labels == 1)).sum()
            fn = ((preds == 0) & (labels == 1)).sum()
            tn = ((preds == 0) & (labels == 0)).sum()
            fp = ((preds == 1) & (labels == 0)).sum()
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0
            score = sens + spec - 1

        if score > best_score:
            best_score = score
            best_threshold = t

    return best_threshold, best_score


def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Calculate Expected Calibration Error (ECE) for model calibration."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]
        if i < n_bins - 1:
            in_bin = (probs >= bin_lower) & (probs < bin_upper)
        else:
            in_bin = (probs >= bin_lower) & (probs <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(labels[in_bin])
            avg_confidence_in_bin = np.mean(probs[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    return float(ece)


def brier_score(
    probs: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Calculate Brier Score (Mean Squared Error on probabilities)."""
    return float(np.mean((probs - labels) ** 2))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def _softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / e_x.sum(axis=-1, keepdims=True)
