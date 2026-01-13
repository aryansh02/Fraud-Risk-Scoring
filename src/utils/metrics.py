# src/utils/metrics.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
)


@dataclass(frozen=True)
class PRPoint:
    threshold: float
    precision: float
    recall: float


def pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(average_precision_score(y_true, y_prob))


def confusion_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> np.ndarray:
    y_pred = (y_prob >= threshold).astype(int)
    return confusion_matrix(y_true, y_pred, labels=[0, 1])


def pr_curve_points(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    return precision, recall, thresholds


def recall_at_min_precision(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_precision: float,
) -> PRPoint:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)

    # precision/recall arrays are len(thresholds)+1
    # For each threshold[i], precision[i+1], recall[i+1] correspond to applying that threshold.
    best = PRPoint(threshold=1.0, precision=float(precision[-1]), recall=float(recall[-1]))
    found = False

    for i, thr in enumerate(thresholds):
        p = float(precision[i + 1])
        r = float(recall[i + 1])
        if p >= min_precision:
            # among those meeting precision, choose max recall
            if (not found) or (r > best.recall):
                best = PRPoint(threshold=float(thr), precision=p, recall=r)
                found = True

    return best


def precision_at_min_recall(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_recall: float,
) -> PRPoint:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)

    best = PRPoint(threshold=1.0, precision=float(precision[-1]), recall=float(recall[-1]))
    found = False

    for i, thr in enumerate(thresholds):
        p = float(precision[i + 1])
        r = float(recall[i + 1])
        if r >= min_recall:
            # among those meeting recall, choose max precision
            if (not found) or (p > best.precision):
                best = PRPoint(threshold=float(thr), precision=p, recall=r)
                found = True

    return best