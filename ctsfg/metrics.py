"""Evaluation metrics defined in Eqs. 10-13 plus one-vs-rest macro AUC."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[int(t), int(p)] += 1
    return cm


def macro_metrics(cm: np.ndarray) -> Dict[str, float]:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    m = cm.sum()
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp),
                   where=(2 * tp + fp + fn) > 0)
    return {
        "acc": float(tp.sum() / m) if m > 0 else 0.0,
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1.mean()),
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": f1.tolist(),
        "support": cm.sum(axis=1).tolist(),
    }


def macro_auc(y_true: Sequence[int], probs: np.ndarray, num_classes: int) -> float:
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    scores = []
    for c in range(num_classes):
        binary = (y_true == c).astype(np.int32)
        if binary.sum() == 0 or binary.sum() == len(binary):
            continue
        scores.append(roc_auc_score(binary, probs[:, c]))
    return float(np.mean(scores)) if scores else float("nan")


def top1_accuracy(logits: np.ndarray, y_true: Sequence[int]) -> float:
    pred = logits.argmax(axis=1)
    return float((pred == np.asarray(y_true)).mean())
