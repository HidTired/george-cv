import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay)

def predict_dataset(model, dataset):
    y_true, y_prob = [], []
    for images, labels in dataset:
        y_prob.extend(model(images, training=False).numpy().reshape(-1).tolist())
        y_true.extend(labels.numpy().reshape(-1).astype(int).tolist())
    return np.asarray(y_true, dtype=int), np.asarray(y_prob, dtype=float)

def metrics_from_probabilities(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_true.ndim != 1 or y_prob.shape != y_true.shape or y_true.size == 0:
        raise ValueError("Expected equal nonempty vectors")
    if not np.isin(y_true, [0, 1]).all() or not np.isfinite(y_prob).all():
        raise ValueError("Expected binary labels and finite probabilities")
    if not 0 <= threshold <= 1 or not ((0 <= y_prob) & (y_prob <= 1)).all():
        raise ValueError("Threshold and probabilities must be in [0, 1]")
    y_pred = (y_prob >= threshold).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    (tn, fp), (fn, tp) = matrix
    return {
        "threshold": float(threshold), "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else None,
        "average_precision": float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else None,
        # Standard order: rows=true [0,1], columns=predicted [0,1].
        "schema_version": 2,
        "class_order": ["non_georges", "georges"],
        "positive_class": "georges",
        "confusion_matrix": matrix,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }

def evaluate(model, dataset, output_dir="reports", threshold=0.5):
    y_true, y_prob = predict_dataset(model, dataset)
    result = metrics_from_probabilities(y_true, y_prob, threshold)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if result["roc_auc"] is not None:
        RocCurveDisplay.from_predictions(y_true, y_prob)
        plt.title("ROC curve"); plt.tight_layout(); plt.savefig(out / "roc_curve.png", dpi=150); plt.close()
    ConfusionMatrixDisplay.from_predictions(y_true, (y_prob >= threshold).astype(int),
        labels=[0, 1], display_labels=["non_georges", "georges"])
    plt.title(f"Confusion matrix (threshold={threshold:.2f})"); plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=150); plt.close()
    return result


def select_threshold(y_true, y_prob):
    """Choose by validation F1, preferring proximity to 0.50 and then the lower threshold."""
    thresholds = [number / 100 for number in range(5, 100, 5)]
    return max(thresholds, key=lambda threshold: (
        metrics_from_probabilities(y_true, y_prob, threshold)["f1"],
        -abs(round(threshold * 100) - 50),
        -threshold,
    ))
