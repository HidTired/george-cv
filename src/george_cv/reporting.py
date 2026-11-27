"""Read evaluation artifacts and render consistent figures."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

from .manifest import read_json

MODEL_ORDER = ("Original", "Cleaned", "Verified V2")
PALETTE = ("#155e75", "#a04a11", "#6546a1", "#28774c", "#735840")


def ordered_models(record):
    models = record["models"]
    names = [name for name in MODEL_ORDER if name in models]
    names.extend(name for name in models if name not in names)
    return [(name, models[name]) for name in names]


def load_evaluation(root, evaluation_path=None):
    if evaluation_path:
        return read_json(evaluation_path)
    return read_json(root / "reports" / "published" / "historical-evaluation.json")


def metrics_table(record):
    columns = ("threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "average_precision")
    return pd.DataFrame({name: {key: result["metrics"][key] for key in columns}
                         for name, result in ordered_models(record)}).T.round(4)


def plot_curves(record):
    figure, (roc, pr) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for index, (name, result) in enumerate(ordered_models(record)):
        color = PALETTE[index % len(PALETTE)]
        nom = result["metrics"]
        curves = result.get("curves") or curve_points(record["labels"], result["probabilities"])
        fpr, tpr = curves["roc"]
        recall, precision = curves["pr"]
        roc.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} ({nom['roc_auc']:.3f})")
        pr.plot(recall, precision, color=color, linewidth=2, label=f"{name} ({nom['average_precision']:.3f})")
    roc.plot([0, 1], [0, 1], linestyle=":", color="gray", label="Chance")
    pr.axhline(record.get("prevalence") if "prevalence" in record else np.mean(record["labels"]), linestyle=":", color="gray", label="Prevalence")
    roc.set(title="ROC", xlabel="False positive rate", ylabel="True positive rate")
    pr.set(title="Precision-recall", xlabel="Recall", ylabel="Precision")
    for axis in (roc, pr):
        axis.legend(fontsize=8)
        axis.set(xlim=(0, 1), ylim=(0, 1.02))
        axis.grid(alpha=0.18)
    return figure


def plot_confusions(record):
    models = ordered_models(record)
    columns = min(3, len(models))
    rows = (len(models) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, squeeze=False,
                               figsize=(4 * columns, 3.8 * rows), layout="constrained")
    maximum = max(max(map(max, item["metrics"]["confusion_matrix"])) for _, item in models)
    for axis, (name, result) in zip(axes.flat, models):
        metrics = result["metrics"]
        display = ConfusionMatrixDisplay(np.asarray(metrics["confusion_matrix"]),
                                         display_labels=["Non-Georges", "Georges"])
        display.plot(ax=axis, colorbar=False, cmap="Blues", im_kw={"vmin": 0, "vmax": maximum})
        axis.set_title(f"{name} | threshold {metrics['threshold']:.2f}")
    for axis in axes.flat[len(models):]:
        axis.remove()
    return figure


def error_summary(record):
    return pd.DataFrame({name: {"False positives": result["metrics"]["fp"],
                               "False negatives": result["metrics"]["fn"]}
                         for name, result in ordered_models(record)}).T


def curve_points(labels, probabilities):
    fpr, tpr, _ = roc_curve(labels, probabilities)
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    return {"roc": [fpr.tolist(), tpr.tolist()], "pr": [recall.tolist(), precision.tolist()]}


def aggregate_evaluation(record):
    """Keep aggregate results and curve coordinates for the public notebook."""
    return {"protocol": record["protocol"], "threshold_policy": record["threshold_policy"],
            "n_samples": len(record["labels"]), "prevalence": float(np.mean(record["labels"])),
            "models": {name: {"metrics": entry["metrics"], "model_sha256": entry["model_sha256"],
                              "curves": curve_points(record["labels"], entry["probabilities"])}
                       for name, entry in record["models"].items()}}


def review_table(record, limit=5):
    """Show the most confident mistakes from a private per-image evaluation."""
    if "image_ids" not in record:
        return None
    rows = []
    for name, result in ordered_models(record):
        threshold = result["metrics"]["threshold"]
        errors = []
        for image_id, label, score in zip(record["image_ids"], record["labels"], result["probabilities"]):
            prediction = int(score >= threshold)
            if prediction != label:
                errors.append({"model": name, "image_id": image_id,
                               "error": "False positive" if prediction else "False negative",
                               "p_georges": score, "distance_from_threshold": abs(score - threshold)})
        rows.extend(sorted(errors, key=lambda row: -row["distance_from_threshold"])[:limit])
    return pd.DataFrame(rows)


def cohort_table(record):
    if "n_samples" in record:
        count = record["n_samples"]
        positive = round(count * record["prevalence"])
    else:
        count = len(record["labels"])
        positive = sum(record["labels"])
    return pd.DataFrame({"Cohort": [record["protocol"]],
                         "Images": [count], "Georges": [positive],
                         "Non-Georges": [count - positive],
                         "Threshold policy": [record["threshold_policy"]]})


def styled_metrics(record):
    names = {"roc_auc": "ROC-AUC", "average_precision": "Average precision",
             "f1": "F1"}
    table = metrics_table(record).rename(columns=lambda name: names.get(name, name.capitalize()))
    table.index.name = "Model"
    return (table.style.format(precision=4)
            .set_table_styles([
                {"selector": "th.col_heading", "props": [("background", "#164e63"), ("color", "white")]},
                {"selector": "td", "props": [("padding", "0.35em 0.6em")]},
            ]))
