"""Evaluation metrics and reporting utilities."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
)


def evaluate_model(
    y_true: np.ndarray,
    y_pred_probs: np.ndarray,
    class_names: list,
) -> dict:
    """
    Compute comprehensive metrics.

    Args:
        y_true: 1D array of integer ground-truth labels.
        y_pred_probs: 2D array of shape (N, num_classes) with softmax probabilities.
        class_names: Ordered list of class name strings.

    Returns:
        Dictionary with all scalar and per-class metrics.
    """
    y_pred = np.argmax(y_pred_probs, axis=1)
    num_classes = len(class_names)

    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)

    # One-vs-rest AUC
    from sklearn.preprocessing import label_binarize
    y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))
    try:
        auc_macro = roc_auc_score(y_true_bin, y_pred_probs, average="macro", multi_class="ovr")
    except ValueError:
        auc_macro = float("nan")

    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    return {
        "accuracy": acc,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "auc_macro": auc_macro,
        "classification_report": report,
        "confusion_matrix": cm,
        "y_pred": y_pred,
        "y_pred_probs": y_pred_probs,
        "y_true": y_true,
    }


def print_metrics_summary(metrics: dict, class_names: list) -> None:
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Accuracy         : {metrics['accuracy']:.4f}")
    print(f"  F1 (macro)       : {metrics['f1_macro']:.4f}")
    print(f"  F1 (weighted)    : {metrics['f1_weighted']:.4f}")
    print(f"  Precision (macro): {metrics['precision_macro']:.4f}")
    print(f"  Recall (macro)   : {metrics['recall_macro']:.4f}")
    print(f"  AUC (macro OvR)  : {metrics['auc_macro']:.4f}")
    print("\nPer-Class Report:")
    report_df = pd.DataFrame(metrics["classification_report"]).transpose()
    print(report_df.round(4).to_string())
    print("=" * 60 + "\n")


def save_metrics_csv(metrics: dict, class_names: list, save_path: str) -> None:
    rows = []
    for cn in class_names:
        r = metrics["classification_report"].get(cn, {})
        rows.append({
            "class": cn,
            "precision": r.get("precision", 0),
            "recall": r.get("recall", 0),
            "f1-score": r.get("f1-score", 0),
            "support": r.get("support", 0),
        })
    rows.append({
        "class": "OVERALL",
        "precision": metrics["precision_macro"],
        "recall": metrics["recall_macro"],
        "f1-score": metrics["f1_macro"],
        "support": sum(r["support"] for r in rows),
    })
    pd.DataFrame(rows).to_csv(save_path, index=False)
    print(f"Metrics saved to {save_path}")
