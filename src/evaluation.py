# src/evaluation.py

from typing import Dict
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
)


def evaluate_predictions(y_true, y_probs, threshold: float = 0.5) -> Dict:
    """
    Given true labels and predicted probabilities, compute:
    - predicted labels (using threshold)
    - precision, recall, f1
    - ROC-AUC
    - PR-AUC (average precision)
    - confusion matrix
    - classification report (text)
    """
    y_probs = np.asarray(y_probs)
    y_true = np.asarray(y_true)
    y_pred = (y_probs >= threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_probs)
    pr_auc = average_precision_score(y_true, y_probs)
    cls_report = classification_report(y_true, y_pred, digits=4)

    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm,
        "classification_report": cls_report,
    }
