import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)


def classification_metrics(y_true, y_pred, y_score):
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "accuracy": accuracy_score(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }


def get_roc_curve(y_true, y_score):
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    return fpr, tpr, thresholds


def get_precision_recall_curve(y_true, y_score):
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    return precision, recall, thresholds


def format_results(results: dict) -> pd.DataFrame:
    return pd.DataFrame(results).T[
        ["precision", "recall", "f1_score", "roc_auc", "accuracy"]
    ]


def anomaly_scores_to_label(scores, threshold):
    return (scores <= threshold).astype(int)


def autoencoder_reconstruction_errors(model, X):
    preds = model.predict(X)
    errors = np.mean(np.square(X - preds), axis=1)
    return errors
