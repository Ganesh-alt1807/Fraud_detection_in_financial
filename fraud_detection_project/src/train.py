from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.metrics import ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation import (
    anomaly_scores_to_label,
    autoencoder_reconstruction_errors,
    classification_metrics,
    format_results,
    get_precision_recall_curve,
    get_roc_curve,
)
from src.models import (
    build_autoencoder,
    load_model_artifact,
    save_model_artifact,
    train_autoencoder,
    train_isolation_forest,
    train_logistic_regression,
    train_random_forest,
)
from src.preprocessing import (
    build_preprocessor,
    find_dataset,
    load_data,
    preprocess_features,
    resample_train,
    split_data,
    summarize_data,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "credit_card_fraud_synthetic.csv"
MODEL_PATH = ROOT / "models" / "fraud_model.pkl"


def plot_class_distribution(df: pd.DataFrame, output_path: Path):
    distribution = df["Class"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=distribution.index, y=distribution.values, palette=["tab:blue", "tab:red"], ax=ax)
    ax.set_title("Class Distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.set_xticklabels(["Non-fraud", "Fraud"])
    fig.tight_layout()
    fig.savefig(output_path / "class_distribution.png")
    plt.close(fig)


def plot_amount_by_class(df: pd.DataFrame, output_path: Path):
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(x="Class", y="Amount", data=df, palette=["tab:blue", "tab:red"], ax=ax)
    ax.set_title("Transaction Amount by Class")
    ax.set_xticklabels(["Non-fraud", "Fraud"])
    fig.tight_layout()
    fig.savefig(output_path / "amount_by_class.png")
    plt.close(fig)


def plot_time_pattern(df: pd.DataFrame, output_path: Path):
    df = df.copy()
    df["hour"] = (df["Time"] / 3600).astype(int)
    hour_distribution = df.groupby(["hour", "Class"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 5))
    hour_distribution.plot(kind="line", ax=ax)
    ax.set_title("Hourly Fraud vs Non-Fraud Transactions")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(output_path / "time_pattern.png")
    plt.close(fig)


def plot_roc_curves(metrics_map, output_path: Path):
    fig, ax = plt.subplots(figsize=(8, 6))
    for model_name, record in metrics_map.items():
        if "roc_curve" in record:
            fpr, tpr, _ = record["roc_curve"]
            ax.plot(fpr, tpr, label=f"{model_name} (AUC={record['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax.set_title("ROC Curves")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path / "roc_curves.png")
    plt.close(fig)


def plot_precision_recall(metrics_map, output_path: Path):
    fig, ax = plt.subplots(figsize=(8, 6))
    for model_name, record in metrics_map.items():
        if "pr_curve" in record:
            precision, recall, _ = record["pr_curve"]
            ax.plot(recall, precision, label=f"{model_name}")
    ax.set_title("Precision-Recall Curves")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path / "precision_recall_curves.png")
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, model_name: str, output_path: Path):
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, cmap="Blues", ax=ax)
    ax.set_title(f"Confusion Matrix: {model_name}")
    fig.tight_layout()
    fig.savefig(output_path / f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png")
    plt.close(fig)


def train_and_evaluate():
    dataset_path = find_dataset(ROOT)
    df = load_data(dataset_path)
    summary = summarize_data(df)
    print("Dataset summary:", summary)

    output_path = ROOT / "models"
    output_path.mkdir(parents=True, exist_ok=True)

    plot_class_distribution(df, output_path)
    plot_amount_by_class(df, output_path)
    plot_time_pattern(df, output_path)

    X, y, transformer, feature_columns = preprocess_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    resampling_methods = ["none", "smote"]
    trained_models = {}
    all_results = {}

    for method in resampling_methods:
        X_res, y_res = resample_train(X_train, y_train, method=method, feature_columns=feature_columns)
        label = method if method != "none" else "baseline"

        lr_model = train_logistic_regression(X_res, y_res)
        rf_model = train_random_forest(X_res, y_res)

        trained_models[f"LogisticRegression_{label}"] = lr_model
        trained_models[f"RandomForest_{label}"] = rf_model

    if len(y_train[y_train == 1]) > 0:
        iso_model = train_isolation_forest(X_train)
        trained_models["IsolationForest"] = iso_model

    try:
        autoencoder = build_autoencoder(X_train.shape[1])
        train_idx = y_train == 0
        X_auto_train = X_train[train_idx]
        X_auto_val = X_test[y_test == 0]
        autoencoder, _ = train_autoencoder(autoencoder, X_auto_train, X_auto_val, epochs=20, batch_size=256, verbose=0)
        trained_models["AutoEncoder"] = autoencoder
    except ImportError as exc:
        print(f"Skipping AutoEncoder training because TensorFlow is unavailable: {exc}")

    for model_name, model in trained_models.items():
        if model_name.startswith("IsolationForest"):
            scores = model.decision_function(X_test)
            threshold = np.percentile(scores, 5)
            y_pred = anomaly_scores_to_label(scores, threshold)
            y_score = -scores
        elif model_name == "AutoEncoder":
            errors = autoencoder_reconstruction_errors(model, X_test)
            threshold = np.percentile(errors, 95)
            y_pred = (errors >= threshold).astype(int)
            y_score = errors
        else:
            y_prob = model.predict_proba(X_test)[:, 1]
            y_pred = (y_prob >= 0.5).astype(int)
            y_score = y_prob

        metrics = classification_metrics(y_test, y_pred, y_score)
        metrics["roc_curve"] = get_roc_curve(y_test, y_score)
        metrics["pr_curve"] = get_precision_recall_curve(y_test, y_score)
        all_results[model_name] = metrics
        plot_confusion_matrix(y_test, y_pred, model_name, output_path)

    results_df = format_results({name: {k: v for k, v in res.items() if k in ["precision", "recall", "f1_score", "roc_auc", "accuracy"]} for name, res in all_results.items()})
    print("Model comparison:\n", results_df)
    plot_roc_curves(all_results, output_path)
    plot_precision_recall(all_results, output_path)

    best_model_name = results_df.sort_values(by=["f1_score", "roc_auc"], ascending=False).index[0]
    print(f"Best model selected: {best_model_name}")
    artifact = {
        "model_type": "classification",
        "model_name": best_model_name,
        "model": trained_models[best_model_name],
        "transformer": transformer,
        "feature_columns": feature_columns,
        "threshold": 0.5,
    }
    save_model_artifact(artifact, MODEL_PATH)
    print(f"Saved best model artifact to {MODEL_PATH}")

    # Save all models for model selector
    for model_name, model in trained_models.items():
        artifact_all = {
            "model_type": "classification",
            "model_name": model_name,
            "model": model,
            "transformer": transformer,
            "feature_columns": feature_columns,
            "threshold": 0.5,
        }
        model_path = ROOT / "models" / f"{model_name.lower().replace(' ', '_')}.pkl"
        save_model_artifact(artifact_all, model_path)
        print(f"Saved {model_name} to {model_path}")

    return results_df


if __name__ == "__main__":
    train_and_evaluate()
