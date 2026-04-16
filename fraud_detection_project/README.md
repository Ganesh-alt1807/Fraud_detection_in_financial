# Fraud Detection Project

This project builds a production-ready fraud detection system using the provided credit card fraud dataset.

## Project structure

- `data/` — dataset assets (expected path either `data/creditcard.csv` or root `credit_card_fraud_synthetic.csv`)
- `src/` — preprocessing, modeling, evaluation, and training modules
- `models/` — saved inference artifact
- `notebooks/` — analysis notebook with visualization and model comparison
- `app/` — prediction wrapper for inference

## Installation

1. Create a Python virtual environment:

```bash
python -m venv .venv
.\.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r fraud_detection_project/requirements.txt
```

## Data

The code is designed to find the dataset automatically using one of these locations:

- workspace root: `credit_card_fraud_synthetic.csv`
- project data folder: `fraud_detection_project/data/creditcard.csv`

If your dataset is in the workspace root, no further action is needed.

## Running training

From the workspace root:

```bash
python fraud_detection_project/src/train.py
```

This will:

- load and summarize the dataset
- train supervised and anomaly-based models
- compare metrics using recall, precision, F1, ROC-AUC
- save the best model artifact to `fraud_detection_project/models/fraud_model.pkl`

## Inference

Use `fraud_detection_project/app/app.py` to load the saved artifact and score new transactions.

## Streamlit app

Launch the inference UI from the workspace root:

```bash
streamlit run fraud_detection_project/app/streamlit_app.py
```

The app will load the saved models and allow you to:

- Select from multiple models: Logistic Regression, Random Forest, Isolation Forest
- Adjust the fraud threshold with a slider
- Score a single transaction with risk level and feature importance
- Upload a batch CSV of transactions
- View statistics, pie chart, and histogram for batch results
- Download scored results

The uploaded CSV should include the model feature columns: `Time`, `Amount`, and `V1`-`V28`.

> Note: TensorFlow is optional for AutoEncoder support. On Python 3.14, the app will still work with the supervised and anomaly detection models, but AutoEncoder training may be skipped.

## Notes

- The dataset provided contains `Time`, `V1`-style PCA features, `Amount`, and `Class`.
- The preprocessing pipeline scales `Time` and `Amount` only, leaving PCA features unchanged.
- The production wrapper exposes `FraudDetector` with a scored threshold and alert label.
