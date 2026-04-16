import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import load_model_artifact


class FraudDetector:
    def __init__(self, artifact_path: Path):
        self.artifact = load_model_artifact(str(artifact_path))
        self.model = self.artifact["model"]
        self.transformer = self.artifact["transformer"]
        self.feature_columns = self.artifact["feature_columns"]
        self.threshold = self.artifact.get("threshold", 0.5)

    def score_transaction(self, transaction_data: dict, threshold: float = None) -> dict:
        results = self.score_transactions(pd.DataFrame([transaction_data]), threshold)
        row = results.iloc[0]
        return {"score": float(row["score"]), "label": row["label"], "threshold": threshold or self.threshold, "risk_level": row["risk_level"]}

    def score_transactions(self, transactions, threshold: float = None) -> pd.DataFrame:
        if isinstance(transactions, list):
            df = pd.DataFrame(transactions)
        elif isinstance(transactions, pd.DataFrame):
            df = transactions.copy()
        else:
            raise ValueError("Transactions must be a DataFrame or list of dicts.")

        input_df = df.reindex(columns=self.feature_columns, fill_value=0.0)
        X = self.transformer.transform(input_df)
        if hasattr(self.model, "predict_proba"):
            scores = self.model.predict_proba(X)[:, 1]
        elif hasattr(self.model, "decision_function"):
            scores = -self.model.decision_function(X)
        else:
            scores = self.model.predict(X).astype(float)

        scored = df.copy()
        scored["score"] = scores
        thresh = threshold or self.threshold
        scored["label"] = scored["score"].apply(lambda s: "Fraud Alert" if s > thresh else "Normal")
        scored["risk_level"] = scored["score"].apply(lambda s: "Low" if s < 0.3 else ("Medium" if s < 0.7 else "High"))
        return scored

    def get_feature_importance(self, top_n: int = 3):
        if hasattr(self.model, "coef_"):
            # Logistic Regression
            importances = abs(self.model.coef_[0])
        elif hasattr(self.model, "feature_importances_"):
            # Random Forest
            importances = self.model.feature_importances_
        else:
            return None  # No importance for Isolation Forest

        features = self.feature_columns
        importance_df = pd.DataFrame({"feature": features, "importance": importances})
        return importance_df.sort_values("importance", ascending=False).head(top_n)

    def _build_input(self, transaction_data: dict):
        return [transaction_data.get(feature, 0.0) for feature in self.feature_columns]


def parse_args():
    parser = argparse.ArgumentParser(description="Run fraud transaction scoring.")
    parser.add_argument("--transaction", type=str, required=True, help="Transaction JSON string or comma-separated values")
    parser.add_argument("--model", type=str, default="../models/fraud_model.pkl", help="Path to saved model artifact")
    return parser.parse_args()


def main():
    args = parse_args()
    import json

    detector = FraudDetector(Path(args.model))
    try:
        payload = json.loads(args.transaction)
    except ValueError:
        columns = detector.feature_columns
        values = [float(value) for value in args.transaction.split(",")]
        payload = dict(zip(columns, values))

    output = detector.score_transaction(payload)
    print(output)


if __name__ == "__main__":
    main()
