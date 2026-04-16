from typing import Any, Dict

import numpy as np


def build_fraud_score(result: Dict[str, Any], threshold: float = 0.5) -> Dict[str, Any]:
    score = float(result.get("score", 0.0))
    label = "Fraud Alert" if score > threshold else "Normal"
    return {"score": score, "label": label, "threshold": threshold}


def normalize_anomaly_score(score: float, min_score: float, max_score: float) -> float:
    if min_score == max_score:
        return 0.0
    return float((score - min_score) / (max_score - min_score))
