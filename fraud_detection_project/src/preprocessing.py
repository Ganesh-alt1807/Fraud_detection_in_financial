from pathlib import Path
from typing import List, Optional, Tuple, Dict

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample


def find_dataset(root: Optional[Path] = None) -> Path:
    root = Path(root or Path.cwd()).resolve()
    search_paths = []
    for base in [root, *root.parents]:
        search_paths.extend(
            [
                base / "credit_card_fraud_synthetic.csv",
                base / "fraud_detection_project" / "data" / "creditcard.csv",
                base / "data" / "creditcard.csv",
                base / "data" / "credit_card_fraud_synthetic.csv",
            ]
        )
    for candidate in search_paths:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Dataset not found. Place the CSV in the workspace root as 'credit_card_fraud_synthetic.csv' "
        "or in 'fraud_detection_project/data/creditcard.csv'."
    )


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def get_v_columns(df: pd.DataFrame) -> List[str]:
    return [column for column in df.columns if column.startswith("V")]


def summarize_data(df: pd.DataFrame) -> Dict[str, object]:
    distribution = df["Class"].value_counts().to_dict()
    imbalance_ratio = None
    if distribution.get(1, 0) > 0:
        imbalance_ratio = distribution.get(0, 0) / distribution.get(1, 0)
    return {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "class_distribution": distribution,
        "imbalance_ratio": imbalance_ratio,
    }


def build_preprocessor(df: pd.DataFrame) -> Tuple[ColumnTransformer, List[str]]:
    v_columns = get_v_columns(df)
    feature_columns = [column for column in ["Time", "Amount"] if column in df.columns] + v_columns
    transformer = ColumnTransformer(
        transformers=[
            (
                "scale",
                StandardScaler(),
                [column for column in ["Time", "Amount"] if column in feature_columns],
            )
        ],
        remainder="passthrough",
        sparse_threshold=0,
        verbose_feature_names_out=False,
    )
    return transformer, feature_columns


def preprocess_features(df: pd.DataFrame) -> Tuple[np.ndarray, pd.Series, ColumnTransformer, List[str]]:
    transformer, feature_columns = build_preprocessor(df)
    X = df[feature_columns].copy()
    transformer.fit(X)
    X_transformed = transformer.transform(X)
    y = df["Class"].astype(int).copy()
    return X_transformed, y, transformer, feature_columns


def split_data(
    X: np.ndarray,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, pd.Series, pd.Series]:
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def resample_train(
    X_train: np.ndarray,
    y_train: pd.Series,
    method: str = "none",
    feature_columns: Optional[List[str]] = None,
    random_state: int = 42,
) -> Tuple[np.ndarray, pd.Series]:
    if method == "none":
        return X_train, y_train

    if method == "smote":
        smote = SMOTE(random_state=random_state)
        X_res, y_res = smote.fit_resample(X_train, y_train)
        return X_res, y_res

    if method == "undersample":
        if feature_columns is None:
            raise ValueError("feature_columns must be provided for undersampling")
        data_frame = pd.DataFrame(X_train, columns=feature_columns)
        data_frame["Class"] = y_train.values
        minority = data_frame[data_frame["Class"] == 1]
        majority = data_frame[data_frame["Class"] == 0]
        majority_downsampled = resample(
            majority,
            replace=False,
            n_samples=len(minority),
            random_state=random_state,
        )
        resampled = pd.concat([majority_downsampled, minority], axis=0).sample(frac=1, random_state=random_state)
        y_res = resampled["Class"].reset_index(drop=True)
        X_res = resampled[feature_columns].values
        return X_res, y_res

    raise ValueError(f"Unsupported resampling method: {method}")
