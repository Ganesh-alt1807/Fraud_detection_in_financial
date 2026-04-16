import joblib
from typing import Tuple

from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

try:
    import tensorflow as tf
    from tensorflow.keras import Input, Model
    from tensorflow.keras.layers import Dense
except ImportError:  # pragma: no cover
    tf = None


def train_logistic_regression(X, y, random_state: int = 42):
    model = LogisticRegression(
        class_weight="balanced",
        solver="liblinear",
        random_state=random_state,
        max_iter=1000,
    )
    model.fit(X, y)
    return model


def train_random_forest(X, y, random_state: int = 42):
    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X, y)
    return model


def train_isolation_forest(X, contamination: float = 0.02, random_state: int = 42):
    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X)
    return model


def build_autoencoder(input_dim: int, encoding_dim: int = 8):
    if tf is None:
        raise ImportError(
            "TensorFlow is required to build the AutoEncoder. Install tensorflow and try again."
        )

    input_layer = Input(shape=(input_dim,))
    encoded = Dense(max(8, encoding_dim * 2), activation="relu")(input_layer)
    encoded = Dense(encoding_dim, activation="relu")(encoded)
    decoded = Dense(max(8, encoding_dim * 2), activation="relu")(encoded)
    decoded = Dense(input_dim, activation="linear")(decoded)
    autoencoder = Model(inputs=input_layer, outputs=decoded)
    autoencoder.compile(optimizer="adam", loss="mse")
    return autoencoder


def train_autoencoder(model, X_train, X_val, epochs: int = 25, batch_size: int = 256, verbose: int = 1):
    history = model.fit(
        X_train,
        X_train,
        validation_data=(X_val, X_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        verbose=verbose,
    )
    return model, history


def save_model_artifact(artifact: dict, output_path):
    output_path = str(output_path)
    if artifact.get("model_type") == "autoencoder":
        keras_path = output_path.replace(".pkl", ".keras")
        model = artifact.pop("model")
        joblib.dump(artifact, output_path)
        model.save(keras_path)
    else:
        joblib.dump(artifact, output_path)


def load_model_artifact(path: str):
    artifact = joblib.load(path)
    if artifact.get("model_type") == "autoencoder":
        keras_path = path.replace(".pkl", ".keras")
        artifact["model"] = tf.keras.models.load_model(keras_path)
    return artifact
