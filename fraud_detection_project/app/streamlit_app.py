import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.app import FraudDetector

MODEL_DIR = ROOT / "models"


def load_detector(model_name: str):
    model_path = MODEL_DIR / f"{model_name.lower().replace(' ', '_')}.pkl"
    if not model_path.exists():
        st.error(f"Model {model_name} not found. Run training first.")
        st.stop()
    return FraudDetector(model_path)


def render_transaction_form(detector: FraudDetector):
    st.sidebar.header("New Transaction Input")
    transaction = {}
    for feature in detector.feature_columns:
        if feature == "Class":
            continue
        default_value = 0.0
        if feature == "Time":
            transaction[feature] = st.sidebar.number_input(
                "Time (seconds since first transaction)", value=float(default_value), step=1.0
            )
        elif feature == "Amount":
            transaction[feature] = st.sidebar.number_input(
                "Amount", value=float(default_value), step=0.1, format="%.2f"
            )
        else:
            transaction[feature] = st.sidebar.number_input(feature, value=float(default_value), step=0.01)
    return transaction


def get_risk_color(risk_level):
    if risk_level == "Low":
        return "green"
    elif risk_level == "Medium":
        return "orange"
    else:
        return "red"


def main():
    st.set_page_config(page_title="Fraud Detection Inference", layout="wide")
    st.title("Credit Card Fraud Detection")
    st.markdown(
        "Use this app to score transactions using trained fraud detection models."
    )

    # Model selector
    available_models = ["LogisticRegression_smote", "RandomForest_smote", "IsolationForest"]
    selected_model = st.selectbox("Select Model", available_models, index=0)

    detector = load_detector(selected_model)
    st.write("**Model:**", detector.artifact.get("model_name", "Unknown"))

    # Threshold slider
    threshold = st.slider("Fraud Threshold", 0.0, 1.0, value=0.5, step=0.01)
    st.write(f"**Threshold:** {threshold}")

    tabs = st.tabs(["Single Transaction", "Batch Upload"])

    with tabs[0]:
        transaction_input = render_transaction_form(detector)
        if st.button("Score Transaction"):
            result = detector.score_transaction(transaction_input, threshold)
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Fraud Probability", f"{result['score']:.4f}")
            with col2:
                if result["label"] == "Fraud Alert":
                    st.error(f"**Label:** {result['label']}")
                else:
                    st.success(f"**Label:** {result['label']}")
            with col3:
                risk_color = get_risk_color(result["risk_level"])
                st.markdown(f"**Risk Level:** <span style='color:{risk_color}; font-weight:bold;'>{result['risk_level']}</span>", unsafe_allow_html=True)

            st.write("### Transaction values")
            st.json(transaction_input)

            # Feature importance
            importance = detector.get_feature_importance(3)
            if importance is not None:
                st.write("### Top 3 Contributing Features")
                st.dataframe(importance)
            else:
                st.write("Feature importance not available for this model.")

    with tabs[1]:
        st.write(
            "Upload a CSV file containing transaction records. The data should include the model features: `Time`, `Amount`, and `V1`-`V28`."
        )
        uploaded_file = st.file_uploader("Upload transactions CSV", type=["csv"])
        if uploaded_file is not None:
            raw_data = pd.read_csv(uploaded_file)
            st.write("### Uploaded data sample")
            st.dataframe(raw_data.head())
            if set(detector.feature_columns).issubset(raw_data.columns):
                scored = detector.score_transactions(raw_data, threshold)
                st.write("### Scored transactions")
                st.dataframe(scored[[*detector.feature_columns, "score", "label", "risk_level"]].head(20))

                # Stats
                total = len(scored)
                fraud_count = (scored["label"] == "Fraud Alert").sum()
                fraud_percentage = (fraud_count / total) * 100 if total > 0 else 0
                st.write("### Summary")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Transactions", total)
                with col2:
                    st.metric("Fraud Count", fraud_count)
                with col3:
                    st.metric("Fraud Percentage", f"{fraud_percentage:.2f}%")

                # Visualizations
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
                # Pie chart
                labels = scored["label"].value_counts().index
                sizes = scored["label"].value_counts().values
                ax1.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
                ax1.set_title("Fraud vs Normal")
                ax1.axis('equal')

                # Histogram
                ax2.hist(scored["score"], bins=20, alpha=0.7, color='blue')
                ax2.set_title("Fraud Probability Distribution")
                ax2.set_xlabel("Probability")
                ax2.set_ylabel("Frequency")

                st.pyplot(fig)

                # Download
                csv_buffer = io.StringIO()
                scored.to_csv(csv_buffer, index=False)
                st.download_button(
                    label="Download scored transactions",
                    data=csv_buffer.getvalue(),
                    file_name="scored_transactions.csv",
                    mime="text/csv",
                )
            else:
                missing = [c for c in detector.feature_columns if c not in raw_data.columns]
                st.error(f"Uploaded file is missing required feature columns: {missing}")

    st.sidebar.markdown("---")
    st.sidebar.write("Enter values for all model features and click the button to classify the transaction.")


if __name__ == "__main__":
    main()
