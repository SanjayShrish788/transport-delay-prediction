"""Streamlit app: upload a CSV of trips, score all three trained models
against it, and compare their accuracy in charts.

Run with: streamlit run app.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from data_prep import clean_dataframe  # noqa: E402
from features import FEATURE_COLUMNS, TARGET, build_feature_table  # noqa: E402

MODELS_DIR = ROOT / "models"
MODEL_FILES = {
    "Linear Regression": "linear_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib",
}
REQUIRED_RAW_COLUMNS = ["date", "time", "weekday", "event_type", TARGET] + [
    c for c in FEATURE_COLUMNS if c not in ("hour", "is_weekend", "has_event")
]

st.set_page_config(page_title="Transport Delay Model Comparison", layout="wide")
st.title("Public Transport Delay — Model Comparison")
st.write(
    "Upload a CSV with the same columns as the "
    "[training dataset](https://www.kaggle.com/datasets/khushikyad001/public-transport-delays-with-weather-and-events) "
    "(must include the true `actual_arrival_delay_min` column) to see how the three trained models "
    "score against it, side by side."
)


@st.cache_resource
def load_models() -> dict:
    missing = [name for name, fname in MODEL_FILES.items() if not (MODELS_DIR / fname).exists()]
    if missing:
        st.error(
            f"Missing trained model file(s) for: {', '.join(missing)}. "
            "Run `python src/train.py` first to generate them."
        )
        st.stop()
    return {name: joblib.load(MODELS_DIR / fname) for name, fname in MODEL_FILES.items()}


def validate_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]


uploaded = st.file_uploader("Drop your CSV here", type="csv")

if uploaded is None:
    st.info("Waiting for a CSV upload.")
    st.stop()

try:
    raw_df = pd.read_csv(uploaded)
except Exception as exc:
    st.error(f"Could not read that file as a CSV: {exc}")
    st.stop()

missing_cols = validate_columns(raw_df)
if missing_cols:
    st.error(f"This CSV is missing required column(s): {', '.join(missing_cols)}")
    st.stop()

try:
    clean_df = clean_dataframe(raw_df)
    X, y = build_feature_table(clean_df)
except Exception as exc:
    st.error(f"Couldn't process this file with the expected schema: {exc}")
    st.stop()

st.success(f"Loaded {len(clean_df)} trips.")
st.dataframe(raw_df.head(10), width="stretch")

models = load_models()

rows = []
predictions = {}
for name, pipe in models.items():
    preds = pipe.predict(X)
    predictions[name] = preds
    rows.append(
        {
            "Model": name,
            "MAE (min)": mean_absolute_error(y, preds),
            "RMSE (min)": float(np.sqrt(mean_squared_error(y, preds))),
            "R2": r2_score(y, preds),
        }
    )

metrics_df = pd.DataFrame(rows).set_index("Model")

st.subheader("Accuracy by model")
st.dataframe(metrics_df.style.format({"MAE (min)": "{:.3f}", "RMSE (min)": "{:.3f}", "R2": "{:.4f}"}),
             width="stretch")

col1, col2 = st.columns(2)
with col1:
    st.markdown("**Error (lower is better)**")
    st.bar_chart(metrics_df[["MAE (min)", "RMSE (min)"]])
with col2:
    st.markdown("**R² (higher is better, 0 = no better than guessing the mean)**")
    st.bar_chart(metrics_df[["R2"]])

st.subheader("Predicted vs actual delay")
chosen_model = st.selectbox("Model", list(models.keys()))
scatter_df = pd.DataFrame({"Actual": y.values, "Predicted": predictions[chosen_model]})
st.scatter_chart(scatter_df, x="Actual", y="Predicted")

st.subheader("Per-trip predictions")
output_df = raw_df.copy()
for name, preds in predictions.items():
    output_df[f"predicted_{name.lower().replace(' ', '_')}"] = preds
st.dataframe(output_df.head(50), width="stretch")
st.download_button(
    "Download all predictions as CSV",
    output_df.to_csv(index=False).encode("utf-8"),
    file_name="predictions.csv",
    mime="text/csv",
)
