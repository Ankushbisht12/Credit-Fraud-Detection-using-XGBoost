# api.py

import io
import os
import numpy as np
import pandas as pd
import joblib

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

import shap

from train_simple import RANDOM_STATE  # reuse seed

app = FastAPI(title="Fraud Detection API with SHAP")

# Allow frontend (any origin for simplicity)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and explainer at startup
ROOT = os.getcwd()
MODEL_PATH = os.path.join(ROOT, "models", "xgb_model.joblib")
EXPLAINER_PATH = os.path.join(ROOT, "models", "shap_explainer.joblib")

model = joblib.load(MODEL_PATH)
explainer = joblib.load(EXPLAINER_PATH) if os.path.exists(EXPLAINER_PATH) else None


def preprocess_like_training(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same preprocessing as in train_simple.py."""
    df = df.copy()
    df = df.drop_duplicates()

    num_cols = df.select_dtypes(include=["int64", "float64"]).columns
    df[num_cols] = df[num_cols].fillna(-1)

    if "Time" in df.columns:
        df["Hour"] = (df["Time"] / 3600).astype(int) % 24
    if "Amount" in df.columns:
        df["LogAmount"] = np.log1p(df["Amount"])

    return df


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Accept a CSV file and return:
    - per-row fraud_prob and pred_label
    - global SHAP importance
    - local SHAP explanation for the first row
    """
    content = await file.read()
    df_raw = pd.read_csv(io.BytesIO(content))

    # Preprocess
    df = preprocess_like_training(df_raw)

    # Separate features
    if "Class" in df.columns:
        X = df.drop(columns=["Class"])
        y_true = df["Class"].tolist()
    else:
        X = df
        y_true = None

    # Predictions
    probs = model.predict_proba(X)[:, 1]
    labels = (probs >= 0.5).astype(int)

    predictions = []
    for idx, (p, l) in enumerate(zip(probs, labels)):
        row = {"index": int(idx), "fraud_prob": float(p), "pred_label": int(l)}
        if y_true is not None:
            row["true_label"] = int(y_true[idx])
        predictions.append(row)

    # SHAP global and local
    global_importance = []
    local_explanation = None

    if explainer is not None:
        # Use a sample for speed
        sample_size = min(300, len(X))
        X_sample = X.iloc[:sample_size]
        shap_values = explainer(X_sample)

        # shap_values.values shape: (n_samples, n_features)
        sv = shap_values.values
        # Global importance: mean |SHAP| per feature
        mean_abs = np.mean(np.abs(sv), axis=0)
        features = list(X.columns)

        for f, imp in sorted(zip(features, mean_abs), key=lambda t: t[1], reverse=True):
            global_importance.append({"feature": f, "importance": float(imp)})

        # Local explanation: first row
        row_idx = 0
        local_vals = sv[row_idx]
        local_explanation = {
            "index": int(row_idx),
            "features": features,
            "shap_values": [float(v) for v in local_vals],
            "base_value": float(shap_values.base_values[row_idx])
            if np.ndim(shap_values.base_values) > 0
            else float(shap_values.base_values),
        }

    return {
        "predictions": predictions,
        "global_importance": global_importance,
        "local_explanation": local_explanation,
    }