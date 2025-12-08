# src/explain.py

import os
import joblib
import pandas as pd
import numpy as np

from src.utils import get_models_dir


def load_model(model_name: str = "xgb_model.joblib"):
    models_dir = get_models_dir()
    path = os.path.join(models_dir, model_name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found at {path}")
    return joblib.load(path)


def get_global_importance(model, X_sample: pd.DataFrame, top_n: int = 20):
    """Return top features by feature_importances_ (fallback explainability)."""
    if not hasattr(model, "feature_importances_"):
        return None
    importances = model.feature_importances_
    df_imp = pd.DataFrame(
        {"feature": X_sample.columns, "importance": importances}
    ).sort_values("importance", ascending=False)
    return df_imp.head(top_n)


def compute_local_shap_kernel(model, X_background: pd.DataFrame, row: pd.DataFrame):
    """
    Compute SHAP values for a single row using model-agnostic KernelExplainer.
    This avoids TreeExplainer/xgboost internal compatibility issues.
    """
    try:
        import shap
    except ImportError:
        return None, "shap is not installed in this environment."

    # Use a small background sample for speed
    background = X_background.sample(
        n=min(200, len(X_background)), random_state=42
    )

    # Define prediction function: takes numpy array, returns probabilities
    def f(x):
        return model.predict_proba(x)[:, 1]

    explainer = shap.KernelExplainer(f, background.to_numpy())
    shap_values = explainer.shap_values(row.to_numpy())
    # shap_values is a 1D array here
    return np.array(shap_values), None
