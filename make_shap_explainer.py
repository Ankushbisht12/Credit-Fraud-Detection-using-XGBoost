# make_shap_explainer.py
"""
Create and save a SHAP TreeExplainer:
- Loads models/xgb_model.joblib
- Loads & preprocesses data/creditcard.csv
- Takes a background sample for SHAP
- Saves explainer to models/shap_explainer.joblib
"""

import os
import joblib
import numpy as np

from preprocessing import load_and_preprocess

RANDOM_STATE = 42


def main():
    print("=== MAKE SHAP EXPLAINER STARTED ===")

    root = os.getcwd()
    data_path = os.path.join(root, "data", "creditcard.csv")
    model_path = os.path.join(root, "models", "xgb_model.joblib")
    explainer_path = os.path.join(root, "models", "shap_explainer.joblib")

    print("Using data:", data_path)
    print("Using model:", model_path)

    if not os.path.exists(model_path):
        print("ERROR: model file not found. Train the model first (train_simple.py).")
        return

    import shap  # ensure shap is installed

    # Load model
    model = joblib.load(model_path)
    print("Model loaded.")

    # Load and preprocess data
    df = load_and_preprocess(data_path)
    if "Class" in df.columns:
        X = df.drop(columns=["Class"])
    else:
        X = df

    # Take a background sample for SHAP
    n_background = min(5000, len(X))
    background = X.sample(n=n_background, random_state=RANDOM_STATE)
    print("Background sample shape for SHAP:", background.shape)

    print("Creating SHAP TreeExplainer (this may take a bit)...")
    try:
        explainer = shap.TreeExplainer(model)
        # Test one call to ensure it's valid
        _ = explainer(background.iloc[:10])
        os.makedirs(os.path.join(root, "models"), exist_ok=True)
        joblib.dump(explainer, explainer_path)
        print("SHAP explainer saved to:", explainer_path)
    except Exception as e:
        print("ERROR while creating SHAP explainer:", e)
        print("You can still use the app; it will fall back to feature_importances_.")

    print("=== MAKE SHAP EXPLAINER FINISHED ===")


if __name__ == "__main__":
    main()
