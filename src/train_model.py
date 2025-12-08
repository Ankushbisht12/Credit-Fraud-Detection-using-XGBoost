# src/train_model.py

import os
import joblib
import numpy as np

from sklearn.model_selection import train_test_split

from src.utils import get_data_path, get_models_dir, RANDOM_STATE
from src.data_loader import load_and_preprocess
from src.model import build_xgb_model
from src.evaluation import evaluate_predictions


def main():
    print("=== TRAIN MODEL SCRIPT STARTED ===")

    data_path = get_data_path("creditcard.csv")
    print("Looking for data at:", data_path)

    if not os.path.exists(data_path):
        print("ERROR: CSV not found. Put your dataset at:", data_path)
        return

    # 1. Load + preprocess
    df = load_and_preprocess(data_path)
    print("Data loaded. Shape:", df.shape)

    if "Class" not in df.columns:
        print("ERROR: No 'Class' column found (target).")
        return

    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)

    # 2. Train-test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos_weight = neg / pos if pos > 0 else 1.0
    print(f"Train negatives: {neg}, positives: {pos}, scale_pos_weight: {scale_pos_weight:.2f}")

    # 3. Build and train model
    model = build_xgb_model(scale_pos_weight=scale_pos_weight)
    model.fit(X_train, y_train)
    print("Model trained.")

    # 4. Evaluate on test set
    probs = model.predict_proba(X_test)[:, 1]
    results = evaluate_predictions(y_test, probs, threshold=0.5)

    print("\n=== Evaluation (threshold = 0.5) ===")
    print("Precision:", results["precision"])
    print("Recall   :", results["recall"], "(important for catching fraud)")
    print("F1       :", results["f1"])
    print("ROC-AUC  :", results["roc_auc"])
    print("PR-AUC   :", results["pr_auc"])
    print("\nConfusion matrix:")
    print(results["confusion_matrix"])
    print("\nClassification report:")
    print(results["classification_report"])

    # 5. Save model
    models_dir = get_models_dir()
    model_path = os.path.join(models_dir, "xgb_model.joblib")
    joblib.dump(model, model_path)
    print("\nModel saved to:", model_path)
    print("=== TRAIN MODEL SCRIPT FINISHED ===")


if __name__ == "__main__":
    main()
