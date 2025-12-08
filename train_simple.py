# train_simple.py
"""
Simple standalone training script.
- Reads data/creditcard.csv
- Uses preprocessing.py
- Trains XGBoost
- Saves models/xgb_model.joblib
"""

import os
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from preprocessing import load_and_preprocess

RANDOM_STATE = 42


def main():
    print("=== SIMPLE TRAIN SCRIPT STARTED ===")

    # 1) Locate dataset
    data_path = os.path.join(os.getcwd(), "data", "creditcard.csv")
    print("Looking for data at:", data_path)

    if not os.path.exists(data_path):
        print("ERROR: data/creditcard.csv not found.")
        print("Put your CSV at: data/creditcard.csv and run again.")
        return

    # 2) Load + preprocess
    df = load_and_preprocess(data_path)
    print("After preprocessing shape:", df.shape)

    if "Class" not in df.columns:
        print("ERROR: 'Class' column (target) not found in dataset.")
        return

    # 3) Split features / target
    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos_weight = neg / pos if pos > 0 else 1.0
    print(f"Train negatives: {neg}, positives: {pos}, scale_pos_weight: {scale_pos_weight:.2f}")

    # 4) Define and train XGBoost
    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        n_estimators=200,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        verbosity=1,
    )

    print("Training XGBoost...")
    model.fit(X_train, y_train)
    print("Model trained.")

    # 5) Evaluate
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    print("\n=== Evaluation (threshold = 0.5) ===")
    print("\nClassification Report:")
    print(classification_report(y_test, preds, digits=4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, preds))

    ap = average_precision_score(y_test, probs)
    auc = roc_auc_score(y_test, probs)

    print(f"\nPR-AUC: {ap:.4f}")
    print(f"ROC-AUC: {auc:.4f}")

    # 6) Save model
    models_dir = os.path.join(os.getcwd(), "models")
    os.makedirs(models_dir, exist_ok=True)

    model_path = os.path.join(models_dir, "xgb_model.joblib")
    joblib.dump(model, model_path)
    print("\nModel saved to:", model_path)

    print("\n=== SIMPLE TRAIN SCRIPT FINISHED ===")


if __name__ == "__main__":
    main()
