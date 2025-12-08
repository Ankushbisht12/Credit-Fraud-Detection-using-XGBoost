# src/model.py

from xgboost import XGBClassifier
from src.utils import RANDOM_STATE


def build_xgb_model(scale_pos_weight: float = 1.0) -> XGBClassifier:
    """
    Returns an XGBoost classifier configured for imbalanced fraud data.
    """
    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",      # PR-AUC is good for imbalance
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        n_estimators=200,         # can increase later when things are stable
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        verbosity=1,
    )
    return model
