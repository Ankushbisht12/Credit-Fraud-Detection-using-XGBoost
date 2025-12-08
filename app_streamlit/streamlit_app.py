# app_streamlit/streamlit_app.py

import os
import io
import warnings

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
)

warnings.filterwarnings("ignore", category=UserWarning)

# ====== PATH SETTINGS ======
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "xgb_model.joblib")

# We reuse your preprocessing pipeline from preprocessing.py at project root
import preprocessing  # make sure preprocessing.py exists


# ========== HELPER FUNCTIONS ==========

@st.cache_resource
def load_trained_model():
    """Load the trained XGBoost model from models/xgb_model.joblib."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. "
            "Train the model first using train_simple.py."
        )
    model = joblib.load(MODEL_PATH)
    return model


def apply_preprocessing_to_uploaded(uploaded_file):
    """
    1) Read uploaded CSV once for raw preview.
    2) Save it temporarily to disk.
    3) Call preprocessing.load_and_preprocess(temp_path) to reuse your pipeline.
    """
    # 1) Preview raw
    uploaded_file.seek(0)
    df_raw = pd.read_csv(uploaded_file)

    # 2) Save to temp file for pipeline
    uploaded_file.seek(0)
    temp_path = os.path.join(PROJECT_ROOT, "uploaded_temp.csv")
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.read())

    # 3) Preprocess using your pipeline
    df_processed = preprocessing.load_and_preprocess(temp_path)
    return df_raw, df_processed


def compute_global_importance_feature_importances(model, X_sample, top_n=20):
    """Fallback global explainability using model.feature_importances_."""
    if not hasattr(model, "feature_importances_"):
        return None
    importances = model.feature_importances_
    df_imp = (
        pd.DataFrame({"feature": X_sample.columns, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
    )
    return df_imp


def compute_global_importance_shap(model, X_sample, max_samples=1000):
    """
    Try to compute SHAP global importance.
    Returns (figure, error_message).
    If SHAP fails → (None, error_message)
    """
    try:
        import shap

        # sample subset for speed
        if len(X_sample) > max_samples:
            sample = X_sample.sample(n=max_samples, random_state=42)
        else:
            sample = X_sample.copy()

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(sample)

        plt.figure()
        shap.summary_plot(shap_values, sample, show=False)
        fig = plt.gcf()
        return fig, None

    except Exception as e:
        return None, str(e)


def compute_local_explanation_shap(model, X_row):
    """
    SHAP local explanation for a single row.
    Returns (shap_values_for_row, error_message).
    """
    try:
        import shap

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_row)

        if isinstance(shap_values, (list, tuple)):
            sv_row = shap_values[0][0]
        else:
            sv_row = shap_values[0]

        return sv_row, None
    except Exception as e:
        return None, str(e)


def nice_metric_card(label, value, color_bg):
    st.markdown(
        f"""
        <div style="
            padding: 16px;
            border-radius: 16px;
            background: {color_bg};
            color: #ffffff;
            text-align: center;
            box-shadow: 0 10px 25px rgba(0,0,0,0.28);
            backdrop-filter: blur(8px);
        ">
            <div style="font-size: 14px; opacity: 0.9;">{label}</div>
            <div style="font-size: 22px; font-weight: 700; margin-top: 4px;">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def compute_full_metrics(y_true, probs, threshold):
    """
    Compute accuracy, precision, recall, f1, confusion matrix
    for a given threshold.
    """
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    y_pred = (probs >= threshold).astype(int)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": cm,
        "y_pred": y_pred,
    }


def compute_curves(y_true, probs):
    """Return PR and ROC curve points."""
    precision, recall, pr_thresh = precision_recall_curve(y_true, probs)
    fpr, tpr, roc_thresh = roc_curve(y_true, probs)
    return (precision, recall, pr_thresh), (fpr, tpr, roc_thresh)


def compute_cost_for_threshold(y_true, probs, threshold, cost_fp, cost_fn):
    """
    Compute total cost for a given threshold.
    cost_fp: cost of false positive
    cost_fn: cost of false negative
    """
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    y_pred = (probs >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    total_cost = fp * cost_fp + fn * cost_fn

    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "total_cost": total_cost,
    }


def search_best_threshold(y_true, probs, mode, cost_fp=1.0, cost_fn=10.0):
    """
    Threshold Optimizer:
    - mode = 'f1' → maximize F1
    - mode = 'recall' → maximize recall
    - mode = 'cost' → minimize financial cost
    Returns dict with best_threshold, metrics, cost.
    """
    thresholds = np.linspace(0.01, 0.99, 99)
    best = None

    for t in thresholds:
        metrics = compute_full_metrics(y_true, probs, t)
        cost_info = compute_cost_for_threshold(y_true, probs, t, cost_fp, cost_fn)

        if mode == "f1":
            score = metrics["f1"]
        elif mode == "recall":
            score = metrics["recall"]
        elif mode == "cost":
            # lower cost is better → use negative
            score = -cost_info["total_cost"]
        else:
            score = metrics["f1"]

        if (best is None) or (score > best["score"]):
            best = {
                "threshold": t,
                "score": score,
                "metrics": metrics,
                "cost": cost_info,
            }

    return best


# ========== STREAMLIT PAGE SETUP ==========

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    layout="wide",
    page_icon="💳",
)

st.markdown(
    """
    <style>
    .main {
        background: radial-gradient(circle at top left, #151833, #050814);
        color: #f5f5f7;
        font-family: 'Segoe UI', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background-color: transparent;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div style="padding: 10px 0 20px 0;">
        <h1 style="color:#ffffff;margin-bottom:4px;">
            💳 Credit Card Fraud Detection
        </h1>
        <p style="color:#c0c4ff;margin:0;">
            XGBoost-based fraud prediction with full evaluation and SHAP-powered explainability.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ========== SIDEBAR CONTROLS ==========

st.sidebar.markdown("## ⚙️ Prediction Settings")

threshold = st.sidebar.slider(
    "Fraud probability threshold",
    0.0,
    1.0,
    0.5,
    0.01,
    help="Predictions with probability ≥ this threshold are flagged as fraud.",
)

use_shap_global = st.sidebar.checkbox(
    "Use SHAP for global explainability (may be slow)", value=False
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 💰 Cost Settings")
cost_fp = st.sidebar.number_input(
    "Cost of False Positive (blocking genuine customer)",
    min_value=0.0,
    value=1.0,
    step=0.5,
)
cost_fn = st.sidebar.number_input(
    "Cost of False Negative (missed fraud)",
    min_value=0.0,
    value=10.0,
    step=0.5,
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📦 Model Status")

# Load model
try:
    model = load_trained_model()
    st.sidebar.success("Model loaded ✅")
except Exception as e:
    st.sidebar.error(f"Model not found: {e}")
    st.stop()

# ========== FILE UPLOAD ==========

st.markdown(
    """
    <div style="
        border-radius: 18px;
        padding: 18px 20px;
        background: linear-gradient(135deg, #111527, #1f2341);
        box-shadow: 0 18px 40px rgba(0,0,0,0.5);
        margin-bottom: 20px;
    ">
        <h3 style="margin:0 0 6px 0; color:#ffffff;">📂 Upload Transactions CSV</h3>
        <p style="margin:0; color:#b0b4ff; font-size:13px;">
            Use the same column structure as the training dataset (e.g., Kaggle creditcard.csv).
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

uploaded = st.file_uploader("Drag & drop or browse CSV file", type=["csv"])

if uploaded is None:
    st.info("Upload a CSV file to see predictions and explanations.")
    st.stop()

# ========== PREPROCESSING & PREDICTION ==========

try:
    df_raw, df_processed = apply_preprocessing_to_uploaded(uploaded)
except Exception as e:
    st.error(f"Failed to preprocess uploaded file: {e}")
    st.stop()

col_raw, col_proc = st.columns(2)

with col_raw:
    st.markdown("#### 📝 Raw data (preview)")
    st.dataframe(df_raw.head(10), use_container_width=True)

with col_proc:
    st.markdown("#### 🧹 Preprocessed data (preview)")
    st.dataframe(df_processed.head(10), use_container_width=True)

# Features & ground truth
if "Class" in df_processed.columns:
    X = df_processed.drop(columns=["Class"])
    y_true = df_processed["Class"].astype(int)
else:
    X = df_processed.copy()
    y_true = None

# Predictions
probs = model.predict_proba(X)[:, 1]
labels = (probs >= threshold).astype(int)

result_df = X.copy()
result_df["fraud_prob"] = probs
result_df["pred_label"] = labels

n_flagged = int(labels.sum())
avg_prob = float(probs.mean())

# ========== SUMMARY CARDS ==========

st.markdown("<br>", unsafe_allow_html=True)
st.markdown("### 📊 Prediction Summary")

c1, c2, c3 = st.columns(3)
with c1:
    nice_metric_card("Total Transactions", f"{len(result_df):,}", "#3238ff")
with c2:
    nice_metric_card("Flagged as Fraud", f"{n_flagged:,}", "#ff4d6a")
with c3:
    nice_metric_card("Avg. Fraud Probability", f"{avg_prob:.3f}", "#00b894")

# If ground truth exists, show current-threshold metrics
if y_true is not None:
    cur_metrics = compute_full_metrics(y_true, probs, threshold)
    st.markdown("### 🧮 Current Threshold Metrics")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        nice_metric_card("Accuracy", f"{cur_metrics['accuracy']:.4f}", "#2d3436")
    with m2:
        nice_metric_card("Precision (Fraud)", f"{cur_metrics['precision']:.4f}", "#6c5ce7")
    with m3:
        nice_metric_card("Recall (Fraud)", f"{cur_metrics['recall']:.4f}", "#00cec9")
    with m4:
        nice_metric_card("F1-score", f"{cur_metrics['f1']:.4f}", "#fdcb6e")

# ========== DETAILED PREDICTIONS ==========

st.markdown("### 🔍 Detailed Predictions")
st.dataframe(result_df.head(200), use_container_width=True)

flagged_df = result_df[result_df["pred_label"] == 1]
st.markdown(f"**Flagged transactions at threshold {threshold:.2f}:** {len(flagged_df):,}")

if not flagged_df.empty:
    buffer = io.StringIO()
    flagged_df.to_csv(buffer, index=False)
    st.download_button(
        "⬇️ Download flagged transactions as CSV",
        data=buffer.getvalue(),
        file_name="flagged_transactions.csv",
        mime="text/csv",
    )

# ========== EVALUATION & THRESHOLD ANALYSIS ==========

st.markdown("<br>", unsafe_allow_html=True)
st.markdown("## 📈 Evaluation & Threshold Analysis")

eval_tab1, eval_tab2, eval_tab3 = st.tabs(
    ["🟦 Threshold Optimizer", "🟩 PR & ROC Curves", "🟧 Financial Cost Evaluation"]
)

if y_true is None:
    with eval_tab1:
        st.info("Ground-truth labels (Class) not available in uploaded data. Threshold optimizer needs the 'Class' column.")
    with eval_tab2:
        st.info("Ground-truth labels (Class) not available. Curves require y_true.")
    with eval_tab3:
        st.info("Ground-truth labels (Class) not available. Cost evaluation requires y_true.")
else:
    # ---------- Threshold Optimizer ----------
    with eval_tab1:
        st.markdown("### 🟦 Threshold Optimizer")

        mode = st.radio(
            "Optimization goal",
            ["Maximize F1-score", "Maximize Recall (fraud)", "Minimize Cost"],
            help="Choose what matters most for your business.",
        )

        if mode == "Maximize F1-score":
            opt_mode = "f1"
        elif mode == "Maximize Recall (fraud)":
            opt_mode = "recall"
        else:
            opt_mode = "cost"

        if st.button("🚀 Run Threshold Optimization"):
            progress = st.progress(0.0)
            # simple animation: simulate progress while computing
            # (search_best_threshold is not very heavy, but we animate anyway)
            best = None
            thresholds = np.linspace(0.01, 0.99, 99)

            for i, t in enumerate(thresholds):
                metrics = compute_full_metrics(y_true, probs, t)
                cost_info = compute_cost_for_threshold(y_true, probs, t, cost_fp, cost_fn)

                if opt_mode == "f1":
                    score = metrics["f1"]
                elif opt_mode == "recall":
                    score = metrics["recall"]
                else:
                    score = -cost_info["total_cost"]

                if (best is None) or (score > best["score"]):
                    best = {
                        "threshold": t,
                        "score": score,
                        "metrics": metrics,
                        "cost": cost_info,
                    }

                progress.progress((i + 1) / len(thresholds))

            progress.empty()

            st.success(f"Recommended threshold: **{best['threshold']:.3f}**")

            b1, b2, b3, b4 = st.columns(4)
            with b1:
                nice_metric_card("Accuracy", f"{best['metrics']['accuracy']:.4f}", "#2d3436")
            with b2:
                nice_metric_card("Precision", f"{best['metrics']['precision']:.4f}", "#6c5ce7")
            with b3:
                nice_metric_card("Recall", f"{best['metrics']['recall']:.4f}", "#00cec9")
            with b4:
                nice_metric_card("F1-score", f"{best['metrics']['f1']:.4f}", "#fdcb6e")

            st.caption("Use this suggested threshold as a guide and adjust the slider in the sidebar if you want to apply it.")

    # ---------- PR & ROC Curves ----------
    with eval_tab2:
        st.markdown("### 🟩 PR Curve & ROC Curve")

        (precision_arr, recall_arr, pr_thresh), (fpr, tpr, roc_thresh) = compute_curves(
            y_true, probs
        )

        cpr, croc = st.columns(2)

        with cpr:
            st.markdown("#### Precision–Recall Curve")
            fig_pr, ax_pr = plt.subplots()
            ax_pr.plot(recall_arr, precision_arr)
            ax_pr.set_xlabel("Recall")
            ax_pr.set_ylabel("Precision")
            ax_pr.set_title("Precision–Recall Curve")
            st.pyplot(fig_pr, clear_figure=True)

        with croc:
            st.markdown("#### ROC Curve")
            fig_roc, ax_roc = plt.subplots()
            ax_roc.plot(fpr, tpr)
            ax_roc.set_xlabel("False Positive Rate")
            ax_roc.set_ylabel("True Positive Rate")
            ax_roc.set_title("ROC Curve")
            st.pyplot(fig_roc, clear_figure=True)

    # ---------- Financial Cost Evaluation ----------
    with eval_tab3:
        st.markdown("### 🟧 Financial Cost Evaluation")

        current_cost_info = compute_cost_for_threshold(
            y_true, probs, threshold, cost_fp, cost_fn
        )

        st.markdown(
            f"""
            With current threshold **{threshold:.2f}**:
            - **False Positives (FP)**: {current_cost_info['fp']:,}
            - **False Negatives (FN)**: {current_cost_info['fn']:,}
            - **Estimated Total Cost**: `{current_cost_info['total_cost']:.2f}`
            """
        )

        st.caption(
            "Cost is computed as: `FP × cost_FP + FN × cost_FN`, where costs come from the sidebar."
        )

# ========== ADVANCED EXPLAINABILITY DASHBOARD ==========

st.markdown("<br>", unsafe_allow_html=True)
st.markdown("## 🧠 Advanced Explainability Dashboard")

exp_tab1, exp_tab2 = st.tabs(["🌐 Global Explainability", "🎯 Local Explainability"])

with exp_tab1:
    st.markdown("### 🌐 Global Explainability")

    sub1, sub2 = st.columns(2)

    with sub1:
        st.markdown("#### SHAP-based (if available)")
        if use_shap_global:
            fig, err = compute_global_importance_shap(model, X)
            if fig is not None:
                st.pyplot(fig, clear_figure=True)
            else:
                st.warning(
                    "Could not compute SHAP global importance:\n\n"
                    f"`{err}`\n\n"
                    "Falling back to feature_importances_ in the right panel."
                )
        else:
            st.info("Enable the SHAP checkbox in the sidebar to compute SHAP global importance.")

    with sub2:
        st.markdown("#### Model Feature Importances")
        df_imp = compute_global_importance_feature_importances(model, X)
        if df_imp is not None:
            st.dataframe(df_imp, use_container_width=True)
        else:
            st.info("Model does not expose feature_importances_ attribute.")

with exp_tab2:
    st.markdown("### 🎯 Local Explainability (per transaction)")

    col_idx, col_show = st.columns([1, 3])

    with col_idx:
        idx = st.number_input(
            "Row index to explain (0-based)",
            min_value=0,
            max_value=max(0, len(X) - 1),
            value=0,
            step=1,
            help="Choose which transaction row to inspect in detail.",
        )
        explain_button = st.button("Explain this transaction")

    with col_show:
        if explain_button:
            row = X.iloc[[int(idx)]]
            st.markdown("#### Transaction Features")
            st.dataframe(row, use_container_width=True)

            st.markdown("#### SHAP Local Explanation")
            shap_vals, err = compute_local_explanation_shap(model, row)

            if shap_vals is not None:
                df_local = (
                    pd.DataFrame({"feature": row.columns, "shap_value": shap_vals})
                    .sort_values("shap_value", key=abs, ascending=False)
                )
                st.dataframe(df_local, use_container_width=True)
                st.caption(
                    "Positive SHAP values push the prediction towards fraud (1), "
                    "negative values push it towards legitimate (0)."
                )
            else:
                st.warning(
                    "Could not compute SHAP local explanation:\n\n"
                    f"`{err}`\n\n"
                    "You can still rely on global feature importance above."
                )
        else:
            st.info("Choose a row index and click **Explain this transaction** to see local SHAP explanation.")
