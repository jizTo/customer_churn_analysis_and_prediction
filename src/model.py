"""
model.py
Churn Prediction Models: Logistic Regression, Random Forest, XGBoost
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection     import train_test_split, cross_val_score
from sklearn.preprocessing       import StandardScaler
from sklearn.linear_model        import LogisticRegression
from sklearn.ensemble            import RandomForestClassifier
from sklearn.metrics             import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, ConfusionMatrixDisplay
)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[WARNING] XGBoost not installed – skipping XGBoost model.")

CHART_DIR  = "outputs/charts"
MODEL_DIR  = "outputs/models"
REPORT_DIR = "outputs/reports"
os.makedirs(CHART_DIR,  exist_ok=True)
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

BG_COLOR   = "#0F0E17"
TEXT_COLOR = "#FFFFFE"
PALETTE    = ["#4361EE", "#F72585"]

def apply_dark_style():
    plt.rcParams.update({
        "figure.facecolor": BG_COLOR,
        "axes.facecolor":   "#1A1A2E",
        "axes.edgecolor":   "#2E2D3D",
        "axes.labelcolor":  TEXT_COLOR,
        "xtick.color":      TEXT_COLOR,
        "ytick.color":      TEXT_COLOR,
        "text.color":       TEXT_COLOR,
        "grid.color":       "#2E2D3D",
        "grid.linestyle":   "--",
        "grid.alpha":       0.4,
        "font.size":        11,
    })

apply_dark_style()

def save_fig(name):
    path = os.path.join(CHART_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor=BG_COLOR)
    plt.close()
    print(f"[CHART] Saved → {path}")


def prepare_data(df_encoded: pd.DataFrame):
    """Split features/target, train/test."""
    X = df_encoded.drop(columns=['Churn'])
    y = df_encoded['Churn']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    # Scale
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)
    print(f"[DATA] Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, X_train_sc, X_test_sc, scaler, X.columns.tolist()


def evaluate_model(name, model, X_test, y_test, y_pred, y_prob=None):
    """Compute and return all metrics."""
    acc = accuracy_score(y_test, y_pred)
    pre = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob) if y_prob is not None else None
    print(f"\n=== {name} ===")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {pre:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    if auc: print(f"  ROC AUC:   {auc:.4f}")
    print(classification_report(y_test, y_pred))
    return {"Model": name, "Accuracy": acc, "Precision": pre,
            "Recall": rec, "F1": f1, "ROC_AUC": auc}


def plot_confusion_matrix(name, y_test, y_pred, filename):
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f"Confusion Matrix – {name}", color=TEXT_COLOR, fontsize=13)
    ax.set_facecolor("#1A1A2E")
    fig.set_facecolor(BG_COLOR)
    plt.tight_layout()
    save_fig(filename)


def plot_roc_curves(roc_data: list):
    fig, ax = plt.subplots(figsize=(9, 7))
    fig.suptitle("ROC Curves – Model Comparison", color=TEXT_COLOR, fontsize=15, fontweight='bold')
    colors = ["#4361EE", "#4CC9F0", "#F72585", "#7209B7"]
    for i, (name, fpr, tpr, auc) in enumerate(roc_data):
        ax.plot(fpr, tpr, color=colors[i % len(colors)], linewidth=2.5,
                label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label="Random (AUC=0.5)")
    ax.set_xlabel("False Positive Rate", color=TEXT_COLOR)
    ax.set_ylabel("True Positive Rate", color=TEXT_COLOR)
    ax.legend(labelcolor=TEXT_COLOR, facecolor="#1A1A2E")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_fig("20_roc_curves.png")


def plot_model_comparison(results: list):
    df_res = pd.DataFrame(results).set_index('Model')
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC_AUC']
    df_plot = df_res[metrics].dropna(axis=1)
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Model Performance Comparison", color=TEXT_COLOR, fontsize=15, fontweight='bold')
    x = np.arange(len(df_plot.columns))
    width = 0.25
    colors = ["#4361EE", "#4CC9F0", "#F72585"]
    for i, (model_name, row) in enumerate(df_plot.iterrows()):
        bars = ax.bar(x + i * width, row.values, width, label=model_name,
                      color=colors[i % len(colors)], edgecolor=BG_COLOR)
        for bar, val in zip(bars, row.values):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                    f"{val:.3f}", ha='center', va='bottom', color=TEXT_COLOR, fontsize=8)
    ax.set_xticks(x + width)
    ax.set_xticklabels(df_plot.columns)
    ax.set_ylabel("Score", color=TEXT_COLOR)
    ax.set_ylim(0, 1.1)
    ax.legend(labelcolor=TEXT_COLOR, facecolor="#1A1A2E")
    plt.tight_layout()
    save_fig("21_model_comparison.png")


def run_models(df_encoded: pd.DataFrame):
    """Train, evaluate, compare all models. Return best model + feature columns."""
    X_train, X_test, y_train, y_test, X_train_sc, X_test_sc, scaler, feature_cols = prepare_data(df_encoded)

    results  = []
    roc_data = []

    # ── Model 1: Logistic Regression ──────────────────────────────────────
    print("\n[MODEL] Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_sc, y_train)
    y_pred_lr   = lr.predict(X_test_sc)
    y_prob_lr   = lr.predict_proba(X_test_sc)[:, 1]
    metrics_lr  = evaluate_model("Logistic Regression", lr, X_test_sc, y_test, y_pred_lr, y_prob_lr)
    results.append(metrics_lr)
    plot_confusion_matrix("Logistic Regression", y_test, y_pred_lr, "17_cm_logistic.png")
    fpr, tpr, _ = roc_curve(y_test, y_prob_lr)
    roc_data.append(("Logistic Regression", fpr, tpr, metrics_lr['ROC_AUC']))

    # ── Model 2: Random Forest ────────────────────────────────────────────
    print("\n[MODEL] Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf   = rf.predict(X_test)
    y_prob_rf   = rf.predict_proba(X_test)[:, 1]
    metrics_rf  = evaluate_model("Random Forest", rf, X_test, y_test, y_pred_rf, y_prob_rf)
    results.append(metrics_rf)
    plot_confusion_matrix("Random Forest", y_test, y_pred_rf, "18_cm_random_forest.png")
    fpr, tpr, _ = roc_curve(y_test, y_prob_rf)
    roc_data.append(("Random Forest", fpr, tpr, metrics_rf['ROC_AUC']))

    # ── Model 3: XGBoost ─────────────────────────────────────────────────
    xgb_model = None
    if XGBOOST_AVAILABLE:
        print("\n[MODEL] Training XGBoost...")
        xgb_model = XGBClassifier(n_estimators=200, use_label_encoder=False,
                                  eval_metric='logloss', random_state=42)
        xgb_model.fit(X_train, y_train)
        y_pred_xgb  = xgb_model.predict(X_test)
        y_prob_xgb  = xgb_model.predict_proba(X_test)[:, 1]
        metrics_xgb = evaluate_model("XGBoost", xgb_model, X_test, y_test, y_pred_xgb, y_prob_xgb)
        results.append(metrics_xgb)
        plot_confusion_matrix("XGBoost", y_test, y_pred_xgb, "19_cm_xgboost.png")
        fpr, tpr, _ = roc_curve(y_test, y_prob_xgb)
        roc_data.append(("XGBoost", fpr, tpr, metrics_xgb['ROC_AUC']))

    # ── ROC Curve comparison ──────────────────────────────────────────────
    plot_roc_curves(roc_data)
    plot_model_comparison(results)

    # ── Choose best model ─────────────────────────────────────────────────
    df_results = pd.DataFrame(results)
    best_idx   = df_results['ROC_AUC'].idxmax()
    best_row   = df_results.iloc[best_idx]
    best_name  = best_row['Model']
    print(f"\n[BEST MODEL] → {best_name} (ROC AUC = {best_row['ROC_AUC']:.4f})")

    # Map model name to object and test data
    model_map = {
        "Logistic Regression": (lr,        X_test_sc, y_test, y_prob_lr),
        "Random Forest":        (rf,        X_test,    y_test, y_prob_rf),
    }
    if XGBOOST_AVAILABLE:
        model_map["XGBoost"] = (xgb_model, X_test, y_test, y_prob_xgb)

    best_model, X_test_best, y_test_best, best_probs = model_map[best_name]

    # ── Save best model & scaler ──────────────────────────────────────────
    joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))
    joblib.dump(scaler,     os.path.join(MODEL_DIR, "scaler.pkl"))
    print(f"[MODEL] Saved best model → {MODEL_DIR}/best_model.pkl")

    # ── Save results CSV ──────────────────────────────────────────────────
    df_results.to_csv(os.path.join(REPORT_DIR, "model_results.csv"), index=False)
    print(f"[REPORT] Saved model results → {REPORT_DIR}/model_results.csv")

    return best_model, best_name, X_train, X_test, y_train, y_test, scaler, feature_cols, df_results, rf


if __name__ == "__main__":
    from preprocessing import run_preprocessing
    df_encoded, _ = run_preprocessing("data/raw/telco_churn.csv", "data/processed/telco_churn_processed.csv")
    run_models(df_encoded)
