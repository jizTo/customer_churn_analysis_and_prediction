"""
visualization.py
Feature Importance & SHAP Analysis for Churn Prediction
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

CHART_DIR  = "outputs/charts"
REPORT_DIR = "outputs/reports"
os.makedirs(CHART_DIR,  exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

BG_COLOR   = "#0F0E17"
TEXT_COLOR = "#FFFFFE"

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


def plot_feature_importance(rf_model, feature_cols: list, top_n: int = 20):
    """Plot and save feature importance from Random Forest."""
    importances = rf_model.feature_importances_
    feat_df = pd.DataFrame({
        'Feature':    feature_cols,
        'Importance': importances
    }).sort_values('Importance', ascending=False).head(top_n)

    gradient_colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(feat_df)))

    fig, ax = plt.subplots(figsize=(12, 8))
    fig.suptitle(f"Top {top_n} Feature Importances (Random Forest)", color=TEXT_COLOR, fontsize=15, fontweight='bold')
    bars = ax.barh(feat_df['Feature'][::-1], feat_df['Importance'][::-1],
                   color=gradient_colors[::-1], edgecolor=BG_COLOR)
    for bar, val in zip(bars, feat_df['Importance'][::-1]):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2.,
                f"{val:.4f}", va='center', ha='left', color=TEXT_COLOR, fontsize=9)
    ax.set_xlabel("Importance Score", color=TEXT_COLOR)
    ax.set_ylabel("Feature", color=TEXT_COLOR)
    plt.tight_layout()
    save_fig("22_feature_importance.png")
    print(f"\n[TOP {top_n} FEATURES]\n{feat_df.to_string(index=False)}")
    return feat_df


def run_shap_analysis(best_model, X_train: pd.DataFrame, X_test: pd.DataFrame,
                      feature_cols: list, best_name: str):
    """Run SHAP analysis if available."""
    try:
        import shap
        print("\n[SHAP] Computing SHAP values...")
        X_train_df = pd.DataFrame(X_train, columns=feature_cols)
        X_test_df  = pd.DataFrame(X_test,  columns=feature_cols)

        if "XGBoost" in best_name or "Random Forest" in best_name:
            explainer = shap.TreeExplainer(best_model)
        else:
            explainer = shap.LinearExplainer(best_model, X_train_df)

        shap_values = explainer.shap_values(X_test_df)
        sv = shap_values[1] if isinstance(shap_values, list) else shap_values

        # Summary plot
        fig, ax = plt.subplots(figsize=(12, 8))
        shap.summary_plot(sv, X_test_df, show=False, plot_type='bar', max_display=15)
        fig.suptitle("SHAP Feature Importance", color=TEXT_COLOR, fontsize=14, fontweight='bold')
        plt.tight_layout()
        save_fig("23_shap_summary.png")

        # Dot plot
        fig2, ax2 = plt.subplots(figsize=(12, 8))
        shap.summary_plot(sv, X_test_df, show=False, max_display=15)
        fig2.suptitle("SHAP Dot Plot", color=TEXT_COLOR, fontsize=14, fontweight='bold')
        plt.tight_layout()
        save_fig("24_shap_dot.png")
        print("[SHAP] Analysis complete.")
    except ImportError:
        print("[SHAP] SHAP library not installed – skipping SHAP analysis.")
    except Exception as e:
        print(f"[SHAP] Error: {e} – skipping SHAP analysis.")


def save_top_drivers(feat_df: pd.DataFrame, top_n: int = 10):
    """Save top churn drivers to report."""
    report = "=== TOP CHURN DRIVERS ===\n\n"
    for i, (_, row) in enumerate(feat_df.head(top_n).iterrows(), 1):
        report += f"  {i:2d}. {row['Feature']:<40} Importance: {row['Importance']:.4f}\n"
    report += """
INTERPRETATION:
  1. tenure           – Longer-tenured customers churn less; protect new customers.
  2. MonthlyCharges   – Higher charges increase churn risk significantly.
  3. TotalCharges     – Correlated with tenure; high-value, loyal customers.
  4. Contract_*       – Month-to-month customers are the highest risk group.
  5. InternetService  – Fiber optic customers churn more (likely price/service quality).
  6. OnlineSecurity   – Lack of security services increases churn probability.
  7. TechSupport      – No tech support is a strong churn predictor.
  8. PaymentMethod    – Electronic check correlates with higher churn.
  9. PaperlessBilling – Digital-first customers are more likely to switch.
 10. SeniorCitizen    – Senior customers need special retention attention.
"""
    path = os.path.join(REPORT_DIR, "top_churn_drivers.txt")
    with open(path, 'w') as f:
        f.write(report)
    print(report)
    print(f"[REPORT] Saved → {path}")


def run_feature_importance(rf_model, best_model, X_train, X_test,
                           feature_cols: list, best_name: str):
    """Full feature importance pipeline."""
    print("\n[FEATURE IMPORTANCE] Starting analysis...")
    feat_df = plot_feature_importance(rf_model, feature_cols, top_n=20)
    run_shap_analysis(best_model, X_train, X_test, feature_cols, best_name)
    save_top_drivers(feat_df, top_n=10)
    print("[FEATURE IMPORTANCE] Complete.")
    return feat_df


if __name__ == "__main__":
    print("Run from main.py to use feature importance analysis.")
