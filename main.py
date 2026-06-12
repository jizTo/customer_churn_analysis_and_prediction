"""
main.py
End-to-End Customer Churn Analysis & Prediction Pipeline
"""
import io
import sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import os
import time

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from preprocessing import run_preprocessing
from eda           import run_eda
from segmentation  import run_segmentation
from model         import run_models
from visualization import run_feature_importance
from retention     import run_retention

import pandas as pd

RAW_PATH       = "data/raw/telco_churn.csv"
PROCESSED_PATH = "data/processed/telco_churn_processed.csv"


def banner(title: str):
    width = 70
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def main():
    start = time.time()
    print("\n" + "=" * 70)
    print("  CUSTOMER CHURN ANALYSIS & PREDICTION -- END-TO-END PIPELINE")
    print("  Telco Customer Churn Dataset")
    print("=" * 70)

    # STEP 1: Preprocessing
    banner("STEP 1 | DATA CLEANING & PREPROCESSING")
    df_encoded, df_clean = run_preprocessing(RAW_PATH, PROCESSED_PATH)
    df_raw = pd.read_csv(RAW_PATH)

    # STEP 2: EDA
    banner("STEP 2 | EXPLORATORY DATA ANALYSIS")
    stats = run_eda(df_raw, df_encoded)

    # STEP 3: Segmentation
    banner("STEP 3 | CUSTOMER SEGMENTATION")
    df_seg, seg_metrics = run_segmentation(df_raw)

    # STEP 4: Model Training
    banner("STEP 4 | CHURN PREDICTION MODELS")
    (best_model, best_name, X_train, X_test,
     y_train, y_test, scaler,
     feature_cols, df_results, rf_model) = run_models(df_encoded)

    # STEP 5: Feature Importance
    banner("STEP 5 | FEATURE IMPORTANCE & SHAP")
    feat_df = run_feature_importance(
        rf_model, best_model, X_train, X_test, feature_cols, best_name
    )

    # STEP 6: Retention Strategy
    banner("STEP 6 | CUSTOMER RETENTION STRATEGY")
    df_ltv = run_retention(df_raw)

    # STEP 7: Final Summary
    elapsed = time.time() - start
    banner("PIPELINE COMPLETE")
    print(f"\n  Total Execution Time:  {elapsed:.1f} seconds")
    print(f"\n  Outputs:")
    print(f"     Charts    -> outputs/charts/   ({len(os.listdir('outputs/charts'))} files)")
    print(f"     Reports   -> outputs/reports/  ({len(os.listdir('outputs/reports'))} files)")
    print(f"     Models    -> outputs/models/   ({len(os.listdir('outputs/models'))} files)")
    print(f"     Processed -> {PROCESSED_PATH}")
    print(f"\n  Best Model: {best_name}")
    best_row = df_results[df_results['Model'] == best_name].iloc[0]
    print(f"     Accuracy : {best_row['Accuracy']:.4f}")
    print(f"     F1 Score : {best_row['F1']:.4f}")
    print(f"     ROC AUC  : {best_row['ROC_AUC']:.4f}")
    print(f"\n  Key Metrics:")
    print(f"     Total Customers : {stats['total_customers']:,}")
    print(f"     Churn Rate      : {stats['churn_rate_pct']}%")
    print(f"     Avg Monthly     : ${stats['avg_monthly_charges']}")
    print(f"     Avg Tenure      : {stats['avg_tenure']} months")
    print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()
