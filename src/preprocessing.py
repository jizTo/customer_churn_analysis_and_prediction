"""
preprocessing.py
Data Cleaning & Preprocessing for Telco Customer Churn Dataset
"""

import pandas as pd
import numpy as np
import os


def load_data(filepath: str) -> pd.DataFrame:
    """Load raw CSV dataset."""
    df = pd.read_csv(filepath)
    print(f"[INFO] Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def inspect_data(df: pd.DataFrame) -> None:
    """Print schema and basic info."""
    print("\n=== SCHEMA ===")
    print(df.dtypes)
    print("\n=== MISSING VALUES ===")
    print(df.isnull().sum())
    print("\n=== DUPLICATES ===")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print("\n=== BASIC STATS ===")
    print(df.describe())


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Full cleaning pipeline."""
    df = df.copy()

    # ── 1. Treat blank strings as NaN ──────────────────────────────────────
    df.replace(r'^\s*$', np.nan, regex=True, inplace=True)

    # ── 2. Convert TotalCharges to numeric ─────────────────────────────────
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    print(f"[INFO] TotalCharges NaNs after conversion: {df['TotalCharges'].isnull().sum()}")

    # ── 3. Impute missing values ────────────────────────────────────────────
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()

    for col in num_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"[INFO] Filled numeric '{col}' with median={median_val:.2f}")

    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            print(f"[INFO] Filled categorical '{col}' with mode='{mode_val}'")

    # ── 4. Remove duplicates ────────────────────────────────────────────────
    before = len(df)
    df.drop_duplicates(inplace=True)
    print(f"[INFO] Removed {before - len(df)} duplicate rows")

    # ── 5. Encode target: Churn Yes=1, No=0 ────────────────────────────────
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # ── 6. Drop customerID (not useful for ML) ──────────────────────────────
    if 'customerID' in df.columns:
        df.drop(columns=['customerID'], inplace=True)

    return df


def detect_outliers(df: pd.DataFrame) -> None:
    """Detect outliers using IQR method."""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    print("\n=== OUTLIER DETECTION (IQR) ===")
    for col in num_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower) | (df[col] > upper)].shape[0]
        if outliers > 0:
            print(f"  {col}: {outliers} outliers (bounds: [{lower:.2f}, {upper:.2f}])")


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """One-Hot Encode all remaining categorical columns."""
    df = df.copy()
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    print(f"\n[INFO] One-Hot Encoding columns: {cat_cols}")
    df = pd.get_dummies(df, columns=cat_cols, drop_first=False)
    # Convert bool columns to int
    bool_cols = df.select_dtypes(include='bool').columns
    df[bool_cols] = df[bool_cols].astype(int)
    print(f"[INFO] Encoded dataset shape: {df.shape}")
    return df


def save_processed(df: pd.DataFrame, path: str) -> None:
    """Save cleaned, encoded DataFrame."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[INFO] Processed dataset saved → {path}")


def run_preprocessing(raw_path: str, processed_path: str) -> pd.DataFrame:
    """End-to-end preprocessing pipeline."""
    df_raw = load_data(raw_path)
    inspect_data(df_raw)
    df_clean = clean_data(df_raw)
    detect_outliers(df_clean)
    df_encoded = encode_features(df_clean)
    save_processed(df_encoded, processed_path)
    return df_encoded, df_clean


if __name__ == "__main__":
    run_preprocessing(
        raw_path="data/raw/telco_churn.csv",
        processed_path="data/processed/telco_churn_processed.csv"
    )
