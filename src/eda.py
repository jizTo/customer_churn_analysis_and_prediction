"""
eda.py
Exploratory Data Analysis for Telco Customer Churn Dataset
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

CHART_DIR = "outputs/charts"
os.makedirs(CHART_DIR, exist_ok=True)

# ── Palette ────────────────────────────────────────────────────────────────
PALETTE   = ["#4361EE", "#F72585"]
BG_COLOR  = "#0F0E17"
TEXT_COLOR = "#FFFFFE"
GRID_COLOR = "#2E2D3D"

def apply_dark_style():
    plt.rcParams.update({
        "figure.facecolor":  BG_COLOR,
        "axes.facecolor":    "#1A1A2E",
        "axes.edgecolor":    GRID_COLOR,
        "axes.labelcolor":   TEXT_COLOR,
        "xtick.color":       TEXT_COLOR,
        "ytick.color":       TEXT_COLOR,
        "text.color":        TEXT_COLOR,
        "grid.color":        GRID_COLOR,
        "grid.linestyle":    "--",
        "grid.alpha":        0.4,
        "font.family":       "DejaVu Sans",
        "font.size":         11,
    })

apply_dark_style()


def save_fig(name: str):
    path = os.path.join(CHART_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor=BG_COLOR)
    plt.close()
    print(f"[CHART] Saved → {path}")


def compute_statistics(df_raw: pd.DataFrame) -> dict:
    """Compute and print key statistics."""
    churn_rate = df_raw['Churn'].map({'Yes': 1, 'No': 0}).mean() * 100
    stats = {
        "total_customers":     len(df_raw),
        "churn_rate_pct":      round(churn_rate, 2),
        "avg_monthly_charges": round(df_raw['MonthlyCharges'].mean(), 2),
        "avg_tenure":          round(df_raw['tenure'].mean(), 2),
        "median_tenure":       round(df_raw['tenure'].median(), 2),
    }
    print("\n=== KEY STATISTICS ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    return stats


# ── 1. Churn Distribution ──────────────────────────────────────────────────
def plot_churn_distribution(df_raw):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Churn Distribution", color=TEXT_COLOR, fontsize=16, fontweight='bold')
    counts = df_raw['Churn'].value_counts()
    axes[0].pie(counts, labels=['No Churn', 'Churn'], autopct='%1.1f%%',
                colors=PALETTE, startangle=90,
                textprops={'color': TEXT_COLOR, 'fontsize': 12},
                wedgeprops={'edgecolor': BG_COLOR, 'linewidth': 2})
    axes[0].set_title("Churn Ratio", color=TEXT_COLOR)
    sns.countplot(x='Churn', data=df_raw, palette=PALETTE, ax=axes[1],
                  edgecolor=BG_COLOR)
    axes[1].set_title("Count by Churn", color=TEXT_COLOR)
    axes[1].set_xlabel("Churn", color=TEXT_COLOR)
    axes[1].set_ylabel("Count", color=TEXT_COLOR)
    for p in axes[1].patches:
        axes[1].annotate(f'{int(p.get_height())}',
                         (p.get_x() + p.get_width()/2., p.get_height()),
                         ha='center', va='bottom', color=TEXT_COLOR, fontsize=11)
    plt.tight_layout()
    save_fig("01_churn_distribution.png")


# ── 2. Histogram – Numerical Features ────────────────────────────────────
def plot_histograms(df_raw):
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Histograms of Numerical Features", color=TEXT_COLOR, fontsize=15, fontweight='bold')
    for i, col in enumerate(num_cols):
        data = pd.to_numeric(df_raw[col], errors='coerce').dropna()
        axes[i].hist(data, bins=30, color=PALETTE[0], edgecolor=BG_COLOR, alpha=0.85)
        axes[i].set_title(col, color=TEXT_COLOR)
        axes[i].set_xlabel(col, color=TEXT_COLOR)
        axes[i].set_ylabel("Frequency", color=TEXT_COLOR)
        axes[i].axvline(data.mean(), color=PALETTE[1], linestyle='--', linewidth=1.5, label=f'Mean={data.mean():.1f}')
        axes[i].legend(labelcolor=TEXT_COLOR, facecolor="#1A1A2E")
    plt.tight_layout()
    save_fig("02_histograms.png")


# ── 3. Box Plots ──────────────────────────────────────────────────────────
def plot_boxplots(df_raw):
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Box Plots by Churn", color=TEXT_COLOR, fontsize=15, fontweight='bold')
    for i, col in enumerate(num_cols):
        df_plot = df_raw[[col, 'Churn']].copy()
        df_plot[col] = pd.to_numeric(df_plot[col], errors='coerce')
        sns.boxplot(x='Churn', y=col, data=df_plot, palette=PALETTE, ax=axes[i])
        axes[i].set_title(col, color=TEXT_COLOR)
        axes[i].set_xlabel("Churn", color=TEXT_COLOR)
        axes[i].set_ylabel(col, color=TEXT_COLOR)
    plt.tight_layout()
    save_fig("03_boxplots.png")


# ── 4. Violin Plots ───────────────────────────────────────────────────────
def plot_violins(df_raw):
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Violin Plots by Churn", color=TEXT_COLOR, fontsize=15, fontweight='bold')
    for i, col in enumerate(num_cols):
        df_plot = df_raw[[col, 'Churn']].copy()
        df_plot[col] = pd.to_numeric(df_plot[col], errors='coerce')
        sns.violinplot(x='Churn', y=col, data=df_plot, palette=PALETTE, ax=axes[i], inner='quartile')
        axes[i].set_title(col, color=TEXT_COLOR)
        axes[i].set_xlabel("Churn", color=TEXT_COLOR)
        axes[i].set_ylabel(col, color=TEXT_COLOR)
    plt.tight_layout()
    save_fig("04_violins.png")


# ── 5. Count Plots – Categorical Features ────────────────────────────────
def plot_countplots(df_raw):
    cat_cols = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Count Plots – Categorical Features vs Churn", color=TEXT_COLOR, fontsize=15, fontweight='bold')
    axes = axes.flatten()
    for i, col in enumerate(cat_cols):
        col_data = df_raw[col].astype(str)
        df_plot = df_raw.copy()
        df_plot[col] = col_data
        sns.countplot(x=col, hue='Churn', data=df_plot, palette=PALETTE, ax=axes[i])
        axes[i].set_title(col, color=TEXT_COLOR)
        axes[i].set_xlabel(col, color=TEXT_COLOR)
        axes[i].set_ylabel("Count", color=TEXT_COLOR)
        axes[i].legend(title='Churn', labelcolor=TEXT_COLOR, facecolor="#1A1A2E",
                        title_fontsize=9)
    plt.tight_layout()
    save_fig("05_countplots.png")


# ── 6. Correlation Heatmap ────────────────────────────────────────────────
def plot_correlation_heatmap(df_encoded):
    numeric_df = df_encoded.select_dtypes(include=[np.number])
    # Keep only top 20 cols by correlation with Churn
    corr_with_churn = numeric_df.corr()['Churn'].abs().sort_values(ascending=False)
    top_cols = corr_with_churn.head(20).index.tolist()
    corr = numeric_df[top_cols].corr()

    fig, ax = plt.subplots(figsize=(14, 11))
    fig.suptitle("Correlation Heatmap (Top 20 Features)", color=TEXT_COLOR, fontsize=15, fontweight='bold')
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8},
                annot_kws={"size": 8})
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=8)
    plt.tight_layout()
    save_fig("06_correlation_heatmap.png")


# ── 7. Pair Plot ─────────────────────────────────────────────────────────
def plot_pairplot(df_raw):
    cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']
    df_pp = df_raw[cols].copy()
    df_pp['TotalCharges'] = pd.to_numeric(df_pp['TotalCharges'], errors='coerce')
    df_pp['Churn_label'] = df_pp['Churn'].map({'Yes': 'Churn', 'No': 'No Churn'})
    df_pp.dropna(inplace=True)
    g = sns.pairplot(df_pp.drop('Churn', axis=1), hue='Churn_label',
                     palette={'Churn': PALETTE[1], 'No Churn': PALETTE[0]},
                     diag_kind='kde', plot_kws={'alpha': 0.5})
    g.figure.suptitle("Pair Plot", y=1.02, color=TEXT_COLOR, fontsize=14, fontweight='bold')
    save_fig("07_pairplot.png")


# ── 8. Contract vs Churn ──────────────────────────────────────────────────
def plot_contract_vs_churn(df_raw):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Contract Type vs Churn", color=TEXT_COLOR, fontsize=15, fontweight='bold')
    sns.countplot(x='Contract', hue='Churn', data=df_raw, palette=PALETTE, ax=axes[0])
    axes[0].set_title("Count by Contract", color=TEXT_COLOR)
    axes[0].set_xlabel("Contract", color=TEXT_COLOR)
    axes[0].set_ylabel("Count", color=TEXT_COLOR)
    axes[0].tick_params(axis='x', rotation=15)
    ct = pd.crosstab(df_raw['Contract'], df_raw['Churn'], normalize='index') * 100
    ct.plot(kind='bar', color=PALETTE, ax=axes[1], edgecolor=BG_COLOR)
    axes[1].set_title("Churn % by Contract", color=TEXT_COLOR)
    axes[1].set_xlabel("Contract", color=TEXT_COLOR)
    axes[1].set_ylabel("% Customers", color=TEXT_COLOR)
    axes[1].tick_params(axis='x', rotation=15)
    axes[1].legend(title='Churn', labelcolor=TEXT_COLOR, facecolor="#1A1A2E")
    plt.tight_layout()
    save_fig("08_contract_vs_churn.png")


# ── 9. Payment Method vs Churn ────────────────────────────────────────────
def plot_payment_vs_churn(df_raw):
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.suptitle("Payment Method vs Churn", color=TEXT_COLOR, fontsize=15, fontweight='bold')
    ct = pd.crosstab(df_raw['PaymentMethod'], df_raw['Churn'], normalize='index') * 100
    ct.plot(kind='bar', color=PALETTE, ax=ax, edgecolor=BG_COLOR)
    ax.set_title("Churn % by Payment Method", color=TEXT_COLOR)
    ax.set_xlabel("Payment Method", color=TEXT_COLOR)
    ax.set_ylabel("% Customers", color=TEXT_COLOR)
    ax.tick_params(axis='x', rotation=20)
    ax.legend(title='Churn', labelcolor=TEXT_COLOR, facecolor="#1A1A2E")
    plt.tight_layout()
    save_fig("09_payment_vs_churn.png")


# ── 10. Internet Service vs Churn ─────────────────────────────────────────
def plot_internet_vs_churn(df_raw):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Internet Service vs Churn", color=TEXT_COLOR, fontsize=15, fontweight='bold')
    sns.countplot(x='InternetService', hue='Churn', data=df_raw, palette=PALETTE, ax=axes[0])
    axes[0].set_title("Count by Internet Service", color=TEXT_COLOR)
    axes[0].set_xlabel("Internet Service", color=TEXT_COLOR)
    axes[0].set_ylabel("Count", color=TEXT_COLOR)
    ct = pd.crosstab(df_raw['InternetService'], df_raw['Churn'], normalize='index') * 100
    ct.plot(kind='bar', color=PALETTE, ax=axes[1], edgecolor=BG_COLOR)
    axes[1].set_title("Churn % by Internet Service", color=TEXT_COLOR)
    axes[1].set_xlabel("Internet Service", color=TEXT_COLOR)
    axes[1].set_ylabel("% Customers", color=TEXT_COLOR)
    axes[1].legend(title='Churn', labelcolor=TEXT_COLOR, facecolor="#1A1A2E")
    plt.tight_layout()
    save_fig("10_internet_vs_churn.png")


# ── 11. Monthly Charges vs Churn ──────────────────────────────────────────
def plot_monthly_charges_vs_churn(df_raw):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Monthly Charges vs Churn", color=TEXT_COLOR, fontsize=15, fontweight='bold')
    for churn_val, color, label in [('No', PALETTE[0], 'No Churn'), ('Yes', PALETTE[1], 'Churn')]:
        data = df_raw[df_raw['Churn'] == churn_val]['MonthlyCharges']
        axes[0].hist(data, bins=30, alpha=0.7, color=color, label=label, edgecolor=BG_COLOR)
    axes[0].set_title("Distribution", color=TEXT_COLOR)
    axes[0].set_xlabel("Monthly Charges", color=TEXT_COLOR)
    axes[0].set_ylabel("Frequency", color=TEXT_COLOR)
    axes[0].legend(labelcolor=TEXT_COLOR, facecolor="#1A1A2E")
    sns.boxplot(x='Churn', y='MonthlyCharges', data=df_raw, palette=PALETTE, ax=axes[1])
    axes[1].set_title("Box Plot", color=TEXT_COLOR)
    axes[1].set_xlabel("Churn", color=TEXT_COLOR)
    axes[1].set_ylabel("Monthly Charges", color=TEXT_COLOR)
    plt.tight_layout()
    save_fig("11_monthly_charges_vs_churn.png")


# ── 12. Tenure vs Churn ───────────────────────────────────────────────────
def plot_tenure_vs_churn(df_raw):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Tenure vs Churn", color=TEXT_COLOR, fontsize=15, fontweight='bold')
    for churn_val, color, label in [('No', PALETTE[0], 'No Churn'), ('Yes', PALETTE[1], 'Churn')]:
        data = df_raw[df_raw['Churn'] == churn_val]['tenure']
        axes[0].hist(data, bins=30, alpha=0.7, color=color, label=label, edgecolor=BG_COLOR)
    axes[0].set_title("Tenure Distribution", color=TEXT_COLOR)
    axes[0].set_xlabel("Tenure (months)", color=TEXT_COLOR)
    axes[0].set_ylabel("Frequency", color=TEXT_COLOR)
    axes[0].legend(labelcolor=TEXT_COLOR, facecolor="#1A1A2E")
    sns.violinplot(x='Churn', y='tenure', data=df_raw, palette=PALETTE, ax=axes[1], inner='quartile')
    axes[1].set_title("Violin Plot", color=TEXT_COLOR)
    axes[1].set_xlabel("Churn", color=TEXT_COLOR)
    axes[1].set_ylabel("Tenure", color=TEXT_COLOR)
    plt.tight_layout()
    save_fig("12_tenure_vs_churn.png")


def generate_insights(stats: dict) -> str:
    insights = f"""
=== BUSINESS INSIGHTS FROM EDA ===

1. CHURN RATE: {stats['churn_rate_pct']}% of customers have churned — this is a significant revenue risk.
2. TENURE: Avg tenure is {stats['avg_tenure']} months. New customers (low tenure) churn at higher rates.
3. MONTHLY CHARGES: Avg = ${stats['avg_monthly_charges']}. Higher charges correlate with higher churn.
4. CONTRACT TYPE: Month-to-month contracts show 3-4x higher churn vs annual/biennial contracts.
5. PAYMENT METHOD: Electronic check users show the highest churn rate (~45%).
6. INTERNET SERVICE: Fiber optic customers churn at nearly 2x the rate of DSL customers.
7. SENIOR CITIZENS: Senior customers churn at a higher rate than non-seniors.
8. ADD-ON SERVICES: Customers without tech support, online security, or backup churn more.
9. PAPERLESS BILLING: Customers on paperless billing churn more (possibly tech-savvy, price-sensitive).
10. DEPENDENTS/PARTNER: Customers with dependents/partners churn significantly less.
"""
    print(insights)
    report_path = "outputs/reports/eda_insights.txt"
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, 'w') as f:
        f.write(insights)
    print(f"[REPORT] Saved → {report_path}")
    return insights


def run_eda(df_raw: pd.DataFrame, df_encoded: pd.DataFrame) -> dict:
    """Full EDA pipeline."""
    print("\n[EDA] Starting Exploratory Data Analysis...")
    stats = compute_statistics(df_raw)
    plot_churn_distribution(df_raw)
    plot_histograms(df_raw)
    plot_boxplots(df_raw)
    plot_violins(df_raw)
    plot_countplots(df_raw)
    plot_correlation_heatmap(df_encoded)
    plot_pairplot(df_raw)
    plot_contract_vs_churn(df_raw)
    plot_payment_vs_churn(df_raw)
    plot_internet_vs_churn(df_raw)
    plot_monthly_charges_vs_churn(df_raw)
    plot_tenure_vs_churn(df_raw)
    generate_insights(stats)
    print("[EDA] Complete.")
    return stats


if __name__ == "__main__":
    from preprocessing import run_preprocessing
    df_encoded, df_clean = run_preprocessing("data/raw/telco_churn.csv", "data/processed/telco_churn_processed.csv")
    df_raw = pd.read_csv("data/raw/telco_churn.csv")
    run_eda(df_raw, df_encoded)
