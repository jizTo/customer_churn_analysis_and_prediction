"""
segmentation.py
Customer Segmentation for Telco Churn Dataset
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

PALETTE    = ["#4361EE", "#4CC9F0", "#F72585", "#7209B7"]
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


def create_segments(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Segment customers by tenure into 4 groups:
      New        : tenure <= 12
      Short-term : 13 ≤ tenure ≤ 24
      Mid-term   : 25 ≤ tenure ≤ 48
      Long-term  : tenure > 48
    """
    df = df_raw.copy()
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
    df['Churn_bin'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # Map contract to numeric for weighting
    contract_map = {'Month-to-month': 0, 'One year': 1, 'Two year': 2}
    df['Contract_num'] = df['Contract'].map(contract_map).fillna(0)

    # Segment
    conditions = [
        df['tenure'] <= 12,
        (df['tenure'] > 12) & (df['tenure'] <= 24),
        (df['tenure'] > 24) & (df['tenure'] <= 48),
        df['tenure'] > 48,
    ]
    labels = ['New (<= 12 mo)', 'Short-term (13-24 mo)', 'Mid-term (25-48 mo)', 'Long-term (> 48 mo)']
    df['Segment'] = np.select(conditions, labels, default='Unknown')
    return df


def compute_segment_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate segment sizes, churn rates, revenue."""
    metrics = df.groupby('Segment').agg(
        Customers      = ('Churn_bin', 'count'),
        Churned        = ('Churn_bin', 'sum'),
        Churn_Rate_Pct = ('Churn_bin', lambda x: round(x.mean() * 100, 2)),
        Avg_Monthly    = ('MonthlyCharges', 'mean'),
        Total_Revenue  = ('TotalCharges', 'sum'),
    ).reset_index()
    metrics['Avg_Monthly'] = metrics['Avg_Monthly'].round(2)
    metrics['Total_Revenue'] = metrics['Total_Revenue'].round(2)
    metrics['Revenue_Share_Pct'] = (metrics['Total_Revenue'] / metrics['Total_Revenue'].sum() * 100).round(2)

    # Sort by tenure order
    order = ['New (<= 12 mo)', 'Short-term (13-24 mo)', 'Mid-term (25-48 mo)', 'Long-term (> 48 mo)']
    metrics['Segment'] = pd.Categorical(metrics['Segment'], categories=order, ordered=True)
    metrics = metrics.sort_values('Segment').reset_index(drop=True)
    return metrics


def plot_segment_size(metrics: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Customer Segment Sizes", color=TEXT_COLOR, fontsize=15, fontweight='bold')
    bars = ax.bar(metrics['Segment'], metrics['Customers'], color=PALETTE, edgecolor=BG_COLOR)
    for bar, val in zip(bars, metrics['Customers']):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 20,
                str(val), ha='center', va='bottom', color=TEXT_COLOR, fontsize=11, fontweight='bold')
    ax.set_xlabel("Segment", color=TEXT_COLOR)
    ax.set_ylabel("Number of Customers", color=TEXT_COLOR)
    ax.tick_params(axis='x', rotation=15)
    plt.tight_layout()
    save_fig("13_segment_sizes.png")


def plot_churn_rate_per_segment(metrics: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Churn Rate per Segment", color=TEXT_COLOR, fontsize=15, fontweight='bold')
    bars = ax.bar(metrics['Segment'], metrics['Churn_Rate_Pct'], color=PALETTE, edgecolor=BG_COLOR)
    for bar, val in zip(bars, metrics['Churn_Rate_Pct']):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                f"{val}%", ha='center', va='bottom', color=TEXT_COLOR, fontsize=11, fontweight='bold')
    ax.set_xlabel("Segment", color=TEXT_COLOR)
    ax.set_ylabel("Churn Rate (%)", color=TEXT_COLOR)
    ax.axhline(metrics['Churn_Rate_Pct'].mean(), color='#F72585', linestyle='--',
               linewidth=1.5, label=f"Avg Churn: {metrics['Churn_Rate_Pct'].mean():.1f}%")
    ax.legend(labelcolor=TEXT_COLOR, facecolor="#1A1A2E")
    ax.tick_params(axis='x', rotation=15)
    plt.tight_layout()
    save_fig("14_churn_rate_per_segment.png")


def plot_revenue_contribution(metrics: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Revenue Contribution by Segment", color=TEXT_COLOR, fontsize=15, fontweight='bold')
    axes[0].pie(metrics['Total_Revenue'], labels=metrics['Segment'],
                autopct='%1.1f%%', colors=PALETTE, startangle=90,
                textprops={'color': TEXT_COLOR}, wedgeprops={'edgecolor': BG_COLOR, 'linewidth': 2})
    axes[0].set_title("Revenue Share", color=TEXT_COLOR)
    bars = axes[1].bar(metrics['Segment'], metrics['Avg_Monthly'], color=PALETTE, edgecolor=BG_COLOR)
    for bar, val in zip(bars, metrics['Avg_Monthly']):
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                     f"${val}", ha='center', va='bottom', color=TEXT_COLOR, fontsize=10)
    axes[1].set_title("Avg Monthly Charges", color=TEXT_COLOR)
    axes[1].set_xlabel("Segment", color=TEXT_COLOR)
    axes[1].set_ylabel("Avg Monthly Charges ($)", color=TEXT_COLOR)
    axes[1].tick_params(axis='x', rotation=15)
    plt.tight_layout()
    save_fig("15_revenue_contribution.png")


def plot_segment_scatter(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.suptitle("Customer Segmentation – Tenure vs Monthly Charges", color=TEXT_COLOR, fontsize=15, fontweight='bold')
    colors_map = {
        'New (<= 12 mo)':        PALETTE[0],
        'Short-term (13-24 mo)': PALETTE[1],
        'Mid-term (25-48 mo)':   PALETTE[2],
        'Long-term (> 48 mo)':   PALETTE[3],
    }
    for segment, color in colors_map.items():
        mask = df['Segment'] == segment
        ax.scatter(df[mask]['tenure'], df[mask]['MonthlyCharges'],
                   c=color, label=segment, alpha=0.5, s=20)
    ax.set_xlabel("Tenure (months)", color=TEXT_COLOR)
    ax.set_ylabel("Monthly Charges ($)", color=TEXT_COLOR)
    ax.legend(labelcolor=TEXT_COLOR, facecolor="#1A1A2E", markerscale=2)
    plt.tight_layout()
    save_fig("16_segmentation_scatter.png")


def generate_segment_insights(metrics: pd.DataFrame) -> str:
    insights = "\n=== CUSTOMER SEGMENTATION INSIGHTS ===\n\n"
    for _, row in metrics.iterrows():
        insights += (
            f"  [{row['Segment']}]\n"
            f"    Customers:       {row['Customers']}\n"
            f"    Churned:         {row['Churned']}\n"
            f"    Churn Rate:      {row['Churn_Rate_Pct']}%\n"
            f"    Avg Monthly:     ${row['Avg_Monthly']}\n"
            f"    Total Revenue:   ${row['Total_Revenue']:,.2f}\n"
            f"    Revenue Share:   {row['Revenue_Share_Pct']}%\n\n"
        )
    insights += (
        "KEY FINDINGS:\n"
        "  - New customers have the highest churn risk.\n"
        "  - Long-term customers are the most valuable and most loyal.\n"
        "  - Mid-to-long term customers generate the bulk of revenue.\n"
        "  - Focus retention efforts on New & Short-term segments.\n"
    )
    print(insights)
    path = os.path.join(REPORT_DIR, "segmentation_insights.txt")
    with open(path, 'w') as f:
        f.write(insights)
    print(f"[REPORT] Saved → {path}")
    return insights


def run_segmentation(df_raw: pd.DataFrame):
    """Full segmentation pipeline."""
    print("\n[SEGMENTATION] Starting customer segmentation...")
    df_seg = create_segments(df_raw)
    metrics = compute_segment_metrics(df_seg)
    print("\n=== SEGMENT METRICS ===")
    print(metrics.to_string(index=False))
    plot_segment_size(metrics)
    plot_churn_rate_per_segment(metrics)
    plot_revenue_contribution(metrics)
    plot_segment_scatter(df_seg)
    generate_segment_insights(metrics)
    print("[SEGMENTATION] Complete.")
    return df_seg, metrics


if __name__ == "__main__":
    df_raw = pd.read_csv("data/raw/telco_churn.csv")
    run_segmentation(df_raw)
