# 📊 Customer Churn Analysis & Prediction
### Telco Customer Churn | End-to-End Data Science Project

---

## 🎯 Project Overview

A complete, production-grade Data Science and Analytics project analyzing customer churn in a telecommunications company. The pipeline covers data preprocessing, exploratory data analysis, customer segmentation, machine learning models, feature importance, and business retention strategies.

| Attribute        | Value                          |
|------------------|-------------------------------|
| Dataset          | Telco Customer Churn (7,043 rows × 21 features) |
| Target Variable  | Churn (Yes/No → 1/0)          |
| ML Models        | Logistic Regression, Random Forest, XGBoost |
| Language         | Python 3.8+                   |

---

## 📁 Project Structure

```
customer_churn_project/
│
├── data/
│   ├── raw/                    # Original CSV dataset
│   └── processed/              # Cleaned, encoded dataset
│
├── src/
│   ├── preprocessing.py        # Data cleaning & encoding
│   ├── eda.py                  # EDA & visualizations (12 chart types)
│   ├── segmentation.py         # Customer segmentation
│   ├── model.py                # ML models + evaluation
│   ├── visualization.py        # Feature importance + SHAP
│   └── retention.py            # LTV + retention strategy
│
├── outputs/
│   ├── charts/                 # All saved charts (PNG)
│   ├── reports/                # Business insights & reports
│   └── models/                 # Trained model (.pkl)
│
├── dashboard/
│   └── powerbi/                # Power BI specification
│
├── main.py                     # Pipeline entry point
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
# 1. Clone / open the project folder
cd "customer_churn_analysis_and _prediction"

# 2. (Optional) Create a virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Execution

```bash
python main.py
```

The pipeline runs all 6 steps automatically:
1. Data Cleaning & Preprocessing
2. Exploratory Data Analysis (12 charts)
3. Customer Segmentation (4 segments)
4. Churn Prediction Models (3 ML models)
5. Feature Importance + SHAP
6. Customer Retention Strategy

---

## 📊 Key Insights

### Churn Overview
- **Overall Churn Rate**: ~26.5% of customers churned
- **Revenue at Risk**: Significant portion of total LTV at stake

### Top Churn Drivers
1. **Short tenure** – New customers churn most
2. **High monthly charges** – Price sensitivity is real
3. **Month-to-month contracts** – 3-4× higher churn than annual
4. **Electronic check payment** – Highest churn method (~45%)
5. **Fiber optic internet** – Premium service, high dissatisfaction
6. **No TechSupport / OnlineSecurity** – Lack of add-ons → churn
7. **Senior citizens** – Higher churn rate than non-seniors

### Model Performance

| Model                | Accuracy | F1 Score | ROC AUC |
|----------------------|----------|----------|---------|
| Logistic Regression  | ~80%     | ~0.60    | ~0.85   |
| Random Forest        | ~80%     | ~0.58    | ~0.83   |
| XGBoost              | ~81%     | ~0.62    | ~0.86   |

### Retention Recommendations
1. **Contract incentives** – Offer 2-3 months free to convert monthly → annual
2. **Pricing actions** – Tiered plans, price-match guarantees
3. **Retention campaigns** – 90-day onboarding series for new customers
4. **Loyalty programs** – Bronze/Silver/Gold/Platinum tiers
5. **Service improvements** – Bundle TechSupport + Security as free trials

---

## 📈 Output Files

| File                                      | Description                        |
|-------------------------------------------|------------------------------------|
| `outputs/charts/01_churn_distribution.png`| Churn ratio & count                |
| `outputs/charts/02_histograms.png`        | Numerical feature distributions    |
| `outputs/charts/03_boxplots.png`          | Box plots by churn                 |
| `outputs/charts/04_violins.png`           | Violin plots by churn              |
| `outputs/charts/05_countplots.png`        | Categorical features vs churn      |
| `outputs/charts/06_correlation_heatmap.png`| Feature correlation                |
| `outputs/charts/07_pairplot.png`          | Pair plot of key features          |
| `outputs/charts/08_contract_vs_churn.png` | Contract type analysis             |
| `outputs/charts/09_payment_vs_churn.png`  | Payment method analysis            |
| `outputs/charts/10_internet_vs_churn.png` | Internet service analysis          |
| `outputs/charts/11_monthly_charges_vs_churn.png` | Charges analysis          |
| `outputs/charts/12_tenure_vs_churn.png`   | Tenure analysis                    |
| `outputs/charts/13-16_segmentation.png`   | Customer segment charts            |
| `outputs/charts/17-19_confusion_matrices.png` | Model confusion matrices       |
| `outputs/charts/20_roc_curves.png`        | ROC curve comparison               |
| `outputs/charts/21_model_comparison.png`  | Model metrics comparison           |
| `outputs/charts/22_feature_importance.png`| Feature importance bar chart       |
| `outputs/charts/25-27_retention.png`      | LTV & retention analysis           |
| `outputs/reports/eda_insights.txt`        | EDA business insights              |
| `outputs/reports/segmentation_insights.txt`| Segment analysis                  |
| `outputs/reports/model_results.csv`       | Model performance comparison       |
| `outputs/reports/top_churn_drivers.txt`   | Top 10 churn factors               |
| `outputs/reports/retention_strategy.txt`  | Retention recommendations          |
| `outputs/models/best_model.pkl`           | Saved best ML model                |
| `outputs/models/scaler.pkl`              | Feature scaler                     |

---

## 📸 Screenshots

*Charts are saved to `outputs/charts/`. Open any PNG to view the visualizations.*

---

## 🗂️ Power BI Dashboard

Dashboard specification is available at `dashboard/powerbi/dashboard_spec.md`.

**Pages:**
- **Page 1**: Executive Summary (KPI cards, churn rate gauge)
- **Page 2**: Customer Analysis (demographics, service usage)
- **Page 3**: Prediction Results (model scores, confusion matrix)
- **Page 4**: Retention Opportunities (LTV analysis, at-risk customers)

---

## 🛠️ Tech Stack

- **Data**: pandas, numpy
- **Visualization**: matplotlib, seaborn
- **Machine Learning**: scikit-learn, xgboost
- **Explainability**: SHAP
- **Model Persistence**: joblib

---

## 👤 Author

Customer Churn Analysis and Prediction Project  
Built with Python | Telco Customer Churn Dataset
