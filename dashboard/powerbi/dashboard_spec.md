# Power BI Dashboard Specification
## Customer Churn Analysis & Prediction

---

## Overview

This document specifies the Power BI dashboard structure for the Telco Customer Churn project.
Import `data/processed/telco_churn_processed.csv` and `outputs/reports/model_results.csv` as data sources.

---

## Page 1: Executive Summary

### KPI Cards (Row 1)
| Card | Measure | Format |
|------|---------|--------|
| Total Customers | COUNT(customerID) | #,### |
| Churn Rate | DIVIDE(COUNTIF(Churn=1), COUNT(Churn)) | 0.00% |
| Avg Monthly Charge | AVERAGE(MonthlyCharges) | $#.## |
| Avg Tenure | AVERAGE(tenure) | # months |
| Revenue at Risk | SUM(LTV) where Churn=1 | $#,###.## |

### Visuals
- **Donut Chart**: Churn vs No Churn ratio
- **Line Chart**: Churn trend by tenure bucket (0-12, 13-24, 25-48, 48+)
- **Bar Chart**: Monthly charges distribution by churn status
- **Gauge**: Churn rate vs target (target = 15%)

### Filters (Slicers)
- Contract Type (Month-to-month / One year / Two year)
- Internet Service (DSL / Fiber optic / No)
- Senior Citizen (Yes / No)
- Date/Tenure Range Slider

---

## Page 2: Customer Analysis

### Demographics Section
- **Bar Chart**: Gender vs Churn Rate
- **Bar Chart**: Senior Citizen vs Churn Rate
- **Bar Chart**: Partner vs Churn Rate
- **Bar Chart**: Dependents vs Churn Rate

### Service Analysis
- **Clustered Bar Chart**: Internet Service vs Churn Count
- **Clustered Bar Chart**: Phone Service vs Churn Count
- **Matrix Table**: Add-on services (OnlineSecurity, TechSupport, etc.) vs Churn Rate

### Financial Analysis
- **Scatter Plot**: Tenure vs MonthlyCharges (color by Churn)
- **Box Plot (via R/Python visual)**: MonthlyCharges distribution by Contract Type
- **Bar Chart**: Payment Method vs Churn Rate

### Filters
- Tenure Range
- Monthly Charges Range

---

## Page 3: Prediction Results

### Model Performance
- **Card**: Best Model Name
- **Card**: ROC AUC Score
- **Card**: F1 Score
- **Card**: Accuracy

### Model Comparison Table
| Column | Description |
|--------|-------------|
| Model | Model name |
| Accuracy | % accuracy |
| Precision | Precision score |
| Recall | Recall score |
| F1 | F1 score |
| ROC AUC | AUC score |

### Visuals
- **Bar Chart**: Model comparison across all metrics
- **Image Visual**: ROC curve chart (from outputs/charts/20_roc_curves.png)
- **Image Visual**: Confusion matrix (from outputs/charts/)
- **Image Visual**: Feature importance chart (from outputs/charts/22_feature_importance.png)

### Customer Risk Table
- **Table**: High-risk customers with churn probability, LTV, tenure, contract type
- **Conditional Formatting**: Red = High risk, Yellow = Medium risk, Green = Low risk

---

## Page 4: Retention Opportunities

### KPI Cards
| Card | Measure |
|------|---------|
| High-Value Customers | COUNT where LTV >= P75 |
| High-Value At-Risk | COUNT where HighValue=1 AND Churn=1 |
| Revenue at Risk | SUM(LTV) where HighValue=1 AND Churn=1 |
| Avg LTV | AVERAGE(LTV) |

### Segment Analysis
- **Bar Chart**: Churn Rate by Segment (New/Short/Mid/Long-term)
- **Bar Chart**: Revenue by Segment
- **Pie Chart**: Customer distribution by Segment

### Retention Priority Matrix
- **Scatter Plot**: LTV (x-axis) vs Churn Probability (y-axis)
  - Quadrant labels: "Protect", "Watch", "Engage", "Ignore"
  - Size = MonthlyCharges
  - Color = Segment

### Contract & Payment Drill-Down
- **Stacked Bar Chart**: Contract Type vs Churn count
- **Stacked Bar Chart**: Payment Method vs Churn count
- **Table**: Top 20 at-risk customers by LTV

### Filters
- Segment
- Contract Type
- LTV Range

---

## DAX Measures

```dax
// Churn Rate
Churn Rate = DIVIDE(CALCULATE(COUNT([Churn]), [Churn] = 1), COUNT([Churn]))

// Customer LTV
LTV = [MonthlyCharges] * [tenure]

// High Value Flag
High Value = IF([LTV] >= PERCENTILE([LTV], 0.75), 1, 0)

// Revenue at Risk
Revenue at Risk = CALCULATE(SUM([LTV]), [Churn] = 1)

// High Value At Risk Revenue
HV At Risk Revenue = CALCULATE(SUM([LTV]), [Churn] = 1, [High Value] = 1)

// Segment
Customer Segment = 
    IF([tenure] <= 12, "New",
    IF([tenure] <= 24, "Short-term",
    IF([tenure] <= 48, "Mid-term", "Long-term")))
```

---

## Color Theme

| Element | Color |
|---------|-------|
| Primary  | #4361EE |
| Churn    | #F72585 |
| Safe     | #4CC9F0 |
| Accent   | #7209B7 |
| Background | #0F0E17 |
| Text     | #FFFFFE |

---

## Data Refresh

- Source: `data/processed/telco_churn_processed.csv`
- Refresh: Manual or scheduled via Power BI Service
- Transform: All transformations done in Python; no Power Query needed

---

## Import Steps

1. Open Power BI Desktop
2. Get Data → Text/CSV → Select `data/processed/telco_churn_processed.csv`
3. Also import `outputs/reports/model_results.csv`
4. Create relationships if multiple tables are loaded
5. Add calculated columns using DAX measures above
6. Build visuals as specified per page
7. Apply the color theme
8. Add slicers as specified filters
9. Publish to Power BI Service (optional)
