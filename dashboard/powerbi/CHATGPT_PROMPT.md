# ChatGPT Prompt for Power BI Dashboard Implementation

Copy and paste the following prompt into ChatGPT to get step-by-step guidance for building the Power BI dashboard:

---

**PROMPT START**

I need help building a Power BI dashboard for a Customer Churn Analysis project. Here's the complete context:

## Project Overview
- **Project**: Customer Churn Analysis & Prediction for Telco Customer Churn Dataset
- **Dataset**: 7,043 rows × 21 features
- **Target Variable**: Churn (Yes/No → 1/0)
- **Overall Churn Rate**: ~26.5%

## Available Data Sources
1. **Primary Data**: `data/processed/telco_churn_processed.csv` - Cleaned, encoded dataset with all features
2. **Model Results**: `outputs/reports/model_results.csv` - Contains model performance metrics for Logistic Regression, Random Forest, and XGBoost
3. **Charts Available**: 27 PNG charts in `outputs/charts/` folder showing various analyses (confusion matrices, ROC curves, feature importance, etc.)

## Dashboard Requirements
I need to build a 4-page Power BI dashboard with the following structure:

### Page 1: Executive Summary
**KPI Cards (Row 1)**:
- Total Customers: COUNT(customerID) formatted as #,###
- Churn Rate: DIVIDE(COUNTIF(Churn=1), COUNT(Churn)) formatted as 0.00%
- Avg Monthly Charge: AVERAGE(MonthlyCharges) formatted as $#.##
- Avg Tenure: AVERAGE(tenure) formatted as # months
- Revenue at Risk: SUM(LTV) where Churn=1 formatted as $#,###.##

**Visuals**:
- Donut Chart: Churn vs No Churn ratio
- Line Chart: Churn trend by tenure bucket (0-12, 13-24, 25-48, 48+)
- Bar Chart: Monthly charges distribution by churn status
- Gauge: Churn rate vs target (target = 15%)

**Filters (Slicers)**:
- Contract Type (Month-to-month / One year / Two year)
- Internet Service (DSL / Fiber optic / No)
- Senior Citizen (Yes / No)
- Date/Tenure Range Slider

### Page 2: Customer Analysis
**Demographics Section**:
- Bar Chart: Gender vs Churn Rate
- Bar Chart: Senior Citizen vs Churn Rate
- Bar Chart: Partner vs Churn Rate
- Bar Chart: Dependents vs Churn Rate

**Service Analysis**:
- Clustered Bar Chart: Internet Service vs Churn Count
- Clustered Bar Chart: Phone Service vs Churn Count
- Matrix Table: Add-on services (OnlineSecurity, TechSupport, etc.) vs Churn Rate

**Financial Analysis**:
- Scatter Plot: Tenure vs MonthlyCharges (color by Churn)
- Box Plot: MonthlyCharges distribution by Contract Type
- Bar Chart: Payment Method vs Churn Rate

**Filters**:
- Tenure Range
- Monthly Charges Range

### Page 3: Prediction Results
**Model Performance Cards**:
- Best Model Name
- ROC AUC Score
- F1 Score
- Accuracy

**Model Comparison Table**:
- Columns: Model, Accuracy, Precision, Recall, F1, ROC AUC

**Visuals**:
- Bar Chart: Model comparison across all metrics
- Image Visual: ROC curve chart (from outputs/charts/20_roc_curves.png)
- Image Visual: Confusion matrix (from outputs/charts/)
- Image Visual: Feature importance chart (from outputs/charts/22_feature_importance.png)

**Customer Risk Table**:
- Table showing high-risk customers with churn probability, LTV, tenure, contract type
- Conditional Formatting: Red = High risk, Yellow = Medium risk, Green = Low risk

### Page 4: Retention Opportunities
**KPI Cards**:
- High-Value Customers: COUNT where LTV >= P75
- High-Value At-Risk: COUNT where HighValue=1 AND Churn=1
- Revenue at Risk: SUM(LTV) where HighValue=1 AND Churn=1
- Avg LTV: AVERAGE(LTV)

**Segment Analysis**:
- Bar Chart: Churn Rate by Segment (New/Short/Mid/Long-term)
- Bar Chart: Revenue by Segment
- Pie Chart: Customer distribution by Segment

**Retention Priority Matrix**:
- Scatter Plot: LTV (x-axis) vs Churn Probability (y-axis)
  - Quadrant labels: "Protect", "Watch", "Engage", "Ignore"
  - Size = MonthlyCharges
  - Color = Segment

**Contract & Payment Drill-Down**:
- Stacked Bar Chart: Contract Type vs Churn count
- Stacked Bar Chart: Payment Method vs Churn count
- Table: Top 20 at-risk customers by LTV

**Filters**:
- Segment
- Contract Type
- LTV Range

## Required DAX Measures
Please provide the DAX formulas for:
1. Churn Rate = DIVIDE(CALCULATE(COUNT([Churn]), [Churn] = 1), COUNT([Churn]))
2. Customer LTV = [MonthlyCharges] * [tenure]
3. High Value = IF([LTV] >= PERCENTILE([LTV], 0.75), 1, 0)
4. Revenue at Risk = CALCULATE(SUM([LTV]), [Churn] = 1)
5. HV At Risk Revenue = CALCULATE(SUM([LTV]), [Churn] = 1, [High Value] = 1)
6. Customer Segment = IF([tenure] <= 12, "New", IF([tenure] <= 24, "Short-term", IF([tenure] <= 48, "Mid-term", "Long-term")))

## Color Theme
- Primary: #4361EE
- Churn: #F72585
- Safe: #4CC9F0
- Accent: #7209B7
- Background: #0F0E17
- Text: #FFFFFE

## What I Need From You
Please provide me with:
1. Step-by-step instructions to import the data sources into Power BI Desktop
2. Detailed instructions for creating each visual on each page
3. The exact DAX measures I need to create
4. How to set up the relationships between tables if needed
5. How to apply the color theme
6. How to configure the slicers/filters
7. Any calculated columns or measures I need to create
8. Tips for formatting and making the dashboard look professional

Please break this down into clear, numbered steps that I can follow sequentially in Power BI Desktop.

**PROMPT END**

---

## Additional Notes for You
- The processed data file is already cleaned and encoded, so no Power Query transformations are needed
- All visualizations from the Python analysis are available as PNG images in the outputs/charts folder
- The model results CSV contains the actual performance metrics to display
- You can reference the dashboard_spec.md file in the same folder for more details if needed
