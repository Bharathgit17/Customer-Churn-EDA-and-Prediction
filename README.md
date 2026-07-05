# Customer Churn EDA & Prediction

End-to-end exploratory data analysis and churn prediction on a telecom customer dataset.

## Overview
Synthetic telecom churn dataset (7,043+ records, matching the structure of the popular
IBM/Kaggle Telco Churn dataset) with realistic data-quality issues (300+ missing values,
15 duplicate rows) intentionally injected to demonstrate the data-cleaning workflow.

## Files
- `telecom_churn.csv` — raw dataset (with missing values & duplicates, as delivered)
- `telecom_churn_cleaned.csv` — cleaned dataset after handling missing values, duplicates, encoding
- `churn_eda_prediction.py` — full pipeline: cleaning → EDA → Logistic Regression → Random Forest → evaluation
- `generate_data.py` — script that generated the synthetic raw dataset
- `build_stakeholder_excel.py` — script that built the Excel summary workbook
- `Customer_Churn_Stakeholder_Summary.xlsx` — stakeholder-ready Excel report (Executive Summary, Model Performance, Churn by Segment, Cleaned Data sample)
- `model_predictions.csv` — test-set predictions with churn probability per customer
- `model_metrics.csv` — accuracy & ROC-AUC for both models
- Charts (`01_churn_distribution.png` → `08_confusion_matrix.png`) — churn distribution, churn by contract, tenure distribution, correlation matrix, monthly charges boxplot, ROC curve, feature importance, confusion matrix

## Key results
- **Churn rate**: 24.8% overall
- **Logistic Regression**: Accuracy 76.4%, ROC-AUC 0.7795
- **Random Forest**: Accuracy 73.8%, ROC-AUC 0.7859
- **Top churn drivers**: Contract type (month-to-month), tenure, Monthly Charges, Internet Service type, lack of Online Security/Tech Support
- Month-to-month contract customers churn at a much higher rate than 1- or 2-year contracts
- Customers with tenure under 12 months are the highest-risk segment

## How to run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl
python generate_data.py          # generates telecom_churn.csv
python churn_eda_prediction.py   # runs cleaning, EDA, modeling — saves charts & CSVs
python build_stakeholder_excel.py  # builds the Excel stakeholder summary
```

## GitHub upload
```bash
git init
git add .
git commit -m "Customer churn EDA and prediction project"
git branch -M main
git remote add origin https://github.com/<your-username>/customer-churn-eda-prediction.git
git push -u origin main
```
