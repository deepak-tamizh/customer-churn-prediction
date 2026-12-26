# Task 1: Implementation Plan

## Data findings
- 7,043 rows, 21 columns, no duplicate rows or customer IDs
- Churn: 26.5% (imbalanced)
- TotalCharges stored as text; 11 blanks, all tenure = 0, fill with 0
- No IQR outliers in tenure, MonthlyCharges, TotalCharges
- Drop customerID; no obvious post-churn columns found

## Approach
- Stratified 80/20 train/test split, random_state=42
- Fit preprocessing on training data only
- Production baseline: simple Logistic Regression
- Candidates: Logistic Regression, Random Forest, XGBoost
- Tune models and choose threshold using cross-validation on training data
- Pick one candidate by cross-validation, then check it on the test set

## Acceptance criteria (test set)
- Recall >= 0.75 and at least 0.05 above production
- Precision >= 0.50
- F1 not below production
- ROC-AUC no more than 0.01 below production
- Reviewer approval before promotion