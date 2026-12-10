# Explainable XGBoost Fraud Detection (MIT 8212 Seminar)

Code and results for the seminar paper "Development of an Explainable
XGBoost-Based Fraud Detection Framework for Reducing Transaction Fraud in
Nigerian Digital Banks" by Favour Maisanda Umaru.

## Contents
- real_fraud_experiment.py: trains Logistic Regression, Random Forest and XGBoost,
  compares class weighting with SMOTE, and produces SHAP explanations.
- results/: tables, plots and settings from the run reported in the paper.

## Data
IEEE-CIS Fraud Detection (Kaggle competition). The data is not included.
Accept the competition rules on Kaggle and download train_transaction.csv.

## How to run
pip install xgboost shap imbalanced-learn scikit-learn pandas matplotlib
python real_fraud_experiment.py --data-dir path/to/data --rf-trees 100

Reported run: Python 3.13, scikit-learn 1.6.1, pandas 2.2.3, NumPy 2.4.6,
XGBoost 3.4.1, SHAP 0.54.1, imbalanced-learn 0.14.2, seed 42.
