# CreditGuard – Credit Card Default Risk & Portfolio Analytics

An educational portfolio project that demonstrates data ingestion, data-quality checks,
SQLite persistence, credit-default classification, model evaluation, portfolio analysis,
and an interactive Streamlit dashboard.

## Dataset

Uses the UCI Machine Learning Repository's **Default of Credit Card Clients** dataset
(UCI ID 350), containing 30,000 records and 23 explanatory features.

- Dataset page: https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bcard%2Bclients
- Citation: Yeh, I. (2009). *Default of Credit Card Clients*. UCI Machine Learning Repository.
  https://doi.org/10.24432/C55S3H
- License: CC BY 4.0. Attribute the dataset and indicate project adaptations.

The data describes Taiwan credit-card clients and payment history from 2005. It is historical
benchmark data, not current banking data and not Bank of America data.

## Features

- Retrieves the public dataset through `ucimlrepo`.
- Performs basic cleaning, duplicate checks and missing-value handling.
- Excludes ID and direct demographic attributes from the demonstration model.
- Trains Logistic Regression and Random Forest pipelines.
- Evaluates Accuracy, Precision, Recall, F1 and ROC-AUC on a stratified holdout set.
- Adds five-fold stratified cross-validation on the training partition.
- Compares precision, recall, F1 and predicted-positive counts across thresholds 0.30–0.70.
- Reports original row count, duplicate rows removed and final row count.
- Creates illustrative predicted-risk bands.
- Stores processed data, predictions and model metrics in SQLite.
- Provides an interactive Streamlit dashboard and CSV export.

## Run on Windows

Use Python 3.10 or 3.11 if available.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, run this once in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

The first run needs internet access to retrieve the UCI dataset. The app creates
`creditguard.db` locally.

## Important limitations

- This is an educational proof-of-concept, not a production credit-scoring system.
- The dataset is historical and from Taiwan (2005); it does not represent current Indian
  or Bank of America portfolios.
- Risk bands are illustrative score thresholds, not validated lending grades.
- Model metrics depend on the selected split, features and threshold.
- Excluding demographic fields does not prove fairness; proxy effects may remain.
- Do not use the predictions for actual lending or customer decisions.
