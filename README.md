# Fraud Detection Defense Dashboard

This repo now includes a Dash app that turns the notebook work into a demo-ready fraud detection dashboard.

## What the app does

- Reuses the PaySim fraud dataset from `notebooks/financial_fraud_detection.ipynb`
- Loads the cached Kaggle dataset automatically, or uses `FRAUD_DATA_PATH` if you set it
- Trains and caches a hybrid fraud scorer the first time you run it
- Scores single transactions from a form
- Scores uploaded CSV files in batch and lets you download the results
- Shows dataset summary, validation metrics, and a confusion matrix for your presentation

## Why this model is slightly different from the notebook

The notebook explores a hybrid deep-learning idea. For the dashboard, I packaged the same fraud fields and hybrid scoring idea into a practical app-friendly pipeline:

- supervised classifier for fraud probability
- anomaly detector for unusual behavior
- combined fraud risk score with an F2-optimized threshold

This keeps the defense demo much faster and more stable while staying faithful to the notebook's fraud-detection workflow.

## Run it

1. Install dependencies:

   `python -m pip install -r requirements.txt`

2. Start the Dash app:

   `python app.py`

3. Open the local URL shown in the terminal, usually `http://127.0.0.1:8050`

## Dataset notes

- If you already ran the notebook, the app should find the cached CSV automatically.
- If not, set `FRAUD_DATA_PATH` to your CSV location.
- On the first run, model training can take a few minutes because the dataset has over 6 million transactions.
- After training, the app saves a cached artifact under `artifacts/` so later launches are much faster.

## Batch CSV format

Required columns:

- `step`
- `type`
- `amount`
- `oldbalanceOrg`
- `newbalanceOrig`
- `oldbalanceDest`
- `newbalanceDest`

Optional column:

- `isFlaggedFraud`
