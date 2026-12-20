# AI Bank Fraud Detection

An XGBoost model that flags fraudulent mobile-money transactions, trained on the
[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) synthetic dataset and served as a
FastAPI scoring service. The service follows Vertex AI custom-container conventions, so the
same code runs locally and on Vertex AI.

## Results (held-out test set)

| Metric    | Baseline (always "not fraud") | XGBoost |
|-----------|------------------------------:|--------:|
| Accuracy  | 99.70%                        | 99.98%  |
| Precision | 0.000                         | 0.972   |
| Recall    | 0.000                         | 0.946   |
| PR-AUC    | 0.003                         | 0.994   |

Accuracy is misleading here: only about 0.13% of all transactions are fraud, so a model that
never flags anything still scores 99.7%. Precision, recall and PR-AUC are the useful measures.

## Project layout

```
.
├── app/
│   └── main.py            # FastAPI scoring service (health + predict)
├── artifacts/
│   ├── model.json         # trained XGBoost booster
│   └── metadata.json      # features, threshold, metrics, library versions
├── data/
│   └── paysim.csv         # dataset (not in git; download it, see below)
├── notebooks/
│   ├── 01_eda.ipynb       # exploratory data analysis
│   └── 02_train.ipynb     # feature engineering, training, threshold, export
└── requirements.txt
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Get the data

The dataset is not in the repository because it is too large for GitHub (~470 MB).
Download it from Kaggle ([ealaxi/paysim1](https://www.kaggle.com/datasets/ealaxi/paysim1))
and save the CSV as `data/paysim.csv`.

## How the model works

**What the EDA found** (`01_eda.ipynb`)
- Fraud only appears in `TRANSFER` and `CASH_OUT` transactions, so the model only uses those two types.
- Fraudulent transactions usually empty the sender's account.
- Fraud rate varies by hour of day.

**Features** (`02_train.ipynb`)

| Feature | Meaning |
|---|---|
| `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest` | raw transaction fields |
| `errorBalanceOrig` | `newbalanceOrig + amount - oldbalanceOrg`: money unaccounted for on the sender's side |
| `errorBalanceDest` | `oldbalanceDest + amount - newbalanceDest`: money unaccounted for on the receiver's side |
| `is_transfer` | 1 for `TRANSFER`, 0 for `CASH_OUT` |
| `hour` | `step % 24` |

**Training**
- Stratified 60 / 20 / 20 train / validation / test split (seed 42).
- `XGBClassifier` with `scale_pos_weight` (about 336) to offset class imbalance, and early stopping on validation PR-AUC.
- The decision threshold is the one with the best F1 on the validation set. The test set is only used once, for the final scores.
- The model and its `metadata.json` are exported to `artifacts/`.

## Run the API

```bash
python -m app.main
# or
uvicorn app.main:app --port 8080
```

| Env var | Default | Purpose |
|---|---|---|
| `AIP_HTTP_PORT` | `8080` | port |
| `AIP_HEALTH_ROUTE` | `/health` | health check route |
| `AIP_PREDICT_ROUTE` | `/predict` | prediction route |
| `MODEL_DIR` | `./artifacts` | where `model.json` and `metadata.json` are loaded from |

### Example request

```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "instances": [{
      "type": "TRANSFER",
      "amount": 181.0,
      "oldbalanceOrg": 181.0,
      "newbalanceOrig": 0.0,
      "oldbalanceDest": 0.0,
      "newbalanceDest": 0.0,
      "step": 1
    }]
  }'
```

Each prediction contains:

```json
{
  "fraud_probability": 0.99,
  "is_fraud": true,
  "threshold": 0.9975,
  "top_reasons": [
    {"feature": "errorBalanceOrig", "value": 0.0, "contribution": 3.21}
  ]
}
```

`top_reasons` lists the three features that pushed the score furthest toward fraud, using
XGBoost's built-in SHAP contributions (in log-odds). A request accepts 1 to 1000 instances.

## Stack

Python · pandas · scikit-learn · XGBoost · FastAPI · Uvicorn
