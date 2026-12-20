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

1. Go to **https://www.kaggle.com/datasets/ealaxi/paysim1** (you need a free Kaggle account).
2. Click **Download** and unzip the file.
3. Rename the CSV (`PS_20174392719_1491204439457_log.csv`) to `paysim.csv` and put it in `data/`.

Or download it with the Kaggle CLI:

```bash
pip install kaggle   # needs an API token in ~/.kaggle/kaggle.json
kaggle datasets download -d ealaxi/paysim1 -p data --unzip
mv data/PS_*.csv data/paysim.csv
```

**About the data:** PaySim is a synthetic dataset of about 6.36 million mobile-money transactions,
generated from real transaction logs of an African mobile-money service. Each `step` is one hour
of simulated time (744 steps, about 30 days). The label is `isFraud`.

## Key concepts

| Concept | What it is | How it's used here |
|---|---|---|
| **Class imbalance** | One class is much rarer than the other | Fraud is about 0.13% of rows. Plain accuracy is useless, so the model is judged on precision, recall and PR-AUC. |
| **EDA (exploratory data analysis)** | Studying the data before modelling | Showed that fraud only occurs in `TRANSFER` and `CASH_OUT` and usually empties the sender's account |
| **Feature engineering** | Building new inputs from raw columns | `errorBalanceOrig` / `errorBalanceDest` capture money that doesn't add up; `hour` comes from `step` |
| **Gradient boosting (XGBoost)** | An ensemble of decision trees, each one correcting the errors of the trees before it | The classifier itself |
| **`scale_pos_weight`** | XGBoost's weight on the positive (fraud) class | Set to legit / fraud count (about 336) so the rare fraud cases count more |
| **Train / validation / test split** | Separate data for fitting, tuning and final scoring | 60/20/20, stratified so every split has the same fraud rate |
| **Stratified sampling** | Keeping class proportions equal in every split | Without it, a split could end up with very few fraud cases |
| **Early stopping** | Stop adding trees once the validation score stops improving | Stops after 30 rounds without improvement; the best iteration was 122 |
| **Precision / Recall / F1** | Precision: of the flagged rows, how many were fraud. Recall: of the frauds, how many were caught. F1: their harmonic mean | The main evaluation metrics |
| **PR-AUC** | Area under the precision-recall curve; works well on imbalanced data | Used both for early stopping and for evaluation |
| **Threshold tuning** | Choosing the probability cutoff instead of the default 0.5 | Picked as the cutoff with the best F1 on the validation set (about 0.997) |
| **Baseline model** | The simplest possible reference | Always predicts "not fraud"; shows why accuracy is misleading here |
| **SHAP explanations** | How much each feature added to a single prediction | Every API response includes its top 3 reasons |
| **Model serving (FastAPI)** | Making the model available over HTTP | The `/predict` endpoint, with request validation by Pydantic |
| **Vertex AI custom container** | Google Cloud's conventions for hosting your own model server | Port and routes are read from the `AIP_*` environment variables |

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
