"""PaySim fraud scoring service.

Follows Vertex AI custom-container rules, so the same code runs locally and on Vertex:
  - listens on AIP_HTTP_PORT (default 8080)
  - serves health on AIP_HEALTH_ROUTE and predictions on AIP_PREDICT_ROUTE
  - accepts {"instances": [...]} and returns {"predictions": [...]}
"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI
from pydantic import BaseModel, Field

# ---------- Configuration from Vertex's AIP_* environment variables ----------
PORT = int(os.environ.get("AIP_HTTP_PORT", "8080"))
HEALTH_ROUTE = os.environ.get("AIP_HEALTH_ROUTE", "/health")
PREDICT_ROUTE = os.environ.get("AIP_PREDICT_ROUTE", "/predict")
MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent.parent / "artifacts"))

state = {}  # filled at startup: booster, metadata


# ---------- Request / response shapes ----------
class Transaction(BaseModel):
    type: Literal["TRANSFER", "CASH_OUT"]
    amount: float = Field(ge=0)
    oldbalanceOrg: float = Field(ge=0)
    newbalanceOrig: float = Field(ge=0)
    oldbalanceDest: float = Field(ge=0)
    newbalanceDest: float = Field(ge=0)
    step: int = Field(ge=0)


class PredictRequest(BaseModel):
    instances: list[Transaction] = Field(min_length=1, max_length=1000)
    parameters: Optional[dict] = None


# ---------- Feature engineering: must match the training notebook exactly ----------
def build_features(txs: list[Transaction], features: list[str]) -> pd.DataFrame:
    df = pd.DataFrame([t.model_dump() for t in txs])
    df["errorBalanceOrig"] = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    df["errorBalanceDest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    df["is_transfer"] = (df["type"] == "TRANSFER").astype(int)
    df["hour"] = df["step"] % 24
    return df[features]  # same columns, same order as training


# ---------- Load the model once at startup ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    booster = xgb.Booster()
    booster.load_model(MODEL_DIR / "model.json")
    state["booster"] = booster
    state["meta"] = json.loads((MODEL_DIR / "metadata.json").read_text())
    yield
    state.clear()


app = FastAPI(title="PaySim Fraud Scoring", lifespan=lifespan)


def health():
    return {"status": "ok", "model": state["meta"].get("model_name")}


def predict(req: PredictRequest):
    meta, booster = state["meta"], state["booster"]
    features = meta["features"]
    X = build_features(req.instances, features)
    dmat = xgb.DMatrix(X, feature_names=features)

    # Use only the trees up to the best early-stopping iteration, as predict_proba did in training
    trees = (0, meta["best_iteration"] + 1)
    proba = booster.predict(dmat, iteration_range=trees)

    # SHAP values built into XGBoost: one contribution per feature (+ a bias column at the end),
    # in log-odds. Positive = pushes toward fraud.
    contribs = booster.predict(dmat, pred_contribs=True, iteration_range=trees)[:, :-1]

    threshold = meta["threshold"]
    predictions = []
    for i, p in enumerate(proba):
        top = np.argsort(contribs[i])[::-1][:3]
        reasons = [
            {
                "feature": features[j],
                "value": float(X.iloc[i, j]),
                "contribution": round(float(contribs[i, j]), 4),
            }
            for j in top
        ]
        predictions.append({
            "fraud_probability": round(float(p), 6),
            "is_fraud": bool(p >= threshold),
            "threshold": threshold,
            "top_reasons": reasons,
        })
    return {"predictions": predictions}


# Routes come from env vars, so they are registered here rather than with decorators
app.add_api_route(HEALTH_ROUTE, health, methods=["GET"])
app.add_api_route(PREDICT_ROUTE, predict, methods=["POST"])


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)