import json
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = "models/xgboost_tuned.joblib"
META_PATH  = "models/xgboost_tuned_meta.json"

app = FastAPI(
    title="Fraud Detection API",
    description="Score a credit card transaction for fraud probability.",
    version="1.0.0",
)

with open(META_PATH) as f:
    _meta = json.load(f)

_model = joblib.load(MODEL_PATH)
_threshold: float = _meta["best_threshold"]
_feature_cols = _model.get_booster().feature_names


class Transaction(BaseModel):
    V1:  float; V2:  float; V3:  float; V4:  float
    V5:  float; V6:  float; V7:  float; V8:  float
    V9:  float; V10: float; V11: float; V12: float
    V13: float; V14: float; V15: float; V16: float
    V17: float; V18: float; V19: float; V20: float
    V21: float; V22: float; V23: float; V24: float
    V25: float; V26: float; V27: float; V28: float
    Amount_scaled: float = Field(..., description="Amount after RobustScaler")
    Time_scaled:   float = Field(..., description="Time after RobustScaler")


class Prediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH, "threshold": _threshold}


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction):
    data = pd.DataFrame([tx.model_dump()])[_feature_cols]
    proba = float(_model.predict_proba(data)[0, 1])
    return Prediction(
        fraud_probability=round(proba, 6),
        is_fraud=proba >= _threshold,
        threshold=_threshold,
    )


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(transactions: list[Transaction]):
    if len(transactions) > 1000:
        raise HTTPException(status_code=400, detail="Batch size limit is 1000.")
    data = pd.DataFrame([t.model_dump() for t in transactions])[_feature_cols]
    probas = _model.predict_proba(data)[:, 1]
    return [
        Prediction(
            fraud_probability=round(float(p), 6),
            is_fraud=float(p) >= _threshold,
            threshold=_threshold,
        )
        for p in probas
    ]
