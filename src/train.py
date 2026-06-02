import pandas as pd
import numpy as np
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    precision_recall_curve, roc_curve,
    confusion_matrix, classification_report,
)

PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"


def load_splits(processed_dir: str = PROCESSED_DIR):
    X_train = pd.read_csv(f"{processed_dir}/X_train.csv")
    X_test  = pd.read_csv(f"{processed_dir}/X_test.csv")
    y_train = pd.read_csv(f"{processed_dir}/y_train.csv").squeeze()
    y_test  = pd.read_csv(f"{processed_dir}/y_test.csv").squeeze()
    return X_train, X_test, y_train, y_test


def build_models(scale_pos_weight: float = 1.0):
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced",
            n_jobs=-1, random_state=42
        ),
        "XGBoost": XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            n_estimators=200, learning_rate=0.05,
            max_depth=6, subsample=0.8,
            eval_metric="aucpr", random_state=42,
            verbosity=0,
        ),
    }


def evaluate(model, X_test, y_test) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    pred  = model.predict(X_test)
    return {
        "pr_auc":  average_precision_score(y_test, proba),
        "roc_auc": roc_auc_score(y_test, proba),
        "proba":   proba,
        "pred":    pred,
        "cm":      confusion_matrix(y_test, pred),
        "report":  classification_report(y_test, pred, target_names=["Legit", "Fraud"]),
    }


def save_model(model, name: str, out_dir: str = MODELS_DIR):
    os.makedirs(out_dir, exist_ok=True)
    slug = name.lower().replace(" ", "_")
    path = f"{out_dir}/{slug}.joblib"
    joblib.dump(model, path)
    print(f"Saved: {path}")
    return path
