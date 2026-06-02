import numpy as np
import joblib
import optuna
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

optuna.logging.set_verbosity(optuna.logging.WARNING)

MODELS_DIR = "models"


def objective(trial, X_train, y_train, scale_pos_weight: float):
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 100, 600),
        "max_depth":         trial.suggest_int("max_depth", 3, 10),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight":  trial.suggest_int("min_child_weight", 1, 10),
        "gamma":             trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "scale_pos_weight":  scale_pos_weight,
        "eval_metric":       "aucpr",
        "random_state":      42,
        "verbosity":         0,
    }
    model = XGBClassifier(**params)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_train, y_train, cv=cv,
                             scoring="average_precision", n_jobs=-1)
    return scores.mean()


def tune(X_train, y_train, n_trials: int = 50) -> optuna.Study:
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(
        lambda trial: objective(trial, X_train, y_train, scale_pos_weight),
        n_trials=n_trials,
        show_progress_bar=True,
    )
    return study


def build_best(study: optuna.Study, X_train, y_train) -> XGBClassifier:
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    params = study.best_params | {
        "scale_pos_weight": scale_pos_weight,
        "eval_metric": "aucpr",
        "random_state": 42,
        "verbosity": 0,
    }
    model = XGBClassifier(**params)
    model.fit(X_train, y_train)
    return model


def save_best(model: XGBClassifier, out_dir: str = MODELS_DIR) -> str:
    path = f"{out_dir}/xgboost_tuned.joblib"
    joblib.dump(model, path)
    print(f"Saved: {path}")
    return path
