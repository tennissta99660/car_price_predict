"""
Hyperparameter tuning module using Optuna (Bayesian optimization / TPE).
- Tunes LightGBM and XGBoost hyperparameters
- Objective: minimize RMSE on K-Fold CV
- Returns best params → feeds back into train.py for OOF regeneration
"""

import logging
import time

import numpy as np
import pandas as pd
import optuna
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
import lightgbm as lgb
import xgboost as xgb

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Suppress Optuna logs below WARNING
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _cv_score(model, X, y, folds):
    """Compute mean RMSE across CV folds."""
    rmses = []
    for train_idx, val_idx in folds:
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model_clone = model.__class__(**model.get_params())
        model_clone.fit(X_train, y_train)

        preds = model_clone.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        rmses.append(rmse)

    return np.mean(rmses)


# ═══════════════════════════════════════════════════════════════════════════════
# LIGHTGBM OBJECTIVE
# ═══════════════════════════════════════════════════════════════════════════════

def lgbm_objective(trial, X, y, folds):
    """Optuna objective for LightGBM hyperparameter tuning."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1000, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "objective": "regression",
        "random_state": config.SEED,
        "verbose": -1,
        "n_jobs": -1,
    }

    # Ensure num_leaves < 2^max_depth
    params["num_leaves"] = min(params["num_leaves"], 2 ** params["max_depth"] - 1)

    model = lgb.LGBMRegressor(**params)
    return _cv_score(model, X, y, folds)


# ═══════════════════════════════════════════════════════════════════════════════
# XGBOOST OBJECTIVE
# ═══════════════════════════════════════════════════════════════════════════════

def xgb_objective(trial, X, y, folds):
    """Optuna objective for XGBoost hyperparameter tuning."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1000, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        "gamma": trial.suggest_float("gamma", 1e-4, 5.0, log=True),
        "objective": "reg:squarederror",
        "random_state": config.SEED,
        "verbosity": 0,
        "n_jobs": -1,
    }

    model = xgb.XGBRegressor(**params)
    return _cv_score(model, X, y, folds)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN TUNING FUNCTION
# ═══════════════════════════════════════════════════════════════════════════════

def tune_hyperparameters(
    X: pd.DataFrame,
    y: pd.Series,
    folds: list,
    n_trials: int = config.OPTUNA_N_TRIALS,
) -> dict:
    """
    Run Optuna Bayesian optimization for LightGBM and XGBoost.

    Returns dict with:
        - lgbm_best_params: best LightGBM hyperparameters
        - xgb_best_params: best XGBoost hyperparameters
        - lgbm_study: Optuna study object
        - xgb_study: Optuna study object
    """
    logger.info("=" * 60)
    logger.info(f"Starting Hyperparameter Tuning ({n_trials} trials per model)")
    logger.info("=" * 60)

    # ── LightGBM ────────────────────────────────────────────────────────────
    logger.info("Tuning LightGBM...")
    start = time.time()

    lgbm_study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=config.SEED),
        study_name="lgbm_tuning",
    )
    lgbm_study.optimize(
        lambda trial: lgbm_objective(trial, X, y, folds),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    lgbm_time = time.time() - start
    lgbm_best = lgbm_study.best_params
    lgbm_best.update({
        "objective": "regression",
        "random_state": config.SEED,
        "verbose": -1,
        "n_jobs": -1,
    })
    # Enforce num_leaves constraint
    lgbm_best["num_leaves"] = min(
        lgbm_best.get("num_leaves", 31),
        2 ** lgbm_best.get("max_depth", 6) - 1,
    )

    logger.info(f"LightGBM best RMSE: ₹{lgbm_study.best_value:,.0f} ({lgbm_time:.0f}s)")
    logger.info(f"LightGBM best params: {lgbm_best}")

    # ── XGBoost ─────────────────────────────────────────────────────────────
    logger.info("Tuning XGBoost...")
    start = time.time()

    xgb_study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=config.SEED),
        study_name="xgb_tuning",
    )
    xgb_study.optimize(
        lambda trial: xgb_objective(trial, X, y, folds),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    xgb_time = time.time() - start
    xgb_best = xgb_study.best_params
    xgb_best.update({
        "objective": "reg:squarederror",
        "random_state": config.SEED,
        "verbosity": 0,
        "n_jobs": -1,
    })

    logger.info(f"XGBoost best RMSE: ₹{xgb_study.best_value:,.0f} ({xgb_time:.0f}s)")
    logger.info(f"XGBoost best params: {xgb_best}")

    return {
        "lgbm_best_params": lgbm_best,
        "xgb_best_params": xgb_best,
        "lgbm_study": lgbm_study,
        "xgb_study": xgb_study,
    }


if __name__ == "__main__":
    from preprocessing import preprocess, encode_features
    from features import prepare_features

    raw = pd.read_csv(config.RAW_DATA_PATH)
    cleaned = preprocess(raw)
    encoded, _, _ = encode_features(cleaned)
    feat = prepare_features(encoded)

    results = tune_hyperparameters(feat["X"], feat["y"], feat["folds"], n_trials=20)
    print("LightGBM best:", results["lgbm_best_params"])
    print("XGBoost best:", results["xgb_best_params"])
