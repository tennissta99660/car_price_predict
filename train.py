"""
Model training module.
- Trains base models with K-Fold CV
- Generates out-of-fold (OOF) predictions for stacking
- Trains point estimate + quantile models (α=0.05, 0.95)
- Saves models to disk
"""

import logging
import time
from copy import deepcopy

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression, QuantileRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import lightgbm as lgb
import xgboost as xgb

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL FACTORY
# ═══════════════════════════════════════════════════════════════════════════════

def get_model(name: str, params: dict = None, quantile: float = None):
    """
    Create a model instance by name.
    If quantile is specified, return the quantile variant.
    """
    if name == "linear":
        if quantile is not None:
            return QuantileRegressor(quantile=quantile, alpha=0.0, solver="highs")
        return LinearRegression()

    elif name == "rf":
        p = params or config.RF_PARAMS
        if quantile is not None:
            # RF doesn't natively support quantile — use criterion="absolute_error"
            # as closest proxy, though not true quantile regression
            p = {**p, "criterion": "absolute_error"}
        return RandomForestRegressor(**p)

    elif name == "lgbm":
        p = params or deepcopy(config.LGBM_PARAMS)
        if quantile is not None:
            p["objective"] = "quantile"
            p["alpha"] = quantile
        else:
            p["objective"] = "regression"
        return lgb.LGBMRegressor(**p)

    elif name == "xgb":
        p = params or deepcopy(config.XGB_PARAMS)
        if quantile is not None:
            p["objective"] = "reg:quantileerror"
            p["quantile_alpha"] = quantile
        else:
            p["objective"] = "reg:squarederror"
        return xgb.XGBRegressor(**p)

    else:
        raise ValueError(f"Unknown model: {name}")


# ═══════════════════════════════════════════════════════════════════════════════
# OOF PREDICTION GENERATOR
# ═══════════════════════════════════════════════════════════════════════════════

def train_oof(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    folds: list,
    params: dict = None,
    quantile: float = None,
) -> dict:
    """
    Train a model using K-Fold CV and generate out-of-fold predictions.

    Returns dict with:
        - oof_preds: OOF predictions (length = len(X))
        - test_model: model refitted on full training data
        - fold_models: list of models (one per fold)
        - fold_scores: RMSE per fold
        - train_time: total training time (seconds)
    """
    tag = f"{model_name}" + (f"_q{quantile}" if quantile else "")
    logger.info(f"Training {tag} with {len(folds)}-fold CV...")

    oof_preds = np.zeros(len(X))
    fold_models = []
    fold_rmses = []
    total_time = 0

    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = get_model(model_name, params, quantile)

        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start
        total_time += elapsed

        preds = model.predict(X_val)
        oof_preds[val_idx] = preds

        rmse = np.sqrt(mean_squared_error(y_val, preds))
        fold_rmses.append(rmse)
        fold_models.append(model)

        logger.info(f"  Fold {fold_idx + 1}: RMSE = ₹{rmse:,.0f} ({elapsed:.1f}s)")

    mean_rmse = np.mean(fold_rmses)
    std_rmse = np.std(fold_rmses)
    logger.info(f"  {tag} CV RMSE: ₹{mean_rmse:,.0f} ± {std_rmse:,.0f} (total: {total_time:.1f}s)")

    # Refit on full training data (for test predictions)
    full_model = get_model(model_name, params, quantile)
    full_model.fit(X, y)

    return {
        "oof_preds": oof_preds,
        "full_model": full_model,
        "fold_models": fold_models,
        "fold_scores": fold_rmses,
        "train_time": total_time,
        "model_name": model_name,
        "quantile": quantile,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# TRAIN ALL BASE MODELS
# ═══════════════════════════════════════════════════════════════════════════════

def train_all_base_models(
    X: pd.DataFrame,
    y: pd.Series,
    folds: list,
    lgbm_params: dict = None,
    xgb_params: dict = None,
) -> dict:
    """
    Train all base models (point + quantile variants) and return results.

    Returns dict keyed by (model_name, quantile|None):
        results[("lgbm", None)] = point estimate result
        results[("lgbm", 0.05)] = lower quantile result
        results[("lgbm", 0.95)] = upper quantile result
    """
    results = {}
    quantiles = [None, config.QUANTILE_LOWER, config.QUANTILE_UPPER]

    # Models to train
    model_configs = [
        ("linear", None),
        ("rf", None),
        ("lgbm", lgbm_params),
        ("xgb", xgb_params),
    ]

    for model_name, params in model_configs:
        for q in quantiles:
            # Linear and RF: only train point estimates (quantile support is limited)
            if model_name in ("linear", "rf") and q is not None:
                continue

            key = (model_name, q)
            results[key] = train_oof(model_name, X, y, folds, params, quantile=q)

            # Save full model
            tag = f"{model_name}" + (f"_q{q}" if q else "")
            model_path = config.MODELS_DIR / f"{tag}_model.pkl"
            joblib.dump(results[key]["full_model"], model_path)
            logger.info(f"  Saved {tag} model to {model_path}")

    return results


def get_training_summary(results: dict, y_true_series: pd.Series = None) -> pd.DataFrame:
    """Create a summary table of all trained models with RMSE, MAE, R², MAPE."""
    rows = []
    for (name, q), res in results.items():
        tag = f"{name}" + (f" (q={q})" if q else " (point)")

        if y_true_series is not None:
            y_true = y_true_series.values
            preds = res["oof_preds"]
            rmse = np.sqrt(mean_squared_error(y_true, preds))
            mae = mean_absolute_error(y_true, preds)
            r2 = r2_score(y_true, preds)
            mape = np.mean(np.abs(y_true - preds) / np.maximum(y_true, 1)) * 100
        else:
            rmse = np.mean(res["fold_scores"])
            mae = r2 = mape = 0

        rows.append({
            "Model": tag,
            "RMSE (₹)": f"{rmse:,.0f}",
            "MAE (₹)": f"{mae:,.0f}",
            "R²": f"{r2:.4f}",
            "MAPE (%)": f"{mape:.1f}",
            "Time (s)": f"{res['train_time']:.1f}",
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from preprocessing import preprocess, encode_features
    from features import prepare_features

    raw = pd.read_csv(config.RAW_DATA_PATH)
    cleaned = preprocess(raw)
    encoded, _, _ = encode_features(cleaned)
    feat = prepare_features(encoded)

    results = train_all_base_models(feat["X"], feat["y"], feat["folds"])
    summary = get_training_summary(results)
    print(summary.to_string(index=False))
