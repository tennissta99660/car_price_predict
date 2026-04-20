"""Model training with K-Fold CV, OOF predictions, and quantile regression."""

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


def get_model(name: str, params: dict = None, quantile: float = None):
    if name == "linear":
        if quantile is not None:
            return QuantileRegressor(quantile=quantile, alpha=0.0, solver="highs")
        return LinearRegression()

    elif name == "rf":
        p = params or config.RF_PARAMS
        if quantile is not None:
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


def train_oof(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    folds: list,
    params: dict = None,
    quantile: float = None,
) -> dict:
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


def train_all_base_models(
    X: pd.DataFrame,
    y: pd.Series,
    folds: list,
    lgbm_params: dict = None,
    xgb_params: dict = None,
) -> dict:
    """Train all base models (point + quantile). Returns dict keyed by (name, quantile)."""
    results = {}
    quantiles = [None, config.QUANTILE_LOWER, config.QUANTILE_UPPER]

    model_configs = [
        ("linear", None),
        ("rf", None),
        ("lgbm", lgbm_params),
        ("xgb", xgb_params),
    ]

    for model_name, params in model_configs:
        for q in quantiles:
            if model_name in ("linear", "rf") and q is not None:
                continue

            key = (model_name, q)
            results[key] = train_oof(model_name, X, y, folds, params, quantile=q)

            tag = f"{model_name}" + (f"_q{q}" if q else "")
            model_path = config.MODELS_DIR / f"{tag}_model.pkl"
            joblib.dump(results[key]["full_model"], model_path)
            logger.info(f"  Saved {tag} model to {model_path}")

    return results


def get_training_summary(results: dict, y_true_series: pd.Series = None) -> pd.DataFrame:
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
