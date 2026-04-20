"""Stacking ensemble: LightGBM and XGBoost meta-models with quantile support."""

import logging
from copy import deepcopy

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import mean_squared_error
import lightgbm as lgb
import xgboost as xgb

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class StackingEnsemble:
    """Two-level stacking ensemble with quantile loss support for meta-model."""

    def __init__(self, meta_model_type: str, quantile: float = None, meta_params: dict = None):
        self.meta_model_type = meta_model_type
        self.quantile = quantile
        self.meta_params = meta_params
        self.meta_model = None
        self.base_model_names = []

    def _create_meta_model(self):
        if self.meta_model_type == "lgbm":
            params = self.meta_params or {
                "n_estimators": 200, "learning_rate": 0.05, "max_depth": 4,
                "num_leaves": 15, "subsample": 0.8, "colsample_bytree": 0.8,
                "random_state": config.SEED, "verbose": -1, "n_jobs": -1,
            }
            if self.quantile is not None:
                params["objective"] = "quantile"
                params["alpha"] = self.quantile
            else:
                params["objective"] = "regression"
            return lgb.LGBMRegressor(**params)

        elif self.meta_model_type == "xgb":
            params = self.meta_params or {
                "n_estimators": 200, "learning_rate": 0.05, "max_depth": 4,
                "subsample": 0.8, "colsample_bytree": 0.8,
                "random_state": config.SEED, "verbosity": 0, "n_jobs": -1,
            }
            if self.quantile is not None:
                params["objective"] = "reg:quantileerror"
                params["quantile_alpha"] = self.quantile
            else:
                params["objective"] = "reg:squarederror"
            return xgb.XGBRegressor(**params)

        else:
            raise ValueError(f"Unknown meta model type: {self.meta_model_type}")

    def fit(self, oof_predictions: dict, y_train: pd.Series):
        self.base_model_names = list(oof_predictions.keys())
        meta_X = pd.DataFrame({name: oof_predictions[name] for name in self.base_model_names})

        self.meta_model = self._create_meta_model()
        self.meta_model.fit(meta_X, y_train)

        meta_preds = self.meta_model.predict(meta_X)
        rmse = np.sqrt(mean_squared_error(y_train, meta_preds))
        tag = f"q={self.quantile}" if self.quantile else "point"
        logger.info(f"  Meta-model ({self.meta_model_type}, {tag}) train RMSE: ₹{rmse:,.0f}")

        return self

    def predict(self, test_predictions: dict) -> np.ndarray:
        meta_X = pd.DataFrame({name: test_predictions[name] for name in self.base_model_names})
        return self.meta_model.predict(meta_X)


def build_lgbm_ensemble(base_results: dict, y_train: pd.Series, X_test: pd.DataFrame = None) -> dict:
    logger.info("=" * 60)
    logger.info("Building LightGBM Stacking Ensemble (Part 1)")
    logger.info("=" * 60)

    ensembles = {}

    point_oof = {
        "rf": base_results[("rf", None)]["oof_preds"],
        "linear": base_results[("linear", None)]["oof_preds"],
        "lgbm": base_results[("lgbm", None)]["oof_preds"],
    }
    ensembles["point"] = StackingEnsemble(meta_model_type="lgbm", quantile=None)
    ensembles["point"].fit(point_oof, y_train)

    lower_oof = {
        "rf": base_results[("rf", None)]["oof_preds"],
        "linear": base_results[("linear", None)]["oof_preds"],
        "lgbm": base_results[("lgbm", config.QUANTILE_LOWER)]["oof_preds"],
    }
    ensembles["lower"] = StackingEnsemble(meta_model_type="lgbm", quantile=config.QUANTILE_LOWER)
    ensembles["lower"].fit(lower_oof, y_train)

    upper_oof = {
        "rf": base_results[("rf", None)]["oof_preds"],
        "linear": base_results[("linear", None)]["oof_preds"],
        "lgbm": base_results[("lgbm", config.QUANTILE_UPPER)]["oof_preds"],
    }
    ensembles["upper"] = StackingEnsemble(meta_model_type="lgbm", quantile=config.QUANTILE_UPPER)
    ensembles["upper"].fit(upper_oof, y_train)

    test_preds = {}
    if X_test is not None:
        for variant in ["point", "lower", "upper"]:
            q = None if variant == "point" else (
                config.QUANTILE_LOWER if variant == "lower" else config.QUANTILE_UPPER
            )
            lgbm_key = ("lgbm", q)
            test_pred_dict = {
                "rf": base_results[("rf", None)]["full_model"].predict(X_test),
                "linear": base_results[("linear", None)]["full_model"].predict(X_test),
                "lgbm": base_results[lgbm_key]["full_model"].predict(X_test),
            }
            test_preds[variant] = ensembles[variant].predict(test_pred_dict)

    joblib.dump(ensembles, config.MODELS_DIR / "lgbm_ensemble.pkl")
    logger.info("Saved LightGBM ensemble to models/lgbm_ensemble.pkl")

    return {"ensembles": ensembles, "test_preds": test_preds}


def build_xgb_ensemble(base_results: dict, y_train: pd.Series, X_test: pd.DataFrame = None) -> dict:
    logger.info("=" * 60)
    logger.info("Building XGBoost Stacking Ensemble (Part 2)")
    logger.info("=" * 60)

    ensembles = {}

    point_oof = {
        "rf": base_results[("rf", None)]["oof_preds"],
        "linear": base_results[("linear", None)]["oof_preds"],
        "xgb": base_results[("xgb", None)]["oof_preds"],
    }
    ensembles["point"] = StackingEnsemble(meta_model_type="xgb", quantile=None)
    ensembles["point"].fit(point_oof, y_train)

    lower_oof = {
        "rf": base_results[("rf", None)]["oof_preds"],
        "linear": base_results[("linear", None)]["oof_preds"],
        "xgb": base_results[("xgb", config.QUANTILE_LOWER)]["oof_preds"],
    }
    ensembles["lower"] = StackingEnsemble(meta_model_type="xgb", quantile=config.QUANTILE_LOWER)
    ensembles["lower"].fit(lower_oof, y_train)

    upper_oof = {
        "rf": base_results[("rf", None)]["oof_preds"],
        "linear": base_results[("linear", None)]["oof_preds"],
        "xgb": base_results[("xgb", config.QUANTILE_UPPER)]["oof_preds"],
    }
    ensembles["upper"] = StackingEnsemble(meta_model_type="xgb", quantile=config.QUANTILE_UPPER)
    ensembles["upper"].fit(upper_oof, y_train)

    test_preds = {}
    if X_test is not None:
        for variant in ["point", "lower", "upper"]:
            q = None if variant == "point" else (
                config.QUANTILE_LOWER if variant == "lower" else config.QUANTILE_UPPER
            )
            xgb_key = ("xgb", q)
            test_pred_dict = {
                "rf": base_results[("rf", None)]["full_model"].predict(X_test),
                "linear": base_results[("linear", None)]["full_model"].predict(X_test),
                "xgb": base_results[xgb_key]["full_model"].predict(X_test),
            }
            test_preds[variant] = ensembles[variant].predict(test_pred_dict)

    joblib.dump(ensembles, config.MODELS_DIR / "xgb_ensemble.pkl")
    logger.info("Saved XGBoost ensemble to models/xgb_ensemble.pkl")

    return {"ensembles": ensembles, "test_preds": test_preds}


def get_ensemble_oof_predictions(
    ensembles: dict, base_results: dict, y_train: pd.Series, boosting_name: str,
) -> dict:
    oof_preds = {}
    for variant in ["point", "lower", "upper"]:
        q = None if variant == "point" else (
            config.QUANTILE_LOWER if variant == "lower" else config.QUANTILE_UPPER
        )
        boost_key = (boosting_name, q)
        oof_dict = {
            "rf": base_results[("rf", None)]["oof_preds"],
            "linear": base_results[("linear", None)]["oof_preds"],
            boosting_name: base_results[boost_key]["oof_preds"],
        }
        oof_preds[variant] = ensembles[variant].predict(oof_dict)

    return oof_preds


if __name__ == "__main__":
    print("Ensemble module loaded. Use build_lgbm_ensemble() or build_xgb_ensemble().")
