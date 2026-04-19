"""
Stacking ensemble construction module.
- Part 1: LightGBM ensemble (RF + Linear + LightGBM → LightGBM meta)
- Part 2: XGBoost ensemble (RF + Linear + XGBoost → XGBoost meta)
- Separate point / lower / upper ensembles
- Meta-models for quantile ensembles use quantile loss (not MSE)
"""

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


# ═══════════════════════════════════════════════════════════════════════════════
# STACKING ENSEMBLE
# ═══════════════════════════════════════════════════════════════════════════════

class StackingEnsemble:
    """
    Two-level stacking ensemble.

    Level 1: Base model OOF predictions (pre-computed)
    Level 2: Meta-model trained on stacked OOF predictions

    For quantile ensembles, the meta-model uses quantile loss
    with matching alpha to preserve interval calibration.
    """

    def __init__(
        self,
        meta_model_type: str,  # "lgbm" or "xgb"
        quantile: float = None,  # None for point, 0.05/0.95 for bounds
        meta_params: dict = None,
    ):
        self.meta_model_type = meta_model_type
        self.quantile = quantile
        self.meta_params = meta_params
        self.meta_model = None
        self.base_model_names = []

    def _create_meta_model(self):
        """Create meta-model with appropriate loss function."""
        if self.meta_model_type == "lgbm":
            params = self.meta_params or {
                "n_estimators": 200,
                "learning_rate": 0.05,
                "max_depth": 4,
                "num_leaves": 15,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "random_state": config.SEED,
                "verbose": -1,
                "n_jobs": -1,
            }
            if self.quantile is not None:
                # CRITICAL: quantile meta-model must use quantile loss
                params["objective"] = "quantile"
                params["alpha"] = self.quantile
            else:
                params["objective"] = "regression"
            return lgb.LGBMRegressor(**params)

        elif self.meta_model_type == "xgb":
            params = self.meta_params or {
                "n_estimators": 200,
                "learning_rate": 0.05,
                "max_depth": 4,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "random_state": config.SEED,
                "verbosity": 0,
                "n_jobs": -1,
            }
            if self.quantile is not None:
                # CRITICAL: quantile meta-model must use quantile loss
                params["objective"] = "reg:quantileerror"
                params["quantile_alpha"] = self.quantile
            else:
                params["objective"] = "reg:squarederror"
            return xgb.XGBRegressor(**params)

        else:
            raise ValueError(f"Unknown meta model type: {self.meta_model_type}")

    def fit(
        self,
        oof_predictions: dict,
        y_train: pd.Series,
    ):
        """
        Train meta-model on OOF predictions from base models.

        Args:
            oof_predictions: dict mapping model_name → oof_pred_array
            y_train: training target values
        """
        self.base_model_names = list(oof_predictions.keys())

        # Stack OOF predictions into a DataFrame (avoids sklearn feature name warning)
        meta_X = pd.DataFrame(
            {name: oof_predictions[name] for name in self.base_model_names}
        )

        self.meta_model = self._create_meta_model()
        self.meta_model.fit(meta_X, y_train)

        # Log meta-model training score
        meta_preds = self.meta_model.predict(meta_X)
        rmse = np.sqrt(mean_squared_error(y_train, meta_preds))
        tag = f"q={self.quantile}" if self.quantile else "point"
        logger.info(f"  Meta-model ({self.meta_model_type}, {tag}) train RMSE: ₹{rmse:,.0f}")

        return self

    def predict(self, test_predictions: dict) -> np.ndarray:
        """
        Generate ensemble predictions from base model test predictions.

        Args:
            test_predictions: dict mapping model_name → test_pred_array
                              (from base models refitted on full train set)
        """
        meta_X = pd.DataFrame(
            {name: test_predictions[name] for name in self.base_model_names}
        )
        return self.meta_model.predict(meta_X)


# ═══════════════════════════════════════════════════════════════════════════════
# BUILD ENSEMBLES
# ═══════════════════════════════════════════════════════════════════════════════

def build_lgbm_ensemble(
    base_results: dict,
    y_train: pd.Series,
    X_test: pd.DataFrame = None,
) -> dict:
    """
    Build Part 1: LightGBM stacking ensemble.
    Level 1: RF + Linear + LightGBM
    Level 2: LightGBM (meta-model)

    Builds 3 ensembles: point, lower (q=0.05), upper (q=0.95)
    """
    logger.info("=" * 60)
    logger.info("Building LightGBM Stacking Ensemble (Part 1)")
    logger.info("=" * 60)

    ensembles = {}

    # Point estimate ensemble
    point_oof = {
        "rf": base_results[("rf", None)]["oof_preds"],
        "linear": base_results[("linear", None)]["oof_preds"],
        "lgbm": base_results[("lgbm", None)]["oof_preds"],
    }
    ensembles["point"] = StackingEnsemble(meta_model_type="lgbm", quantile=None)
    ensembles["point"].fit(point_oof, y_train)

    # Lower bound ensemble (quantile = 0.05)
    lower_oof = {
        "rf": base_results[("rf", None)]["oof_preds"],  # RF has no quantile variant
        "linear": base_results[("linear", None)]["oof_preds"],
        "lgbm": base_results[("lgbm", config.QUANTILE_LOWER)]["oof_preds"],
    }
    ensembles["lower"] = StackingEnsemble(
        meta_model_type="lgbm", quantile=config.QUANTILE_LOWER
    )
    ensembles["lower"].fit(lower_oof, y_train)

    # Upper bound ensemble (quantile = 0.95)
    upper_oof = {
        "rf": base_results[("rf", None)]["oof_preds"],
        "linear": base_results[("linear", None)]["oof_preds"],
        "lgbm": base_results[("lgbm", config.QUANTILE_UPPER)]["oof_preds"],
    }
    ensembles["upper"] = StackingEnsemble(
        meta_model_type="lgbm", quantile=config.QUANTILE_UPPER
    )
    ensembles["upper"].fit(upper_oof, y_train)

    # Generate test predictions if X_test is provided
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

    # Save ensemble models
    joblib.dump(ensembles, config.MODELS_DIR / "lgbm_ensemble.pkl")
    logger.info("Saved LightGBM ensemble to models/lgbm_ensemble.pkl")

    return {"ensembles": ensembles, "test_preds": test_preds}


def build_xgb_ensemble(
    base_results: dict,
    y_train: pd.Series,
    X_test: pd.DataFrame = None,
) -> dict:
    """
    Build Part 2: XGBoost stacking ensemble.
    Level 1: RF + Linear + XGBoost
    Level 2: XGBoost (meta-model)

    Builds 3 ensembles: point, lower (q=0.05), upper (q=0.95)
    """
    logger.info("=" * 60)
    logger.info("Building XGBoost Stacking Ensemble (Part 2)")
    logger.info("=" * 60)

    ensembles = {}

    # Point estimate ensemble
    point_oof = {
        "rf": base_results[("rf", None)]["oof_preds"],
        "linear": base_results[("linear", None)]["oof_preds"],
        "xgb": base_results[("xgb", None)]["oof_preds"],
    }
    ensembles["point"] = StackingEnsemble(meta_model_type="xgb", quantile=None)
    ensembles["point"].fit(point_oof, y_train)

    # Lower bound ensemble (quantile = 0.05)
    lower_oof = {
        "rf": base_results[("rf", None)]["oof_preds"],
        "linear": base_results[("linear", None)]["oof_preds"],
        "xgb": base_results[("xgb", config.QUANTILE_LOWER)]["oof_preds"],
    }
    ensembles["lower"] = StackingEnsemble(
        meta_model_type="xgb", quantile=config.QUANTILE_LOWER
    )
    ensembles["lower"].fit(lower_oof, y_train)

    # Upper bound ensemble (quantile = 0.95)
    upper_oof = {
        "rf": base_results[("rf", None)]["oof_preds"],
        "linear": base_results[("linear", None)]["oof_preds"],
        "xgb": base_results[("xgb", config.QUANTILE_UPPER)]["oof_preds"],
    }
    ensembles["upper"] = StackingEnsemble(
        meta_model_type="xgb", quantile=config.QUANTILE_UPPER
    )
    ensembles["upper"].fit(upper_oof, y_train)

    # Generate test predictions if X_test is provided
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

    # Save ensemble models
    joblib.dump(ensembles, config.MODELS_DIR / "xgb_ensemble.pkl")
    logger.info("Saved XGBoost ensemble to models/xgb_ensemble.pkl")

    return {"ensembles": ensembles, "test_preds": test_preds}


def get_ensemble_oof_predictions(
    ensembles: dict,
    base_results: dict,
    y_train: pd.Series,
    boosting_name: str,
) -> dict:
    """
    Get OOF predictions from the stacking ensemble (for evaluation on train set).
    Uses base model OOF predictions → meta-model predict.
    """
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
