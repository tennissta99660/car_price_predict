"""
FastAPI deployment module with prediction intervals.
- POST /predict — single prediction with [lower, point, upper]
- POST /predict/batch — batch predictions
- GET /health — health check
- GET /model/info — model metadata & feature importance
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import config
from preprocessing import (
    clean_price, clean_mileage, clean_year,
    frequency_encode, one_hot_encode, apply_tfidf,
)
from features import create_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# APP SETUP
# ═══════════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="Car Price Prediction API",
    description="Predicts used car prices with prediction intervals using stacking ensembles",
    version="1.0.0",
)


# ═══════════════════════════════════════════════════════════════════════════════
# PYDANTIC MODELS
# ═══════════════════════════════════════════════════════════════════════════════

class CarFeatures(BaseModel):
    """Input features for a single car prediction."""
    brand: str = Field(..., example="Maruti")
    model: str = Field(..., example="Swift")
    year: int = Field(..., ge=1990, le=2026, example=2020)
    mileage: float = Field(..., ge=0, example=35000)
    fuel_type: str = Field(..., example="Petrol")
    transmission: str = Field(..., example="Manual")
    location: str = Field(..., example="Mumbai")
    description: Optional[str] = Field("", example="Well maintained car in good condition")


class PredictionResponse(BaseModel):
    """Prediction output with uncertainty bounds."""
    predicted_price: float
    lower_bound: float
    upper_bound: float
    confidence_level: float = 0.90
    currency: str = "INR"


class BatchCarFeatures(BaseModel):
    """Batch input for multiple predictions."""
    cars: list[CarFeatures]


class BatchPredictionResponse(BaseModel):
    """Batch prediction output."""
    predictions: list[PredictionResponse]
    count: int


class ModelInfo(BaseModel):
    """Model metadata."""
    model_type: str
    n_features: int
    top_features: list[dict]
    ensemble_type: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL STATE (loaded at startup)
# ═══════════════════════════════════════════════════════════════════════════════

class ModelState:
    """Holds loaded models and preprocessing artifacts."""

    def __init__(self):
        self.base_models = {}       # keyed by (model_name, quantile)
        self.lgbm_ensembles = None  # dict with "point", "lower", "upper"
        self.xgb_ensembles = None
        self.freq_maps = None
        self.tfidf_vectorizer = None
        self.feature_columns = None
        self.loaded = False
        self.active_ensemble = "lgbm"  # Default to LightGBM ensemble


state = ModelState()


def load_models():
    """Load trained models and preprocessing artifacts from disk."""
    try:
        # Load base models
        for name in ["linear", "rf", "lgbm", "xgb"]:
            for q in [None, config.QUANTILE_LOWER, config.QUANTILE_UPPER]:
                tag = f"{name}" + (f"_q{q}" if q else "")
                path = config.MODELS_DIR / f"{tag}_model.pkl"
                if path.exists():
                    state.base_models[(name, q)] = joblib.load(path)
                    logger.info(f"Loaded {tag} model")

        # Load ensembles
        lgbm_path = config.MODELS_DIR / "lgbm_ensemble.pkl"
        if lgbm_path.exists():
            state.lgbm_ensembles = joblib.load(lgbm_path)
            logger.info("Loaded LightGBM ensemble")

        xgb_path = config.MODELS_DIR / "xgb_ensemble.pkl"
        if xgb_path.exists():
            state.xgb_ensembles = joblib.load(xgb_path)
            logger.info("Loaded XGBoost ensemble")

        # Load preprocessing artifacts
        freq_path = config.MODELS_DIR / "freq_maps.pkl"
        if freq_path.exists():
            state.freq_maps = joblib.load(freq_path)

        tfidf_path = config.MODELS_DIR / "tfidf_vectorizer.pkl"
        if tfidf_path.exists():
            state.tfidf_vectorizer = joblib.load(tfidf_path)

        feat_path = config.MODELS_DIR / "feature_columns.pkl"
        if feat_path.exists():
            state.feature_columns = joblib.load(feat_path)

        state.loaded = True
        logger.info("All models loaded successfully.")

    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        state.loaded = False


@app.on_event("startup")
async def startup_event():
    """Load models when the API starts."""
    load_models()


# ═══════════════════════════════════════════════════════════════════════════════
# PREDICTION LOGIC
# ═══════════════════════════════════════════════════════════════════════════════

def preprocess_input(car: CarFeatures) -> pd.DataFrame:
    """Convert a CarFeatures input to a feature DataFrame."""
    data = {
        "brand": [car.brand.strip().title()],
        "model": [car.model.strip().title()],
        "year": [car.year],
        "mileage": [car.mileage],
        "fuel_type": [car.fuel_type.strip().title()],
        "transmission": [car.transmission.strip().title()],
        "location": [car.location.strip().title()],
        "description": [car.description or ""],
    }
    df = pd.DataFrame(data)

    # Create features
    df = create_features(df)

    # Frequency encoding
    if state.freq_maps:
        df, _ = frequency_encode(df, config.HIGH_CARD_COLS, state.freq_maps)

    # One-hot encoding
    df = one_hot_encode(df, config.LOW_CARD_COLS)

    # TF-IDF
    if config.TFIDF_ENABLED and state.tfidf_vectorizer and "description" in df.columns:
        tfidf_df, _ = apply_tfidf(df["description"], vectorizer=state.tfidf_vectorizer)
        df = pd.concat([df.reset_index(drop=True), tfidf_df.reset_index(drop=True)], axis=1)

    # Drop raw columns
    drop_cols = config.HIGH_CARD_COLS + config.LOW_CARD_COLS + ["description", "year"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    # Align with training feature columns
    if state.feature_columns:
        for col in state.feature_columns:
            if col not in df.columns:
                df[col] = 0.0
        df = df[state.feature_columns]

    # Ensure numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    return df


def predict_with_intervals(
    X: pd.DataFrame,
    ensemble_type: str = "lgbm",
) -> list[PredictionResponse]:
    """
    Generate predictions with prediction intervals using the stacking ensemble.
    Falls back to base models if ensembles are unavailable.
    """
    ensembles = state.lgbm_ensembles if ensemble_type == "lgbm" else state.xgb_ensembles
    boosting_name = "lgbm" if ensemble_type == "lgbm" else "xgb"

    results = []

    if ensembles:
        # Use stacking ensemble
        for variant in ["point", "lower", "upper"]:
            q = None if variant == "point" else (
                config.QUANTILE_LOWER if variant == "lower" else config.QUANTILE_UPPER
            )
            boost_key = (boosting_name, q)

            base_preds = {}

            # Get base model predictions
            rf_model = state.base_models.get(("rf", None))
            lr_model = state.base_models.get(("linear", None))
            boost_model = state.base_models.get(boost_key)

            if rf_model:
                base_preds["rf"] = rf_model.predict(X)
            if lr_model:
                base_preds["linear"] = lr_model.predict(X)
            if boost_model:
                base_preds[boosting_name] = boost_model.predict(X)

            if len(base_preds) == 3:
                preds = ensembles[variant].predict(base_preds)
            else:
                # Fallback: use boosting model directly
                preds = boost_model.predict(X) if boost_model else np.zeros(len(X))

            results.append(preds)
    else:
        # Fallback: use base models directly
        boost_model = state.base_models.get((boosting_name, None))
        lower_model = state.base_models.get((boosting_name, config.QUANTILE_LOWER))
        upper_model = state.base_models.get((boosting_name, config.QUANTILE_UPPER))

        point = boost_model.predict(X) if boost_model else np.zeros(len(X))
        lower = lower_model.predict(X) if lower_model else point * 0.8
        upper = upper_model.predict(X) if upper_model else point * 1.2
        results = [point, lower, upper]

    point_preds, lower_preds, upper_preds = results

    # Ensure lower < point < upper and non-negative
    responses = []
    for i in range(len(X)):
        pt = max(0, float(point_preds[i]))
        lo = max(0, float(min(lower_preds[i], point_preds[i])))
        hi = max(0, float(max(upper_preds[i], point_preds[i])))

        responses.append(PredictionResponse(
            predicted_price=round(pt, 2),
            lower_bound=round(lo, 2),
            upper_bound=round(hi, 2),
        ))

    return responses


# ═══════════════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if state.loaded else "degraded",
        model_loaded=state.loaded,
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_single(car: CarFeatures):
    """Predict price for a single car with prediction intervals."""
    if not state.loaded:
        raise HTTPException(status_code=503, detail="Models not loaded. Run the training pipeline first.")

    try:
        X = preprocess_input(car)
        predictions = predict_with_intervals(X, ensemble_type=state.active_ensemble)
        return predictions[0]
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(batch: BatchCarFeatures):
    """Predict prices for multiple cars."""
    if not state.loaded:
        raise HTTPException(status_code=503, detail="Models not loaded. Run the training pipeline first.")

    try:
        all_predictions = []
        for car in batch.cars:
            X = preprocess_input(car)
            preds = predict_with_intervals(X, ensemble_type=state.active_ensemble)
            all_predictions.extend(preds)

        return BatchPredictionResponse(
            predictions=all_predictions,
            count=len(all_predictions),
        )
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model/info", response_model=ModelInfo)
async def model_info():
    """Get model metadata and top features."""
    if not state.loaded:
        raise HTTPException(status_code=503, detail="Models not loaded.")

    boosting_name = "lgbm" if state.active_ensemble == "lgbm" else "xgb"
    model = state.base_models.get((boosting_name, None))

    top_features = []
    if model and hasattr(model, "feature_importances_") and state.feature_columns:
        importances = model.feature_importances_
        indices = np.argsort(importances)[-10:][::-1]
        for i in indices:
            name = state.feature_columns[i] if i < len(state.feature_columns) else f"feature_{i}"
            top_features.append({"name": name, "importance": float(importances[i])})

    return ModelInfo(
        model_type=boosting_name.upper(),
        n_features=len(state.feature_columns) if state.feature_columns else 0,
        top_features=top_features,
        ensemble_type=f"{boosting_name.upper()} Stacking Ensemble",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# RUN SERVER
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api:app",
        host=config.API_HOST,
        port=config.API_PORT,
        reload=True,
    )
