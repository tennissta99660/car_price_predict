"""
Feature engineering module.
- car_age, car_age_squared
- brand_avg_price (fold-aware target encoding)
- model_avg_price (fold-aware target encoding)
- engine_displacement (parsed from car name)
- brand_segment (luxury / premium / mid / budget)
- location_density
- mileage_per_year

Target encoding is strictly fold-aware to prevent leakage.
"""

import re
import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class FoldAwareTargetEncoder:
    """
    Target encoder that computes means strictly within each CV fold's
    training split, preventing target leakage.

    For final test encoding, uses the full training set means.
    """

    def __init__(self, columns: list, smoothing: float = 10.0):
        self.columns = columns
        self.smoothing = smoothing
        self.global_mean_ = None
        self.encoding_maps_ = {}  # Final maps (fitted on full train)

    def fit(self, df: pd.DataFrame, y: pd.Series):
        """Fit on full training data (used for test set encoding)."""
        self.global_mean_ = y.mean()
        for col in self.columns:
            if col not in df.columns:
                continue
            stats = pd.DataFrame({"target": y, "col": df[col]})
            agg = stats.groupby("col")["target"].agg(["mean", "count"])
            # Smoothed encoding: weighted average of category mean and global mean
            smoothed = (
                (agg["count"] * agg["mean"] + self.smoothing * self.global_mean_)
                / (agg["count"] + self.smoothing)
            )
            self.encoding_maps_[col] = smoothed.to_dict()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform using fitted maps (for test set)."""
        df = df.copy()
        for col in self.columns:
            if col in self.encoding_maps_:
                df[f"{col}_target_enc"] = (
                    df[col].map(self.encoding_maps_[col]).fillna(self.global_mean_)
                )
        return df

    def fit_transform_cv(
        self, df: pd.DataFrame, y: pd.Series, folds: list
    ) -> pd.DataFrame:
        """
        Generate out-of-fold target-encoded features.
        Each sample's encoding is computed from the OTHER folds only.
        """
        df = df.copy()
        global_mean = y.mean()

        for col in self.columns:
            if col not in df.columns:
                continue
            encoded = pd.Series(np.nan, index=df.index, dtype=float)

            for train_idx, val_idx in folds:
                # Compute means ONLY from train fold
                train_y = y.iloc[train_idx]
                train_col = df[col].iloc[train_idx]

                stats = pd.DataFrame({"target": train_y, "col": train_col})
                agg = stats.groupby("col")["target"].agg(["mean", "count"])
                smoothed = (
                    (agg["count"] * agg["mean"] + self.smoothing * global_mean)
                    / (agg["count"] + self.smoothing)
                )
                fold_map = smoothed.to_dict()

                # Apply to val fold
                encoded.iloc[val_idx] = (
                    df[col].iloc[val_idx].map(fold_map).fillna(global_mean)
                )

            df[f"{col}_target_enc"] = encoded

        # Also fit final maps on full data for test set
        self.fit(df, y)

        return df


# ═══════════════════════════════════════════════════════════════════════════════
# BRAND SEGMENT MAPPING
# ═══════════════════════════════════════════════════════════════════════════════

LUXURY_BRANDS = {
    "Mercedes-Benz", "BMW", "Audi", "Jaguar", "Land Rover",
    "Volvo", "Porsche", "Lexus", "Lamborghini", "Mini",
}
PREMIUM_BRANDS = {
    "Toyota", "Honda", "Skoda", "Volkswagen", "Jeep", "Kia", "MG",
}
MID_BRANDS = {
    "Hyundai", "Tata", "Mahindra", "Ford", "Nissan", "Mitsubishi",
}
# Everything else is budget


def _extract_engine_displacement(name: str) -> float:
    """Extract engine displacement (e.g. 1.6, 2.0) from car name string."""
    if pd.isna(name):
        return np.nan
    # Match patterns like 1.6, 2.0, 1.2L, 2.2, 1.4, etc.
    match = re.search(r'\b(\d\.\d)\b', str(name))
    if match:
        return float(match.group(1))
    return np.nan


def _get_brand_segment(brand: str) -> int:
    """Map brand to market segment: 3=luxury, 2=premium, 1=mid, 0=budget."""
    if brand in LUXURY_BRANDS:
        return 3
    elif brand in PREMIUM_BRANDS:
        return 2
    elif brand in MID_BRANDS:
        return 1
    return 0


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create engineered features (non-target-dependent).
    Target-dependent features (brand/model avg price) are handled separately
    via FoldAwareTargetEncoder.
    """
    df = df.copy()

    # Car age
    if "year" in df.columns:
        df["car_age"] = config.CURRENT_YEAR - df["year"]
        df["car_age"] = df["car_age"].clip(lower=0)
        df["car_age_sq"] = df["car_age"] ** 2  # Captures accelerating depreciation
        logger.info("Created features: car_age, car_age_sq")

    # Engine displacement from car name
    if "car_name" in df.columns:
        df["engine_displacement"] = df["car_name"].apply(_extract_engine_displacement)
        # Fill NaN with median (not all names have displacement)
        median_disp = df["engine_displacement"].median()
        df["engine_displacement"] = df["engine_displacement"].fillna(median_disp if not pd.isna(median_disp) else 1.2)
        logger.info(f"Created feature: engine_displacement (median fill: {median_disp:.1f})")

    # Brand segment
    if "brand" in df.columns:
        df["brand_segment"] = df["brand"].apply(_get_brand_segment)
        logger.info("Created feature: brand_segment (0=budget, 1=mid, 2=premium, 3=luxury)")

    # Location listing density (frequency-based)
    if "location" in df.columns:
        loc_counts = df["location"].value_counts()
        df["location_density"] = df["location"].map(loc_counts)
        logger.info("Created feature: location_density")

    # Mileage per year (usage intensity)
    if "mileage" in df.columns and "car_age" in df.columns:
        df["mileage_per_year"] = df["mileage"] / df["car_age"].clip(lower=1)
        logger.info("Created feature: mileage_per_year")

    # Log-transform of price (useful for EDA, not training target)
    if "price" in df.columns:
        df["log_price"] = np.log1p(df["price"])

    return df


def prepare_features(
    df: pd.DataFrame,
    target_col: str = "price",
    n_folds: int = config.N_FOLDS,
) -> dict:
    """
    Full feature preparation pipeline:
    1. Create basic features
    2. Apply fold-aware target encoding
    3. Return feature matrix, target, fold indices, and encoder

    Returns a dict with:
        - X: feature DataFrame (all features, target-encoded with CV)
        - y: target Series
        - folds: list of (train_idx, val_idx) tuples
        - target_encoder: fitted FoldAwareTargetEncoder (for test set)
        - feature_columns: list of feature column names used for modeling
    """
    logger.info("Preparing features...")

    df = create_features(df)

    y = df[target_col].copy()

    # Generate CV folds
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=config.SEED)
    folds = list(kf.split(df))

    # Target encoding — fold-aware (brand + model)
    target_encoder = FoldAwareTargetEncoder(
        columns=["brand", "model"],
        smoothing=10.0,
    )
    df = target_encoder.fit_transform_cv(df, y, folds)
    logger.info("Applied fold-aware target encoding for brand + model")

    # Determine feature columns (drop target + raw categoricals + text + identifiers)
    exclude_cols = {
        target_col, "log_price", "description",
        "brand", "model", "location", "fuel_type", "transmission",
        "seller_type", "owner_type", "car_name",
        "year",  # Replaced by car_age
    }
    feature_columns = [c for c in df.columns if c not in exclude_cols]

    X = df[feature_columns].copy()

    # Ensure all features are numeric
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    X = X.fillna(0)

    logger.info(f"Feature matrix: {X.shape[0]} rows × {X.shape[1]} features")
    logger.info(f"Features: {feature_columns}")

    return {
        "X": X,
        "y": y,
        "folds": folds,
        "target_encoder": target_encoder,
        "feature_columns": feature_columns,
        "df_full": df,  # Keep full df for error analysis
    }


if __name__ == "__main__":
    from preprocessing import preprocess, encode_features

    raw = pd.read_csv(config.RAW_DATA_PATH)
    cleaned = preprocess(raw)
    encoded, _, _ = encode_features(cleaned)
    result = prepare_features(encoded)
    print(f"X shape: {result['X'].shape}")
    print(f"Features: {result['feature_columns']}")
