"""Data cleaning and preprocessing module."""

import logging
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def clean_price(series: pd.Series) -> pd.Series:
    def _to_numeric(val):
        if pd.isna(val):
            return np.nan
        if isinstance(val, (int, float)):
            return float(val)
        cleaned = re.sub(r"[^\d.]", "", str(val))
        try:
            return float(cleaned) if cleaned else np.nan
        except ValueError:
            return np.nan
    return series.apply(_to_numeric)


def clean_mileage(series: pd.Series) -> pd.Series:
    def _to_km(val):
        if pd.isna(val):
            return np.nan
        if isinstance(val, (int, float)):
            return float(val)
        s = str(val).lower().replace(",", "")
        m = re.search(r"([\d.]+)", s)
        if not m:
            return np.nan
        num = float(m.group(1))
        if "mile" in s:
            num *= 1.60934
        return num
    return series.apply(_to_km)


def clean_year(series: pd.Series) -> pd.Series:
    def _to_year(val):
        if pd.isna(val):
            return np.nan
        if isinstance(val, (int, float)) and 1990 <= val <= config.CURRENT_YEAR:
            return int(val)
        m = re.search(r"(19\d{2}|20[0-2]\d)", str(val))
        return int(m.group()) if m else np.nan
    return series.apply(_to_year)


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    initial_len = len(df)
    df = df.dropna(subset=["price"]).copy()
    dropped = initial_len - len(df)
    if dropped > 0:
        logger.info(f"Dropped {dropped} rows with missing price.")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.info(f"Imputed {col} with median={median_val:.2f}")

    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    for col in cat_cols:
        if col == "description":
            df[col] = df[col].fillna("")
        elif df[col].isna().any():
            df[col] = df[col].fillna("unknown")
            logger.info(f"Imputed {col} with 'unknown'")

    return df


def clip_outliers(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    df = df.copy()
    for col in columns:
        if col not in df.columns:
            continue
        lower = df[col].quantile(config.OUTLIER_LOWER_PERCENTILE)
        upper = df[col].quantile(config.OUTLIER_UPPER_PERCENTILE)
        before = len(df)
        df = df[(df[col] >= lower) & (df[col] <= upper)]
        clipped = before - len(df)
        if clipped > 0:
            logger.info(f"Clipped {clipped} outlier rows from {col} (range: {lower:.0f}–{upper:.0f})")
    return df.reset_index(drop=True)


def frequency_encode(df: pd.DataFrame, columns: list, freq_maps: dict = None) -> tuple:
    df = df.copy()
    if freq_maps is None:
        freq_maps = {}
        for col in columns:
            if col in df.columns:
                freq_maps[col] = df[col].value_counts(normalize=True).to_dict()

    for col in columns:
        if col in df.columns and col in freq_maps:
            df[f"{col}_freq"] = df[col].map(freq_maps[col]).fillna(0.0)

    return df, freq_maps


def one_hot_encode(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=True, dtype=float)
            df = pd.concat([df, dummies], axis=1)
    return df


def apply_tfidf(
    texts: pd.Series,
    vectorizer: TfidfVectorizer = None,
    max_features: int = config.TFIDF_MAX_FEATURES,
) -> tuple:
    texts = texts.fillna("").astype(str)

    if vectorizer is None:
        vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=5,
            max_df=0.95,
            sublinear_tf=True,
        )
        tfidf_matrix = vectorizer.fit_transform(texts)
    else:
        tfidf_matrix = vectorizer.transform(texts)

    feature_names = [f"tfidf_{name}" for name in vectorizer.get_feature_names_out()]
    tfidf_df = pd.DataFrame(
        tfidf_matrix.toarray(),
        columns=feature_names,
        index=texts.index,
    )

    return tfidf_df, vectorizer


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Full preprocessing: type normalization, missing values, outlier clipping."""
    logger.info(f"Starting preprocessing on {len(df)} rows...")

    df = df.copy()
    df["price"] = clean_price(df["price"])
    df["mileage"] = clean_mileage(df["mileage"])
    df["year"] = clean_year(df["year"])

    for col in ["brand", "model", "fuel_type", "transmission", "location"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()

    df = handle_missing_values(df)
    df = clip_outliers(df, columns=["price", "mileage", "year"])

    logger.info(f"Preprocessing complete: {len(df)} rows remaining.")

    df.to_csv(config.CLEANED_DATA_PATH, index=False)
    logger.info(f"Cleaned data saved to {config.CLEANED_DATA_PATH}")

    return df


def encode_features(
    df: pd.DataFrame,
    freq_maps: dict = None,
    tfidf_vectorizer: TfidfVectorizer = None,
    is_train: bool = True,
) -> tuple:
    """Apply frequency, one-hot, and TF-IDF encoding. Returns (df, freq_maps, vectorizer)."""
    df = df.copy()

    df, freq_maps = frequency_encode(df, config.HIGH_CARD_COLS, freq_maps)
    df = one_hot_encode(df, config.LOW_CARD_COLS)

    if config.TFIDF_ENABLED and "description" in df.columns:
        tfidf_df, tfidf_vectorizer = apply_tfidf(
            df["description"],
            vectorizer=tfidf_vectorizer if not is_train else None,
            max_features=config.TFIDF_MAX_FEATURES,
        )
        df = pd.concat([df.reset_index(drop=True), tfidf_df.reset_index(drop=True)], axis=1)

    drop_cols = config.HIGH_CARD_COLS + config.LOW_CARD_COLS + ["description"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    return df, freq_maps, tfidf_vectorizer


if __name__ == "__main__":
    raw = pd.read_csv(config.RAW_DATA_PATH)
    cleaned = preprocess(raw)
    print(f"Cleaned shape: {cleaned.shape}")
    encoded, _, _ = encode_features(cleaned)
    print(f"Encoded shape: {encoded.shape}")
    print(f"Columns: {list(encoded.columns)}")
