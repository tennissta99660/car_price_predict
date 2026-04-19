"""
Central configuration for the car price ML pipeline.
All paths are relative using pathlib for portability.
"""

from pathlib import Path

# ── Project root (portable, based on this file's location) ──────────────────
PROJECT_ROOT = Path(__file__).parent.resolve()

# ── Directory paths ─────────────────────────────────────────────────────────
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"

# Create directories if they don't exist
for d in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── File paths ──────────────────────────────────────────────────────────────
RAW_DATA_PATH = DATA_DIR / "raw_data.csv"
CLEANED_DATA_PATH = DATA_DIR / "cleaned_data.csv"
REPORT_PATH = OUTPUTS_DIR / "report.md"

# ── Random seed ─────────────────────────────────────────────────────────────
SEED = 42

# ── Data generation ─────────────────────────────────────────────────────────
SYNTHETIC_N_ROWS = 6000          # Number of rows for synthetic fallback
CURRENT_YEAR = 2026

# ── Scraper settings ────────────────────────────────────────────────────────
SCRAPE_MAX_PAGES = 100
SCRAPE_DELAY_SECONDS = 2.0       # Polite crawl delay
SCRAPE_TIMEOUT = 15

# ── Preprocessing ───────────────────────────────────────────────────────────
OUTLIER_LOWER_PERCENTILE = 0.01
OUTLIER_UPPER_PERCENTILE = 0.99

# TF-IDF settings (set TFIDF_ENABLED=False for cleaner benchmarks)
TFIDF_ENABLED = True
TFIDF_MAX_FEATURES = 50

# ── Feature engineering ─────────────────────────────────────────────────────
# High-cardinality columns → frequency / target encoding
HIGH_CARD_COLS = ["brand", "model", "location"]
# Low-cardinality columns → one-hot encoding
LOW_CARD_COLS = ["fuel_type", "transmission", "seller_type", "owner_type"]

# ── Cross-validation ───────────────────────────────────────────────────────
N_FOLDS = 5

# ── Model defaults ──────────────────────────────────────────────────────────
RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": 15,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "n_jobs": -1,
    "random_state": SEED,
}

LGBM_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 7,
    "num_leaves": 63,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": SEED,
    "verbose": -1,
    "n_jobs": -1,
}

XGB_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 7,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "min_child_weight": 3,
    "random_state": SEED,
    "verbosity": 0,
    "n_jobs": -1,
}

# ── Optuna ──────────────────────────────────────────────────────────────────
OPTUNA_N_TRIALS = 100

# ── Quantile regression alphas for prediction intervals ─────────────────────
QUANTILE_LOWER = 0.05
QUANTILE_UPPER = 0.95

# ── FastAPI ─────────────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000
