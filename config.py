"""Central configuration for the car price ML pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"

for d in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

RAW_DATA_PATH = DATA_DIR / "raw_data.csv"
CLEANED_DATA_PATH = DATA_DIR / "cleaned_data.csv"
REPORT_PATH = OUTPUTS_DIR / "report.md"

SEED = 42

SYNTHETIC_N_ROWS = 6000
CURRENT_YEAR = 2026

SCRAPE_MAX_PAGES = 100
SCRAPE_DELAY_SECONDS = 2.0
SCRAPE_TIMEOUT = 15

OUTLIER_LOWER_PERCENTILE = 0.01
OUTLIER_UPPER_PERCENTILE = 0.99

TFIDF_ENABLED = True
TFIDF_MAX_FEATURES = 50

HIGH_CARD_COLS = ["brand", "model", "location"]
LOW_CARD_COLS = ["fuel_type", "transmission", "seller_type", "owner_type"]

N_FOLDS = 5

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

OPTUNA_N_TRIALS = 100

QUANTILE_LOWER = 0.05
QUANTILE_UPPER = 0.95

API_HOST = "0.0.0.0"
API_PORT = 8000
