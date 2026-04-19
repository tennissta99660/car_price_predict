# Car Price ML Pipeline — Dual Ensemble Benchmark

End-to-end machine learning pipeline that scrapes real **CarDekho** used car listings, preprocesses data, engineers rich features, and benchmarks **LightGBM vs XGBoost** stacking ensembles under identical conditions.

## Features

- **Data Extraction**: Real CarDekho dataset (4,000+ Indian market listings) with synthetic fallback
- **Preprocessing**: Type normalization, outlier clipping (P1–P99), frequency/one-hot encoding, TF-IDF on descriptions
- **Feature Engineering**: Car age, engine displacement, brand segment, brand & model target encoding (fold-aware), mileage intensity
- **Stacking Ensembles**: Two-level stacking with quantile-aware meta-models for prediction intervals
- **Optuna Tuning**: Bayesian optimization (TPE) with configurable trials per model
- **Default vs Tuned Comparison**: Side-by-side performance reports for default and tuned hyperparameters
- **FastAPI Deployment**: REST API with prediction intervals (`[lower, point, upper]`)

## Results

### Model Performance (Tuned HPs — 200 Optuna trials)

| Model             | RMSE (₹)  | MAE (₹)  | R²     | MAPE (%) |
|:------------------|:----------|:---------|:-------|:---------|
| XGBoost Ensemble  | 133,429   | 91,277   | 0.8596 | 26.8     |
| LightGBM Ensemble | 146,864   | 96,332   | 0.8298 | 27.1     |
| LGBM (base)       | 159,532   | 101,708  | 0.7992 | 28.5     |
| XGB (base)        | 161,005   | 102,382  | 0.7955 | 28.7     |
| RF (base)         | 167,412   | 106,123  | 0.7789 | 30.1     |
| LINEAR (base)     | 221,631   | 151,729  | 0.6125 | 46.2     |

**🏆 Winner: XGBoost Ensemble** — RMSE ₹1.33L, R² 0.86

### Default vs Tuned HP Comparison

| Model             | Default RMSE | Tuned RMSE | Improvement |
|:------------------|:-------------|:-----------|:------------|
| LGBM (base)       | ₹163,755     | ₹159,532   | +2.6%       |
| XGB (base)        | ₹164,533     | ₹161,005   | +2.1%       |
| LightGBM Ensemble | ₹149,008     | ₹146,864   | +1.4%       |
| XGBoost Ensemble  | ₹134,708     | ₹133,429   | +0.9%       |

### Prediction Intervals (90%)
- LightGBM: 90.0% coverage, avg width ₹4.28L
- XGBoost: 90.2% coverage, avg width ₹4.12L

### Top Features (by importance)
| Rank | LightGBM          | XGBoost                    |
|:-----|:------------------|:---------------------------|
| 1    | brand_freq        | transmission_Manual        |
| 2    | model_freq        | fuel_type_Diesel           |
| 3    | engine_displacement| car_age                   |
| 4    | mileage           | car_age_sq                 |
| 5    | mileage_per_year  | engine_displacement        |

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run full pipeline (default HPs only — fast)
python main.py

# 3. Run with Optuna tuning + default vs tuned comparison
python main.py --tune --trials 50

# 4. Run with 200 trials for better tuning
python main.py --tune --trials 200

# 5. Start API server
python main.py --api
```

## Project Structure

```
car_price_pipeline/
├── config.py              # Central configuration (paths, hyperparams)
├── scraper.py             # CarDekho dataset download + synthetic fallback
├── preprocessing.py       # Data cleaning, encoding, TF-IDF
├── features.py            # Feature engineering + fold-aware target encoding
├── train.py               # K-Fold CV training (point + quantile models)
├── ensemble.py            # Stacking ensemble (LightGBM & XGBoost)
├── evaluate.py            # Metrics, plots, markdown report
├── tune.py                # Optuna Bayesian optimization
├── api.py                 # FastAPI deployment
├── main.py                # Pipeline orchestrator
├── notebooks/
│   └── eda.py             # Exploratory data analysis
├── data/                  # Raw & cleaned datasets
├── models/                # Saved trained models
└── outputs/               # Plots, reports & comparison
    ├── report_default.md
    ├── report_tuned.md
    └── comparison_default_vs_tuned.md
```

## Pipeline Stages

| # | Stage | Description |
|---|-------|-------------|
| 1 | Data Extraction | Download CarDekho dataset (or synthetic fallback) |
| 2 | Preprocessing | Clean, impute, clip outliers, encode |
| 3 | Feature Engineering | Car age, engine displacement, brand segment, target encoding |
| 4 | Default HP Training | Train all models with default hyperparameters |
| 5a | Hyperparameter Tuning | Optuna TPE optimization (optional) |
| 5b | Tuned HP Training | Retrain all models with tuned HPs |
| — | Comparison | Side-by-side default vs tuned performance |

## Feature Engineering

| Feature | Source | Description |
|---------|--------|-------------|
| `car_age` | `year` | Current year − manufacture year |
| `car_age_sq` | `car_age` | Squared age (captures accelerating depreciation) |
| `engine_displacement` | `car_name` | Engine size extracted via regex (e.g., "1.6" from "Verna 1.6 SX") |
| `brand_segment` | `brand` | Market tier: 0=budget, 1=mid, 2=premium, 3=luxury |
| `brand_target_enc` | `brand` × `price` | Fold-aware smoothed mean price per brand |
| `model_target_enc` | `model` × `price` | Fold-aware smoothed mean price per model |
| `mileage_per_year` | `mileage` / `car_age` | Usage intensity |
| `location_density` | `location` | Number of listings per city |
| TF-IDF features | `description` | Top 50 text features from description |

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/predict` | Single prediction with intervals |
| POST | `/predict/batch` | Batch predictions |
| GET | `/health` | Health check |
| GET | `/model/info` | Model metadata & top features |

### Example Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "brand": "Maruti",
    "model": "Swift",
    "year": 2020,
    "mileage": 35000,
    "fuel_type": "Petrol",
    "transmission": "Manual",
    "location": "Mumbai",
    "description": "Well maintained car"
  }'
```

### Example Response

```json
{
  "predicted_price": 582340.50,
  "lower_bound": 498200.00,
  "upper_bound": 672100.00,
  "confidence_level": 0.90,
  "currency": "INR"
}
```

## Key Design Decisions

1. **Fold-aware target encoding**: `brand` and `model` mean prices computed strictly inside CV folds — no target leakage
2. **Engine displacement extraction**: Regex parses "1.6", "2.0" etc. from car names — strong price signal the dataset doesn't provide natively
3. **Brand segmentation**: Domain knowledge mapping (Luxury/Premium/Mid/Budget) provides an ordinal feature that generalizes across unseen models
4. **Quantile meta-models**: Lower/upper ensembles use `objective='quantile'` with matching α (0.05/0.95) — preserves interval calibration
5. **Default vs Tuned comparison**: Pipeline always trains with defaults first, then optionally tunes and retrains — producing a comparison report
6. **TF-IDF capped at 50**: Optional, toggleable in config — avoids noise from descriptions

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **RMSE** | Root Mean Squared Error (₹) — primary metric |
| **MAE** | Mean Absolute Error (₹) |
| **R²** | Coefficient of determination |
| **MAPE** | Mean Absolute Percentage Error (%) |

All metrics computed on OOF predictions (K-Fold CV) for unbiased estimation.

## Dependencies

- Python 3.8+
- `lightgbm`, `xgboost`, `scikit-learn`, `pandas`, `numpy`
- `optuna` (HP tuning), `fastapi` + `uvicorn` (API)
- `matplotlib`, `seaborn` (visualization)
- `joblib`, `tqdm`, `tabulate` (utilities)
