"""
Evaluation and comparison module.
- Computes RMSE, MAE, R² on validation and test sets
- Generates comparison report (LightGBM vs XGBoost)
- Creates plots: error distribution, feature importance, actual vs predicted
- Error analysis by price range and car age group
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Plot style
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})
sns.set_style("whitegrid")


# ═══════════════════════════════════════════════════════════════════════════════
# METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute RMSE, MAE, R² for a set of predictions."""
    return {
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def build_metrics_table(
    y_true: np.ndarray,
    predictions: dict,
) -> pd.DataFrame:
    """
    Build a comparison table of metrics for multiple models.

    Args:
        y_true: true target values
        predictions: dict mapping model_name → predictions array
    """
    rows = []
    for name, preds in predictions.items():
        metrics = compute_metrics(y_true, preds)
        rows.append({"Model": name, **metrics})
    return pd.DataFrame(rows).sort_values("RMSE")


# ═══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ═══════════════════════════════════════════════════════════════════════════════

def plot_actual_vs_predicted(
    y_true: np.ndarray,
    predictions: dict,
    title: str = "Actual vs Predicted",
    save_path: Path = None,
):
    """Scatter plot of actual vs predicted for multiple models."""
    n_models = len(predictions)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))
    if n_models == 1:
        axes = [axes]

    for ax, (name, preds) in zip(axes, predictions.items()):
        ax.scatter(y_true, preds, alpha=0.3, s=10, color="steelblue")
        lims = [
            min(y_true.min(), preds.min()),
            max(y_true.max(), preds.max()),
        ]
        ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect")
        ax.set_xlabel("Actual Price (₹)")
        ax.set_ylabel("Predicted Price (₹)")
        ax.set_title(name)
        metrics = compute_metrics(y_true, preds)
        ax.text(
            0.05, 0.90,
            f"R²={metrics['R2']:.3f}\nRMSE={metrics['RMSE']:,.0f}",
            transform=ax.transAxes, fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )
        ax.legend(loc="lower right")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved plot: {save_path}")
    plt.close(fig)


def plot_error_distribution(
    y_true: np.ndarray,
    predictions: dict,
    title: str = "Prediction Error Distribution",
    save_path: Path = None,
):
    """Histogram of residuals for multiple models."""
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, preds in predictions.items():
        errors = y_true - preds
        ax.hist(errors, bins=50, alpha=0.5, label=f"{name} (std={np.std(errors):,.0f})")

    ax.set_xlabel("Prediction Error (₹)")
    ax.set_ylabel("Frequency")
    ax.set_title(title)
    ax.legend()
    ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved plot: {save_path}")
    plt.close(fig)


def plot_feature_importance(
    base_results: dict,
    feature_names: list,
    save_path: Path = None,
):
    """Side-by-side feature importance for LightGBM vs XGBoost."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 8))

    for ax, (model_name, title) in zip(axes, [("lgbm", "LightGBM"), ("xgb", "XGBoost")]):
        key = (model_name, None)
        if key not in base_results:
            continue

        model = base_results[key]["full_model"]

        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            indices = np.argsort(importances)[-20:]  # Top 20

            ax.barh(
                range(len(indices)),
                importances[indices],
                color="steelblue" if model_name == "lgbm" else "coral",
            )
            ax.set_yticks(range(len(indices)))
            ax.set_yticklabels(
                [feature_names[i] if i < len(feature_names) else f"feat_{i}" for i in indices],
                fontsize=9,
            )
            ax.set_xlabel("Importance")
            ax.set_title(f"{title} — Top 20 Features")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved plot: {save_path}")
    plt.close(fig)


def plot_error_by_group(
    y_true: np.ndarray,
    predictions: dict,
    group_values: np.ndarray,
    group_name: str,
    bins: int = 5,
    save_path: Path = None,
):
    """Bar plot of RMSE across groups (price ranges or car age groups)."""
    # Create bins
    bin_edges = np.percentile(group_values, np.linspace(0, 100, bins + 1))
    bin_edges = np.unique(bin_edges)
    bin_labels = [f"{bin_edges[i]:,.0f}–{bin_edges[i+1]:,.0f}" for i in range(len(bin_edges) - 1)]
    bin_indices = np.digitize(group_values, bin_edges[1:-1])

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(bin_labels))
    width = 0.8 / len(predictions)

    for i, (name, preds) in enumerate(predictions.items()):
        group_rmses = []
        for b in range(len(bin_labels)):
            mask = bin_indices == b
            if mask.sum() > 0:
                rmse = np.sqrt(mean_squared_error(y_true[mask], preds[mask]))
            else:
                rmse = 0
            group_rmses.append(rmse)

        ax.bar(x + i * width, group_rmses, width, label=name, alpha=0.8)

    ax.set_xlabel(group_name)
    ax.set_ylabel("RMSE (₹)")
    ax.set_title(f"RMSE by {group_name}")
    ax.set_xticks(x + width * len(predictions) / 2)
    ax.set_xticklabels(bin_labels, rotation=30, ha="right", fontsize=9)
    ax.legend()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved plot: {save_path}")
    plt.close(fig)


def plot_prediction_intervals(
    y_true: np.ndarray,
    point_preds: np.ndarray,
    lower_preds: np.ndarray,
    upper_preds: np.ndarray,
    title: str = "Prediction Intervals",
    n_samples: int = 100,
    save_path: Path = None,
):
    """Plot prediction intervals for a sample of predictions."""
    # Sort by true value for cleaner visualization
    idx = np.argsort(y_true)[:n_samples]

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(idx))

    ax.fill_between(
        x, lower_preds[idx], upper_preds[idx],
        alpha=0.3, color="steelblue", label="90% Prediction Interval",
    )
    ax.plot(x, y_true[idx], "ko", markersize=3, label="Actual", alpha=0.7)
    ax.plot(x, point_preds[idx], "r-", linewidth=1, label="Point Prediction", alpha=0.7)

    coverage = np.mean((y_true >= lower_preds) & (y_true <= upper_preds))
    ax.set_xlabel("Sample Index (sorted by actual price)")
    ax.set_ylabel("Price (₹)")
    ax.set_title(f"{title} — Coverage: {coverage:.1%}")
    ax.legend()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved plot: {save_path}")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# REPORT GENERATION
# ═══════════════════════════════════════════════════════════════════════════════

def generate_report(
    base_results: dict,
    lgbm_ensemble_preds: dict,
    xgb_ensemble_preds: dict,
    y_true: np.ndarray,
    feature_names: list,
    df_full: pd.DataFrame = None,
    output_path: Path = None,
) -> str:
    """
    Generate complete evaluation report.
    Creates all plots and writes markdown report.
    """
    logger.info("=" * 60)
    logger.info("Generating Evaluation Report")
    logger.info("=" * 60)

    # ── Collect all predictions ─────────────────────────────────────────────
    all_predictions = {}

    # Base models (point estimates)
    for (name, q), res in base_results.items():
        if q is None:
            all_predictions[f"{name.upper()} (base)"] = res["oof_preds"]

    # Ensemble predictions
    if "point" in lgbm_ensemble_preds:
        all_predictions["LightGBM Ensemble"] = lgbm_ensemble_preds["point"]
    if "point" in xgb_ensemble_preds:
        all_predictions["XGBoost Ensemble"] = xgb_ensemble_preds["point"]

    # ── Metrics table ───────────────────────────────────────────────────────
    metrics_df = build_metrics_table(y_true, all_predictions)
    logger.info("Performance Table:\n" + metrics_df.to_string(index=False))

    # ── Ensemble gain ───────────────────────────────────────────────────────
    base_rmses = {
        name: compute_metrics(y_true, preds)["RMSE"]
        for name, preds in all_predictions.items()
        if "(base)" in name
    }
    best_base_name = min(base_rmses, key=base_rmses.get)
    best_base_rmse = base_rmses[best_base_name]

    lgbm_ens_rmse = compute_metrics(y_true, lgbm_ensemble_preds.get("point", y_true))["RMSE"]
    xgb_ens_rmse = compute_metrics(y_true, xgb_ensemble_preds.get("point", y_true))["RMSE"]

    # ── Training times ──────────────────────────────────────────────────────
    lgbm_time = base_results.get(("lgbm", None), {}).get("train_time", 0)
    xgb_time = base_results.get(("xgb", None), {}).get("train_time", 0)

    lgbm_stability = np.std(base_results.get(("lgbm", None), {}).get("fold_scores", [0]))
    xgb_stability = np.std(base_results.get(("xgb", None), {}).get("fold_scores", [0]))

    # ── Plots ───────────────────────────────────────────────────────────────
    # 1. Actual vs Predicted
    plot_actual_vs_predicted(
        y_true,
        {k: v for k, v in all_predictions.items() if "Ensemble" in k},
        title="Ensemble: Actual vs Predicted",
        save_path=config.PLOTS_DIR / "actual_vs_predicted_ensemble.png",
    )

    plot_actual_vs_predicted(
        y_true,
        {k: v for k, v in all_predictions.items() if "(base)" in k},
        title="Base Models: Actual vs Predicted",
        save_path=config.PLOTS_DIR / "actual_vs_predicted_base.png",
    )

    # 2. Error distribution
    plot_error_distribution(
        y_true, all_predictions,
        save_path=config.PLOTS_DIR / "error_distribution.png",
    )

    # 3. Feature importance
    plot_feature_importance(
        base_results, feature_names,
        save_path=config.PLOTS_DIR / "feature_importance.png",
    )

    # 4. Error by price range
    plot_error_by_group(
        y_true, all_predictions, y_true, "Price Range",
        save_path=config.PLOTS_DIR / "error_by_price_range.png",
    )

    # 5. Error by car age
    if df_full is not None and "car_age" in df_full.columns:
        car_ages = df_full["car_age"].values[:len(y_true)]
        plot_error_by_group(
            y_true, all_predictions, car_ages, "Car Age (years)",
            save_path=config.PLOTS_DIR / "error_by_car_age.png",
        )

    # 6. Prediction intervals
    if "lower" in lgbm_ensemble_preds and "upper" in lgbm_ensemble_preds:
        plot_prediction_intervals(
            y_true,
            lgbm_ensemble_preds["point"],
            lgbm_ensemble_preds["lower"],
            lgbm_ensemble_preds["upper"],
            title="LightGBM Prediction Intervals (90%)",
            save_path=config.PLOTS_DIR / "prediction_intervals_lgbm.png",
        )

    if "lower" in xgb_ensemble_preds and "upper" in xgb_ensemble_preds:
        plot_prediction_intervals(
            y_true,
            xgb_ensemble_preds["point"],
            xgb_ensemble_preds["lower"],
            xgb_ensemble_preds["upper"],
            title="XGBoost Prediction Intervals (90%)",
            save_path=config.PLOTS_DIR / "prediction_intervals_xgb.png",
        )

    # ── Markdown Report ─────────────────────────────────────────────────────
    report = f"""# ML Pipeline Evaluation Report

## 1. Model Performance Table

{metrics_df.to_markdown(index=False)}

## 2. LightGBM vs XGBoost Comparison

| Metric                  | LightGBM       | XGBoost        |
|:------------------------|:---------------|:---------------|
| Base RMSE               | {base_results.get(("lgbm", None), {}).get("fold_scores", [0]).__class__.__name__ != 'list' or f"{np.mean(base_results[('lgbm', None)]['fold_scores']):,.0f}"} | {f"{np.mean(base_results[('xgb', None)]['fold_scores']):,.0f}"} |
| Ensemble RMSE           | {lgbm_ens_rmse:,.0f} | {xgb_ens_rmse:,.0f} |
| Training Time (s)       | {lgbm_time:.1f} | {xgb_time:.1f} |
| CV Stability (std)      | {lgbm_stability:,.0f} | {xgb_stability:,.0f} |

### Winner: **{"LightGBM" if lgbm_ens_rmse < xgb_ens_rmse else "XGBoost"}** (lower ensemble RMSE)

## 3. Ensemble Gain

- Best single model: **{best_base_name}** (RMSE: {best_base_rmse:,.0f})
- LightGBM Ensemble RMSE: **{lgbm_ens_rmse:,.0f}** (gain: {(best_base_rmse - lgbm_ens_rmse) / best_base_rmse * 100:.1f}%)
- XGBoost Ensemble RMSE: **{xgb_ens_rmse:,.0f}** (gain: {(best_base_rmse - xgb_ens_rmse) / best_base_rmse * 100:.1f}%)

## 4. Feature Importance

See: `outputs/plots/feature_importance.png`

Top features are compared side-by-side across LightGBM and XGBoost.

## 5. Error Analysis

### By Price Range
See: `outputs/plots/error_by_price_range.png`

### By Car Age
See: `outputs/plots/error_by_car_age.png`

## 6. Prediction Intervals

- LightGBM: `outputs/plots/prediction_intervals_lgbm.png`
- XGBoost: `outputs/plots/prediction_intervals_xgb.png`

## 7. Plots

| Plot | File |
|:-----|:-----|
| Actual vs Predicted (Ensembles) | `actual_vs_predicted_ensemble.png` |
| Actual vs Predicted (Base) | `actual_vs_predicted_base.png` |
| Error Distribution | `error_distribution.png` |
| Feature Importance | `feature_importance.png` |
| Error by Price Range | `error_by_price_range.png` |
| Error by Car Age | `error_by_car_age.png` |
| Prediction Intervals (LightGBM) | `prediction_intervals_lgbm.png` |
| Prediction Intervals (XGBoost) | `prediction_intervals_xgb.png` |
"""

    # Save report
    save_path = output_path or config.REPORT_PATH
    save_path.write_text(report, encoding="utf-8")
    logger.info(f"Report saved to {save_path}")

    return report


if __name__ == "__main__":
    print("Evaluation module loaded. Use generate_report() from main.py.")
