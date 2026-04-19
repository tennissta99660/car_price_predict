"""
Main orchestrator script.
Runs the full ML pipeline end-to-end with timestamped stage logging.

Usage:
    python main.py                    # Full pipeline (no tuning)
    python main.py --tune             # Full pipeline + Optuna tuning
    python main.py --tune --trials 50 # Tuning with 50 trials
    python main.py --api              # Start FastAPI server after pipeline
"""

import argparse
import logging
import time
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

import config
from scraper import run_scraper
from preprocessing import preprocess, encode_features
from features import prepare_features
from train import train_all_base_models, get_training_summary
from ensemble import (
    build_lgbm_ensemble, build_xgb_ensemble,
    get_ensemble_oof_predictions,
)
from evaluate import generate_report, compute_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(config.OUTPUTS_DIR / "pipeline.log", mode="w"),
    ],
)
logger = logging.getLogger(__name__)


class StageTimer:
    """Context manager for timing pipeline stages."""

    def __init__(self, stage_name: str):
        self.stage_name = stage_name
        self.start = None
        self.elapsed = None

    def __enter__(self):
        self.start = time.time()
        logger.info(f"\n{'═' * 60}")
        logger.info(f"STAGE: {self.stage_name}")
        logger.info(f"Started: {datetime.now().strftime('%H:%M:%S')}")
        logger.info(f"{'═' * 60}")
        return self

    def __exit__(self, *args):
        self.elapsed = time.time() - self.start
        logger.info(f"✓ {self.stage_name} completed in {self.elapsed:.1f}s")
        logger.info("")


def main(tune: bool = False, n_trials: int = config.OPTUNA_N_TRIALS, start_api: bool = False):
    """Run the full ML pipeline."""
    pipeline_start = time.time()

    logger.info("=" * 60)
    logger.info("CAR PRICE ML PIPELINE — Starting")
    logger.info(f"Timestamp: {datetime.now().isoformat()}")
    logger.info(f"Tuning: {'Enabled' if tune else 'Disabled'}")
    logger.info("=" * 60)

    stage_times = {}

    # ── Stage 1: Data Extraction ────────────────────────────────────────────
    with StageTimer("1. Data Extraction") as t:
        df_raw = run_scraper(use_synthetic_fallback=True)
        logger.info(f"Raw dataset: {df_raw.shape[0]} rows, {df_raw.shape[1]} columns")
    stage_times["Data Extraction"] = t.elapsed

    # ── Stage 2: Preprocessing ──────────────────────────────────────────────
    with StageTimer("2. Preprocessing") as t:
        df_cleaned = preprocess(df_raw)
        logger.info(f"Cleaned dataset: {df_cleaned.shape[0]} rows")

        # Encode features (fit on full data, will be re-done per fold)
        df_encoded, freq_maps, tfidf_vectorizer = encode_features(
            df_cleaned, is_train=True
        )
        logger.info(f"Encoded dataset: {df_encoded.shape}")

        # Save preprocessing artifacts for API
        joblib.dump(freq_maps, config.MODELS_DIR / "freq_maps.pkl")
        if tfidf_vectorizer:
            joblib.dump(tfidf_vectorizer, config.MODELS_DIR / "tfidf_vectorizer.pkl")
    stage_times["Preprocessing"] = t.elapsed

    # ── Stage 3: Feature Engineering ────────────────────────────────────────
    with StageTimer("3. Feature Engineering") as t:
        feat_data = prepare_features(df_encoded)
        X = feat_data["X"]
        y = feat_data["y"]
        folds = feat_data["folds"]
        feature_columns = feat_data["feature_columns"]

        # Save feature columns for API
        joblib.dump(feature_columns, config.MODELS_DIR / "feature_columns.pkl")

        logger.info(f"Feature matrix: {X.shape}")
        logger.info(f"Target range: ₹{y.min():,.0f} – ₹{y.max():,.0f}")
    stage_times["Feature Engineering"] = t.elapsed
    # ══════════════════════════════════════════════════════════════════════════
    # HELPER: Train + Ensemble + Evaluate (reusable for default & tuned runs)
    # ══════════════════════════════════════════════════════════════════════════
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    def run_train_and_evaluate(
        X, y, folds, feature_columns, feat_data,
        lgbm_params=None, xgb_params=None,
        run_label="default", report_suffix="default",
    ):
        """Train all models, build ensembles, evaluate. Returns metrics dict."""
        logger.info(f"\n{'▓' * 60}")
        logger.info(f"  RUN: {run_label.upper()} HYPERPARAMETERS")
        logger.info(f"{'▓' * 60}")

        # ── Train base models ───────────────────────────────────────────
        base_results = train_all_base_models(
            X, y, folds,
            lgbm_params=lgbm_params,
            xgb_params=xgb_params,
        )

        summary = get_training_summary(base_results, y_true_series=y)
        logger.info(f"\nTraining Summary ({run_label}):\n{summary.to_string(index=False)}")

        # ── Build ensembles ─────────────────────────────────────────────
        lgbm_result = build_lgbm_ensemble(base_results, y, X_test=None)
        lgbm_oof = get_ensemble_oof_predictions(
            lgbm_result["ensembles"], base_results, y, "lgbm"
        )

        xgb_result = build_xgb_ensemble(base_results, y, X_test=None)
        xgb_oof = get_ensemble_oof_predictions(
            xgb_result["ensembles"], base_results, y, "xgb"
        )

        # ── Compute metrics ─────────────────────────────────────────────
        y_true = y.values
        all_preds = {}
        for (name, q), res in base_results.items():
            if q is None:
                all_preds[f"{name.upper()} (base)"] = res["oof_preds"]
        all_preds["LightGBM Ensemble"] = lgbm_oof["point"]
        all_preds["XGBoost Ensemble"] = xgb_oof["point"]

        metrics = {}
        for model_name, preds in all_preds.items():
            rmse = np.sqrt(mean_squared_error(y_true, preds))
            mae = mean_absolute_error(y_true, preds)
            r2 = r2_score(y_true, preds)
            mape = np.mean(np.abs(y_true - preds) / np.maximum(y_true, 1)) * 100
            metrics[model_name] = {"RMSE": rmse, "MAE": mae, "R²": r2, "MAPE": mape}

        # ── Print metrics ───────────────────────────────────────────────
        rows = []
        for model_name, m in metrics.items():
            rows.append({
                "Model": model_name,
                "RMSE (₹)": f"{m['RMSE']:,.0f}",
                "MAE (₹)": f"{m['MAE']:,.0f}",
                "R²": f"{m['R²']:.4f}",
                "MAPE (%)": f"{m['MAPE']:.1f}",
            })
        df = pd.DataFrame(rows)
        logger.info(f"\nPerformance ({run_label}):\n{df.to_string(index=False)}")

        # ── Generate report ─────────────────────────────────────────────
        report_path = config.OUTPUTS_DIR / f"report_{report_suffix}.md"
        generate_report(
            base_results=base_results,
            lgbm_ensemble_preds=lgbm_oof,
            xgb_ensemble_preds=xgb_oof,
            y_true=y_true,
            feature_names=feature_columns,
            df_full=feat_data["df_full"],
            output_path=report_path,
        )
        logger.info(f"Report saved to: {report_path}")

        # ── Prediction intervals ────────────────────────────────────────
        for name, oof in [("LightGBM", lgbm_oof), ("XGBoost", xgb_oof)]:
            if "lower" in oof and "upper" in oof:
                coverage = np.mean(
                    (y_true >= oof["lower"]) & (y_true <= oof["upper"])
                ) * 100
                avg_width = np.mean(oof["upper"] - oof["lower"])
                logger.info(f"  {name}: {coverage:.1f}% coverage, avg interval ₹{avg_width:,.0f}")

        return metrics, base_results, lgbm_oof, xgb_oof

    # ══════════════════════════════════════════════════════════════════════════
    # Stage 4: DEFAULT HP Run
    # ══════════════════════════════════════════════════════════════════════════
    with StageTimer("4. Training with Default HPs") as t:
        default_metrics, default_base, default_lgbm_oof, default_xgb_oof = \
            run_train_and_evaluate(
                X, y, folds, feature_columns, feat_data,
                lgbm_params=None, xgb_params=None,
                run_label="Default HPs", report_suffix="default",
            )
    stage_times["Default HP Training"] = t.elapsed

    # ══════════════════════════════════════════════════════════════════════════
    # Stage 5: TUNED HP Run (optional)
    # ══════════════════════════════════════════════════════════════════════════
    tuned_metrics = None
    if tune:
        with StageTimer(f"5a. Hyperparameter Tuning ({n_trials} trials)") as t:
            from tune import tune_hyperparameters
            tune_results = tune_hyperparameters(X, y, folds, n_trials=n_trials)
            lgbm_params = tune_results["lgbm_best_params"]
            xgb_params = tune_results["xgb_best_params"]

            logger.info(f"LightGBM best RMSE: ₹{tune_results['lgbm_study'].best_value:,.0f}")
            logger.info(f"XGBoost best RMSE: ₹{tune_results['xgb_study'].best_value:,.0f}")

            # HP comparison table
            logger.info(f"\n{'─' * 60}")
            logger.info("HYPERPARAMETER COMPARISON: Default vs Tuned")
            logger.info(f"{'─' * 60}")

            for label, defaults, tuned in [
                ("LightGBM", config.LGBM_PARAMS, lgbm_params),
                ("XGBoost", config.XGB_PARAMS, xgb_params),
            ]:
                keys = [k for k in defaults if k not in ("random_state", "verbose", "verbosity", "n_jobs", "objective")]
                logger.info(f"\n  {label}:")
                logger.info(f"  {'Parameter':<25s} {'Default':>15s} {'Tuned':>15s}")
                logger.info(f"  {'─' * 55}")
                for k in keys:
                    d_val = defaults.get(k, "—")
                    t_val = tuned.get(k, "—")
                    d_str = f"{d_val}" if isinstance(d_val, int) else f"{d_val:.6f}" if isinstance(d_val, float) else str(d_val)
                    t_str = f"{t_val}" if isinstance(t_val, int) else f"{t_val:.6f}" if isinstance(t_val, float) else str(t_val)
                    changed = " *" if d_val != t_val else ""
                    logger.info(f"  {k:<25s} {d_str:>15s} {t_str:>15s}{changed}")
                # Show any new params from tuning not in defaults
                for k in tuned:
                    if k not in defaults and k not in ("random_state", "verbose", "verbosity", "n_jobs", "objective"):
                        t_val = tuned[k]
                        t_str = f"{t_val}" if isinstance(t_val, int) else f"{t_val:.6f}" if isinstance(t_val, float) else str(t_val)
                        logger.info(f"  {k:<25s} {'—':>15s} {t_str:>15s} *")
            logger.info(f"\n  (* = changed from default)")
        stage_times["Hyperparameter Tuning"] = t.elapsed

        with StageTimer("5b. Training with Tuned HPs") as t:
            tuned_metrics, tuned_base, tuned_lgbm_oof, tuned_xgb_oof = \
                run_train_and_evaluate(
                    X, y, folds, feature_columns, feat_data,
                    lgbm_params=lgbm_params, xgb_params=xgb_params,
                    run_label="Tuned HPs", report_suffix="tuned",
                )
        stage_times["Tuned HP Training"] = t.elapsed

        # Use tuned results as final output
        base_results = tuned_base
        lgbm_oof = tuned_lgbm_oof
        xgb_oof = tuned_xgb_oof
        final_metrics = tuned_metrics
    else:
        logger.info("\nSkipping hyperparameter tuning (use --tune to enable).\n")
        base_results = default_base
        lgbm_oof = default_lgbm_oof
        xgb_oof = default_xgb_oof
        final_metrics = default_metrics

    # Save final models feature columns
    joblib.dump(feature_columns, config.MODELS_DIR / "feature_columns.pkl")

    # ══════════════════════════════════════════════════════════════════════════
    # COMPARISON: Default vs Tuned
    # ══════════════════════════════════════════════════════════════════════════
    if tuned_metrics is not None:
        logger.info(f"\n{'═' * 80}")
        logger.info("DEFAULT vs TUNED PERFORMANCE COMPARISON")
        logger.info(f"{'═' * 80}")

        comp_rows = []
        for model_name in default_metrics:
            d = default_metrics[model_name]
            t = tuned_metrics[model_name]
            rmse_change = (d["RMSE"] - t["RMSE"]) / d["RMSE"] * 100
            comp_rows.append({
                "Model": model_name,
                "Default RMSE": f"₹{d['RMSE']:,.0f}",
                "Tuned RMSE": f"₹{t['RMSE']:,.0f}",
                "Improvement": f"{rmse_change:+.1f}%",
                "Default R²": f"{d['R²']:.4f}",
                "Tuned R²": f"{t['R²']:.4f}",
            })
        comp_df = pd.DataFrame(comp_rows)
        logger.info(f"\n{comp_df.to_string(index=False)}")

        # Save comparison to file
        comp_path = config.OUTPUTS_DIR / "comparison_default_vs_tuned.md"
        with open(comp_path, "w", encoding="utf-8") as f:
            f.write("# Default vs Tuned Hyperparameter Performance Comparison\n\n")
            f.write(f"Generated: {datetime.now().isoformat()}\n\n")
            f.write("## Metrics Comparison\n\n")
            f.write(comp_df.to_markdown(index=False))
            f.write("\n\n## Default HP Detailed Metrics\n\n")
            def_rows = []
            for mn, m in default_metrics.items():
                def_rows.append({"Model": mn, "RMSE (₹)": f"{m['RMSE']:,.0f}",
                                "MAE (₹)": f"{m['MAE']:,.0f}", "R²": f"{m['R²']:.4f}",
                                "MAPE (%)": f"{m['MAPE']:.1f}"})
            f.write(pd.DataFrame(def_rows).to_markdown(index=False))
            f.write("\n\n## Tuned HP Detailed Metrics\n\n")
            tun_rows = []
            for mn, m in tuned_metrics.items():
                tun_rows.append({"Model": mn, "RMSE (₹)": f"{m['RMSE']:,.0f}",
                                "MAE (₹)": f"{m['MAE']:,.0f}", "R²": f"{m['R²']:.4f}",
                                "MAPE (%)": f"{m['MAPE']:.1f}"})
            f.write(pd.DataFrame(tun_rows).to_markdown(index=False))
            f.write("\n")
        logger.info(f"\nComparison saved to: {comp_path}")

    # ══════════════════════════════════════════════════════════════════════════
    # FINAL SUMMARY
    # ══════════════════════════════════════════════════════════════════════════
    total_time = time.time() - pipeline_start

    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Total time: {total_time:.1f}s")
    logger.info("\nStage times:")
    for stage, elapsed in stage_times.items():
        pct = elapsed / total_time * 100
        logger.info(f"  {stage:30s} {elapsed:7.1f}s  ({pct:4.1f}%)")

    logger.info(f"\nOutputs:")
    logger.info(f"  Data:    {config.DATA_DIR}")
    logger.info(f"  Models:  {config.MODELS_DIR}")
    logger.info(f"  Plots:   {config.PLOTS_DIR}")
    if tuned_metrics is not None:
        logger.info(f"  Report (default): {config.OUTPUTS_DIR / 'report_default.md'}")
        logger.info(f"  Report (tuned):   {config.OUTPUTS_DIR / 'report_tuned.md'}")
        logger.info(f"  Comparison:       {config.OUTPUTS_DIR / 'comparison_default_vs_tuned.md'}")
    else:
        logger.info(f"  Report: {config.OUTPUTS_DIR / 'report_default.md'}")

    # ── Final winner ────────────────────────────────────────────────────────
    y_true = y.values
    lgbm_ens_rmse = np.sqrt(mean_squared_error(y_true, lgbm_oof["point"]))
    xgb_ens_rmse = np.sqrt(mean_squared_error(y_true, xgb_oof["point"]))
    winner = "LightGBM" if lgbm_ens_rmse < xgb_ens_rmse else "XGBoost"
    logger.info(f"\n🏆 Best model: {winner} Ensemble (RMSE: ₹{min(lgbm_ens_rmse, xgb_ens_rmse):,.0f}, "
                f"R²: {max(final_metrics['LightGBM Ensemble']['R²'], final_metrics['XGBoost Ensemble']['R²']):.4f})")

    # Feature importance (top 10)
    logger.info(f"\n{'─' * 50}")
    logger.info("Top 10 Feature Importance:")
    for boost_name in ["lgbm", "xgb"]:
        key = (boost_name, None)
        if key in base_results:
            model = base_results[key]["full_model"]
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
                top_idx = np.argsort(importances)[-10:][::-1]
                logger.info(f"\n  {boost_name.upper()}:")
                for i, idx in enumerate(top_idx):
                    fname = feature_columns[idx] if idx < len(feature_columns) else f"feat_{idx}"
                    logger.info(f"    {i+1:2d}. {fname:30s} {importances[idx]:.4f}")

    # ── Optional: Start API ─────────────────────────────────────────────────
    if start_api:
        logger.info("\nStarting FastAPI server...")
        import uvicorn
        uvicorn.run("api:app", host=config.API_HOST, port=config.API_PORT, reload=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Car Price ML Pipeline")
    parser.add_argument("--tune", action="store_true", help="Enable Optuna tuning")
    parser.add_argument("--trials", type=int, default=config.OPTUNA_N_TRIALS,
                        help="Number of Optuna trials")
    parser.add_argument("--api", action="store_true", help="Start FastAPI after pipeline")
    args = parser.parse_args()

    main(tune=args.tune, n_trials=args.trials, start_api=args.api)
