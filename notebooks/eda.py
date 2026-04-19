"""
Exploratory Data Analysis script.
Run this after scraping/generating data to understand the dataset
before training models. Useful for debugging ensemble performance.

Usage:
    python notebooks/eda.py
"""

import sys
from pathlib import Path

# Add parent dir to path so we can import config
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import config

sns.set_style("whitegrid")
plt.rcParams.update({"figure.figsize": (12, 6), "font.size": 11})


def run_eda():
    """Run full exploratory data analysis on the cleaned dataset."""
    # Create EDA output directory
    eda_dir = config.PLOTS_DIR / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    raw_path = config.RAW_DATA_PATH
    clean_path = config.CLEANED_DATA_PATH

    if clean_path.exists():
        df = pd.read_csv(clean_path)
        print(f"Loaded cleaned data: {df.shape}")
    elif raw_path.exists():
        df = pd.read_csv(raw_path)
        print(f"Loaded raw data: {df.shape}")
    else:
        print("No data found. Run scraper.py first.")
        return

    # ── 1. Basic Info ───────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print(f"\nColumn types:\n{df.dtypes}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    print(f"\nBasic statistics:\n{df.describe()}")

    # ── 2. Target Distribution ──────────────────────────────────────────────
    if "price" in df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].hist(df["price"], bins=50, color="steelblue", edgecolor="white")
        axes[0].set_xlabel("Price (₹)")
        axes[0].set_ylabel("Frequency")
        axes[0].set_title("Price Distribution")
        axes[0].axvline(df["price"].median(), color="red", linestyle="--",
                         label=f"Median: ₹{df['price'].median():,.0f}")
        axes[0].legend()

        axes[1].hist(np.log1p(df["price"]), bins=50, color="coral", edgecolor="white")
        axes[1].set_xlabel("Log(Price + 1)")
        axes[1].set_ylabel("Frequency")
        axes[1].set_title("Log-Price Distribution")

        plt.tight_layout()
        fig.savefig(eda_dir / "price_distribution.png", dpi=150)
        plt.close()
        print("\n✓ Saved price_distribution.png")

    # ── 3. Categorical Distributions ────────────────────────────────────────
    cat_cols = ["brand", "fuel_type", "transmission", "location"]
    existing_cats = [c for c in cat_cols if c in df.columns]

    if existing_cats:
        n = len(existing_cats)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
        if n == 1:
            axes = [axes]

        for ax, col in zip(axes, existing_cats):
            counts = df[col].value_counts().head(15)
            counts.plot(kind="barh", ax=ax, color="steelblue")
            ax.set_title(f"{col.replace('_', ' ').title()} Distribution")
            ax.set_xlabel("Count")

        plt.tight_layout()
        fig.savefig(eda_dir / "categorical_distributions.png", dpi=150)
        plt.close()
        print("✓ Saved categorical_distributions.png")

    # ── 4. Price by Category ────────────────────────────────────────────────
    for col in ["brand", "fuel_type", "transmission"]:
        if col in df.columns and "price" in df.columns:
            fig, ax = plt.subplots(figsize=(12, 6))
            order = df.groupby(col)["price"].median().sort_values(ascending=False).index[:15]
            sns.boxplot(data=df[df[col].isin(order)], x=col, y="price", order=order, ax=ax)
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
            ax.set_title(f"Price by {col.replace('_', ' ').title()}")
            ax.set_ylabel("Price (₹)")
            plt.tight_layout()
            fig.savefig(eda_dir / f"price_by_{col}.png", dpi=150)
            plt.close()
            print(f"✓ Saved price_by_{col}.png")

    # ── 5. Correlation Matrix ───────────────────────────────────────────────
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 2:
        fig, ax = plt.subplots(figsize=(10, 8))
        corr = df[numeric_cols].corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                    center=0, ax=ax, square=True)
        ax.set_title("Feature Correlations")
        plt.tight_layout()
        fig.savefig(eda_dir / "correlation_matrix.png", dpi=150)
        plt.close()
        print("✓ Saved correlation_matrix.png")

    # ── 6. Year vs Price Trend ──────────────────────────────────────────────
    if "year" in df.columns and "price" in df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        yearly = df.groupby("year")["price"].agg(["mean", "median", "count"])
        ax.plot(yearly.index, yearly["mean"], "o-", label="Mean Price", color="steelblue")
        ax.plot(yearly.index, yearly["median"], "s-", label="Median Price", color="coral")
        ax2 = ax.twinx()
        ax2.bar(yearly.index, yearly["count"], alpha=0.2, color="gray", label="Count")
        ax.set_xlabel("Year")
        ax.set_ylabel("Price (₹)")
        ax2.set_ylabel("Number of Listings")
        ax.set_title("Price Trend by Year")
        ax.legend(loc="upper left")
        ax2.legend(loc="upper right")
        plt.tight_layout()
        fig.savefig(eda_dir / "price_by_year.png", dpi=150)
        plt.close()
        print("✓ Saved price_by_year.png")

    # ── 7. Mileage vs Price Scatter ─────────────────────────────────────────
    if "mileage" in df.columns and "price" in df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        sample = df.sample(min(2000, len(df)), random_state=config.SEED)
        ax.scatter(sample["mileage"], sample["price"], alpha=0.3, s=10, color="steelblue")
        ax.set_xlabel("Mileage (km)")
        ax.set_ylabel("Price (₹)")
        ax.set_title("Mileage vs Price")
        plt.tight_layout()
        fig.savefig(eda_dir / "mileage_vs_price.png", dpi=150)
        plt.close()
        print("✓ Saved mileage_vs_price.png")

    # ── Summary ─────────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"EDA Complete. All plots saved to: {eda_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    run_eda()
