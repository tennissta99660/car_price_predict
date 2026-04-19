"""
Data extraction module.
- Downloads real CarDekho used car dataset from GitHub
- Parses car name into brand/model
- Falls back to synthetic data if download fails
"""

import csv
import random
import re
import logging
from io import StringIO
from typing import Optional

import numpy as np
import pandas as pd
import requests

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# REAL DATA DOWNLOAD (CarDekho dataset)
# ═══════════════════════════════════════════════════════════════════════════════

CARDEKHO_URL = (
    "https://raw.githubusercontent.com/VarunV991/Car-Value-Prediction/"
    "master/CAR%20DETAILS%20FROM%20CAR%20DEKHO.csv"
)

# Known Indian car brands for parsing
KNOWN_BRANDS = [
    "Maruti", "Hyundai", "Tata", "Honda", "Toyota", "Mahindra", "Kia",
    "Ford", "Volkswagen", "Skoda", "Renault", "Nissan", "Chevrolet",
    "Mercedes-Benz", "BMW", "Audi", "Jaguar", "Land Rover", "Volvo",
    "Jeep", "Datsun", "Fiat", "Mitsubishi", "MG", "Isuzu",
    "Force", "Lexus", "Porsche", "Mini", "Lamborghini",
]


def download_cardekho_data() -> pd.DataFrame:
    """
    Download real CarDekho used car data from GitHub.
    Parses car name → brand + model, renames columns to pipeline schema.
    """
    logger.info(f"Downloading CarDekho dataset from GitHub...")

    try:
        resp = requests.get(CARDEKHO_URL, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as e:
        logger.error(f"Download failed: {e}")
        return pd.DataFrame()

    df = pd.read_csv(StringIO(resp.text))
    logger.info(f"Downloaded {len(df)} rows. Columns: {list(df.columns)}")

    # Drop exact duplicate rows
    initial = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    logger.info(f"Dropped {initial - len(df)} exact duplicates. Remaining: {len(df)}")

    # Rename columns to match pipeline schema
    df = df.rename(columns={
        "name": "car_name",
        "selling_price": "price",
        "km_driven": "mileage",
        "fuel": "fuel_type",
        "owner": "owner_type",
    })

    # Parse brand and model from car_name
    df["brand"] = df["car_name"].apply(_extract_brand)
    df["model"] = df["car_name"].apply(_extract_model)

    # Create a description from available fields
    df["description"] = df.apply(
        lambda r: (
            f"{r['car_name']} {r['year']} model. "
            f"{r['fuel_type']} engine with {r['transmission']} transmission. "
            f"{r['mileage']:,.0f} km driven. {r['seller_type']} seller. "
            f"{r['owner_type']}."
        ),
        axis=1,
    )

    # Add location (not in dataset — use weighted random for realism)
    rng = np.random.default_rng(config.SEED)
    locations = [
        "Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai",
        "Pune", "Kolkata", "Ahmedabad", "Jaipur", "Lucknow",
        "Chandigarh", "Kochi", "Coimbatore", "Indore", "Nagpur",
    ]
    loc_weights = np.array([0.15, 0.14, 0.13, 0.10, 0.09,
                            0.08, 0.06, 0.05, 0.04, 0.04,
                            0.03, 0.03, 0.02, 0.02, 0.02])
    loc_weights = loc_weights / loc_weights.sum()
    df["location"] = rng.choice(locations, size=len(df), p=loc_weights)

    # Keep relevant columns
    cols = ["price", "brand", "model", "year", "mileage",
            "fuel_type", "transmission", "location", "description",
            "seller_type", "owner_type", "car_name"]
    df = df[[c for c in cols if c in df.columns]]

    logger.info(f"Parsed {len(df)} listings with {df['brand'].nunique()} brands.")
    return df


def _extract_brand(name: str) -> str:
    """Extract brand from car name string."""
    if pd.isna(name):
        return "Unknown"
    name = str(name).strip()
    # Check against known brands (handles multi-word like Mercedes-Benz, Land Rover)
    for brand in sorted(KNOWN_BRANDS, key=len, reverse=True):
        if name.lower().startswith(brand.lower()):
            return brand
    # Fallback: first word
    return name.split()[0] if name else "Unknown"


def _extract_model(name: str) -> str:
    """Extract model from car name (everything after brand)."""
    if pd.isna(name):
        return "Unknown"
    name = str(name).strip()
    for brand in sorted(KNOWN_BRANDS, key=len, reverse=True):
        if name.lower().startswith(brand.lower()):
            model_part = name[len(brand):].strip()
            # Take first 2-3 words as model name
            words = model_part.split()[:3]
            return " ".join(words) if words else "Unknown"
    words = name.split()
    return " ".join(words[1:3]) if len(words) > 1 else "Unknown"


# ═══════════════════════════════════════════════════════════════════════════════
# SYNTHETIC DATA GENERATOR (Fallback)
# ═══════════════════════════════════════════════════════════════════════════════

BRANDS_MODELS = {
    "Maruti": {
        "models": ["Swift", "Baleno", "Alto", "WagonR", "Dzire", "Vitara Brezza", "Ertiga", "Ciaz"],
        "weight": 0.28, "base_price": (250000, 900000),
    },
    "Hyundai": {
        "models": ["i20", "Creta", "Venue", "Grand i10", "Verna", "Santro"],
        "weight": 0.20, "base_price": (300000, 1500000),
    },
    "Tata": {
        "models": ["Nexon", "Punch", "Harrier", "Tiago", "Tigor"],
        "weight": 0.12, "base_price": (300000, 1800000),
    },
    "Honda": {
        "models": ["City", "Amaze", "Jazz", "WR-V"],
        "weight": 0.10, "base_price": (400000, 1600000),
    },
    "Toyota": {
        "models": ["Innova Crysta", "Fortuner", "Glanza", "Etios"],
        "weight": 0.07, "base_price": (500000, 3500000),
    },
    "Mahindra": {
        "models": ["XUV700", "Thar", "Scorpio", "XUV300", "Bolero"],
        "weight": 0.08, "base_price": (350000, 2200000),
    },
    "Ford": {
        "models": ["EcoSport", "Endeavour", "Figo", "Aspire"],
        "weight": 0.05, "base_price": (350000, 2000000),
    },
    "Volkswagen": {
        "models": ["Polo", "Vento", "Taigun"],
        "weight": 0.04, "base_price": (400000, 2500000),
    },
    "Skoda": {
        "models": ["Kushaq", "Rapid", "Superb", "Octavia"],
        "weight": 0.03, "base_price": (500000, 3000000),
    },
    "Renault": {
        "models": ["Kwid", "Duster", "Triber"],
        "weight": 0.03, "base_price": (300000, 1500000),
    },
}

FUEL_TYPES = ["Petrol", "Diesel", "CNG", "LPG"]
FUEL_WEIGHTS = [0.50, 0.35, 0.10, 0.05]

TRANSMISSIONS = ["Manual", "Automatic"]
TRANSMISSION_WEIGHTS = [0.65, 0.35]

LOCATIONS = [
    "Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai",
    "Pune", "Kolkata", "Ahmedabad", "Jaipur", "Lucknow",
]
LOCATION_WEIGHTS = [0.18, 0.16, 0.14, 0.10, 0.10,
                    0.08, 0.07, 0.06, 0.06, 0.05]

SELLER_TYPES = ["Individual", "Dealer", "Trustmark Dealer"]
SELLER_WEIGHTS = [0.60, 0.30, 0.10]

OWNER_TYPES = ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner"]
OWNER_WEIGHTS = [0.55, 0.30, 0.10, 0.05]

DESCRIPTION_TEMPLATES = [
    "Well maintained {year} {brand} {model} with {fuel} engine. {mileage} km driven. "
    "{trans} transmission. {owner}. Located in {loc}.",
    "{brand} {model} {year} model for sale. Runs on {fuel}. Total {mileage} km done. "
    "{trans} gear. {seller} seller. {loc}.",
    "Selling my {year} {brand} {model}. {fuel} variant with {trans} transmission. "
    "Driven only {mileage} km. {owner}. {loc} registration.",
    "{year} {brand} {model} {fuel} {trans}. {mileage} km on odometer. "
    "{owner}. Available for test drive in {loc}.",
]


def generate_synthetic_data(n: int = config.SYNTHETIC_N_ROWS) -> pd.DataFrame:
    """Generate realistic synthetic used car listings for fallback."""
    rng = np.random.default_rng(config.SEED)
    random.seed(config.SEED)

    brands = list(BRANDS_MODELS.keys())
    brand_w = np.array([BRANDS_MODELS[b]["weight"] for b in brands])
    brand_w = brand_w / brand_w.sum()

    fuel_w = np.array(FUEL_WEIGHTS) / np.sum(FUEL_WEIGHTS)
    loc_w = np.array(LOCATION_WEIGHTS) / np.sum(LOCATION_WEIGHTS)
    seller_w = np.array(SELLER_WEIGHTS) / np.sum(SELLER_WEIGHTS)
    owner_w = np.array(OWNER_WEIGHTS) / np.sum(OWNER_WEIGHTS)

    records = []
    for _ in range(n):
        brand = rng.choice(brands, p=brand_w)
        info = BRANDS_MODELS[brand]
        model = rng.choice(info["models"])

        year = int(rng.choice(range(2000, config.CURRENT_YEAR),
                              p=_year_weights(2000, config.CURRENT_YEAR)))
        car_age = config.CURRENT_YEAR - year

        fuel_type = rng.choice(FUEL_TYPES, p=fuel_w)
        trans_w = np.array([0.45, 0.55] if year >= 2019 else TRANSMISSION_WEIGHTS)
        trans_w = trans_w / trans_w.sum()
        transmission = rng.choice(TRANSMISSIONS, p=trans_w)

        avg_km_per_year = rng.uniform(6000, 18000)
        mileage = max(500, int(car_age * avg_km_per_year + rng.normal(0, 5000)))

        location = rng.choice(LOCATIONS, p=loc_w)
        seller_type = rng.choice(SELLER_TYPES, p=seller_w)
        owner_type = rng.choice(OWNER_TYPES, p=owner_w)

        # Price model
        base_low, base_high = info["base_price"]
        base_price = rng.uniform(base_low, base_high)
        depreciation = 1.0
        for y in range(car_age):
            depreciation *= (0.88 - 0.005 * y)
        depreciation = max(depreciation, 0.10)
        price = base_price * depreciation

        if fuel_type == "Diesel":
            price *= rng.uniform(1.05, 1.15)
        if transmission == "Automatic":
            price *= rng.uniform(1.08, 1.18)
        if mileage > 100000:
            price *= rng.uniform(0.80, 0.92)
        if "Second" in owner_type:
            price *= rng.uniform(0.88, 0.95)
        elif "Third" in owner_type:
            price *= rng.uniform(0.78, 0.88)
        elif "Fourth" in owner_type:
            price *= rng.uniform(0.65, 0.78)
        if seller_type == "Dealer":
            price *= rng.uniform(1.02, 1.08)

        price = max(30000, int(price + rng.normal(0, price * 0.03)))

        desc = random.choice(DESCRIPTION_TEMPLATES).format(
            year=year, brand=brand, model=model,
            fuel=fuel_type, mileage=f"{mileage:,}",
            trans=transmission, loc=location,
            seller=seller_type, owner=owner_type,
        )

        records.append({
            "price": price, "brand": brand, "model": model,
            "year": year, "mileage": mileage, "fuel_type": fuel_type,
            "transmission": transmission, "location": location,
            "description": desc, "seller_type": seller_type,
            "owner_type": owner_type,
        })

    df = pd.DataFrame(records)
    # Inject ~2% missing for realism
    for col in ["mileage", "fuel_type", "transmission"]:
        mask = rng.random(len(df)) < 0.02
        df.loc[mask, col] = np.nan

    logger.info(f"Generated {len(df)} synthetic listings.")
    return df


def _year_weights(start: int, end: int) -> np.ndarray:
    years = np.arange(start, end)
    w = np.exp(0.15 * (years - start))
    return w / w.sum()


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def run_scraper(use_synthetic_fallback: bool = True) -> pd.DataFrame:
    """
    Download real CarDekho data. If it fails, fall back to synthetic.
    """
    df = pd.DataFrame()

    # Attempt real download
    logger.info("Attempting to download CarDekho dataset...")
    try:
        df = download_cardekho_data()
    except Exception as e:
        logger.error(f"Download failed: {e}")

    # Fallback to synthetic if insufficient data
    if len(df) < 1000 and use_synthetic_fallback:
        logger.info(f"Only got {len(df)} rows. Generating synthetic data as fallback...")
        df = generate_synthetic_data()

    # Save raw data
    df.to_csv(config.RAW_DATA_PATH, index=False)
    logger.info(f"Raw data saved to {config.RAW_DATA_PATH} ({len(df)} rows)")
    return df


if __name__ == "__main__":
    run_scraper()
