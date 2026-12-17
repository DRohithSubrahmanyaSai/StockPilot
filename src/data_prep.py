"""
StockPilot Data Preparation - Makes Raw Data Ready for AI

This module takes sales data and creates features for prediction.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Optional

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Paths
DATA_PATH = Path("../data/raw/")
OUTPUT_PATH = Path("../data/processed/")
CACHE_PATH = Path("../cache/")

# Walmart M5 dataset configuration
ITEMS = [f'ITEM_{i:03d}' for i in range(1, 11)]
STORES = ['STORE_CA_1', 'STORE_CA_2', 'STORE_TX_1', 'STORE_WI_1']
HOLIDAYS = ['NewYear', 'Easter', 'Thanksgiving', 'Christmas', 'BlackFriday', 'SuperBowl']


def generate_sample_data(n_days: int = 1913) -> pd.DataFrame:
    """Generate simulated sales data similar to Walmart M5 format."""
    logger.info(f"Generating {n_days} days of sample sales data...")

    np.random.seed(42)
    records = []

    for item_id in ITEMS:
        for store_id in STORES:
            # Base demand varies by item
            base_demand = np.random.randint(10, 200)

            for day_idx in range(n_days):
                # Weekly seasonality (7-day pattern)
                weekly_pattern = 1 + 0.3 * np.sin(2 * np.pi * day_idx / 7)

                # Yearly seasonality (365-day pattern)
                yearly_pattern = 1 + 0.2 * np.sin(2 * np.pi * day_idx / 365)

                # Random noise
                noise = np.random.normal(1, 0.15)

                # Calculate sales
                sales = max(0, int(base_demand * weekly_pattern * yearly_pattern * noise))

                # Price changes occasionally
                price = np.random.uniform(0.95, 1.05) * base_demand

                # Random SNAP flag (food stamps)
                snap = np.random.choice([0, 1], p=[0.8, 0.2])

                # Random event flags
                event1 = np.random.choice([0, 1], p=[0.9, 0.1])
                event2 = np.random.choice([0, 1], p=[0.9, 0.1])

                records.append({
                    'item_id': item_id,
                    'store_id': store_id,
                    'sales': sales,
                    'price': price,
                    'price_rel_1': 1.0,
                    'price_rel_28': 1.0,
                    'snap_flag': snap,
                    'event_type_1': event1,
                    'event_type_2': event2,
                    'day_index': day_idx
                })

    df = pd.DataFrame(records)
    return df


def create_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lag features (sales from previous days)."""
    logger.info("Creating lag features...")

    # Sort by item and day
    df = df.sort_values(['item_id', 'store_id', 'day_index'])

    # Create lag features
    df['sales_lag_1'] = df.groupby(['item_id', 'store_id'])['sales'].shift(1)
    df['sales_lag_7'] = df.groupby(['item_id', 'store_id'])['sales'].shift(7)
    df['sales_lag_28'] = df.groupby(['item_id', 'store_id'])['sales'].shift(28)
    df['sales_lag_364'] = df.groupby(['item_id', 'store_id'])['sales'].shift(364)

    return df


def create_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add rolling window statistics."""
    logger.info("Creating rolling features...")

    # Sort again
    df = df.sort_values(['item_id', 'store_id', 'day_index'])

    # Rolling means and standard deviations
    df['roll_mean_7'] = df.groupby(['item_id', 'store_id'])['sales'].transform(lambda x: x.shift(1).rolling(7, min_periods=1).mean())
    df['roll_std_7'] = df.groupby(['item_id', 'store_id'])['sales'].transform(lambda x: x.shift(1).rolling(7, min_periods=1).std())

    df['roll_mean_28'] = df.groupby(['item_id', 'store_id'])['sales'].transform(lambda x: x.shift(1).rolling(28, min_periods=1).mean())
    df['roll_std_28'] = df.groupby(['item_id', 'store_id'])['sales'].transform(lambda x: x.shift(1).rolling(28, min_periods=1).std())

    df['roll_mean_364'] = df.groupby(['item_id', 'store_id'])['sales'].transform(lambda x: x.shift(1).rolling(364, min_periods=1).mean())
    df['roll_std_364'] = df.groupby(['item_id', 'store_id'])['sales'].transform(lambda x: x.shift(1).rolling(364, min_periods=1).std())

    # Expanding mean
    df['exp_mean'] = df.groupby(['item_id', 'store_id'])['sales'].transform(lambda x: x.shift(1).expanding(min_periods=1).mean())

    return df


def create_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add date/calendar features."""
    logger.info("Creating calendar features...")

    # Day of week (1-7, where 1=Monday)
    df['wday'] = (df['day_index'] % 7) + 1

    # Month (1-12)
    df['month'] = ((df['day_index'] % 365) // 30) + 1

    # Year
    df['year'] = 2011 + (df['day_index'] // 365)

    return df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature engineering steps."""
    logger.info("Applying feature engineering...")

    # Apply all transformations
    df = create_lag_features(df)
    df = create_rolling_features(df)
    df = create_calendar_features(df)

    # Fill missing values
    df = df.fillna(0)

    return df


def run_pipeline():
    """Run the complete data preparation pipeline."""
    logger.info("=" * 60)
    logger.info("StockPilot Data Preparation Pipeline")
    logger.info("=" * 60)

    # Create output directories
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.mkdir(parents=True, exist_ok=True)

    # Generate sample data
    df_raw = generate_sample_data(n_days=1913)
    logger.info(f"Generated {len(df_raw)} rows of raw data")

    # Create features
    df_features = prepare_features(df_raw)
    logger.info(f"Created {len(df_features.columns)} features")

    # Save processed data
    output_file = OUTPUT_PATH / 'sales_features.parquet'
    df_features.to_parquet(output_file, index=False)
    logger.info(f"Saved processed data to {output_file}")

    print("\n" + "=" * 60)
    print("DATA PREPARATION SUMMARY")
    print("=" * 60)
    print(f"Total records: {len(df_features)}")
    print(f"Items: {df_features['item_id'].nunique()}")
    print(f"Stores: {df_features['store_id'].nunique()}")
    print(f"Prediction horizon: 28 days")
    print(f"Training period: Days 0-1189")
    print(f"Validation period: Days 1190-1240")
    print(f"Testing period: Days 1241-1912")

    return df_features


if __name__ == "__main__":
    run_pipeline()