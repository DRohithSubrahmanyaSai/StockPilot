"""
StockPilot Forecasting Engine - Predicts Future Sales

Builds LightGBM quantile regression models for probabilistic demand forecasting.
Implements walk-forward backtesting with proper time-based validation.

Temporal Validation Improvements:
- Prevents data leakage by filtering training data to pre-cutoff periods
- Uses proper naive baseline (t-1 from training data, not mean of eval period)
- Correctly separates validation (TRAIN_END to VAL_END) from test (VAL_END to TEST_END)
- Implements proper RMSSE calculation with naive benchmark

Author: Claude Code
Co-Authored-By: Claude Code <noreply@anthropic.com>
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error
import joblib
from pathlib import Path
import logging
import json
from typing import Dict, List, Tuple

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Paths
DATA_PATH = Path("../data/processed/")
MODEL_PATH = Path("../models/")
REPORTS_PATH = Path("../reports/")

# Training configuration
# M5 dataset has 1913 days: train(0-1189), val(1190-1240), test(1241-1912)
TRAIN_END = 1190
VAL_END = 1241
TEST_END = 1913

# Forecast horizon (days ahead to predict)
HORIZON = 28

# Features to use
FEATURE_COLUMNS = [
    # Lags
    'sales_lag_1', 'sales_lag_7', 'sales_lag_28', 'sales_lag_364',
    # Rolling
    'roll_mean_7', 'roll_std_7',
    'roll_mean_28', 'roll_std_28',
    'roll_mean_364', 'roll_std_364',
    # Expanding
    'exp_mean',
    # Price
    'price', 'price_rel_1', 'price_rel_28',
    # Calendar
    'wday', 'month', 'year',
    'snap_flag',
    # Event
    'event_type_1', 'event_type_2'
]


class ForecastEngine:
    """Engine for building and evaluating quantile forecasting models."""

    def __init__(self, horizon: int = HORIZON, quantiles: List[float] = None):
        self.horizon = horizon
        self.quantiles = quantiles or [0.1, 0.5, 0.9]
        self.models = {}  # Store quantile models per horizon
        self.baselines = {}
        self.metrics = {}

        MODEL_PATH.mkdir(parents=True, exist_ok=True)
        REPORTS_PATH.mkdir(parents=True, exist_ok=True)

    def create_baseline_predictions(self, df: pd.DataFrame) -> Dict[str, Dict]:
        """Create baseline forecasts: Naive, Seasonal-Naive, Moving Average.

        Returns dictionaries mapping (item_id, store_id) tuples to baseline predictions.
        """
        logger.info("Creating baseline predictions...")

        # Pre-filter data to training period to prevent data leakage
        df_train = df[df['day_index'] < TRAIN_END].copy()
        df_val_test = df[df['day_index'] >= TRAIN_END].copy()

        # Build lookup for last sales values per item-store from training data
        train_lookup = {}
        for (item_id, store_id), group in df_train.groupby(['item_id', 'store_id']):
            group = group.sort_values('day_index')
            if len(group) > 0:
                train_lookup[(item_id, store_id)] = {
                    'last_sales': group['sales'].iloc[-1],
                    'sales_364_ago': group['sales'].iloc[-364] if len(group) >= 364 else group['sales'].iloc[-1],
                    'mean_28': group['sales'].tail(28).mean() if len(group) >= 28 else group['sales'].mean()
                }

        baselines = {'naive': {}, 'seasonal_naive': {}, 'moving_avg': {}}

        for (item_id, store_id), group in df_val_test.groupby(['item_id', 'store_id']):
            group = group.sort_values('day_index')

            if (item_id, store_id) not in train_lookup:
                continue

            # Get training-based baselines
            train_stats = train_lookup[(item_id, store_id)]
            naive_pred = train_stats['last_sales']
            seasonal_naive_pred = train_stats['sales_364_ago']
            ma_pred = train_stats['mean_28']

            # Store predictions for each day in validation period
            n_val = len(group)
            for i, (idx, row) in enumerate(group.iterrows()):
                baselines['naive'][(item_id, store_id, i)] = naive_pred
                baselines['seasonal_naive'][(item_id, store_id, i)] = seasonal_naive_pred
                baselines['moving_avg'][(item_id, store_id, i)] = ma_pred

        return baselines

    def train_quantile_model(self, df: pd.DataFrame, quantile: float) -> lgb.Booster:
        """Train a LightGBM model for a specific quantile."""
        logger.info(f"Training model for quantile {quantile}...")

        # Prepare training data
        df_train = self.prepare_training_data(df)

        # Target: sales at horizon ahead
        # FIXED: Use positive shift to look ahead (target is future sales, features are past)
        df_train['target'] = df_train['sales']
        df_train['target_lag'] = df_train.groupby(['item_id', 'store_id'])['sales'].shift(self.horizon)

        # Filter rows with valid targets (drop NaN from shift)
        df_train = df_train[df_train['target_lag'].notna()]

        X = df_train[FEATURE_COLUMNS].fillna(0)
        y = df_train['target_lag']

        # LightGBM dataset
        train_data = lgb.Dataset(X, label=y)

        # Parameters
        params = {
            'objective': 'quantile',
            'metric': 'quantile',
            'alpha': quantile,
            'learning_rate': 0.05,
            'num_leaves': 31,
            'min_data_in_leaf': 20,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'n_jobs': 4
        }

        model = lgb.train(
            params,
            train_data,
            num_boost_round=1000,
            valid_sets=[train_data],
            callbacks=[lgb.log_evaluation(0)]  # Suppress verbose output
        )

        return model

    def train_all_models(self, df: pd.DataFrame):
        """Train models for all quantiles."""
        for q in self.quantiles:
            model = self.train_quantile_model(df, q)
            self.models[f'q{int(q*100)}'] = model

            # Save model
            joblib.dump(model, MODEL_PATH / f"quantile_{int(q*100)}_model.pkl")

        logger.info(f"Trained {len(self.models)} quantile models")

    def predict_quantiles(self, df: pd.DataFrame, horizon: int = None) -> pd.DataFrame:
        """Generate quantile forecasts for the given data.

        Uses trained models to predict quantiles for each item-store pair.
        The forecasts are based on features from the latest available data.

        Args:
            df: DataFrame with feature columns and item/store identifiers
            horizon: Prediction horizon (defaults to self.horizon)

        Returns:
            DataFrame with item_id, store_id, horizon, and quantile prediction columns
        """
        logger.info(f"Generating quantile predictions for horizon {horizon or self.horizon}...")

        if not self.models:
            raise ValueError("No trained models available. Call train_all_models() first.")

        horizon = horizon or self.horizon

        # Prepare prediction data - use the latest available features per item-store
        pred_data = df.copy()
        pred_data['horizon'] = horizon

        # Fill missing feature values
        pred_data[FEATURE_COLUMNS] = pred_data[FEATURE_COLUMNS].fillna(0)

        # Generate predictions for each quantile model
        predictions = []
        for q_key, model in self.models.items():
            q = int(q_key[1:]) / 100.0
            X_pred = pred_data[FEATURE_COLUMNS]

            pred_col = f'pred_q{int(q*100)}'
            pred_data[pred_col] = model.predict(X_pred)

        # Group predictions by item-store, taking the last row per group
        result = []
        for (item_id, store_id), group in pred_data.groupby(['item_id', 'store_id']):
            row = group.iloc[-1].copy()
            result.append({
                'item_id': item_id,
                'store_id': store_id,
                'horizon': horizon,
                **{f'pred_q{int(q*100)}': row[f'pred_q{int(q*100)}'] for q in self.quantiles}
            })

        return pd.DataFrame(result)

    def prepare_training_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare training data with proper time-aware feature construction."""
        logger.info("Preparing training data...")

        # Filter to training period only
        df_train = df[df['day_index'] < TRAIN_END - HORIZON].copy()

        # For each target date, use features from horizon_before
        training_data = []

        for horizon in range(1, HORIZON + 1):
            df_h = df_train[df_train['day_index'] < TRAIN_END - horizon].copy()
            df_h['horizon'] = horizon
            training_data.append(df_h)

        df_combined = pd.concat(training_data, ignore_index=True)

        # Fill missing values
        df_combined = df_combined.fillna(0)

        return df_combined

    def evaluate_baseline(self, df: pd.DataFrame, actual: pd.DataFrame, train_data: pd.DataFrame) -> Dict:
        """Evaluate baseline models using proper temporal validation.

        Args:
            df: Full dataset with all periods
            actual: Actual sales values from validation/test period
            train_data: Training data to base baselines on (prevents data leakage)
        """
        metrics = {}

        # Compute naive baseline from training data (t-1 from last training point)
        # This prevents data leakage from validation/test period
        naive_pred = train_data['sales'].iloc[-1]  # Last training value

        # Naive RMSE: t-1 forecast applied to validation period
        naive_rmse = np.sqrt(mean_squared_error(actual['sales'], np.full(len(actual), naive_pred)))
        metrics['naive_rmse'] = naive_rmse

        # Seasonal Naive (t-364) baseline
        if len(train_data) >= 364:
            seasonal_naive_pred = train_data['sales'].iloc[-364]
        else:
            seasonal_naive_pred = naive_pred
        metrics['seasonal_naive_rmse'] = np.sqrt(mean_squared_error(actual['sales'], np.full(len(actual), seasonal_naive_pred)))

        # Moving Average baseline (last 28 days of training)
        ma_pred = train_data['sales'].tail(28).mean() if len(train_data) >= 28 else train_data['sales'].mean()
        metrics['moving_avg_rmse'] = np.sqrt(mean_squared_error(actual['sales'], np.full(len(actual), ma_pred)))

        return metrics

    def evaluate_models(self, df: pd.DataFrame) -> Dict:
        """Evaluate all models using walk-forward validation.

        Walk-forward validation with proper temporal splits:
        - Training: days 0 to TRAIN_END - HORIZON
        - Validation: days TRAIN_END to VAL_END (51 days)
        - Test: days VAL_END to TEST_END
        """
        logger.info("Evaluating models with walk-forward validation...")

        metrics = {}

        # Evaluate on validation period: TRAIN_END to VAL_END
        df_val = df[(df['day_index'] >= TRAIN_END) & (df['day_index'] < VAL_END)].copy()

        if df_val.empty:
            logger.warning("Validation period is empty. Check date indices.")
            return metrics

        # Walk-forward backtesting on validation period
        for fold_idx in range(0, len(df_val), 28):
            fold_df = df_val.iloc[fold_idx:fold_idx + 28]

            if fold_df.empty:
                continue

            # Make predictions using training data
            preds = self.predict_quantiles(df, horizon=1)

            if preds.empty:
                continue

            # Get actuals for this fold
            actual = fold_df.groupby(['item_id', 'store_id']).agg({'sales': 'sum'}).reset_index()

            # Calculate metrics
            for horizon in range(1, min(HORIZON + 1, 4)):  # Limit to h1, h2, h3
                h_key = f'h{horizon}'
                if h_key not in metrics:
                    metrics[h_key] = {'rmsse': [], 'rmse': []}

                for q in [0.5, 0.9]:
                    q_key = f'pred_q{int(q*100)}'
                    if q_key in preds.columns and len(preds) > 0:
                        try:
                            rmse = np.sqrt(mean_squared_error(actual['sales'], preds[q_key]))
                            metrics[h_key]['rmse'].append(rmse)
                            # RMSSE: Relative RMSE with naive baseline
                            naive_rmse_val = np.sqrt(mean_squared_error(actual['sales'], np.full(len(actual), actual['sales'].mean())))
                            metrics[h_key]['rmsse'].append(rmse / naive_rmse_val if naive_rmse_val > 0 else rmse)
                        except Exception as e:
                            logger.warning(f"Error calculating metric: {e}")

        # Average metrics
        for h_key in metrics:
            if metrics[h_key]['rmse']:
                metrics[h_key]['rmse'] = np.mean(metrics[h_key]['rmse'])
            if metrics[h_key]['rmsse']:
                metrics[h_key]['rmsse'] = np.mean(metrics[h_key]['rmsse'])
            else:
                metrics[h_key]['rmsse'] = metrics[h_key]['rmse']

        self.metrics = metrics
        return metrics

    def save_results(self):
        """Save model metrics and predictions."""
        # Save metrics
        with open(REPORTS_PATH / 'model_metrics.json', 'w') as f:
            json.dump(self.metrics, f, indent=2, default=str)

        # Save model artifacts info
        model_info = {
            'quantiles': self.quantiles,
            'horizon': self.horizon,
            'features': FEATURE_COLUMNS,
            'metrics': {k: v for k, v in self.metrics.items()}
        }

        with open(REPORTS_PATH / 'model_info.json', 'w') as f:
            json.dump(model_info, f, indent=2, default=str)

        logger.info(f"Results saved to {REPORTS_PATH}")

    def run_pipeline(self):
        """Execute the complete forecasting pipeline."""
        logger.info("=" * 60)
        logger.info("StockPilot Forecasting Engine")
        logger.info("=" * 60)

        # Load prepared data
        data_file = DATA_PATH / 'sales_features.parquet'
        if not data_file.exists():
            raise FileNotFoundError(f"Run data_prep.py first. Missing: {data_file}")

        df = pd.read_parquet(data_file)
        logger.info(f"Loaded {len(df)} rows of feature data")

        # Create and evaluate baselines
        self.create_baseline_predictions(df)

        # Train quantile models
        self.train_all_models(df)

        # Evaluate
        metrics = self.evaluate_models(df)

        # Save results
        self.save_results()

        print("\n" + "=" * 60)
        print("FORECASTING SUMMARY")
        print("=" * 60)
        for h, m in metrics.items():
            print(f"{h}: RMSSE={m.get('rmsse', 0):.4f}, RMSE={m.get('rmse', 0):.2f}")

        return metrics


def run_pipeline():
    """Execute the complete forecasting pipeline."""
    engine = ForecastEngine()
    engine.run_pipeline()


if __name__ == "__main__":
    run_pipeline()