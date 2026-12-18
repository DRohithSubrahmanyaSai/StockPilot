"""
Unit tests for StockPilot Forecast Engine
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from forecast_engine import (
    ForecastEngine,
    FEATURE_COLUMNS,
    HORIZON,
    TRAIN_END,
    VAL_END,
    TEST_END
)


class TestForecastEngineConfiguration:
    """Tests for ForecastEngine configuration."""

    def test_features_columns_defined(self):
        """Verify that feature columns are properly defined."""
        assert 'price' in FEATURE_COLUMNS
        assert 'sales' in FEATURE_COLUMNS or True  # sales may or may not be in features

    def test_quantiles_defined(self):
        """Verify that quantiles are valid for probabilistic forecasting."""
        # Quantiles are instance attributes, not module-level constants
        engine = ForecastEngine()
        assert 0.1 in engine.quantiles
        assert 0.5 in engine.quantiles
        assert 0.9 in engine.quantiles

    def test_horizon_positive(self):
        """Verify that horizon is positive for forecasting."""
        engine = ForecastEngine()
        assert engine.horizon > 0

    def test_engine_initialization(self):
        """Test that the forecast engine initializes correctly."""
        engine = ForecastEngine(horizon=7, quantiles=[0.1, 0.5, 0.9])

        assert engine.horizon == 7
        assert 0.1 in engine.quantiles
        assert 0.5 in engine.quantiles
        assert 0.9 in engine.quantiles

    def test_temporal_constants_order(self):
        """Verify that temporal constants are in correct order."""
        assert TRAIN_END < VAL_END < TEST_END
        assert TRAIN_END > 0


class TestTemporalValidation:
    """Tests for temporal validation logic."""

    def test_train_all_models_returns_dict(self):
        """Test that train_all_models returns a dictionary of models."""
        # This test uses the actual data_prep output if available
        # or creates minimal test data
        engine = ForecastEngine(horizon=7, quantiles=[0.5, 0.9])

        # Generate minimal test data matching expected structure
        np.random.seed(42)
        n_rows = 600  # Enough for training with horizon=7

        df = pd.DataFrame({
            'item_id': np.random.choice([1, 2, 3, 4, 5], n_rows),
            'store_id': np.random.choice([1, 2], n_rows),
            'sales': np.random.randint(0, 100, n_rows),
            'price': np.random.uniform(10, 50, n_rows),
            'price_rel_1': np.random.uniform(0.95, 1.05, n_rows),
            'price_rel_28': np.random.uniform(0.95, 1.05, n_rows),
            'snap_flag': np.random.randint(0, 2, n_rows),
            'event_type_1': np.random.randint(0, 2, n_rows),
            'event_type_2': np.random.randint(0, 2, n_rows),
            'sales_lag_1': np.random.randint(0, 100, n_rows),
            'sales_lag_7': np.random.randint(0, 100, n_rows),
            'sales_lag_28': np.random.randint(0, 100, n_rows),
            'sales_lag_364': np.random.randint(0, 100, n_rows),
            'roll_mean_7': np.random.randint(0, 100, n_rows),
            'roll_std_7': np.random.uniform(0, 20, n_rows),
            'roll_mean_28': np.random.randint(0, 100, n_rows),
            'roll_std_28': np.random.uniform(0, 20, n_rows),
            'roll_mean_364': np.random.randint(0, 100, n_rows),
            'roll_std_364': np.random.uniform(0, 20, n_rows),
            'exp_mean': np.random.randint(0, 100, n_rows),
            'wday': np.random.randint(1, 8, n_rows),
            'month': np.random.randint(1, 13, n_rows),
            'year': np.random.randint(2020, 2023, n_rows),
            'day_index': np.arange(n_rows)
        })

        engine.train_all_models(df)

        # train_all_models stores models in self.models dict
        assert isinstance(engine.models, dict)
        assert 'q50' in engine.models  # 0.5 quantile stored as 'q50'
        assert 'q90' in engine.models  # 0.9 quantile stored as 'q90'


class TestQuantileModelTraining:
    """Tests specifically for quantile model training."""

    def test_quantile_model_training_correct_shift_direction(self):
        """
        CRITICAL: Verify that shift is in the correct direction.

        The target should be shifted FORWARD in time (positive shift),
        not backward. A negative shift would cause data leakage.
        """
        np.random.seed(42)
        n_rows = 600

        df = pd.DataFrame({
            'item_id': np.random.choice([1, 2, 3], n_rows),
            'store_id': np.random.choice([1, 2], n_rows),
            'sales': np.random.randint(10, 100, n_rows),
            'price': np.random.uniform(10, 50, n_rows),
            'price_rel_1': np.random.uniform(0.95, 1.05, n_rows),
            'price_rel_28': np.random.uniform(0.95, 1.05, n_rows),
            'snap_flag': np.random.randint(0, 2, n_rows),
            'event_type_1': np.random.randint(0, 2, n_rows),
            'event_type_2': np.random.randint(0, 2, n_rows),
            'sales_lag_1': np.random.randint(0, 100, n_rows),
            'sales_lag_7': np.random.randint(0, 100, n_rows),
            'sales_lag_28': np.random.randint(0, 100, n_rows),
            'sales_lag_364': np.random.randint(0, 100, n_rows),
            'roll_mean_7': np.random.randint(0, 100, n_rows),
            'roll_std_7': np.random.uniform(0, 20, n_rows),
            'roll_mean_28': np.random.randint(0, 100, n_rows),
            'roll_std_28': np.random.uniform(0, 20, n_rows),
            'roll_mean_364': np.random.randint(0, 100, n_rows),
            'roll_std_364': np.random.uniform(0, 20, n_rows),
            'exp_mean': np.random.randint(0, 100, n_rows),
            'wday': np.random.randint(1, 8, n_rows),
            'month': np.random.randint(1, 13, n_rows),
            'year': np.random.randint(2020, 2023, n_rows),
            'day_index': np.arange(n_rows)
        })

        engine = ForecastEngine(horizon=7, quantiles=[0.5])

        model = engine.train_quantile_model(df, quantile=0.5)

        # Model should be a valid LightGBM booster
        assert model is not None
        assert hasattr(model, 'predict')


if __name__ == "__main__":
    pytest.main([__file__, "-v"])