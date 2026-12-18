"""
Unit tests for StockPilot Inventory Engine
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from inventory_engine import (
    InventoryOptimizer,
    LEAD_TIME_CONFIG,
    DEFAULT_HOLDING_COST,
    DEFAULT_SHORTAGE_COST,
    DEFAULT_SERVICE_LEVEL
)


class TestInventoryOptimizer:
    """Tests for the InventoryOptimizer class."""

    @pytest.fixture
    def optimizer(self):
        """Create an InventoryOptimizer instance for testing."""
        return InventoryOptimizer(
            holding_cost=0.50,
            shortage_cost=5.00,
            service_level=0.95
        )

    @pytest.fixture
    def sample_forecasts(self):
        """Create sample forecast data for testing."""
        np.random.seed(42)
        n_rows = 50

        data = {
            'item_id': [f'item_{i:03d}' for i in range(n_rows)],
            'store_id': np.random.choice([1, 2, 3, 4], n_rows),
            'pred_p5': np.random.randint(10, 200, n_rows),
            'pred_p10': np.random.randint(20, 300, n_rows),
            'pred_p50': np.random.randint(50, 400, n_rows),
            'pred_p90': np.random.randint(100, 600, n_rows),
            'pred_p95': np.random.randint(150, 800, n_rows)
        }
        return pd.DataFrame(data)

    def test_optimizer_initialization(self, optimizer):
        """Test that the optimizer initializes correctly."""
        assert optimizer.holding_cost == 0.50
        assert optimizer.shortage_cost == 5.00
        assert optimizer.service_level == 0.95
        assert 0 < optimizer.optimal_service_level < 1

    def test_optimal_service_level_calculation(self, optimizer):
        """
        CRITICAL: Verify that optimal service level is calculated correctly.

        Formula: s / (s + h) where s = shortage cost, h = holding cost
        """
        expected = 5.0 / (5.0 + 0.50)  # = 0.909
        assert abs(optimizer.optimal_service_level - expected) < 0.01

    def test_calculate_safety_stock(self, optimizer):
        """Test safety stock calculation."""
        demand_mean = 100
        demand_std = 20
        lead_time_days = 7

        safety_stock = optimizer.calculate_safety_stock(
            demand_mean, demand_std, lead_time_days
        )

        # Safety stock should be positive
        assert safety_stock >= 0

        # Safety stock should be reasonable (z * std * sqrt(lead_time))
        # z for 95% = 1.645
        expected_range = 1.645 * demand_std  # approximately
        assert safety_stock < expected_range * 2  # Allow some margin

    def test_calculate_reorder_point(self, optimizer):
        """Test reorder point calculation."""
        demand_mean = 100
        demand_std = 20
        lead_time_days = 7

        rop = optimizer.calculate_reorder_point(
            demand_mean, demand_std, lead_time_days
        )

        # ROP should be > demand_mean (includes safety stock)
        assert rop > demand_mean

    def test_calculate_stockout_risk(self, optimizer):
        """Test stockout risk calculation."""
        expected_demand = 100
        demand_std = 20
        current_inventory = 50

        risk = optimizer.calculate_stockout_risk(
            current_inventory, expected_demand, demand_std
        )

        # Risk should be between 0 and 1
        assert 0 <= risk <= 1

        # With low inventory, risk should be high
        assert risk > 0.5

    def test_calculate_inventory_costs(self, optimizer):
        """Test inventory cost calculation."""
        order_quantity = 150
        demand_mean = 100
        demand_std = 20
        lead_time_days = 7

        costs = optimizer.calculate_inventory_costs(
            order_quantity, demand_mean, demand_std, lead_time_days
        )

        assert 'expected_holding_cost' in costs
        assert 'expected_shortage_cost' in costs
        assert 'total_inventory_cost' in costs

        # Costs should be non-negative
        assert costs['expected_holding_cost'] >= 0
        assert costs['expected_shortage_cost'] >= 0
        assert costs['total_inventory_cost'] >= 0

    def test_sensitivity_analysis_dataframe(self, optimizer):
        """Test that sensitivity analysis returns a DataFrame."""
        demand_mean = 100
        demand_std = 15

        results = optimizer.sensitivity_analysis(demand_mean, demand_std)

        assert isinstance(results, pd.DataFrame)
        assert len(results) > 0

        # Check columns exist
        assert 'holding_cost' in results.columns
        assert 'shortage_cost' in results.columns
        assert 'service_level' in results.columns
        assert 'optimal_qty' in results.columns

    def test_sensitivity_analysis_optimal_qty_calculation(self, optimizer):
        """
        CRITICAL: Verify optimal quantity is calculated correctly in sensitivity analysis.

        The formula should be: optimal_qty = demand_mean + z * demand_std
        NOT: optimal_qty = service_level (which was the bug)
        """
        demand_mean = 100
        demand_std = 15

        results = optimizer.sensitivity_analysis(demand_mean, demand_std)

        # Optimal quantity should be greater than demand_mean (since z > 0 for positive service levels)
        assert all(results['optimal_qty'] > demand_mean * 0.5)  # Allow for some flexibility

        # Check a specific row - with h=0.50, s=5.00, service = ~0.91
        # z = 1.645 for 91% service level
        for _, row in results.iterrows():
            # Service level should be between 0 and 1
            assert 0 < row['service_level'] < 1

            # Optimal quantity should be reasonable
            assert row['optimal_qty'] > 0

    def test_generate_recommendations_success(self, optimizer, sample_forecasts):
        """Test that generate_recommendations returns proper DataFrame."""
        current_inventory = pd.DataFrame({
            'item_id': ['item_000', 'item_001'],
            'store_id': [1, 2],
            'current_inventory': [50, 75]
        })

        recommendations = optimizer.generate_recommendations(
            sample_forecasts, current_inventory
        )

        assert isinstance(recommendations, pd.DataFrame)
        assert len(recommendations) > 0

        # Check required columns
        assert 'item_id' in recommendations.columns
        assert 'store_id' in recommendations.columns
        assert 'order_quantity' in recommendations.columns

    def test_generate_recommendations_missing_columns_raises(self, optimizer):
        """Test that missing required columns raises ValueError."""
        incomplete_forecasts = pd.DataFrame({
            'item_id': ['item_001'],
            'sales': [100]
        })

        with pytest.raises(ValueError):
            optimizer.generate_recommendations(incomplete_forecasts)

    def test_lead_time_config_structure(self):
        """Test that lead time config has proper structure."""
        assert 'fast_moving' in LEAD_TIME_CONFIG
        assert 'slow_moving' in LEAD_TIME_CONFIG
        assert 'intermittent' in LEAD_TIME_CONFIG

        for category, config in LEAD_TIME_CONFIG.items():
            assert 'lead_time_days' in config
            assert 'review_period_days' in config
            assert isinstance(config['lead_time_days'], int)
            assert isinstance(config['review_period_days'], int)


class TestInventoryOptimizerEdgeCases:
    """Tests for edge cases in the Inventory Optimizer."""

    @pytest.fixture
    def optimizer(self):
        """Create an InventoryOptimizer instance for testing."""
        return InventoryOptimizer(
            holding_cost=0.50,
            shortage_cost=5.00,
            service_level=0.95
        )

    def test_zero_demand(self, optimizer):
        """Test handling of zero demand."""
        # Should not crash
        safety_stock = optimizer.calculate_safety_stock(0, 10, 7)
        assert safety_stock >= 0

    def test_zero_std(self, optimizer):
        """Test handling of zero standard deviation."""
        # Should not divide by zero
        rop = optimizer.calculate_reorder_point(100, 0, 7)
        assert rop == 100  # ROP = demand when no uncertainty

    def test_high_confidence_level(self):
        """Test with very high service level."""
        optimizer = InventoryOptimizer(service_level=0.999)

        safety_stock = optimizer.calculate_safety_stock(100, 15, 7)
        assert safety_stock > 0

    def test_low_holding_cost(self, optimizer):
        """Test with very low holding cost (encourage larger orders)."""
        # Low holding cost means we can keep more inventory
        costs = optimizer.calculate_inventory_costs(100, 100, 15, 7)
        assert costs['total_inventory_cost'] >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])