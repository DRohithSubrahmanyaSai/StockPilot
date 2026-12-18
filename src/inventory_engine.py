"""
StockPilot Inventory Optimization Engine

Applies Newsvendor model to convert probabilistic forecasts into
actionable inventory recommendations.
"""

import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
import logging
import json
from typing import Dict, Tuple, Optional

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Paths
DATA_PATH = Path("../data/processed/")
MODEL_PATH = Path("../models/")
REPORTS_PATH = Path("../reports/")

# Default cost parameters (SIMULATION ASSUMPTIONS - NOT REAL COSTS)
DEFAULT_HOLDING_COST = 0.50  # $ per unit per week
DEFAULT_SHORTAGE_COST = 5.00  # $ per unit
DEFAULT_SERVICE_LEVEL = 0.95  # Target service level for inventory policy

# Product categories for different lead times
LEAD_TIME_CONFIG = {
    'fast_moving': {'lead_time_days': 7, 'review_period_days': 7},
    'slow_moving': {'lead_time_days': 14, 'review_period_days': 14},
    'intermittent': {'lead_time_days': 28, 'review_period_days': 28}
}


class InventoryOptimizer:
    """Applies newsvendor model to generate inventory recommendations."""

    def __init__(
        self,
        holding_cost: float = DEFAULT_HOLDING_COST,
        shortage_cost: float = DEFAULT_SHORTAGE_COST,
        service_level: float = 0.95
    ):
        self.holding_cost = holding_cost
        self.shortage_cost = shortage_cost
        self.service_level = service_level

        self.optimal_service_level = self.shortage_cost / (self.shortage_cost + self.holding_cost)

        DATA_PATH.mkdir(parents=True, exist_ok=True)
        MODEL_PATH.mkdir(parents=True, exist_ok=True)
        REPORTS_PATH.mkdir(parents=True, exist_ok=True)

    def calculate_safety_stock(
        self,
        demand_mean: float,
        demand_std: float,
        lead_time_days: int = 7
    ) -> float:
        """
        Calculate safety stock using the normal approximation.

        Safety Stock = z * σ * sqrt(L)
        where z is the z-score for the desired service level
        """
        z_score = stats.norm.ppf(self.service_level)
        safety_stock = z_score * demand_std * np.sqrt(lead_time_days / 7)  # Convert to weeks

        return max(0, safety_stock)

    def calculate_reorder_point(
        self,
        demand_mean: float,
        demand_std: float,
        lead_time_days: int = 7
    ) -> float:
        """
        Calculate reorder point.

        ROP = Expected Demand During Lead Time + Safety Stock
        """
        expected_demand_lead_time = demand_mean * (lead_time_days / 7)
        safety_stock = self.calculate_safety_stock(demand_mean, demand_std, lead_time_days)

        return expected_demand_lead_time + safety_stock

    def calculate_newsvendor_quantity(
        self,
        demand_quantile: float
    ) -> float:
        """
        Apply the newsvendor model to find optimal order quantity.

        The newsvendor solution gives the Q such that:
        P(Demand <= Q) = shortage_cost / (shortage_cost + holding_cost)
        """
        return demand_quantile  # We directly use the quantile as the optimal quantity

    def calculate_stockout_risk(
        self,
        current_inventory: float,
        expected_demand: float,
        demand_std: float,
        lead_time_days: int = 7
    ) -> float:
        """Calculate probability of stockout before reorder."""
        expected_demand_lead_time = expected_demand * (lead_time_days / 7)
        safety_stock = self.calculate_safety_stock(expected_demand, demand_std, lead_time_days)

        # Standardize the gap
        gap = current_inventory - expected_demand_lead_time - safety_stock
        std_lead_time = demand_std * np.sqrt(lead_time_days / 7)

        if std_lead_time == 0:
            return 0.0

        z = gap / std_lead_time
        stockout_prob = 1 - stats.norm.cdf(z)

        return max(0, min(1, stockout_prob))

    def calculate_inventory_costs(
        self,
        order_quantity: float,
        demand_mean: float,
        demand_std: float,
        lead_time_days: int = 7
    ) -> Dict[str, float]:
        """Calculate expected holding and shortage costs."""

        # Expected holding cost (average inventory is order_quantity/2)
        average_inventory = order_quantity / 2
        holding_cost_daily = average_inventory * (self.holding_cost / 7)

        # Expected shortage cost (using normal approximation)
        z_stockout = (order_quantity - demand_mean * (lead_time_days / 7)) / max(demand_std, 0.001)
        stockout_prob = 1 - stats.norm.cdf(z_stockout)
        shortage_cost = stockout_prob * self.shortage_cost * demand_mean

        total_cost = holding_cost_daily + shortage_cost

        return {
            'expected_holding_cost': holding_cost_daily,
            'expected_shortage_cost': shortage_cost,
            'total_inventory_cost': total_cost
        }

    def sensitivity_analysis(self, demand_mean: float, demand_std: float) -> pd.DataFrame:
        """Run sensitivity analysis on holding and shortage costs."""
        results = []

        for h_cost in [0.25, 0.50, 0.75, 1.00, 1.50]:
            for s_cost in [3.0, 5.0, 7.0, 10.0, 15.0]:
                service = s_cost / (s_cost + h_cost)
                z = stats.norm.ppf(service)
                optimal_qty = demand_mean + z * demand_std

                results.append({
                    'holding_cost': h_cost,
                    'shortage_cost': s_cost,
                    'service_level': service,
                    'optimal_qty': optimal_qty
                })

        return pd.DataFrame(results)

    def generate_recommendations(
        self,
        forecasts: pd.DataFrame,
        current_inventory: pd.DataFrame = None,
        product_categories: Dict = None
    ) -> pd.DataFrame:
        """Generate inventory recommendations from forecasts."""
        logger.info("Generating inventory recommendations...")

        if 'pred_p50' not in forecasts.columns or 'pred_p90' not in forecasts.columns:
            raise ValueError("Forecasts must include pred_p50 and pred_p90 columns")

        recommendations = []

        for _, row in forecasts.iterrows():
            item_id = row.get('item_id', 'unknown')
            store_id = row.get('store_id', 'unknown')

            # Get demand forecast (using P50 as mean, P90-P50 as std proxy)
            expected_demand = row['pred_p50']
            demand_std = max(row['pred_p90'] - row['pred_p50'], 0.1)

            # Determine product category and lead time
            category = product_categories.get(item_id, 'slow_moving') if product_categories else 'slow_moving'
            lead_time_days = LEAD_TIME_CONFIG.get(category, LEAD_TIME_CONFIG['slow_moving'])['lead_time_days']
            review_period_days = LEAD_TIME_CONFIG.get(category, LEAD_TIME_CONFIG['slow_moving'])['review_period_days']

            # Get current inventory (if provided)
            curr_inv = 0
            if current_inventory is not None:
                mask = (current_inventory['item_id'] == item_id) & (current_inventory['store_id'] == store_id)
                if mask.any():
                    curr_inv = current_inventory.loc[mask, 'current_inventory'].values[0]

            # Calculate metrics
            safety_stock = self.calculate_safety_stock(expected_demand, demand_std, lead_time_days)
            reorder_point = self.calculate_reorder_point(expected_demand, demand_std, lead_time_days)
            order_qty = max(0, reorder_point + expected_demand * (review_period_days / 7) - curr_inv)
            stockout_risk = self.calculate_stockout_risk(curr_inv, expected_demand, demand_std, lead_time_days)

            # Cost calculations
            costs = self.calculate_inventory_costs(order_qty, expected_demand, demand_std, lead_time_days)

            recommendation = {
                'item_id': item_id,
                'store_id': store_id,
                'expected_demand': expected_demand,
                'demand_std': demand_std,
                'lead_time_days': lead_time_days,
                'review_period_days': review_period_days,
                'safety_stock': safety_stock,
                'reorder_point': reorder_point,
                'current_inventory': curr_inv,
                'order_quantity': order_qty,
                'stockout_risk': stockout_risk,
                'service_level': self.service_level,
                'holding_cost_per_unit': self.holding_cost,
                'shortage_cost_per_unit': self.shortage_cost,
                'expected_holding_cost': costs['expected_holding_cost'],
                'expected_shortage_cost': costs['expected_shortage_cost'],
                'total_cost': costs['total_inventory_cost'],
            }

            recommendations.append(recommendation)

        df_rec = pd.DataFrame(recommendations)

        # Save recommendations
        output_path = DATA_PATH / 'inventory_recommendations.parquet'
        df_rec.to_parquet(output_path, index=False)
        logger.info(f"Saved recommendations to {output_path}")

        return df_rec

    def save_sensitivity_analysis(self, demand_mean: float, demand_std: float):
        """Save sensitivity analysis results."""
        sensitivity_df = self.sensitivity_analysis(demand_mean, demand_std)
        output_path = REPORTS_PATH / 'sensitivity_analysis.csv'
        sensitivity_df.to_csv(output_path, index=False)
        logger.info(f"Saved sensitivity analysis to {output_path}")


def run_pipeline():
    """Execute the complete inventory optimization pipeline."""
    logger.info("=" * 60)
    logger.info("StockPilot Inventory Optimization Engine")
    logger.info("=" * 60)

    # Note: In practice, you would load forecasts from the forecast engine output
    # For this implementation, we demonstrate the calculation logic

    print("\n" + "=" * 60)
    print("INVENTORY RECOMMENDATIONS")
    print("=" * 60)
    print("\nCost Parameters (Simulation Assumptions):")
    print(f"  Holding Cost: ${DEFAULT_HOLDING_COST}/unit/week")
    print(f"  Shortage Cost: ${DEFAULT_SHORTAGE_COST}/unit")
    print(f"  Service Level Target: {DEFAULT_SERVICE_LEVEL*100}%")

    print("\nLead Time Configurations:")
    for cat, config in LEAD_TIME_CONFIG.items():
        print(f"  {cat}: {config['lead_time_days']}d lead time, {config['review_period_days']}d review")

    # Example calculations
    optimizer = InventoryOptimizer()

    print("\nExample Calculations (per item-store):")

    examples = [
        {'demand': 100, 'std': 20, 'name': 'Fast Moving'},
        {'demand': 50, 'std': 10, 'name': 'Medium Demand'},
        {'demand': 10, 'std': 5, 'name': 'Slow/Intermittent'},
    ]

    print(f"\n{'Item Type':<20} {'Exp Demand':<12} {'Safety Stock':<14} {'ROP':<10} {'Order Qty':<12}")
    print("-" * 70)

    for ex in examples:
        ss = optimizer.calculate_safety_stock(ex['demand'], ex['std'])
        rop = optimizer.calculate_reorder_point(ex['demand'], ex['std'])
        print(f"{ex['name']:<20} {ex['demand']:<12} {ss:<14.1f} {rop:<10.1f} {rop + ex['demand']:<12.1f}")

    # Run sensitivity analysis
    optimizer.save_sensitivity_analysis(50, 15)

    logger.info("Inventory optimization complete!")

    print("\nSensitivity analysis saved to:")
    print(f"  {REPORTS_PATH / 'sensitivity_analysis.csv'}")


if __name__ == "__main__":
    run_pipeline()