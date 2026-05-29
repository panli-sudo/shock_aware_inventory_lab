"""Evaluation metrics and inventory simulation."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def forecast_metrics(df: pd.DataFrame, prediction_col: str = 'forecast') -> Dict[str, float]:
    """Compute standard demand forecast metrics."""

    y_true = df['demand'].to_numpy()
    y_pred = df[prediction_col].to_numpy()
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs(y_true - y_pred) / np.maximum(y_true, 1))
    bias = np.mean(y_pred - y_true)
    return {
        'forecast_mae': float(mae),
        'forecast_rmse': float(rmse),
        'forecast_mape': float(mape),
        'forecast_bias': float(bias),
    }


def simulate_inventory_policy(
    df: pd.DataFrame,
    order_policy: Callable,
    policy_context: Optional[object] = None,
    holding_cost: float = 0.06,
    stockout_penalty: float = 5.0,
    order_cost: float = 0.15,
) -> pd.DataFrame:
    """Simulate daily inventory dynamics for each SKU-location pair.

    Orders arrive after the row-specific lead time. Inventory position includes
    on-hand inventory plus outstanding pipeline inventory.
    """

    required = {'sku_id', 'location_id', 'date', 'demand', 'forecast', 'lead_time_days', 'initial_inventory'}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f'Missing required columns for simulation: {sorted(missing)}')

    records = []
    data = df.sort_values(['sku_id', 'location_id', 'date']).copy()

    for (sku, loc), group in data.groupby(['sku_id', 'location_id']):
        on_hand = float(group['initial_inventory'].iloc[0])
        pipeline = deque()

        for _, row in group.iterrows():
            today = row['date']

            arriving = 0.0
            remaining_pipeline = deque()
            for arrival_date, qty in pipeline:
                if arrival_date <= today:
                    arriving += qty
                else:
                    remaining_pipeline.append((arrival_date, qty))
            pipeline = remaining_pipeline
            on_hand += arriving

            inventory_position = on_hand + sum(qty for _, qty in pipeline)
            if policy_context is None:
                order_qty = order_policy(row, inventory_position)
            else:
                order_qty = order_policy(row, inventory_position, policy_context)

            if order_qty > 0:
                arrival_date = today + pd.Timedelta(days=int(row['lead_time_days']))
                pipeline.append((arrival_date, float(order_qty)))

            demand = float(row['demand'])
            fulfilled = min(on_hand, demand)
            lost_sales = max(0.0, demand - fulfilled)
            on_hand -= fulfilled

            holding = holding_cost * on_hand
            stockout = stockout_penalty * lost_sales
            ordering = order_cost * order_qty
            total = holding + stockout + ordering

            records.append(
                {
                    'date': today,
                    'sku_id': sku,
                    'location_id': loc,
                    'demand': demand,
                    'forecast': float(row['forecast']),
                    'order_qty': order_qty,
                    'arriving_qty': arriving,
                    'ending_inventory': on_hand,
                    'lost_sales': lost_sales,
                    'stockout': int(lost_sales > 0),
                    'holding_cost': holding,
                    'stockout_cost': stockout,
                    'order_cost': ordering,
                    'total_cost': total,
                    'market_shock': int(row.get('market_shock', 0)),
                }
            )

    return pd.DataFrame(records)


def inventory_metrics(sim_df: pd.DataFrame) -> Dict[str, float]:
    """Summarize operational outcomes from an inventory simulation."""

    total_demand = sim_df['demand'].sum()
    lost_sales = sim_df['lost_sales'].sum()
    service_level = 1.0 - lost_sales / max(total_demand, 1.0)
    return {
        'service_level': float(service_level),
        'stockout_rate': float(sim_df['stockout'].mean()),
        'avg_ending_inventory': float(sim_df['ending_inventory'].mean()),
        'lost_sales_units': float(lost_sales),
        'holding_cost': float(sim_df['holding_cost'].sum()),
        'stockout_cost': float(sim_df['stockout_cost'].sum()),
        'ordering_cost': float(sim_df['order_cost'].sum()),
        'total_cost': float(sim_df['total_cost'].sum()),
    }


def combined_metrics(method_name: str, forecast_df: pd.DataFrame, sim_df: pd.DataFrame) -> Dict[str, float | str]:
    """Merge forecast and inventory metrics into one record."""

    result: Dict[str, float | str] = {'method': method_name}
    result.update(forecast_metrics(forecast_df))
    result.update(inventory_metrics(sim_df))
    return result
