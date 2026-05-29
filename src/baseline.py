"""Baseline forecasting and inventory policy."""

from __future__ import annotations

import numpy as np
import pandas as pd


def moving_average_forecast(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """Create a rolling moving-average forecast for each SKU-location pair."""

    out = df.sort_values(['sku_id', 'location_id', 'date']).copy()
    group_cols = ['sku_id', 'location_id']
    out['forecast'] = out.groupby(group_cols)['demand'].transform(
        lambda s: s.shift(1).rolling(window=window, min_periods=3).mean()
    )
    fallback = out.groupby(group_cols)['demand'].transform('median')
    out['forecast'] = out['forecast'].fillna(fallback).fillna(out['demand'].median())
    out['forecast'] = out['forecast'].clip(lower=0)
    return out


def baseline_order_quantity(row: pd.Series, inventory_position: float, review_period: int = 1, safety_multiplier: float = 1.0) -> int:
    """Classical order-up-to policy using forecast times lead time plus safety stock."""

    lead_time = int(row['lead_time_days'])
    demand_forecast = float(row['forecast'])
    rolling_std = float(row.get('rolling_std_7', max(1.0, demand_forecast * 0.15)))
    target = demand_forecast * (lead_time + review_period) + safety_multiplier * rolling_std * np.sqrt(lead_time + review_period)
    return int(max(0, round(target - inventory_position)))
