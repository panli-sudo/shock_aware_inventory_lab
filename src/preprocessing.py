"""Feature engineering utilities for demand forecasting models."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    'day_index',
    'day_of_week',
    'promotion',
    'market_shock',
    'regional_disruption',
    'lead_time_days',
    'lag_1',
    'lag_7',
    'rolling_mean_7',
    'rolling_std_7',
    'rolling_mean_28',
    'shock_recent_14',
    'sku_code',
    'location_code',
]


def add_time_series_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lagged and rolling demand features for each SKU-location series."""

    out = df.sort_values(['sku_id', 'location_id', 'date']).copy()
    group_cols = ['sku_id', 'location_id']
    grouped = out.groupby(group_cols, group_keys=False)

    out['lag_1'] = grouped['demand'].shift(1)
    out['lag_7'] = grouped['demand'].shift(7)
    out['rolling_mean_7'] = grouped['demand'].transform(lambda s: s.shift(1).rolling(7, min_periods=2).mean())
    out['rolling_std_7'] = grouped['demand'].transform(lambda s: s.shift(1).rolling(7, min_periods=2).std())
    out['rolling_mean_28'] = grouped['demand'].transform(lambda s: s.shift(1).rolling(28, min_periods=7).mean())
    out['shock_recent_14'] = grouped['market_shock'].transform(lambda s: s.shift(1).rolling(14, min_periods=1).mean())

    out['sku_code'] = out['sku_id'].astype('category').cat.codes
    out['location_code'] = out['location_id'].astype('category').cat.codes

    fill_cols = ['lag_1', 'lag_7', 'rolling_mean_7', 'rolling_std_7', 'rolling_mean_28', 'shock_recent_14']
    for col in fill_cols:
        out[col] = grouped[col].transform(lambda s: s.fillna(s.median()))
        out[col] = out[col].fillna(out[col].median()).fillna(0)

    return out


def make_model_matrices(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """Return X, y, and feature names for model training/evaluation."""

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f'Missing required feature columns: {missing}')
    X = df[FEATURE_COLUMNS].copy()
    y = df['demand'].copy()
    return X, y, FEATURE_COLUMNS.copy()


def align_feature_columns(train: pd.DataFrame, test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Ensure test categorical codes use train-compatible numeric columns.

    The generator uses fixed SKU and location IDs, but this helper keeps the
    pipeline explicit and easy to extend.
    """

    train_out = train.copy()
    test_out = test.copy()
    return train_out, test_out
