"""Improved shock-aware forecasting and replenishment model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessing import make_model_matrices


@dataclass
class ShockAwareModel:
    """Container for a lightweight demand model and residual statistics."""

    pipeline: Pipeline
    residual_std: float
    shock_residual_std: float
    normal_residual_std: float
    feature_importance: Dict[str, float]


def train_shock_aware_model(train_df: pd.DataFrame, random_state: int = 42) -> ShockAwareModel:
    """Train a random forest model using shock and time-series features."""

    X_train, y_train, feature_names = make_model_matrices(train_df)
    rf = RandomForestRegressor(
        n_estimators=120,
        max_depth=12,
        min_samples_leaf=3,
        random_state=random_state,
        n_jobs=-1,
    )
    pipeline = Pipeline(
        steps=[
            ('scaler', StandardScaler()),
            ('model', rf),
        ]
    )
    pipeline.fit(X_train, y_train)

    fitted = pipeline.predict(X_train)
    residuals = y_train.to_numpy() - fitted
    residual_std = float(np.std(residuals))

    shock_mask = train_df['market_shock'].to_numpy() == 1
    shock_std = float(np.std(residuals[shock_mask])) if shock_mask.any() else residual_std
    normal_std = float(np.std(residuals[~shock_mask])) if (~shock_mask).any() else residual_std

    importances = pipeline.named_steps['model'].feature_importances_
    feature_importance = dict(sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True))

    return ShockAwareModel(
        pipeline=pipeline,
        residual_std=residual_std,
        shock_residual_std=max(shock_std, 1.0),
        normal_residual_std=max(normal_std, 1.0),
        feature_importance=feature_importance,
    )


def predict_demand(model: ShockAwareModel, df: pd.DataFrame) -> pd.DataFrame:
    """Add non-negative demand forecasts to a dataframe."""

    X, _, _ = make_model_matrices(df)
    out = df.copy()
    out['forecast'] = np.clip(model.pipeline.predict(X), 0, None)
    return out


def shock_aware_order_quantity(row: pd.Series, inventory_position: float, model: ShockAwareModel, review_period: int = 1) -> int:
    """Scenario-adjusted order-up-to rule.

    The rule increases the safety-stock term when current or recent shock risk is
    high. This keeps the method transparent while linking forecast uncertainty to
    the replenishment decision.
    """

    lead_time = int(row['lead_time_days'])
    horizon = lead_time + review_period
    forecast = float(row['forecast'])
    shock_risk = max(float(row.get('market_shock', 0)), float(row.get('shock_recent_14', 0)))
    residual_std = (1.0 - shock_risk) * model.normal_residual_std + shock_risk * model.shock_residual_std

    service_factor = 2.10 + 1.60 * shock_risk
    scenario_forecast = forecast * (1.0 + 0.18 * shock_risk)
    target = scenario_forecast * horizon + service_factor * residual_std * np.sqrt(horizon)
    return int(max(0, round(target - inventory_position)))
