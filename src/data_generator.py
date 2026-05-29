"""Synthetic data generator for shock-aware demand and inventory experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GeneratorConfig:
    """Configuration for synthetic demand generation."""

    n_skus: int = 8
    n_locations: int = 4
    n_days: int = 420
    seed: int = 42
    shock_probability: float = 0.035
    min_shock_length: int = 5
    max_shock_length: int = 16


def _make_shock_calendar(n_days: int, rng: np.random.Generator, cfg: GeneratorConfig) -> np.ndarray:
    """Create temporary shock windows shared across the market."""

    shock = np.zeros(n_days, dtype=int)
    day = 0
    while day < n_days:
        if rng.random() < cfg.shock_probability:
            length = int(rng.integers(cfg.min_shock_length, cfg.max_shock_length + 1))
            shock[day : min(day + length, n_days)] = 1
            day += length
        else:
            day += 1
    return shock


def generate_synthetic_demand(cfg: GeneratorConfig = GeneratorConfig()) -> pd.DataFrame:
    """Generate a synthetic panel of SKU-location demand observations.

    The generator intentionally uses transparent structural components so the
    experiment is easy to audit: base demand, trend, day-of-week seasonality,
    promotion uplift, stochastic noise, and temporary demand shocks.
    """

    rng = np.random.default_rng(cfg.seed)
    dates = pd.date_range('2023-01-01', periods=cfg.n_days, freq='D')
    shock_calendar = _make_shock_calendar(cfg.n_days, rng, cfg)

    rows = []
    for sku in range(cfg.n_skus):
        sku_base = rng.uniform(25, 95)
        sku_trend = rng.uniform(-0.015, 0.045)
        sku_elasticity = rng.uniform(0.18, 0.55)
        sku_shock_sensitivity = rng.uniform(0.35, 1.10)

        for loc in range(cfg.n_locations):
            loc_multiplier = rng.uniform(0.70, 1.35)
            lead_time_base = int(rng.integers(2, 7))
            inventory_start = int(sku_base * loc_multiplier * rng.uniform(6, 10))

            for t, date in enumerate(dates):
                dow = date.dayofweek
                weekly = 1.0 + 0.18 * np.sin(2 * np.pi * dow / 7.0)
                annual = 1.0 + 0.10 * np.sin(2 * np.pi * t / 365.0)
                promotion = int(rng.random() < (0.08 + 0.04 * (dow in [4, 5])))
                regional_disruption = int(rng.random() < 0.025)
                lead_time = max(1, lead_time_base + regional_disruption + int(shock_calendar[t] == 1 and rng.random() < 0.45))

                latent_mean = sku_base * loc_multiplier * weekly * annual
                latent_mean *= 1.0 + sku_trend * (t / 30.0)
                latent_mean *= 1.0 + promotion * sku_elasticity
                latent_mean *= 1.0 + shock_calendar[t] * sku_shock_sensitivity

                noise = rng.normal(0, max(3.0, 0.13 * latent_mean))
                demand = max(0, int(round(latent_mean + noise)))

                rows.append(
                    {
                        'date': date,
                        'sku_id': f'SKU_{sku:02d}',
                        'location_id': f'LOC_{loc:02d}',
                        'day_index': t,
                        'day_of_week': dow,
                        'promotion': promotion,
                        'market_shock': int(shock_calendar[t]),
                        'regional_disruption': regional_disruption,
                        'lead_time_days': lead_time,
                        'initial_inventory': inventory_start,
                        'demand': demand,
                    }
                )

    df = pd.DataFrame(rows)
    df.sort_values(['sku_id', 'location_id', 'date'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def train_test_split_by_date(df: pd.DataFrame, train_fraction: float = 0.70) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split panel data by time so the evaluation mimics forecasting future demand."""

    unique_dates = np.array(sorted(df['date'].unique()))
    cutoff_idx = int(len(unique_dates) * train_fraction)
    cutoff_date = unique_dates[cutoff_idx]
    train = df[df['date'] < cutoff_date].copy()
    test = df[df['date'] >= cutoff_date].copy()
    return train, test
