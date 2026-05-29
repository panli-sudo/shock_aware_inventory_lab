"""Visualization helpers for experiment outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd


def plot_forecast_comparison(baseline_df: pd.DataFrame, improved_df: pd.DataFrame, output_path: Path) -> None:
    """Plot actual demand against baseline and improved forecasts for one series."""

    sample_key = baseline_df[['sku_id', 'location_id']].drop_duplicates().iloc[0]
    sku, loc = sample_key['sku_id'], sample_key['location_id']
    base = baseline_df[(baseline_df['sku_id'] == sku) & (baseline_df['location_id'] == loc)].copy()
    improved = improved_df[(improved_df['sku_id'] == sku) & (improved_df['location_id'] == loc)].copy()

    plt.figure(figsize=(10, 5))
    plt.plot(base['date'], base['demand'], label='Actual demand')
    plt.plot(base['date'], base['forecast'], label='Baseline forecast')
    plt.plot(improved['date'], improved['forecast'], label='Shock-aware forecast')
    shock_dates = base.loc[base['market_shock'] == 1, 'date']
    for d in shock_dates.iloc[:: max(1, len(shock_dates) // 12 or 1)]:
        plt.axvline(d, alpha=0.10)
    plt.title(f'Demand forecast comparison: {sku} / {loc}')
    plt.xlabel('Date')
    plt.ylabel('Units')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_inventory_comparison(baseline_sim: pd.DataFrame, improved_sim: pd.DataFrame, output_path: Path) -> None:
    """Plot ending inventory for one SKU-location under both policies."""

    sample_key = baseline_sim[['sku_id', 'location_id']].drop_duplicates().iloc[0]
    sku, loc = sample_key['sku_id'], sample_key['location_id']
    base = baseline_sim[(baseline_sim['sku_id'] == sku) & (baseline_sim['location_id'] == loc)].copy()
    improved = improved_sim[(improved_sim['sku_id'] == sku) & (improved_sim['location_id'] == loc)].copy()

    plt.figure(figsize=(10, 5))
    plt.plot(base['date'], base['ending_inventory'], label='Baseline ending inventory')
    plt.plot(improved['date'], improved['ending_inventory'], label='Shock-aware ending inventory')
    plt.title(f'Inventory comparison: {sku} / {loc}')
    plt.xlabel('Date')
    plt.ylabel('Units on hand')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_cost_breakdown(metrics_df: pd.DataFrame, output_path: Path) -> None:
    """Create a simple stacked cost comparison chart."""

    cost_cols = ['holding_cost', 'stockout_cost', 'ordering_cost']
    plot_df = metrics_df.set_index('method')[cost_cols]
    ax = plot_df.plot(kind='bar', stacked=True, figsize=(9, 5))
    ax.set_title('Inventory cost breakdown')
    ax.set_xlabel('Method')
    ax.set_ylabel('Cost units')
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_feature_importance(feature_importance: Dict[str, float], output_path: Path) -> None:
    """Save feature importance values as a CSV file."""

    pd.DataFrame(
        [{'feature': k, 'importance': v} for k, v in feature_importance.items()]
    ).to_csv(output_path, index=False)
