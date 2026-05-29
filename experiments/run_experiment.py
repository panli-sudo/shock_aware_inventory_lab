"""Run the complete shock-aware inventory experiment.

Execute from the repository root:

    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import baseline_order_quantity, moving_average_forecast
from src.data_generator import GeneratorConfig, generate_synthetic_demand, train_test_split_by_date
from src.evaluation import combined_metrics, simulate_inventory_policy
from src.model import predict_demand, shock_aware_order_quantity, train_shock_aware_model
from src.preprocessing import add_time_series_features, align_feature_columns
from src.visualization import (
    plot_cost_breakdown,
    plot_forecast_comparison,
    plot_inventory_comparison,
    save_feature_importance,
)


def main() -> None:
    output_dir = ROOT / 'outputs'
    output_dir.mkdir(exist_ok=True)

    cfg = GeneratorConfig(n_skus=8, n_locations=4, n_days=420, seed=42)
    raw = generate_synthetic_demand(cfg)
    featured = add_time_series_features(raw)
    train, test = train_test_split_by_date(featured, train_fraction=0.70)
    train, test = align_feature_columns(train, test)

    # Baseline: moving average demand forecast + classical order-up-to policy.
    baseline_all = moving_average_forecast(pd.concat([train, test], ignore_index=True), window=14)
    baseline_test = baseline_all[baseline_all['date'].isin(test['date'])].copy()
    baseline_sim = simulate_inventory_policy(baseline_test, baseline_order_quantity)

    # Improved: shock-aware features + random forest forecast + scenario safety stock.
    model = train_shock_aware_model(train, random_state=42)
    improved_test = predict_demand(model, test)
    improved_sim = simulate_inventory_policy(improved_test, shock_aware_order_quantity, policy_context=model)

    metrics = pd.DataFrame(
        [
            combined_metrics('baseline_moving_average', baseline_test, baseline_sim),
            combined_metrics('shock_aware_random_forest', improved_test, improved_sim),
        ]
    )

    metrics.to_csv(output_dir / 'metrics.csv', index=False)
    baseline_sim.to_csv(output_dir / 'baseline_inventory_simulation.csv', index=False)
    improved_sim.to_csv(output_dir / 'shock_aware_inventory_simulation.csv', index=False)
    save_feature_importance(model.feature_importance, output_dir / 'feature_importance.csv')

    plot_forecast_comparison(baseline_test, improved_test, output_dir / 'forecast_comparison.png')
    plot_inventory_comparison(baseline_sim, improved_sim, output_dir / 'inventory_comparison.png')
    plot_cost_breakdown(metrics, output_dir / 'cost_breakdown.png')

    display_cols = [
        'method',
        'forecast_mae',
        'forecast_rmse',
        'forecast_mape',
        'service_level',
        'stockout_rate',
        'avg_ending_inventory',
        'lost_sales_units',
        'total_cost',
    ]
    print('\nShock-Aware Inventory Lab: experiment results')
    print(metrics[display_cols].round(4).to_string(index=False))
    print(f'\nSaved outputs to: {output_dir}')


if __name__ == '__main__':
    main()
