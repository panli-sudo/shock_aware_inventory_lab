# Shock-Aware Inventory Lab

## Project overview

Shock-Aware Inventory Lab is a lightweight Python research prototype for studying how demand shocks affect inventory replenishment decisions in disruption-prone supply chains. The repository creates a synthetic retail-distribution dataset with seasonality, promotions, lead-time variation, and temporary demand shocks, then compares two approaches:

1. **Baseline:** moving-average demand forecasting plus a classical order-up-to replenishment rule.
2. **Improved method:** a shock-aware machine-learning forecast with scenario-adjusted safety stock and replenishment decisions.

The goal is not to build a production inventory system. The goal is to provide a small, reproducible technical implementation that connects forecasting accuracy with operational inventory outcomes.

## Research problem

Can a lightweight shock-aware forecasting and replenishment policy reduce stockouts and total inventory cost compared with a classical moving-average order-up-to policy when demand is affected by promotions, seasonality, and temporary disruption shocks?

## Why the topic matters

Supply chains often face demand spikes, delayed replenishment, and changing customer behavior during disruptions. Many simple forecasting systems smooth away these short-term shocks, while many inventory policies assume that forecast errors are stable. This mismatch can lead to excessive stockouts during high-demand periods or excessive holding costs after shocks pass.

This prototype focuses on a narrow but practical question: whether explicitly modeling shock indicators and translating forecast uncertainty into safety stock can improve inventory decisions under volatile demand.

## Repository structure

```text
shock_aware_inventory_lab/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    __init__.py
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
  outputs/
    .gitkeep
```

## Installation

Create and activate a virtual environment, then install the dependencies.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the reproducible experiment from the repository root:

```bash
python experiments/run_experiment.py
```

This will:

1. Generate synthetic SKU-location daily demand data.
2. Train and evaluate a moving-average baseline.
3. Train and evaluate a shock-aware random forest forecasting model.
4. Simulate replenishment decisions for both methods.
5. Save metrics and visualizations to `outputs/`.

To run the basic tests:

```bash
pytest
```

## Methodology summary

The experiment simulates demand for multiple SKUs and locations over daily time periods. Demand is generated from structured components: trend, weekly seasonality, promotion effects, random noise, and temporary shock windows. Each policy is evaluated in two linked stages:

1. **Demand forecasting:** estimate future daily demand.
2. **Inventory simulation:** convert the forecast into replenishment orders under lead time, holding cost, stockout penalty, and order cost assumptions.

The baseline uses a rolling moving average forecast. The improved method uses engineered time, promotion, lag, rolling, and shock-risk features with a random forest regressor. The improved replenishment policy estimates residual uncertainty and increases safety stock during high-risk shock windows.

## Example output

After running the experiment, the console prints a compact metrics table similar to:

```text
method                         forecast_mae  forecast_rmse  service_level  stockout_rate  total_cost
baseline_moving_average        8.75          12.30          0.88           0.12           14820.5
shock_aware_random_forest      6.10          9.25           0.94           0.06           12440.8
```

Exact values may differ slightly because the data generator includes controlled random variation. The default seed is fixed for reproducibility.

Generated files include:

```text
outputs/metrics.csv
outputs/forecast_comparison.png
outputs/inventory_comparison.png
outputs/cost_breakdown.png
```

## Limitations

This is a research prototype using synthetic data. It does not represent a deployed commercial inventory system. The model does not include supplier contracts, capacity constraints, multi-echelon routing, perishability, or real ERP integration. The shock labels are simulated rather than learned from external event streams.

## Future work

Future extensions could add multi-echelon inventory flows, perishable inventory aging, supplier lead-time uncertainty, carbon-cost terms, graph-based supply dependency features, and benchmarking against mixed-integer optimization or reinforcement-learning policies.

## Disclaimer

This repository is a research prototype. It is designed for reproducible experimentation and technical demonstration, not for direct operational deployment without validation on real data and domain-specific constraints.
