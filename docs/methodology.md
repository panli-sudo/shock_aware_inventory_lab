# Methodology

## 1. Research question

This prototype evaluates whether a lightweight shock-aware forecasting and replenishment approach can improve inventory outcomes under volatile demand compared with a classical moving-average order-up-to policy.

The study is intentionally narrow. It does not attempt to optimize an entire supply chain. It focuses on one measurable problem: daily replenishment decisions for SKU-location pairs when demand includes seasonality, promotions, and temporary shock windows.

## 2. Data design

The repository uses synthetic data so that the experiment is reproducible and can run on a normal laptop. The synthetic data is not random noise only. It is generated from interpretable components:

- SKU-level base demand.
- Location-level demand multipliers.
- Weekly and annual seasonality.
- Promotion uplift.
- Temporary market-wide shock windows.
- Regional disruption flags.
- Lead-time variation.
- Stochastic demand noise.

Each row represents one SKU-location-day observation with observed demand and operational context.

## 3. Baseline method

The baseline represents a common lightweight operational approach:

1. Forecast demand using a rolling moving average.
2. Set an order-up-to target based on forecast demand over lead time.
3. Add a simple safety-stock term from recent rolling demand variability.

This baseline is transparent and computationally cheap, but it can underreact when shocks change demand conditions quickly.

## 4. Improved method

The improved method has two linked components.

### Shock-aware demand model

A random forest regressor predicts daily demand using:

- Calendar features.
- Promotion indicator.
- Current market shock and regional disruption indicators.
- SKU and location identifiers encoded as numeric categories.
- Lagged demand.
- Rolling demand statistics.
- Recent shock exposure.

Random forests are used because they are lightweight, nonlinear, robust on tabular data, and easy to run without deep-learning infrastructure.

### Scenario-adjusted replenishment

The improved order policy uses the demand forecast but adjusts safety stock according to shock risk. When current or recent shock indicators are high, the policy uses a larger residual uncertainty term. This creates a transparent link between predictive uncertainty and inventory decisions.

## 5. Evaluation metrics

The experiment reports both prediction and operational metrics.

Forecast metrics:

- Mean absolute error.
- Root mean squared error.
- Mean absolute percentage error.
- Forecast bias.

Inventory metrics:

- Service level.
- Stockout rate.
- Average ending inventory.
- Lost-sales units.
- Holding cost.
- Stockout cost.
- Ordering cost.
- Total cost.

This dual evaluation matters because a better forecast does not automatically imply a better inventory decision. The prototype therefore evaluates the full forecast-to-replenishment pipeline.

## 6. Reproducibility

The experiment uses a fixed random seed and stores all outputs under `outputs/`. The default configuration is small enough to run in a few minutes on a typical laptop.

## 7. Interpretation

A useful result is not simply that one model has lower forecast error. The stronger result is when improved demand estimation also reduces stockouts or total cost without creating excessive inventory. This reflects the practical link between forecasting research and supply-chain decision support.
