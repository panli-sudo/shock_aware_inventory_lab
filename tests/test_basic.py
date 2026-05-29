"""Basic tests for the research prototype."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import moving_average_forecast
from src.data_generator import GeneratorConfig, generate_synthetic_demand, train_test_split_by_date
from src.evaluation import forecast_metrics, simulate_inventory_policy
from src.model import predict_demand, shock_aware_order_quantity, train_shock_aware_model
from src.preprocessing import add_time_series_features, make_model_matrices


def test_data_generation_shape_and_columns():
    cfg = GeneratorConfig(n_skus=2, n_locations=2, n_days=60, seed=7)
    df = generate_synthetic_demand(cfg)
    assert len(df) == 2 * 2 * 60
    assert {'date', 'sku_id', 'location_id', 'demand', 'market_shock', 'lead_time_days'}.issubset(df.columns)
    assert df['demand'].min() >= 0


def test_feature_engineering_and_model_training():
    cfg = GeneratorConfig(n_skus=2, n_locations=2, n_days=90, seed=11)
    df = add_time_series_features(generate_synthetic_demand(cfg))
    train, test = train_test_split_by_date(df, train_fraction=0.7)
    X_train, y_train, features = make_model_matrices(train)
    assert X_train.shape[0] == y_train.shape[0]
    assert len(features) > 5

    model = train_shock_aware_model(train, random_state=11)
    pred = predict_demand(model, test)
    assert 'forecast' in pred.columns
    assert pred['forecast'].min() >= 0


def test_baseline_and_inventory_simulation_runs():
    cfg = GeneratorConfig(n_skus=1, n_locations=1, n_days=80, seed=13)
    df = add_time_series_features(generate_synthetic_demand(cfg))
    forecasted = moving_average_forecast(df, window=7)
    sim = simulate_inventory_policy(forecasted, lambda row, inventory_position: max(0, int(row['forecast'] - inventory_position)))
    assert not sim.empty
    assert {'ending_inventory', 'lost_sales', 'total_cost'}.issubset(sim.columns)
    assert sim['total_cost'].sum() >= 0


def test_forecast_metrics_have_expected_keys():
    cfg = GeneratorConfig(n_skus=1, n_locations=1, n_days=50, seed=17)
    df = moving_average_forecast(add_time_series_features(generate_synthetic_demand(cfg)), window=7)
    metrics = forecast_metrics(df)
    assert {'forecast_mae', 'forecast_rmse', 'forecast_mape', 'forecast_bias'}.issubset(metrics.keys())
