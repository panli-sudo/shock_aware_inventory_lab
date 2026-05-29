# Limitations

This repository is a research prototype and has several important limitations.

## Synthetic data

The experiment uses synthetic data. The data generator includes structured demand drivers, but it cannot capture all details of real supply-chain operations, supplier behavior, consumer substitution, or enterprise data quality issues.

## Simplified inventory dynamics

The simulation uses a daily periodic-review replenishment setting. It does not include all real-world inventory constraints, such as supplier minimum order quantities, truckload capacity, warehouse labor constraints, shelf-space limits, substitution effects, backorders, or expiration.

## No multi-echelon network

The prototype evaluates SKU-location replenishment independently. It does not model distribution centers, upstream suppliers, transfer decisions, or network-wide allocation constraints.

## Simulated shock labels

Shock indicators are generated inside the synthetic data. In a real application, shock signals would need to be inferred from external data sources such as event feeds, weather data, supplier notices, port delays, market signals, or transaction anomalies.

## Lightweight model choice

The improved model uses a random forest rather than deep sequence modeling or reinforcement learning. This is intentional for laptop-scale reproducibility, but it limits the model's ability to learn long-horizon temporal dependencies or policy interactions.

## Cost assumptions

Holding costs, stockout penalties, and ordering costs are simplified scalar assumptions. Different cost structures may change which policy is preferred.

## Validation scope

The repository demonstrates a controlled experiment, not a validated operational system. Any real deployment would require domain-specific calibration, historical validation, monitoring, and stakeholder review.
