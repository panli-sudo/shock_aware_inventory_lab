# Research Positioning

## Relation to the person's research or professional field

This project sits at the intersection of demand forecasting, inventory control, and supply-chain resilience. It reflects a technical research direction concerned with how machine-learning models can support operational decisions when supply chains face volatile demand, promotional effects, and disruption-driven shocks.

The prototype is aligned with work on joint forecasting and inventory management because it does not stop at prediction accuracy. It carries forecasts into replenishment decisions and evaluates whether the resulting policy improves service level, stockout rate, and inventory cost.

## Practical relevance of the problem

Organizations often make replenishment decisions under uncertainty. During demand shocks, a policy that performs well in stable periods may fail because recent average demand no longer represents near-future demand. Conversely, overreacting to shocks can create excessive inventory after the disruption fades.

This prototype addresses that practical tension by testing a transparent shock-aware approach. It uses event-style shock indicators, recent shock exposure, and residual uncertainty to adjust safety stock. The practical relevance lies in showing how predictive signals can be connected to operational decision rules rather than treated as a separate analytics output.

## Technical implementation ability demonstrated

The repository demonstrates implementation ability in several ways:

1. It defines a reproducible synthetic data generator with interpretable demand drivers.
2. It implements a baseline policy and an improved policy in separate modular files.
3. It connects forecasting outputs to an inventory simulation rather than evaluating prediction in isolation.
4. It reports both statistical and operational metrics.
5. It creates visual outputs for forecast comparison, inventory trajectories, and cost decomposition.
6. It includes documentation and tests so the project can be understood, executed, and extended.

## Scope discipline

The project is intentionally scoped as a research prototype rather than a broad commercial platform. It does not claim production deployment or real-world adoption. Its value is that it makes a specific research idea concrete: shock-aware demand modeling can be evaluated not only by forecast accuracy but also by downstream replenishment outcomes.

## Extension pathway

Natural extensions include multi-echelon inventory networks, perishability constraints, lead-time prediction, supplier reliability modeling, graph-based supply dependencies, and comparison against optimization or reinforcement-learning policies. These extensions would preserve the same research logic while increasing realism and methodological depth.
