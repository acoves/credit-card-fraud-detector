# Datasets & Label-Maturity Discipline

Tollgate separates synthetic simulation data used for end-to-end streaming and delayed-label validation from external public benchmarks used to sanity-check modeling assumptions.

## Dataset Cards

- [Tollgate Synthetic Transaction Simulator](data_cards/simulator.md) — Default `seed=42`, `configs/simulator.yaml` (`1,358,945` transactions across `120` days, `23,262` frauds / `1.7118%`, `509` attack intervals across `compromised_merchant`, `compromised_card`, and `card_testing`).
- [ULB European Cardholders Credit Card Fraud](data_cards/ulb.md) — Public PCA benchmark used for M0 temporal baseline sanity checks (`src/tollgate/datasets/ulb.py`, `notebooks/00_ulb_baseline.ipynb`).
- [IEEE-CIS Fraud Detection](data_cards/ieee_cis.md) — External schema/leakage reference card for pseudo-user identity grouping and delayed-label propagation pitfalls (backlog `#22`).

## Strict Temporal & Maturity Rules

All offline feature builders, DuckDB dataset loaders, trainers, and experiment simulators enforce two non-negotiable invariants:

1. **Strict Point-in-Time Exclusivity (`< t`, Never `<= t`):** Rolling velocity aggregates (`60s` through `2592000s`) and entity histories at `event_time = t` exclude the transaction at `t` itself and exclude all future events, preserving parity with Redis Lua execution (`score_tx.lua`).
2. **Label Maturity Enforcement (`event_time + dispute_window_days <= as_of`):** Chargeback labels only arrive for fraud after a log-normal dispute lag (`median=7.0d`, `sigma=0.8`, clipped to `[1, 30]` days). Recent un-disputed transactions cannot be treated as safe negatives until their 30-day `dispute_window_days` expires, preventing systematic false-negative label corruption during weekly retraining (`src/tollgate/training/dataset.py`, `src/tollgate/experiments/feedback_loop.py`).
