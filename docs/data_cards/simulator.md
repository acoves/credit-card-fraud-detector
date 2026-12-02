# Tollgate Synthetic Transaction Simulator

- **Source / citation:** Synthetic generator implemented in `src/tollgate/simulator/`, inspired by the customer/terminal framework of Le Borgne et al. (*Reproducible Machine Learning for Credit Card Fraud Detection: Practical Handbook*).
- **License / usage terms:** MIT (code in this repository); synthetic data generated deterministically on demand (`make simulate` / `uv run tollgate simulate`).
- **Rows, time span, fraud rate:** Default configuration (`configs/simulator.yaml`, `seed=42`, `config_hash=f81b1f5b693a`): **1,358,945 transactions** over **120 days** (`2026-01-05` to `2026-05-05` UTC); **23,262 frauds (1.7118%)** across **509** realized attack intervals (`17,400` `compromised_merchant`, `4,147` `card_testing`, `1,715` `compromised_card`).
- **Entity IDs available:** `card_id`, `customer_id`, `merchant_id`, `device_id` (for `ecommerce` channel only).
- **How labels were produced (and what they miss):**
  - Ground-truth fraud flags and scenario names are written separately to `truth.parquet`.
  - Delayed chargeback labels (`labels.parquet`) are generated exclusively for fraudulent transactions using a log-normal delay (`median=7.0` days, `sigma=0.8`) clipped to `[1, 30]` days (`dispute_window_days=30`, compressed from real ~120-day network windows for 120-day simulation experiments).
  - Legitimate transactions receive no label record; maturity is evaluated offline relative to `as_of` (`event_time + dispute_window <= as_of`).
- **Known leakage traps and how Tollgate handles them:**
  - *Label maturity bias:* treating uncharged recent transactions as legitimate biases training data toward false negatives. Tollgate filters training/calibration rows strictly by `label_time <= as_of` and `event_time + dispute_window <= as_of`.
  - *Simulator assumptions:* synthetic behaviors reflect encoded rules (diurnal curve, Spain geographic box, 3 attack scenarios). Feature utility is validated against point-in-time parity and delayed-feedback stress tests rather than assumed universally.
- **Split used (always temporal) and why:** Train days `[0, 70)`, calibration days `[70, 84)`, test days `[84, 120)` under `configs/training.yaml`. Random splits would leak card-level velocity and compromised-entity patterns across time.
- **Features disabled for this source:** None; all canonical fields and feature families (`FEATURES_FULL` and `FEATURES_LITE`) are supported.
