# Model Card — Tollgate Champion (`lgbm-20261202-155210`)

## Model Details

- **Model ID:** `lgbm-20261202-155210`
- **Artifacts:** Native LightGBM text boosters (`model.txt`, `lite_model.txt`) paired with zero-pickle piecewise-linear JSON `IsotonicCalibrator` mappings (`calibrator.json`, `lite_calibrator.json`) and metadata (`metadata.json`).
- **Training Pipeline:** `uv run tollgate train --config configs/training.yaml` (`seed=42`, `config_hash=f1cd800c73b4`).
- **Feature Sets:**
  - `lgbm_full`: 26 online/offline parity features (`FEATURES_FULL`: 15 card sliding-window aggregates over `60s`, `300s`, `3600s`, `86400s`, `2592000s`, `amount_to_card_avg_30d`, `is_new_merchant`, `seconds_since_last_tx`, `km_from_last_tx`, `speed_kmh_from_last_tx`, and 6 request-only features).
  - `lgbm_lite`: 6 request-only features (`FEATURES_LITE`: `amount`, `log_amount`, `hour_of_day`, `is_weekend`, `channel_code`, `mcc_code`) used when Redis is unavailable.

## Training, Calibration & Holdout Splits

Strict chronological splitting with 30-day label maturity enforcement:

| Split | Days | Rows | Frauds | Notes |
| --- | --- | ---: | ---: | --- |
| Train | 0–69 (matured at day 70) | 790,881 | 8,627 | Strictly matured chargebacks (`<= day 70`) and settled negatives (`event_time + 30d <= day 70`) |
| Calibration | 70–83 (matured at day 84) | 159,057 | 3,484 | Out-of-time isotonic calibration slice |
| Temporal Test | 84–119 (truth) | 409,007 | 11,151 | Holdout fraud rate `2.73%` (includes escalated `card_testing` and `compromised_merchant` regimes) |

## Evaluation Metrics (Temporal Holdout, `reports/evaluation.md`)

Evaluated under `configs/policy.yaml` (`chargeback_fee=20.0`, `margin_rate=0.03`, `churn_cost=10.0`, `abandonment_rate=0.05`, `fraud_pass_rate=0.10`, `liability_shift=0.80`, `ops_fee=5.0`) and `configs/rules.yaml`:

| Strategy | PR-AUC | ROC-AUC | Recall @ 0.5% alert | Brier | Realized Cost (EUR) | Net Savings vs Approve (EUR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `always_approve` | — | — | — | — | 882,494.68 | 0.00 |
| `rules_only` | — | — | — | — | 878,846.07 | 3,648.61 |
| `lr` | 0.2275 | 0.6467 | 0.1621 | 0.02237 | 243,399.35 | 639,095.33 |
| `rf` | 0.2906 | 0.6605 | 0.1834 | 0.02018 | 248,039.31 | 634,455.37 |
| `lgbm_lite` | 0.0873 | 0.5895 | 0.0747 | 0.02540 | 264,964.71 | 617,529.97 |
| `lgbm_full` | 0.2847 | 0.6394 | 0.1791 | 0.02063 | 240,359.51 | **642,135.17** |

## Limitations, Drift & Operational Guardrails

- **Concept Drift Sensitivity:** Because the `compromised_merchant` and `card_testing` scenarios intensify after day 56 and day 84, post-reference 30-day matured Brier degrades from `0.00844` (Days 14–49) to `0.01594` (Days 50–89) on a frozen model (`reports/drift.md`).
- **Low-Friction 3DS Challenge Rate:** Because 3DS challenges carry small expected cost (`abandonment_rate=0.05`) relative to chargeback fees, optimal 3-action thresholds trigger challenges across broad mid-low probabilities (~`78%` challenge rate vs `< 0.1%–0.9%` hard declines).
- **Mandatory Promotion Gates:** Any challenger model must clear all 5 gates in `configs/training.yaml` (`min_savings_lift_pct >= 1.0%`, `max_brier_degradation <= 0.002`, `max_disagreement_rate <= 0.05`, `max_inference_p99_ms <= 3.0 ms`, `max_alert_rate_multiplier <= 1.25x`) before promotion (`tollgate promote`). Instant fallback to the prior champion is supported via `tollgate rollback`.
