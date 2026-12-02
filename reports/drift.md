# Drift Monitoring & Time-to-Detect Report

- **Date (UTC):** 2026-12-02 17:41:16
- **Model Version:** `lgbm-20261202-155210`
- **Reference Window:** Days 14-49
- **Baseline Alert Rate:** 0.07% (2x threshold: 0.14%)
- **Config Hash:** `policy:df60f80a109b,rules:8dbfbcbae27d,training:f1cd800c73b4`
- **Hardware:** Windows AMD64, 16 logical CPUs
- **Command:** `uv run tollgate monitor drift --features data\features\features.parquet --sim data\sim --model-dir artifacts\models --out reports\drift.md`

## Time-to-Detect vs Attack Schedule (`attacks.parquet`)

| Scenario | Onset Day | First PSI > 0.25 Day | First Alert > 2x Day | Time-to-Detect (Days) | Time-to-Detect (Hours) | Trigger |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `card_testing` | 56 | — | 56 | 0 | 0.0 | `alert_rate>2x` |

## Top-10 Model Features Peak Daily PSI (Days 50-119)

| Feature (Gain Rank) | Mean PSI (Post-Ref) | Max PSI (Post-Ref) | Peak Day |
| --- | ---: | ---: | ---: |
| `mcc_code` | 0.0008 | 0.0026 | 94 |
| `card_count_2592000s` | 0.1072 | 0.1220 | 71 |
| `card_max_2592000s` | 0.0267 | 0.0629 | 117 |
| `amount_to_card_avg_30d` | 0.0018 | 0.0048 | 115 |
| `km_from_last_tx` | 0.0011 | 0.0027 | 115 |
| `is_new_merchant` | 0.0000 | 0.0000 | 50 |
| `seconds_since_last_tx` | 0.0012 | 0.0025 | 115 |
| `card_sum_2592000s` | 0.0365 | 0.0501 | 118 |
| `channel_code` | 0.0000 | 0.0000 | 50 |
| `card_max_86400s` | 0.0023 | 0.0063 | 55 |

## Calibration & Alert Drift Summary

- **Pre-drift mean 30d matured Brier (Days 14-49):** 0.00844
- **Post-reference mean 30d matured Brier (Days 50-89):** 0.01594
- **Peak Score PSI:** 0.0233 (Day 14)
- **Peak Alert Rate:** 0.94% (Day 91)

## Drift Timeline

![Drift Monitoring Timeline](drift_timeline.png)

## Drift Recovery & Challenger Promotion

See [drift_recovery.md](drift_recovery.md) for the full 5-gate challenger recovery evaluation on post-drift holdout Days 91-119 (`329,647` transactions):

- **Stage 1 (`post-drift-cold-v2`, blocked):** Cold retrain improved savings (`+17.85%`) and Brier (`-0.00647`), but was blocked by `disagreement_rate` (`34.12% > 5.0%`) and `alert_rate_capacity` (`1.957x > 1.25x`).
- **Stage 2 (`post-drift-warm-v2`, promoted):** 10-tree warm-start continuation passed all 5 strict promotion gates (`+8.67%` net savings lift to EUR `506,084.36`, `-0.00247` Brier delta, `3.35%` disagreement, `0.144 ms` single-row p99, `1.102x` alert capacity), promoted cleanly, and verified instant registry rollback to `pre-drift-v1`.
