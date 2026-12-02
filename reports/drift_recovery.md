# Drift Recovery & Challenger Promotion Report

- **Date (UTC):** 2026-12-02 18:04:26
- **Seed:** 42
- **Config Hash:** `policy:df60f80a109b,rules:8dbfbcbae27d,training:f1cd800c73b4`
- **Hardware:** Windows AMD64, 16 logical CPUs
- **Command:** `uv run python scripts/drift_recovery.py`

## Experiment Setup

- **Pre-drift Champion (`pre-drift-v1`):** Trained Days 0-41, calibrated Days 42-55
- **Stage 1 Cold-Start Challenger (`post-drift-cold-v2`):** Trained Days 0-76, calibrated Days 77-90
- **Stage 2 Warm-Start Challenger (`post-drift-warm-v2`):** 10 incremental LightGBM trees (`lr=0.01`) on Days 0-90 preserving champion calibration
- **Post-drift Holdout (Days 91-119):** 329,647 transactions

## Stage 1: Cold-Start Retrain Gate Evaluation (`post-drift-cold-v2`)

- **Verdict:** `BLOCKED`

| Gate | Status | Measured | Threshold | Detail |
| --- | --- | ---: | ---: | --- |
| `net_savings_lift` | **PASS** | 17.8491 | 1.0000 | lift=+17.85% (EUR 548,815.86 vs 465,693.74) |
| `brier_margin` | **PASS** | -0.0065 | 0.0020 | delta=-0.00647 (0.01955 vs 0.02602) |
| `disagreement_rate` | **FAIL** | 0.3412 | 0.0500 | disagreement=34.12% |
| `inference_p99_ms` | **PASS** | 0.2129 | 3.0000 | single_row_p99=0.213 ms |
| `alert_rate_capacity` | **FAIL** | 1.9573 | 1.2500 | multiplier=1.957x (63.64% vs 32.51%) |

## Stage 2: Bounded Warm-Start Gate Evaluation (`post-drift-warm-v2`)

- **Verdict:** `PASSED`

| Gate | Status | Measured | Threshold | Detail |
| --- | --- | ---: | ---: | --- |
| `net_savings_lift` | **PASS** | 8.6732 | 1.0000 | lift=+8.67% (EUR 506,084.36 vs 465,693.74) |
| `brier_margin` | **PASS** | -0.0025 | 0.0020 | delta=-0.00247 (0.02354 vs 0.02602) |
| `disagreement_rate` | **PASS** | 0.0335 | 0.0500 | disagreement=3.35% |
| `inference_p99_ms` | **PASS** | 0.1435 | 3.0000 | single_row_p99=0.144 ms |
| `alert_rate_capacity` | **PASS** | 1.1020 | 1.2500 | multiplier=1.102x (35.83% vs 32.51%) |

## Recovery Summary & Rollback Verification

- **Pre-drift Champion Net Savings (Days 91-119):** EUR 465,693.74
- **Promoted Challenger Net Savings (Days 91-119):** EUR 506,084.36 (+40,390.62 EUR, +8.67%)
- **Registry Promotion:** `post-drift-warm-v2` (champion -> `post-drift-warm-v2`)
- **Registry Rollback:** `pre-drift-v1` (champion -> `pre-drift-v1`)
