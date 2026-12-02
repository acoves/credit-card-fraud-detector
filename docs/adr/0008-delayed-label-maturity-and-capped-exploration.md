# ADR 0008: Strict Label Maturity, Dal Pozzolo Feedback Ensembles, and Capped Exploration

- **Status:** Accepted
- **Date:** 2026-12-02

## Context

In production card scoring, declined unreviewed transactions never settle or produce chargebacks (selection bias), and settled transactions require up to 30 days (`dispute_window_days`) to mature safely as negatives. Retraining naively on all historical data blinds models to new attacks (`card_testing` at day 56), while aggressively updating unanchored models causes huge 3DS challenge spikes.

## Decision

1. Enforce strict maturity (`event_time + dispute_window_days <= as_of`) in offline DuckDB dataset assembly (`dataset.py`).
2. Compare weekly retraining strategies under `K=50/day` human review (`feedback_loop.py`) prioritizing high expected loss reduction `p * (A + F)` (`review.py`), demonstrating how a Dal Pozzolo delayed + feedback ensemble adapts to day-56 attacks with 57% fewer challenges (`149,624` vs `351,133`) than unthrottled matured-only retraining.
3. Implement `1%` exploration strictly capped to declines `< EUR 50.00` with exact propensity logging and HT-IPS / SNIPS estimators (`exploration.py`).

## Consequences

- Counterfactual evaluation recovers candidate policy net savings within 95% bootstrap CIs (`EUR 254,864.52` HT-IPS vs `EUR 260,030.16` oracle) at a bounded direct exploration cost of `EUR 263.52`, while `764` high-value declines (`>= EUR 50.00`) remain 100% protected.
