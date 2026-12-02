# ADR 0009: Code-Enforced Five-Gate Promotion and Instant Registry Rollback

- **Status:** Accepted
- **Date:** 2026-12-02

## Context

In post-drift recovery experiments (`scripts/drift_recovery.py`), a full cold-start retrain boosted net savings by `+17.85%` yet spiked 3DS alert volume by `1.957x` (`63.64%` vs `32.51%`) and disagreed on `34.12%` of champion decisions, risking severe customer friction if promoted automatically based on offline PR-AUC or savings alone.

## Decision

Evaluate challengers out-of-process against `scored_events` (`ShadowScorerWorker`), and enforce 5 mandatory gates in `src/tollgate/training/promotion.py` (`tollgate promote`) configured via `configs/training.yaml`:
1. `net_savings_lift >= 1.0%`
2. `brier_margin <= 0.002`
3. `disagreement_rate <= 0.05`
4. `inference_p99_ms <= 3.0 ms`
5. `alert_rate_capacity <= 1.25x`

Maintain immutable versioned artifacts and atomic `registry.json` history so `tollgate rollback` restores the prior champion in one command.

## Consequences

- Unthrottled cold retrains are deterministically blocked before reaching live traffic, while a bounded 10-tree warm-start challenger clears all 5 gates (`+8.67%` savings lift, `-0.00247` Brier delta, `3.35%` disagreement, `0.144 ms` p99, `1.102x` alert ratio).
- Every promotion and rollback event is audited in `artifacts/models/registry.json`.
