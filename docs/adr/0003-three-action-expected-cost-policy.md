# ADR 0003: Three-Action Minimum Expected-Cost Decision Policy

- **Status:** Accepted
- **Date:** 2026-12-02

## Context

Evaluating fraud models solely on PR-AUC or fixed probability cutoffs ignores asymmetric transaction economics: blocking a legitimate EUR 500 transaction incurs margin and customer churn loss, whereas stepping up with 3DS (`challenge`) shifts fraud liability at low customer abandonment cost.

## Decision

Implement an analytical 3-action expected-cost optimizer (`src/tollgate/decision/policy.py`, `configs/policy.yaml`) selecting `argmin(approve, challenge, decline)` per transaction using calibrated fraud probability `p`, amount `A`, chargeback fee `F`, margin rate, churn cost `C`, 3DS abandonment `a`, fraud pass rate, and liability shift `l`.

## Consequences

- `lgbm_full` saves EUR `642,135.17` vs `always_approve` on the temporal holdout (EUR `240,359.51` realized cost vs EUR `878,846.07` for `rules_only`).
- Policy parameters are externalized in YAML, enabling counterfactual cost sensitivity audits without retraining models.
