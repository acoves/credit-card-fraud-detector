# ADR 0001: Single Declarative Feature Specification for Online/Offline Parity

- **Status:** Accepted
- **Date:** 2026-12-02

## Context

Training-serving skew in real-time fraud engines commonly arises when offline SQL/DataFrame pipelines compute features with `<= event_time` or calendar day boundaries while online microservices read live sliding-window counters.

## Decision

Define all 26 core scoring features and 2 asynchronous merchant features declaratively in `src/tollgate/features/specs.yaml` (`specs.py`), enforcing strict half-open intervals `[event_time - window, event_time)` in both the offline engine (`offline.py`) and the online Redis Lua store (`score_tx.lua`). Gate CI with automated parity tests (`tests/parity/test_feature_parity.py`) verifying numerical agreement across normal, retry, and out-of-order sequences.

## Consequences

- Guarantees zero point-in-time feature leakage and eliminates subtle divergence between offline validation and online serving.
- Every new feature requires updates to both `offline.py` and `score_tx.lua` plus a parity test assertion before merging.
