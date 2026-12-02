# Changelog

All notable changes to Tollgate are documented in this file.

## [0.1.0] — 2026-12-02

### Added
- **Foundations & Baselines (M0):** Project packaging (`pyproject.toml`, `uv.lock`), CI lint/test/integration pipelines, and temporal ULB Credit Card Fraud baseline (`notebooks/00_ulb_baseline.ipynb`).
- **Deterministic Simulator (M1):** Canonical transaction/feature Pydantic schemas and 120-day synthetic generator (`compromised_merchant`, `compromised_card`, `card_testing`) with data cards and EDA notebook.
- **Offline Features, Training & Cost Policy (M2):** Declarative `specs.yaml` dual-store definitions, DuckDB label-maturity dataset loader (`dispute_window_days=30`), LightGBM full/lite trainers with zero-pickle JSON isotonic calibration, 3-action expected-cost optimizer (`approve`/`challenge`/`decline`), and `reports/evaluation.md`.
- **Real-Time Serving & Streaming (M3):** Atomic Redis Lua sliding-window & idempotency engine (`score_tx.lua`), FastAPI `/v1/score` API, Redpanda publisher with local disk outbox, Parquet sink & 10m merchant feature workers, online/offline parity & integration CI suites, and Docker Compose + Prometheus/Grafana observability stack.
- **Resilience, Load Testing & Chaos Engineering (M4):** Per-dependency timeouts, circuit breaker, `:lite` fallback and fail-open degradation, k6 load profiles (`steady`, `ramp`, `spike`, `retry_storm`), lazy-SHAP single-threaded inference optimization, live chaos verification (`scripts/chaos.py`), and `reports/latency.md`.
- **Delayed Feedback & Counterfactual Exploration (M5):** Daily `K=50` expected-loss review queue, 4-strategy weekly retraining simulation (`static`, `matured_only`, `matured_plus_review`, `dal_pozzolo`), and 1% capped `< EUR 50` exploration with HT-IPS/SNIPS counterfactual estimation (`reports/feedback_loop.md`, `reports/exploration_ips.md`).
- **Monitoring & Drift (M6):** Deduplicated quantile PSI tracking, operational decline-rate monitoring, 30-day matured Brier tracking, and objective time-to-detect reporting (`reports/drift.md`).
- **Shadow Deployment & Promotion Gates (M7):** Out-of-process `ShadowScorerWorker`, 5 code-enforced challenger promotion gates (`tollgate promote`), instant `tollgate rollback`, Compose `shadow-scorer` wiring, and `reports/drift_recovery.md`.
- **Documentation, Security & Release (M8):** Architecture specification, model card, dataset docs, 9 ADRs (`docs/adr/0001..0009.md`), benchmarked `README.md`, and CodeQL security scanning.
