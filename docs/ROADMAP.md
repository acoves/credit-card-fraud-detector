# Tollgate Roadmap & Backlog

## Completed Milestones (`v0.1.0`)

| Milestone | Scope Delivered | Key Issues |
| --- | --- | --- |
| **M0: Foundations & ULB Baseline** | Repo layout, uv/ruff/mypy CI pipelines, ULB Credit Card Fraud temporal baseline (`00_ulb_baseline.ipynb`). | `#1`, `#2`, `#38`, `#40` |
| **M1: Schema, Configs & Deterministic Simulator** | Canonical schemas, Pydantic configs, 120-day simulator (1.36M tx, 3 fraud scenarios), data cards, EDA notebook. | `#3`, `#4`, `#5` |
| **M2: Offline Features, Training & Cost Policy** | `specs.yaml` dual parity definitions, DuckDB matured dataset splits, LightGBM full/lite + JSON isotonic calibration, 3-action cost policy, `reports/evaluation.md`. | `#6`, `#7`, `#8` |
| **M3: Real-Time Serving & Streaming Stack** | Atomic Redis Lua store + idempotency, FastAPI `/v1/score` API, Redpanda outbox + sink + merchant workers, parity & Redis CI integration tests, Docker Compose + Prometheus/Grafana stack. | `#9`, `#10`, `#11`, `#12`, `#13` |
| **M4: Resilience, Load Testing & Chaos** | Circuit breaker, dependency timeouts, lite-model & fail-open fallbacks, k6 load profiles (`steady`, `ramp`, `spike`, `retry_storm`), lazy-SHAP optimization, Redis/Redpanda chaos drills (`reports/latency.md`). | `#14`, `#15` |
| **M5: Delayed Labels & Human Review** | `K=50`/day analyst queue, 4-strategy weekly retraining comparison (`static`, `matured_only`, `matured_plus_review`, `dal_pozzolo`), 1% `< EUR 50` capped exploration & HT-IPS/SNIPS evaluation (`reports/feedback_loop.md`, `reports/exploration_ips.md`). | `#16`, `#17` |
| **M6: Monitoring & Drift** | Deduplicated quantile PSI (continuous & zero-inflated), 30d matured Brier tracking, operational decline-rate alerting, objective time-to-detect reporting (`reports/drift.md`). | `#18` |
| **M7: Shadow Deployment & Promotion** | Out-of-process `ShadowScorerWorker`, 5 code-enforced promotion gates (`tollgate promote`), instant `tollgate rollback`, Compose `shadow-scorer` wiring, drift recovery validation (`reports/drift_recovery.md`). | `#19` |
| **M8: Documentation, Security & Release** | Architecture, model card, dataset docs, 9 ADRs, benchmarked README, CodeQL workflow, changelog, `v0.1.0` release. | `#20`, `#21` |

## Open Post-v0.1.0 Backlog

Planned follow-on enhancements tracked as open GitHub Issues:

- `#22` — IEEE-CIS offline lab: pseudo-user reconstruction and label-propagation trap (`area:data`, `area:ml`)
- `#23` — Impossible-travel and coordinated-ring simulator scenarios (`area:data`)
- `#24` — CatBoost challenger model with native categorical handling (`area:ml`)
- `#25` — ONNX Runtime vs Treelite serving latency benchmark (`area:serving`)
- `#26` — Labeled merchant fraud-rate features on matured labels (`area:features`)
- `#27` — Sequence model (GRU) over last N card transactions (`area:ml`)
- `#28` — Fairness audit: false-positive-rate parity on Bank Account Fraud (BAF) dataset (`area:ml`)
- `#29` — Redis Cluster hot-key mitigation for merchant counters (`area:serving`, `area:infra`)
- `#30` — SHAP-based analyst review UI (`area:monitoring`)
- `#31` — Real labels Redpanda topic streaming chargeback events (`area:infra`)
