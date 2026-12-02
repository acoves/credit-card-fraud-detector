# ADR 0005: Fire-and-Forget Streaming Publication with Local Disk Outbox

- **Status:** Accepted
- **Date:** 2026-12-02

## Context

Synchronous Kafka/Redpanda acknowledgment inside `POST /v1/score` would couple authorization tail latency and availability directly to broker stalls or partitions.

## Decision

Publish `scored_events` asynchronously on the API hot path (`src/tollgate/serving/publisher.py`), persisting undelivered events to a local JSONL disk outbox (`var/outbox/`) whenever Kafka is unreachable or buffers fill, and draining buffered events on broker recovery.

## Consequences

- Confirmed by `scripts/chaos.py`: stopping Redpanda yields `5/5` HTTP 200 responses with zero authorization interruption.
- Downstream `OfflineSink` (`data/offline/scored_events`), `MerchantWorker`, and `ShadowScorerWorker` remain cleanly decoupled from online authorization SLAs.
