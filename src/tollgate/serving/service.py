"""Core transaction scoring pipeline orchestrating rules, store, circuit breaker, and model."""

from __future__ import annotations

import asyncio
import contextlib
import time

import orjson

from tollgate.config import PolicyConfig, RulesConfig, Settings
from tollgate.decision.policy import DecisionAction, decide_one
from tollgate.decision.rules import evaluate_rules
from tollgate.features.derived import compute_request_only_features
from tollgate.features.online import OnlineFeatureStore
from tollgate.schema import to_epoch_seconds
from tollgate.serving.circuit import CircuitBreaker
from tollgate.serving.metrics import (
    DECISIONS_TOTAL,
    DEGRADED_TOTAL,
    DUPLICATES_TOTAL,
    FEATURE_STALENESS,
    REQUEST_LATENCY,
)
from tollgate.serving.publisher import EventPublisher, NullPublisher
from tollgate.serving.runtime import ModelBundle
from tollgate.serving.schemas import ScoreRequest, ScoreResponse


class ScoringService:
    """Stateless async scoring orchestrator with timeouts and graceful degradation."""

    def __init__(
        self,
        *,
        settings: Settings,
        policy_cfg: PolicyConfig,
        rules_cfg: RulesConfig,
        store: OnlineFeatureStore,
        bundle: ModelBundle | None,
        publisher: EventPublisher | None = None,
        circuit: CircuitBreaker | None = None,
    ) -> None:
        self.settings = settings
        self.policy_cfg = policy_cfg
        self.rules_cfg = rules_cfg
        self.store = store
        self.bundle = bundle
        self.publisher: EventPublisher = publisher or NullPublisher()
        self.circuit = circuit or CircuitBreaker(failure_threshold=5, recovery_timeout_s=5.0)

    def _fail_open_decision(self, amount: float) -> DecisionAction:
        return "approve" if amount <= self.policy_cfg.degraded_amount_threshold else "challenge"

    def _record_and_build(
        self,
        *,
        decision: DecisionAction,
        fraud_probability: float,
        expected_loss_eur: float,
        reasons: list[str],
        model_version: str,
        degraded: bool,
        start_perf: float,
    ) -> ScoreResponse:
        elapsed_s = time.perf_counter() - start_perf
        REQUEST_LATENCY.observe(elapsed_s)
        DECISIONS_TOTAL.labels(decision=decision).inc()
        return ScoreResponse(
            decision=decision,
            fraud_probability=round(fraud_probability, 6),
            expected_loss_eur=round(expected_loss_eur, 4),
            reasons=reasons,
            model_version=model_version,
            degraded=degraded,
            latency_ms=round(elapsed_s * 1000.0, 3),
        )

    def _publish_event(
        self,
        req: ScoreRequest,
        event_ts: int,
        features: dict[str, float],
        resp: ScoreResponse,
    ) -> None:
        self.publisher.publish(
            {
                "transaction_id": req.transaction_id,
                "event_ts": event_ts,
                "card_id": req.card_id,
                "merchant_id": req.merchant_id,
                "amount": req.amount,
                "currency": req.currency,
                "channel": req.channel,
                "mcc": req.mcc,
                "lat": req.lat,
                "lon": req.lon,
                "features": features,
                "decision": resp.decision,
                "fraud_probability": resp.fraud_probability,
                "expected_loss_eur": resp.expected_loss_eur,
                "model_version": resp.model_version,
                "degraded": resp.degraded,
            }
        )

    async def _degraded_redis_score(
        self,
        req: ScoreRequest,
        event_ts: int,
        model_ver: str,
        start_perf: float,
    ) -> ScoreResponse:
        DEGRADED_TOTAL.labels(reason="redis_unavailable").inc()
        lite_feats = compute_request_only_features(
            amount=req.amount,
            event_ts=event_ts,
            channel=req.channel,
            mcc=req.mcc,
        )
        if self.bundle is None:
            DEGRADED_TOTAL.labels(reason="no_model").inc()
            resp = self._record_and_build(
                decision=self._fail_open_decision(req.amount),
                fraud_probability=0.0,
                expected_loss_eur=0.0,
                reasons=["redis_unavailable", "no_model"],
                model_version="rules-only",
                degraded=True,
                start_perf=start_perf,
            )
            self._publish_event(req, event_ts, lite_feats, resp)
            return resp

        try:
            t0 = time.perf_counter()
            prob, lite_reasons = self.bundle.predict_lite(lite_feats)
            if (time.perf_counter() - t0) * 1000.0 > self.settings.model_timeout_ms:
                raise TimeoutError("Lite model inference exceeded timeout")
            policy_dec = decide_one(prob, req.amount, self.policy_cfg)
            resp = self._record_and_build(
                decision=policy_dec.decision,
                fraud_probability=prob,
                expected_loss_eur=policy_dec.expected_loss_eur,
                reasons=["redis_unavailable", *lite_reasons],
                model_version=f"{self.bundle.version}:lite",
                degraded=True,
                start_perf=start_perf,
            )
        except Exception:
            DEGRADED_TOTAL.labels(reason="model_unavailable").inc()
            resp = self._record_and_build(
                decision=self._fail_open_decision(req.amount),
                fraud_probability=0.0,
                expected_loss_eur=0.0,
                reasons=["redis_unavailable", "model_unavailable"],
                model_version=model_ver,
                degraded=True,
                start_perf=start_perf,
            )

        self._publish_event(req, event_ts, lite_feats, resp)
        return resp

    async def score(self, req: ScoreRequest) -> ScoreResponse:
        """Score one transaction request following the online critical path."""
        start_perf = time.perf_counter()
        event_ts = to_epoch_seconds(req.timestamp)
        model_ver = self.bundle.version if self.bundle is not None else "rules-only"

        # 1. Stage-1 deterministic request-only rules
        stage1_hit = evaluate_rules(
            self.rules_cfg,
            1,
            {
                "transaction_id": req.transaction_id,
                "card_id": req.card_id,
                "merchant_id": req.merchant_id,
                "amount": req.amount,
                "channel": req.channel,
                "mcc": req.mcc,
            },
        )
        if stage1_hit is not None:
            prob = 1.0 if stage1_hit.action == "decline" else 0.5
            resp = self._record_and_build(
                decision=stage1_hit.action,
                fraud_probability=prob,
                expected_loss_eur=0.0,
                reasons=[stage1_hit.reason],
                model_version=model_ver,
                degraded=False,
                start_perf=start_perf,
            )
            self._publish_event(req, event_ts, {}, resp)
            return resp

        # 2. Atomic Redis Lua feature fetch + idempotency lock with timeout + circuit breaker
        if not self.circuit.allow_request():
            return await self._degraded_redis_score(req, event_ts, model_ver, start_perf)

        try:
            fetch = await asyncio.wait_for(
                self.store.fetch_and_update(
                    transaction_id=req.transaction_id,
                    event_ts=event_ts,
                    card_id=req.card_id,
                    merchant_id=req.merchant_id,
                    amount=req.amount,
                    mcc=req.mcc,
                    channel=req.channel,
                    lat=req.lat,
                    lon=req.lon,
                ),
                timeout=self.settings.redis_timeout_ms / 1000.0,
            )
            self.circuit.record_success()
        except Exception:
            self.circuit.record_failure()
            return await self._degraded_redis_score(req, event_ts, model_ver, start_perf)

        if fetch.status == "cached" and fetch.cached_payload is not None:
            DUPLICATES_TOTAL.labels(kind="cached").inc()
            cached_data = orjson.loads(fetch.cached_payload)
            elapsed_s = time.perf_counter() - start_perf
            REQUEST_LATENCY.observe(elapsed_s)
            DECISIONS_TOTAL.labels(decision=cached_data["decision"]).inc()
            return ScoreResponse(**cached_data)

        if fetch.status == "inflight":
            try:
                cached_str = await self.store.wait_for_cached(req.transaction_id)
            except Exception:
                cached_str = None
            if cached_str is not None:
                DUPLICATES_TOTAL.labels(kind="cached").inc()
                cached_data = orjson.loads(cached_str)
                elapsed_s = time.perf_counter() - start_perf
                REQUEST_LATENCY.observe(elapsed_s)
                DECISIONS_TOTAL.labels(decision=cached_data["decision"]).inc()
                return ScoreResponse(**cached_data)

            DUPLICATES_TOTAL.labels(kind="inflight").inc()
            DEGRADED_TOTAL.labels(reason="duplicate_inflight").inc()
            return self._record_and_build(
                decision=self._fail_open_decision(req.amount),
                fraud_probability=0.0,
                expected_loss_eur=0.0,
                reasons=["duplicate_inflight"],
                model_version=model_ver,
                degraded=True,
                start_perf=start_perf,
            )

        if fetch.merchant_asof_ts is not None:
            staleness = max(0.0, float(event_ts - fetch.merchant_asof_ts))
            FEATURE_STALENESS.observe(staleness)

        # 3. Stage-2 feature-based rules
        stage2_hit = evaluate_rules(self.rules_cfg, 2, fetch.features)
        if stage2_hit is not None:
            prob = 1.0 if stage2_hit.action == "decline" else 0.5
            resp = self._record_and_build(
                decision=stage2_hit.action,
                fraud_probability=prob,
                expected_loss_eur=0.0,
                reasons=[stage2_hit.reason],
                model_version=model_ver,
                degraded=False,
                start_perf=start_perf,
            )
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    self.store.cache_response(req.transaction_id, orjson.dumps(resp.model_dump())),
                    timeout=self.settings.redis_timeout_ms / 1000.0,
                )
            self._publish_event(req, event_ts, fetch.features, resp)
            return resp

        # 4. Model inference (with timeout/error fallback) + calibrated 3-action cost policy
        if self.bundle is None:
            DEGRADED_TOTAL.labels(reason="no_model").inc()
            resp = self._record_and_build(
                decision=self._fail_open_decision(req.amount),
                fraud_probability=0.0,
                expected_loss_eur=0.0,
                reasons=["no_model"],
                model_version="rules-only",
                degraded=True,
                start_perf=start_perf,
            )
        else:
            try:
                t0 = time.perf_counter()
                prob, reasons = self.bundle.predict_full(fetch.features)
                if (time.perf_counter() - t0) * 1000.0 > self.settings.model_timeout_ms:
                    raise TimeoutError("Full model inference exceeded timeout")
                policy_dec = decide_one(prob, req.amount, self.policy_cfg)
                resp = self._record_and_build(
                    decision=policy_dec.decision,
                    fraud_probability=prob,
                    expected_loss_eur=policy_dec.expected_loss_eur,
                    reasons=reasons,
                    model_version=self.bundle.version,
                    degraded=False,
                    start_perf=start_perf,
                )
            except Exception:
                DEGRADED_TOTAL.labels(reason="model_unavailable").inc()
                resp = self._record_and_build(
                    decision=self._fail_open_decision(req.amount),
                    fraud_probability=0.0,
                    expected_loss_eur=0.0,
                    reasons=["model_unavailable"],
                    model_version=model_ver,
                    degraded=True,
                    start_perf=start_perf,
                )

        with contextlib.suppress(Exception):
            await asyncio.wait_for(
                self.store.cache_response(req.transaction_id, orjson.dumps(resp.model_dump())),
                timeout=self.settings.redis_timeout_ms / 1000.0,
            )
        self._publish_event(req, event_ts, fetch.features, resp)
        return resp
