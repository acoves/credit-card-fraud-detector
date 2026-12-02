"""Unit tests for circuit breaker, Redis timeouts/errors, and model fallback."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import fakeredis.aioredis
import pytest

from tollgate.config import PolicyConfig, RulesConfig, Settings
from tollgate.features.offline import build_features_from_sim
from tollgate.features.online import OnlineFeatureStore
from tollgate.serving.circuit import CircuitBreaker
from tollgate.serving.runtime import ModelBundle
from tollgate.serving.schemas import ScoreRequest
from tollgate.serving.service import ScoringService
from tollgate.simulator.config import load_simulator_config
from tollgate.simulator.generator import run_simulation
from tollgate.training.train import run_training


@pytest.fixture(scope="module")
def resilience_bundle(tmp_path_factory: pytest.TempPathFactory) -> ModelBundle:
    tmp_dir = tmp_path_factory.mktemp("resilience_model")
    cfg, cfg_hash = load_simulator_config(Path("configs/simulator_ci.yaml"))
    sim_dir = tmp_dir / "sim"
    run_simulation(cfg, sim_dir, config_hash=cfg_hash)
    feat_path = build_features_from_sim(sim_dir, tmp_dir / "features.parquet")
    model_dir = tmp_dir / "models"
    run_training(
        config_path=Path("configs/training_ci.yaml"),
        features_path=feat_path,
        sim_dir=sim_dir,
        model_dir=model_dir,
        rf_estimators=10,
        num_boost_round=25,
    )
    bundle = ModelBundle.load_champion(model_dir)
    assert bundle is not None
    return bundle


def _sample_req(tx_id: str, amount: float = 50.0) -> ScoreRequest:
    return ScoreRequest(
        transaction_id=tx_id,
        card_id="card_res_1",
        merchant_id="m_res_1",
        amount=amount,
        currency="EUR",
        timestamp=datetime(2026, 3, 14, 15, 0, 0, tzinfo=UTC),
        lat=40.4,
        lon=-3.7,
        channel="ecommerce",
        mcc="5732",
    )


def test_circuit_breaker_state_transitions() -> None:
    now = 100.0
    cb = CircuitBreaker(failure_threshold=5, recovery_timeout_s=5.0, clock=lambda: now)
    assert cb.state == "closed"
    assert cb.allow_request() is True

    for _ in range(4):
        cb.record_failure()
        assert cb.state == "closed"

    cb.record_failure()
    assert cb.state == "open"
    assert cb.allow_request() is False

    now += 5.1
    assert cb.state == "half_open"
    assert cb.allow_request() is True

    # Half-open failure trips immediately back to open
    cb.record_failure()
    assert cb.state == "open"

    # Half-open success closes the circuit
    now += 5.1
    assert cb.state == "half_open"
    cb.record_success()
    assert cb.state == "closed"


class _BrokenStore:
    def __init__(self, *, mode: str) -> None:
        self.mode = mode
        self.calls = 0

    async def fetch_and_update(self, **kwargs: Any) -> Any:
        self.calls += 1
        if self.mode == "sleep":
            await asyncio.sleep(0.05)
            return None
        raise ConnectionError("redis down")

    async def cache_response(self, transaction_id: str, payload: str | bytes) -> None:
        return None


async def test_redis_error_and_timeout_degrade_to_lite_model(
    resilience_bundle: ModelBundle,
) -> None:
    settings = Settings(REDIS_TIMEOUT_MS=10, MODEL_TIMEOUT_MS=200)
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout_s=60.0)

    broken_err = _BrokenStore(mode="error")
    svc_err = ScoringService(
        settings=settings,
        policy_cfg=PolicyConfig(),
        rules_cfg=RulesConfig(),
        store=broken_err,  # type: ignore[arg-type]
        bundle=resilience_bundle,
        circuit=cb,
    )
    r1 = await svc_err.score(_sample_req("tx_r_err_1"))
    assert r1.degraded is True
    assert r1.reasons[0] == "redis_unavailable"
    assert r1.model_version.endswith(":lite")

    # Second failure opens the circuit -> 3rd call skips Redis completely
    r2 = await svc_err.score(_sample_req("tx_r_err_2"))
    assert r2.degraded is True
    assert cb.state == "open"
    r3 = await svc_err.score(_sample_req("tx_r_err_3"))
    assert r3.degraded is True
    assert broken_err.calls == 2

    # Timeout case
    broken_slow = _BrokenStore(mode="sleep")
    svc_slow = ScoringService(
        settings=settings,
        policy_cfg=PolicyConfig(),
        rules_cfg=RulesConfig(),
        store=broken_slow,  # type: ignore[arg-type]
        bundle=resilience_bundle,
    )
    r_slow = await svc_slow.score(_sample_req("tx_r_slow_1"))
    assert r_slow.degraded is True
    assert "redis_unavailable" in r_slow.reasons


class _BrokenBundle:
    version = "broken-1"

    def predict_full(self, features: Mapping[str, float]) -> tuple[float, list[str]]:
        raise RuntimeError("inference boom")

    def predict_lite(self, features: Mapping[str, float]) -> tuple[float, list[str]]:
        raise RuntimeError("lite boom")


async def test_model_error_degrades_to_fail_open_policy() -> None:
    redis = fakeredis.aioredis.FakeRedis()
    store = OnlineFeatureStore(redis)
    svc = ScoringService(
        settings=Settings(MODEL_TIMEOUT_MS=50),
        policy_cfg=PolicyConfig(degraded_amount_threshold=150.0),
        rules_cfg=RulesConfig(),
        store=store,
        bundle=_BrokenBundle(),  # type: ignore[arg-type]
    )
    low_resp = await svc.score(_sample_req("tx_m_low", amount=80.0))
    assert low_resp.degraded is True
    assert low_resp.decision == "approve"
    assert low_resp.reasons == ["model_unavailable"]

    high_resp = await svc.score(_sample_req("tx_m_high", amount=300.0))
    assert high_resp.degraded is True
    assert high_resp.decision == "challenge"
    assert high_resp.reasons == ["model_unavailable"]
    await redis.aclose()
