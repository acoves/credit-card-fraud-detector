"""API tests for the FastAPI scoring service using ASGITransport and fakeredis."""

from __future__ import annotations

from pathlib import Path

import fakeredis.aioredis
import httpx
import pytest

from tollgate.config import Settings
from tollgate.features.offline import build_features_from_sim
from tollgate.serving.app import create_app
from tollgate.serving.runtime import ModelBundle
from tollgate.simulator.config import load_simulator_config
from tollgate.simulator.generator import run_simulation
from tollgate.training.train import run_training


@pytest.fixture(scope="module")
def trained_bundle(tmp_path_factory: pytest.TempPathFactory) -> ModelBundle:
    tmp_dir = tmp_path_factory.mktemp("serving_model")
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
        num_boost_round=30,
    )
    bundle = ModelBundle.load_champion(model_dir)
    assert bundle is not None
    return bundle


async def test_scoring_api_end_to_end_and_retry(trained_bundle: ModelBundle) -> None:
    redis = fakeredis.aioredis.FakeRedis()
    app = create_app(
        settings=Settings(
            MODEL_DIR=Path("nonexistent"), REDIS_TIMEOUT_MS=200, MODEL_TIMEOUT_MS=200
        ),
        redis_client=redis,
        bundle=trained_bundle,
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        health = await client.get("/healthz")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        ready = await client.get("/readyz")
        assert ready.status_code == 200
        assert ready.json()["model_version"] == trained_bundle.version

        payload = {
            "transaction_id": "tx_api_001",
            "card_id": "card_api_1",
            "merchant_id": "m_001",
            "amount": 49.90,
            "currency": "EUR",
            "timestamp": "2026-03-14T15:00:00Z",
            "lat": 40.4168,
            "lon": -3.7038,
            "channel": "ecommerce",
            "mcc": "5732",
        }
        r1 = await client.post("/v1/score", json=payload)
        assert r1.status_code == 200
        body1 = r1.json()
        assert body1["decision"] in {"approve", "challenge", "decline"}
        assert body1["model_version"] == trained_bundle.version
        assert body1["degraded"] is False
        assert body1["latency_ms"] >= 0.0

        # Idempotent retry returns identical decision & probability
        r2 = await client.post("/v1/score", json=payload)
        assert r2.status_code == 200
        body2 = r2.json()
        assert body2["decision"] == body1["decision"]
        assert body2["fraud_probability"] == body1["fraud_probability"]
        assert body2["reasons"] == body1["reasons"]

        # Stage-1 hard rule (> 10,000 EUR -> decline)
        hard_payload = {**payload, "transaction_id": "tx_api_hard", "amount": 15000.0}
        r_hard = await client.post("/v1/score", json=hard_payload)
        assert r_hard.status_code == 200
        assert r_hard.json()["decision"] == "decline"
        assert r_hard.json()["reasons"] == ["rule:amount_over_limit"]

        metrics = await client.get("/metrics")
        assert metrics.status_code == 200
        assert "tollgate_request_latency_seconds" in metrics.text
        assert "tollgate_decisions_total" in metrics.text
    await redis.aclose()


async def test_scoring_api_no_model_degraded_mode() -> None:
    redis = fakeredis.aioredis.FakeRedis()
    app = create_app(
        settings=Settings(MODEL_DIR=Path("nonexistent")),
        redis_client=redis,
        bundle=None,
        skip_model_load=True,
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        resp = await client.post(
            "/v1/score",
            json={
                "transaction_id": "tx_nomodel_1",
                "card_id": "card_nm_1",
                "merchant_id": "m_001",
                "amount": 30.0,
                "timestamp": "2026-03-14T15:00:00Z",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["decision"] == "approve"
        assert data["degraded"] is True
        assert data["reasons"] == ["no_model"]
        assert data["model_version"] == "rules-only"
    await redis.aclose()
