"""Integration test exercising FastAPI scoring service against Redis."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import fakeredis.aioredis
import httpx
import pytest
import redis.asyncio as aioredis

from tollgate.config import Settings
from tollgate.features.offline import build_features_from_sim
from tollgate.serving.app import create_app
from tollgate.serving.runtime import ModelBundle
from tollgate.simulator.config import load_simulator_config
from tollgate.simulator.generator import run_simulation
from tollgate.training.train import run_training


async def _make_redis_client() -> Any:
    redis_url = os.environ.get("REDIS_URL", "").strip()
    if redis_url:
        client = aioredis.from_url(redis_url, decode_responses=False)
        await client.flushdb()
        return client
    return fakeredis.aioredis.FakeRedis()


@pytest.mark.integration
async def test_api_redis_end_to_end(tmp_path: Path) -> None:
    cfg, cfg_hash = load_simulator_config(Path("configs/simulator_ci.yaml"))
    sim_dir = tmp_path / "sim"
    run_simulation(cfg, sim_dir, config_hash=cfg_hash)
    feat_path = build_features_from_sim(sim_dir, tmp_path / "features.parquet")
    model_dir = tmp_path / "models"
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

    redis_client = await _make_redis_client()
    app = create_app(
        settings=Settings(MODEL_DIR=model_dir, REDIS_TIMEOUT_MS=200, MODEL_TIMEOUT_MS=200),
        redis_client=redis_client,
        bundle=bundle,
    )
    try:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            ready = await client.get("/readyz")
            assert ready.status_code == 200
            assert ready.json()["status"] == "ready"

            req_body = {
                "transaction_id": "tx_integ_001",
                "card_id": "card_integ_1",
                "merchant_id": "m_integ_1",
                "amount": 88.50,
                "currency": "EUR",
                "timestamp": "2026-04-01T10:15:00Z",
                "lat": 40.42,
                "lon": -3.70,
                "channel": "ecommerce",
                "mcc": "5732",
            }
            r1 = await client.post("/v1/score", json=req_body)
            assert r1.status_code == 200
            r2 = await client.post("/v1/score", json=req_body)
            assert r2.status_code == 200
            assert r2.json()["decision"] == r1.json()["decision"]
            assert r2.json()["fraud_probability"] == r1.json()["fraud_probability"]
    finally:
        await redis_client.aclose()
