"""FastAPI scoring application with lifespan wiring and health/metrics endpoints."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import redis.asyncio as aioredis
from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from tollgate import __version__
from tollgate.config import PolicyConfig, RulesConfig, Settings, load_yaml_config
from tollgate.features.online import OnlineFeatureStore
from tollgate.serving.publisher import EventPublisher, KafkaEventPublisher, NullPublisher
from tollgate.serving.runtime import ModelBundle
from tollgate.serving.schemas import ScoreRequest, ScoreResponse
from tollgate.serving.service import ScoringService


def create_app(
    *,
    settings: Settings | None = None,
    policy_path: Path = Path("configs/policy.yaml"),
    rules_path: Path = Path("configs/rules.yaml"),
    redis_client: Any | None = None,
    bundle: ModelBundle | None = None,
    publisher: EventPublisher | None = None,
    skip_model_load: bool = False,
) -> FastAPI:
    """Build a configured Tollgate FastAPI application."""
    cfg_settings = settings or Settings()
    policy_cfg = (
        load_yaml_config(policy_path, PolicyConfig) if policy_path.exists() else PolicyConfig()
    )
    rules_cfg = load_yaml_config(rules_path, RulesConfig) if rules_path.exists() else RulesConfig()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        owns_redis = redis_client is None
        client = (
            redis_client
            if redis_client is not None
            else aioredis.from_url(cfg_settings.redis_url, decode_responses=False)
        )
        loaded_bundle = bundle
        if loaded_bundle is None and not skip_model_load:
            loaded_bundle = ModelBundle.load_champion(cfg_settings.model_dir)

        store = OnlineFeatureStore(
            client,
            idem_ttl_s=cfg_settings.idem_ttl_s,
            inflight_wait_ms=cfg_settings.inflight_wait_ms,
        )
        if publisher is not None:
            active_publisher: EventPublisher = publisher
            owns_publisher = False
        elif cfg_settings.kafka_bootstrap:
            active_publisher = KafkaEventPublisher(
                cfg_settings.kafka_bootstrap,
                outbox_dir=cfg_settings.outbox_dir,
            )
            owns_publisher = True
        else:
            active_publisher = NullPublisher()
            owns_publisher = False

        if owns_publisher:
            await active_publisher.start()

        fastapi_app.state.redis = client
        fastapi_app.state.bundle = loaded_bundle
        fastapi_app.state.service = ScoringService(
            settings=cfg_settings,
            policy_cfg=policy_cfg,
            rules_cfg=rules_cfg,
            store=store,
            bundle=loaded_bundle,
            publisher=active_publisher,
        )
        try:
            yield
        finally:
            if owns_publisher:
                await active_publisher.close()
            if owns_redis:
                await client.aclose()

    fastapi_app = FastAPI(
        title="Tollgate Scoring API",
        version=__version__,
        lifespan=lifespan,
    )

    @fastapi_app.post("/v1/score", response_model=ScoreResponse)
    async def score_transaction(req: ScoreRequest) -> ScoreResponse:
        service: ScoringService = fastapi_app.state.service
        return await service.score(req)

    @fastapi_app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @fastapi_app.get("/readyz")
    async def readyz() -> Response:
        try:
            await fastapi_app.state.redis.ping()
        except Exception:
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", "reason": "redis_unavailable"},
            )
        active_bundle: ModelBundle | None = fastapi_app.state.bundle
        return JSONResponse(
            status_code=200,
            content={
                "status": "ready",
                "model_version": active_bundle.version if active_bundle else "rules-only",
            },
        )

    @fastapi_app.get("/metrics")
    async def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return fastapi_app


app = create_app()
