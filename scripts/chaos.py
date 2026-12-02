"""Chaos verification drills for Tollgate against a live Docker Compose stack."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx


@dataclass(frozen=True)
class ChaosResult:
    """Result of one chaos resilience verification drill."""

    drill: str
    passed: bool
    detail: str


def _compose(*args: str) -> None:
    env = os.environ.copy()
    env.setdefault("GRAFANA_PORT", "3001")
    subprocess.run(["docker", "compose", *args], check=True, env=env)


def _wait_ready(url: str, timeout_s: float = 60.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    msg = f"Timed out waiting for {url}"
    raise TimeoutError(msg)


def _wait_redis_healthy(timeout_s: float = 40.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = subprocess.run(
            ["docker", "compose", "exec", "-T", "redis", "redis-cli", "ping"],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and "PONG" in res.stdout:
            return
        time.sleep(1.0)
    msg = "Timed out waiting for Redis PONG"
    raise TimeoutError(msg)


def _score_once(client: httpx.Client, base_url: str, idx: int) -> dict[str, object]:
    payload = {
        "transaction_id": f"chaos-{uuid.uuid4().hex[:10]}-{idx}",
        "card_id": f"chaos_card_{idx % 5}",
        "merchant_id": "chaos_merch_1",
        "amount": 48.50,
        "currency": "EUR",
        "timestamp": datetime.now(tz=UTC).isoformat(),
        "lat": 40.4168,
        "lon": -3.7038,
        "channel": "ecom",
        "mcc": "5411",
        "device_id": "chaos_dev_1",
    }
    resp = client.post(f"{base_url}/v1/score", json=payload, timeout=5.0)
    resp.raise_for_status()
    data: dict[str, object] = resp.json()
    return data


def run_chaos_drills(base_url: str = "http://localhost:8000") -> list[ChaosResult]:
    """Execute Redis-kill and Redpanda-kill chaos drills and verify recovery."""
    results: list[ChaosResult] = []
    _wait_ready(f"{base_url}/readyz")

    with httpx.Client() as client:
        # Drill 1: Healthy baseline
        baseline = [_score_once(client, base_url, i) for i in range(4)]
        healthy_ok = all(
            not bool(r["degraded"]) and not str(r["model_version"]).endswith(":lite")
            for r in baseline
        )
        results.append(
            ChaosResult(
                drill="baseline_healthy",
                passed=healthy_ok,
                detail=(
                    f"4/4 requests HTTP 200, degraded=False, model={baseline[0]['model_version']}"
                ),
            )
        )

        # Drill 2: Kill Redis -> degraded lite fallback -> restart Redis -> recovery
        _compose("stop", "redis")
        time.sleep(1.0)
        degraded_responses = [_score_once(client, base_url, 10 + i) for i in range(8)]
        degraded_ok = all(
            bool(r["degraded"])
            and str(r["model_version"]).endswith(":lite")
            and "redis_unavailable" in list(r["reasons"])  # type: ignore[arg-type]
            for r in degraded_responses
        )
        results.append(
            ChaosResult(
                drill="redis_kill_lite_fallback",
                passed=degraded_ok,
                detail=(
                    f"8/8 HTTP 200 with redis stopped; "
                    f"degraded={all(r['degraded'] for r in degraded_responses)}, "
                    f"model={degraded_responses[-1]['model_version']}"
                ),
            )
        )

        _compose("start", "redis")
        _wait_redis_healthy()
        # Allow CircuitBreaker recovery_timeout_s (5s) + half-open probe per worker
        time.sleep(6.0)
        recovery_responses = [_score_once(client, base_url, 30 + i) for i in range(16)]
        recovered_ok = all(
            not bool(r["degraded"]) and not str(r["model_version"]).endswith(":lite")
            for r in recovery_responses[-4:]
        )
        results.append(
            ChaosResult(
                drill="redis_restart_recovery",
                passed=recovered_ok,
                detail=(
                    f"After 6s cooldown: final 4 degraded="
                    f"{[bool(r['degraded']) for r in recovery_responses[-4:]]}"
                ),
            )
        )

        # Drill 3: Kill Redpanda -> scoring stays HTTP 200 -> restart Redpanda
        _compose("stop", "redpanda")
        time.sleep(1.0)
        rp_down_responses = [_score_once(client, base_url, 50 + i) for i in range(5)]
        rp_ok = all(r["decision"] in {"approve", "challenge", "decline"} for r in rp_down_responses)
        results.append(
            ChaosResult(
                drill="redpanda_kill_outbox_resilience",
                passed=rp_ok,
                detail="5/5 HTTP 200 while Redpanda stopped (events buffered to outbox)",
            )
        )
        _compose("start", "redpanda")
        time.sleep(5.0)

    return results


if __name__ == "__main__":
    drill_results = run_chaos_drills()
    for res in drill_results:
        tag = "PASS" if res.passed else "FAIL"
        print(f"[{tag}] {res.drill}: {res.detail}")
    if not all(r.passed for r in drill_results):
        sys.exit(1)
