"""Out-of-process shadow scorer consuming scored_events for registered challengers."""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from prometheus_client import Counter, Gauge, start_http_server

from tollgate.config import PolicyConfig, load_yaml_config
from tollgate.decision.policy import decide_one
from tollgate.serving.runtime import ModelBundle
from tollgate.streaming.consumer import create_json_consumer, decode_event
from tollgate.training.registry import ModelRegistry

logger = logging.getLogger("tollgate.shadow")

SHADOW_DISAGREEMENT_RATE = Gauge(
    "tollgate_shadow_disagreement_rate",
    "Cumulative fraction of shadow events where challenger decision differs from champion.",
)
SHADOW_SCORED_TOTAL = Counter(
    "tollgate_shadow_scored_total",
    "Count of scored events evaluated by the challenger shadow worker.",
)


class ShadowScorer:
    """Evaluates logged production feature vectors with a challenger ModelBundle."""

    def __init__(
        self,
        *,
        challenger: ModelBundle,
        policy_cfg: PolicyConfig,
        out_dir: Path = Path("data/shadow"),
        record_metrics: bool = True,
    ) -> None:
        self.challenger = challenger
        self.policy_cfg = policy_cfg
        self.out_dir = out_dir
        self.record_metrics = record_metrics
        self.total_scored = 0
        self.total_disagreements = 0

    @property
    def disagreement_rate(self) -> float:
        """Cumulative champion-vs-challenger decision disagreement ratio."""
        if self.total_scored == 0:
            return 0.0
        return self.total_disagreements / float(self.total_scored)

    def score_event(self, ev: dict[str, Any]) -> dict[str, Any]:
        """Score a single ``scored_events`` payload with the challenger bundle."""
        event_ts = int(ev["event_ts"])
        dt = datetime.fromtimestamp(event_ts, tz=UTC)
        feat_map = {str(k): float(v) for k, v in (ev.get("features") or {}).items()}
        amount = float(ev["amount"])
        champ_decision = str(ev["decision"])

        chall_prob, _ = self.challenger.predict_full(feat_map)
        chall_policy = decide_one(chall_prob, amount, self.policy_cfg)
        disagreed = chall_policy.decision != champ_decision

        self.total_scored += 1
        if disagreed:
            self.total_disagreements += 1
        if self.record_metrics:
            SHADOW_SCORED_TOTAL.inc()
            SHADOW_DISAGREEMENT_RATE.set(self.disagreement_rate)

        return {
            "transaction_id": str(ev["transaction_id"]),
            "event_time": dt,
            "date_str": dt.strftime("%Y-%m-%d"),
            "amount": amount,
            "champion_version": str(ev.get("model_version", "unknown")),
            "champion_decision": champ_decision,
            "champion_prob": float(ev.get("fraud_probability", 0.0)),
            "challenger_version": self.challenger.version,
            "challenger_decision": chall_policy.decision,
            "challenger_prob": float(chall_prob),
            "challenger_expected_loss_eur": float(chall_policy.expected_loss_eur),
            "disagreed": bool(disagreed),
        }

    def flush_batch(self, events: list[dict[str, Any]]) -> list[Path]:
        """Score a batch of events and write UTC date-partitioned Parquet shadow logs."""
        if not events:
            return []
        rows = [self.score_event(ev) for ev in events]
        df = pd.DataFrame(rows)
        written: list[Path] = []
        for date_val, part_df in df.groupby("date_str"):
            part_dir = self.out_dir / f"date={date_val}"
            part_dir.mkdir(parents=True, exist_ok=True)
            out_file = part_dir / f"part-{uuid.uuid4().hex[:12]}.parquet"
            clean_df = part_df.drop(columns=["date_str"])
            pq.write_table(pa.Table.from_pandas(clean_df, preserve_index=False), out_file)
            written.append(out_file)
        return written


async def run_shadow_worker(
    *,
    bootstrap_servers: str,
    model_dir: Path = Path("artifacts/models"),
    policy_path: Path = Path("configs/policy.yaml"),
    topic: str = "scored_events",
    out_dir: Path = Path("data/shadow"),
    group_id: str = "tollgate-shadow",
    batch_size: int = 200,
    flush_interval_s: float = 2.0,
    metrics_port: int | None = 9102,
) -> None:
    """Consume ``scored_events`` and score asynchronously with the registered challenger."""
    if metrics_port is not None:
        start_http_server(metrics_port)

    policy_cfg = load_yaml_config(policy_path, PolicyConfig)
    registry = ModelRegistry(model_dir)
    challenger_ver = registry.get_challenger_version()
    while challenger_ver is None:
        logger.info("No challenger registered in %s; sleeping 10s...", model_dir)
        await asyncio.sleep(10.0)
        challenger_ver = registry.get_challenger_version()

    challenger = ModelBundle.load_version(registry, challenger_ver)
    scorer = ShadowScorer(challenger=challenger, policy_cfg=policy_cfg, out_dir=out_dir)

    consumer = create_json_consumer(
        topic=topic,
        bootstrap_servers=bootstrap_servers,
        group_id=group_id,
    )
    await consumer.start()
    buffer: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    last_flush = loop.time()

    try:
        while True:
            records = await consumer.getmany(timeout_ms=500, max_records=batch_size)
            for _tp, msgs in records.items():
                for msg in msgs:
                    buffer.append(decode_event(msg.value))

            now = loop.time()
            if buffer and (len(buffer) >= batch_size or (now - last_flush) >= flush_interval_s):
                latest_ver = registry.get_challenger_version()
                if latest_ver is not None and latest_ver != scorer.challenger.version:
                    scorer.challenger = ModelBundle.load_version(registry, latest_ver)
                scorer.flush_batch(buffer)
                await consumer.commit()
                buffer.clear()
                last_flush = now
    finally:
        if buffer:
            scorer.flush_batch(buffer)
            await consumer.commit()
        await consumer.stop()
