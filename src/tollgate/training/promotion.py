"""Code-enforced challenger promotion gates and safe rollback."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import brier_score_loss

from tollgate.config import (
    PolicyConfig,
    PromotionGatesConfig,
    RulesConfig,
    TrainingConfig,
    load_yaml_config,
)
from tollgate.decision.policy import decide_batch, realized_cost_batch
from tollgate.decision.rules import evaluate_rules_batch
from tollgate.features.specs import FEATURES_FULL
from tollgate.serving.runtime import ModelBundle
from tollgate.training.registry import ModelRegistry


@dataclass(frozen=True)
class GateCheck:
    """Single deterministic promotion gate evaluation result."""

    name: str
    passed: bool
    value: float
    threshold: float
    detail: str


@dataclass(frozen=True)
class PromotionReport:
    """Full 5-gate evaluation output comparing challenger vs champion."""

    champion_version: str
    challenger_version: str
    passed: bool
    gates: list[GateCheck]
    champion_net_savings_eur: float
    challenger_net_savings_eur: float
    champion_brier: float
    challenger_brier: float
    disagreement_rate: float
    inference_p99_ms: float
    champion_alert_rate: float
    challenger_alert_rate: float


class PromotionGateError(RuntimeError):
    """Raised when a challenger fails one or more mandatory promotion gates."""

    def __init__(self, report: PromotionReport) -> None:
        self.report = report
        failed = ", ".join(g.name for g in report.gates if not g.passed)
        super().__init__(
            f"Challenger {report.challenger_version} blocked by promotion gates: {failed}"
        )


def measure_single_row_p99_ms(
    bundle: ModelBundle,
    sample_row: NDArray[np.float64],
    *,
    trials: int = 300,
    warmup: int = 20,
) -> float:
    """Measure single-row core inference (booster + isotonic calibrator) p99 latency in ms."""
    row = np.asarray(sample_row, dtype=np.float64).reshape(1, -1)
    for _ in range(warmup):
        raw_prob = float(bundle.full_booster.predict(row, num_threads=1)[0])
        bundle.full_calibrator.predict_one(raw_prob)

    latencies_ms = np.empty(trials, dtype=np.float64)
    for idx in range(trials):
        t0 = time.perf_counter()
        raw_prob = float(bundle.full_booster.predict(row, num_threads=1)[0])
        bundle.full_calibrator.predict_one(raw_prob)
        latencies_ms[idx] = (time.perf_counter() - t0) * 1000.0
    return float(np.percentile(latencies_ms, 99.0))


def evaluate_promotion_gates(
    *,
    champion: ModelBundle,
    challenger: ModelBundle,
    eval_df: pd.DataFrame,
    y_true: NDArray[np.int64],
    policy_cfg: PolicyConfig,
    rules_cfg: RulesConfig,
    promotion_cfg: PromotionGatesConfig,
    latency_trials: int = 300,
    measured_p99_ms: float | None = None,
) -> PromotionReport:
    """Evaluate all 5 code-enforced promotion gates before allowing challenger promotion."""
    x_champ = eval_df[champion.features_full].to_numpy(dtype=np.float64)
    x_chall = eval_df[challenger.features_full].to_numpy(dtype=np.float64)
    amounts = eval_df["amount"].to_numpy(dtype=np.float64)

    p_champ = champion.full_calibrator.predict(
        np.asarray(champion.full_booster.predict(x_champ), dtype=np.float64)
    )
    p_chall = challenger.full_calibrator.predict(
        np.asarray(challenger.full_booster.predict(x_chall), dtype=np.float64)
    )

    rule_actions, _ = evaluate_rules_batch(rules_cfg, eval_df)
    has_rule = rule_actions != ""
    ml_champ, _ = decide_batch(p_champ, amounts, policy_cfg)
    ml_chall, _ = decide_batch(p_chall, amounts, policy_cfg)
    champ_dec = np.where(has_rule, rule_actions, ml_champ)
    chall_dec = np.where(has_rule, rule_actions, ml_chall)

    base_cost = realized_cost_batch(
        y_true, np.full(len(y_true), "approve", dtype="<U16"), amounts, policy_cfg
    )
    champ_savings = float(
        np.sum(base_cost - realized_cost_batch(y_true, champ_dec, amounts, policy_cfg))
    )
    chall_savings = float(
        np.sum(base_cost - realized_cost_batch(y_true, chall_dec, amounts, policy_cfg))
    )
    denom = max(abs(champ_savings), 1.0)
    savings_lift_pct = ((chall_savings - champ_savings) / denom) * 100.0

    champ_brier = float(brier_score_loss(y_true, p_champ))
    chall_brier = float(brier_score_loss(y_true, p_chall))
    brier_degradation = chall_brier - champ_brier

    disagreement_rate = float(np.mean(chall_dec != champ_dec))
    champ_alert_rate = float(np.mean(champ_dec != "approve"))
    chall_alert_rate = float(np.mean(chall_dec != "approve"))
    alert_multiplier = chall_alert_rate / max(champ_alert_rate, 1e-9)

    p99_ms = (
        measured_p99_ms
        if measured_p99_ms is not None
        else measure_single_row_p99_ms(challenger, x_chall[0], trials=latency_trials)
    )

    gates = [
        GateCheck(
            name="net_savings_lift",
            passed=savings_lift_pct >= promotion_cfg.min_savings_lift_pct,
            value=savings_lift_pct,
            threshold=promotion_cfg.min_savings_lift_pct,
            detail=(
                f"lift={savings_lift_pct:+.2f}% (EUR {chall_savings:,.2f} vs {champ_savings:,.2f})"
            ),
        ),
        GateCheck(
            name="brier_margin",
            passed=brier_degradation <= promotion_cfg.max_brier_degradation,
            value=brier_degradation,
            threshold=promotion_cfg.max_brier_degradation,
            detail=(f"delta={brier_degradation:+.5f} ({chall_brier:.5f} vs {champ_brier:.5f})"),
        ),
        GateCheck(
            name="disagreement_rate",
            passed=disagreement_rate <= promotion_cfg.max_disagreement_rate,
            value=disagreement_rate,
            threshold=promotion_cfg.max_disagreement_rate,
            detail=f"disagreement={disagreement_rate * 100:.2f}%",
        ),
        GateCheck(
            name="inference_p99_ms",
            passed=p99_ms <= promotion_cfg.max_inference_p99_ms,
            value=p99_ms,
            threshold=promotion_cfg.max_inference_p99_ms,
            detail=f"single_row_p99={p99_ms:.3f} ms",
        ),
        GateCheck(
            name="alert_rate_capacity",
            passed=alert_multiplier <= promotion_cfg.max_alert_rate_multiplier,
            value=alert_multiplier,
            threshold=promotion_cfg.max_alert_rate_multiplier,
            detail=(
                f"multiplier={alert_multiplier:.3f}x "
                f"({chall_alert_rate * 100:.2f}% vs {champ_alert_rate * 100:.2f}%)"
            ),
        ),
    ]

    return PromotionReport(
        champion_version=champion.version,
        challenger_version=challenger.version,
        passed=all(g.passed for g in gates),
        gates=gates,
        champion_net_savings_eur=champ_savings,
        challenger_net_savings_eur=chall_savings,
        champion_brier=champ_brier,
        challenger_brier=chall_brier,
        disagreement_rate=disagreement_rate,
        inference_p99_ms=p99_ms,
        champion_alert_rate=champ_alert_rate,
        challenger_alert_rate=chall_alert_rate,
    )


def promote_with_gates(
    *,
    model_dir: Path = Path("artifacts/models"),
    features_path: Path = Path("data/features/features.parquet"),
    sim_dir: Path = Path("data/sim"),
    policy_path: Path = Path("configs/policy.yaml"),
    rules_path: Path = Path("configs/rules.yaml"),
    training_path: Path = Path("configs/training.yaml"),
    dry_run: bool = False,
) -> PromotionReport:
    """Evaluate the registered challenger against champion and promote if all gates pass."""
    registry = ModelRegistry(model_dir)
    champ_ver = registry.get_champion_version()
    chall_ver = registry.get_challenger_version()
    if champ_ver is None:
        msg = f"No champion model registered in {model_dir}."
        raise ValueError(msg)
    if chall_ver is None:
        msg = f"No challenger model registered in {model_dir}."
        raise ValueError(msg)

    champion = ModelBundle.load_version(registry, champ_ver)
    challenger = ModelBundle.load_version(registry, chall_ver)
    policy_cfg = load_yaml_config(policy_path, PolicyConfig)
    rules_cfg = load_yaml_config(rules_path, RulesConfig)
    train_cfg = load_yaml_config(training_path, TrainingConfig)

    tx_path = sim_dir / "transactions.parquet"
    truth_path = sim_dir / "truth.parquet"
    f_cols = ", ".join(f"f.{c}" for c in FEATURES_FULL)
    con = duckdb.connect()
    try:
        min_ts = con.execute(
            f"SELECT MIN(event_time) FROM read_parquet('{features_path.as_posix()}')"
        ).fetchone()
        if min_ts is None or min_ts[0] is None:
            msg = f"Features table at {features_path} is empty."
            raise ValueError(msg)
        start_ts = pd.Timestamp(min_ts[0]).tz_convert("UTC").normalize()
        cal_end_iso = (start_ts + pd.Timedelta(days=train_cfg.cal_end_day)).isoformat()
        df = con.execute(
            f"""
            SELECT
                tx.mcc,
                tx.channel,
                CAST(tr.is_fraud AS INTEGER) AS y_true,
                {f_cols}
            FROM read_parquet('{features_path.as_posix()}') f
            JOIN read_parquet('{tx_path.as_posix()}') tx
                ON f.transaction_id = tx.transaction_id
            JOIN read_parquet('{truth_path.as_posix()}') tr
                ON f.transaction_id = tr.transaction_id
            WHERE f.event_time >= TIMESTAMPTZ '{cal_end_iso}'
            ORDER BY f.event_time, f.transaction_id
            """
        ).df()
    finally:
        con.close()

    y_true = df["y_true"].to_numpy(dtype=np.int64)
    report = evaluate_promotion_gates(
        champion=champion,
        challenger=challenger,
        eval_df=df,
        y_true=y_true,
        policy_cfg=policy_cfg,
        rules_cfg=rules_cfg,
        promotion_cfg=train_cfg.promotion,
    )
    if not report.passed:
        raise PromotionGateError(report)
    if not dry_run:
        registry.promote_challenger()
    return report
