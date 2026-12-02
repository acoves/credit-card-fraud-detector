"""Classification, calibration, and business-cost evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from tollgate.config import PolicyConfig
from tollgate.decision.policy import realized_cost_batch


@dataclass(frozen=True)
class StrategyMetrics:
    """Summary metrics for one decision strategy on the temporal test holdout."""

    strategy: str
    pr_auc: float | None
    roc_auc: float | None
    recall_at_05pct: float | None
    brier: float | None
    alert_rate_pct: float
    realized_cost_eur: float
    net_savings_eur: float
    savings_vs_rules_pct: float


def recall_at_alert_rate(
    y_true: NDArray[np.int64],
    probs: NDArray[np.float64],
    *,
    alert_rate: float = 0.005,
) -> float:
    """Compute recall when flagging the top `alert_rate` fraction by predicted score."""
    total_pos = int(y_true.sum())
    if total_pos == 0 or len(y_true) == 0:
        return 0.0
    k = max(1, int(np.floor(len(y_true) * alert_rate)))
    top_idx = np.argpartition(probs, -k)[-k:]
    return float(y_true[top_idx].sum() / total_pos)


def compute_strategy_metrics(
    *,
    strategy: str,
    y_true: NDArray[np.int64],
    probs: NDArray[np.float64] | None,
    decisions: NDArray[Any],
    amounts: NDArray[np.float64],
    policy_cfg: PolicyConfig,
    always_approve_cost_eur: float,
    rules_only_cost_eur: float,
) -> StrategyMetrics:
    """Compute classification, calibration, and business metrics for one strategy."""
    cost_vec = realized_cost_batch(y_true, decisions, amounts, policy_cfg)
    realized_cost = float(np.sum(cost_vec))
    net_savings = always_approve_cost_eur - realized_cost

    rules_savings = always_approve_cost_eur - rules_only_cost_eur
    if abs(rules_savings) > 1e-6:
        vs_rules_pct = (net_savings - rules_savings) / abs(rules_savings) * 100.0
    else:
        vs_rules_pct = 0.0

    dec_arr = np.asarray(decisions, dtype=str)
    alert_rate = float(np.mean((dec_arr == "challenge") | (dec_arr == "decline")) * 100.0)

    if probs is not None and len(np.unique(y_true)) >= 2:
        pr_auc: float | None = float(average_precision_score(y_true, probs))
        roc_auc: float | None = float(roc_auc_score(y_true, probs))
        rec_05: float | None = recall_at_alert_rate(y_true, probs, alert_rate=0.005)
        brier: float | None = float(brier_score_loss(y_true, np.clip(probs, 0.0, 1.0)))
    else:
        pr_auc = None
        roc_auc = None
        rec_05 = None
        brier = None

    return StrategyMetrics(
        strategy=strategy,
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        recall_at_05pct=rec_05,
        brier=brier,
        alert_rate_pct=alert_rate,
        realized_cost_eur=realized_cost,
        net_savings_eur=net_savings,
        savings_vs_rules_pct=vs_rules_pct,
    )
