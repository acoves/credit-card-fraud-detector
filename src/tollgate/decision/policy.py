"""Three-action expected cost decision policy and realized cost accounting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from tollgate.config import PolicyConfig

DecisionAction = Literal["approve", "challenge", "decline"]


@dataclass(frozen=True)
class PolicyDecision:
    """Cost-optimal decision and expected loss in EUR for a single transaction."""

    decision: DecisionAction
    expected_loss_eur: float


def two_action_threshold(amount: float, cfg: PolicyConfig) -> float:
    """Compute break-even fraud probability p* between approve and decline."""
    false_decline_cost = cfg.margin_rate * amount + cfg.churn_cost
    denom = amount + cfg.chargeback_fee + false_decline_cost
    return false_decline_cost / denom if denom > 0.0 else 1.0


def expected_action_costs(
    prob: float,
    amount: float,
    cfg: PolicyConfig,
) -> tuple[float, float, float]:
    """Return expected EUR costs for (approve, challenge, decline)."""
    p = min(max(float(prob), 0.0), 1.0)
    a = float(amount)
    good_loss = cfg.margin_rate * a + cfg.churn_cost
    fraud_loss = a + cfg.chargeback_fee

    cost_approve = p * fraud_loss
    cost_decline = (1.0 - p) * good_loss
    shifted_fraud = (1.0 - cfg.liability_shift) * fraud_loss + cfg.liability_shift * cfg.ops_fee
    cost_challenge = (1.0 - p) * cfg.abandonment_rate * good_loss + (
        p * cfg.fraud_pass_rate * shifted_fraud
    )
    return cost_approve, cost_challenge, cost_decline


def decide_one(prob: float, amount: float, cfg: PolicyConfig) -> PolicyDecision:
    """Choose the minimum-expected-cost action among approve, challenge, and decline."""
    c_app, c_chal, c_dec = expected_action_costs(prob, amount, cfg)
    if c_app <= c_chal and c_app <= c_dec:
        return PolicyDecision(decision="approve", expected_loss_eur=c_app)
    if c_chal <= c_dec:
        return PolicyDecision(decision="challenge", expected_loss_eur=c_chal)
    return PolicyDecision(decision="decline", expected_loss_eur=c_dec)


def decide_batch(
    probs: NDArray[np.float64],
    amounts: NDArray[np.float64],
    cfg: PolicyConfig,
) -> tuple[NDArray[np.str_], NDArray[np.float64]]:
    """Vectorized minimum-expected-cost decisions over a batch of transactions."""
    p = np.clip(probs, 0.0, 1.0)
    a = np.asarray(amounts, dtype=np.float64)
    good_loss = cfg.margin_rate * a + cfg.churn_cost
    fraud_loss = a + cfg.chargeback_fee

    cost_approve = p * fraud_loss
    cost_decline = (1.0 - p) * good_loss
    shifted_fraud = (1.0 - cfg.liability_shift) * fraud_loss + cfg.liability_shift * cfg.ops_fee
    cost_challenge = (1.0 - p) * cfg.abandonment_rate * good_loss + (
        p * cfg.fraud_pass_rate * shifted_fraud
    )

    costs = np.stack([cost_approve, cost_challenge, cost_decline], axis=1)
    best_idx = np.argmin(costs, axis=1)
    labels = np.array(["approve", "challenge", "decline"], dtype="<U16")
    decisions = labels[best_idx]
    min_costs = costs[np.arange(len(p)), best_idx]
    return decisions, min_costs


def realized_cost_batch(
    y_true: NDArray[np.int64],
    decisions: NDArray[Any],
    amounts: NDArray[np.float64],
    cfg: PolicyConfig,
) -> NDArray[np.float64]:
    """Compute realized per-transaction cost (EUR) given ground-truth labels and actions."""
    y = np.asarray(y_true, dtype=np.float64)
    a = np.asarray(amounts, dtype=np.float64)
    dec = np.asarray(decisions, dtype=str)

    good_loss = cfg.margin_rate * a + cfg.churn_cost
    fraud_loss = a + cfg.chargeback_fee
    shifted_fraud = (1.0 - cfg.liability_shift) * fraud_loss + cfg.liability_shift * cfg.ops_fee

    cost = np.zeros(len(y), dtype=np.float64)
    is_app = dec == "approve"
    is_chal = dec == "challenge"
    is_dec = dec == "decline"

    cost[is_app] = y[is_app] * fraud_loss[is_app]
    cost[is_dec] = (1.0 - y[is_dec]) * good_loss[is_dec]
    cost[is_chal] = (1.0 - y[is_chal]) * cfg.abandonment_rate * good_loss[is_chal] + (
        y[is_chal] * cfg.fraud_pass_rate * shifted_fraud[is_chal]
    )
    return cost
