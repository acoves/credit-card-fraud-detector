"""Unit tests for capped exploration, propensity logging, and IPS estimation."""

from __future__ import annotations

import numpy as np

from tollgate.config import PolicyConfig
from tollgate.decision.policy import realized_cost_batch
from tollgate.experiments.exploration import (
    apply_capped_exploration,
    compute_direct_exploration_cost,
    estimate_ips_savings,
)


def test_capped_exploration_strict_amount_cap_and_propensities() -> None:
    n = 10_000
    rng = np.random.default_rng(1)
    decisions = np.where(rng.random(n) < 0.5, "decline", "approve")
    amounts = rng.uniform(5.0, 200.0, size=n)

    log = apply_capped_exploration(decisions, amounts, epsilon=0.02, max_amount=50.0, seed=11)

    # Zero declines >= 50 EUR may ever be explored
    assert not np.any(log.explored_mask & (amounts >= 50.0))
    # Non-declines may never be explored
    assert not np.any(log.explored_mask & (decisions != "decline"))
    # Explored rows switched strictly to approve with propensity == epsilon
    assert np.all(log.executed_decisions[log.explored_mask] == "approve")
    assert np.allclose(log.propensities[log.explored_mask], 0.02)
    # Non-explored eligible rows stay decline with propensity == 1 - epsilon
    kept_eligible = log.eligible_mask & (~log.explored_mask)
    assert np.all(log.executed_decisions[kept_eligible] == "decline")
    assert np.allclose(log.propensities[kept_eligible], 0.98)
    # Ineligible rows have propensity 1.0
    assert np.allclose(log.propensities[~log.eligible_mask], 1.0)


def test_ips_estimator_is_consistent_and_never_peeks_unobserved_declines() -> None:
    cfg = PolicyConfig()
    rng = np.random.default_rng(99)
    n = 40_000
    amounts = rng.uniform(5.0, 45.0, size=n)  # 100% below EUR 50 cap -> full positivity
    y_true = (rng.random(n) < 0.15).astype(np.int64)
    logged = np.where(rng.random(n) < 0.30, "decline", "approve")
    target = np.where(rng.random(n) < 0.40, "decline", "challenge")

    log = apply_capped_exploration(logged, amounts, epsilon=0.10, max_amount=50.0, seed=42)
    est = estimate_ips_savings(
        policy_name="candidate",
        y_true=y_true,
        logged_policy_decisions=logged,
        executed_decisions=log.executed_decisions,
        target_decisions=target,
        propensities=log.propensities,
        amounts=amounts,
        policy_cfg=cfg,
        max_amount=50.0,
        n_bootstrap=100,
        seed=42,
    )

    # Verify IPS confidence interval covers true oracle savings on full support
    assert est.supported_count == n
    assert est.observed_supported_count < n
    rel_err_snips = abs(est.snips_savings_eur - est.oracle_supported_savings_eur) / max(
        abs(est.oracle_supported_savings_eur), 1.0
    )
    assert rel_err_snips < 0.15
    assert est.ht_ci_low_eur <= est.oracle_supported_savings_eur <= est.ht_ci_high_eur

    # Corrupting unobserved declined ground-truth must NOT affect IPS estimate
    unobserved = log.executed_decisions == "decline"
    y_corrupted = y_true.copy()
    y_corrupted[unobserved] = 1 - y_corrupted[unobserved]
    est_corrupted = estimate_ips_savings(
        policy_name="candidate",
        y_true=y_corrupted,
        logged_policy_decisions=logged,
        executed_decisions=log.executed_decisions,
        target_decisions=target,
        propensities=log.propensities,
        amounts=amounts,
        policy_cfg=cfg,
        max_amount=50.0,
        n_bootstrap=100,
        seed=42,
    )
    assert np.isclose(est_corrupted.ht_ips_savings_eur, est.ht_ips_savings_eur)
    assert np.isclose(est_corrupted.snips_savings_eur, est.snips_savings_eur)


def test_direct_exploration_cost_matches_exact_delta() -> None:
    cfg = PolicyConfig()
    y_true = np.array([1, 0, 1], dtype=np.int64)
    amounts = np.array([20.0, 30.0, 40.0], dtype=np.float64)
    explored = np.array([True, True, False], dtype=bool)
    direct_cost = compute_direct_exploration_cost(y_true, amounts, explored, cfg)
    c_app = realized_cost_batch(y_true[:2], np.array(["approve", "approve"]), amounts[:2], cfg)
    c_dec = realized_cost_batch(y_true[:2], np.array(["decline", "decline"]), amounts[:2], cfg)
    assert np.isclose(direct_cost, float(np.sum(c_app - c_dec)))
