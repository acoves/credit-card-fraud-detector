"""Unit tests for three-action expected-cost policy and two-stage YAML rules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tollgate.config import PolicyConfig, RuleEntry, RulesConfig
from tollgate.decision.policy import (
    decide_batch,
    decide_one,
    realized_cost_batch,
    two_action_threshold,
)
from tollgate.decision.rules import evaluate_rules, evaluate_rules_batch


def test_two_action_thresholds_match_design_doc() -> None:
    cfg = PolicyConfig(chargeback_fee=20.0, margin_rate=0.03, churn_cost=10.0)
    assert two_action_threshold(10.0, cfg) == pytest.approx(0.2555, abs=0.01)
    assert two_action_threshold(100.0, cfg) == pytest.approx(0.0977, abs=0.01)
    assert two_action_threshold(1000.0, cfg) == pytest.approx(0.0377, abs=0.01)


def test_three_action_policy_liability_shift_and_batch_parity() -> None:
    cfg = PolicyConfig(
        chargeback_fee=20.0,
        margin_rate=0.03,
        churn_cost=10.0,
        abandonment_rate=0.05,
        fraud_pass_rate=0.10,
        liability_shift=0.80,
        ops_fee=5.0,
    )
    # Very low risk -> approve
    assert decide_one(0.001, 50.0, cfg).decision == "approve"
    # Mid risk on high amount -> challenge due to 3DS liability shift
    assert decide_one(0.08, 800.0, cfg).decision == "challenge"
    # Very high risk -> decline
    assert decide_one(0.95, 500.0, cfg).decision == "decline"

    probs = np.array([0.001, 0.08, 0.95], dtype=np.float64)
    amounts = np.array([50.0, 800.0, 500.0], dtype=np.float64)
    decs, losses = decide_batch(probs, amounts, cfg)
    assert list(decs) == ["approve", "challenge", "decline"]
    assert np.all(losses >= 0.0)

    y_true = np.array([0, 1, 1], dtype=np.int64)
    realized = realized_cost_batch(y_true, decs, amounts, cfg)
    assert realized[0] == 0.0  # legitimate approved
    assert realized[2] == 0.0  # fraud declined


def test_rules_evaluation_scalar_and_batch() -> None:
    cfg = RulesConfig(
        blocked_cards=["card_bad"],
        rules=[
            RuleEntry(
                name="block",
                stage=1,
                field="card_id",
                operator="in",
                value=[],
                action="decline",
                reason="rule:blocklisted_card",
            ),
            RuleEntry(
                name="vel",
                stage=2,
                field="card_count_60s",
                operator="gt",
                value=10.0,
                action="challenge",
                reason="rule:card_count_60s>10",
            ),
        ],
    )
    hit1 = evaluate_rules(cfg, 1, {"card_id": "card_bad", "amount": 10.0})
    assert hit1 is not None and hit1.action == "decline"
    assert evaluate_rules(cfg, 1, {"card_id": "card_ok", "amount": 10.0}) is None

    hit2 = evaluate_rules(cfg, 2, {"card_count_60s": 12.0})
    assert hit2 is not None and hit2.action == "challenge"

    df = pd.DataFrame(
        [
            {"card_id": "card_bad", "card_count_60s": 1.0},
            {"card_id": "card_ok", "card_count_60s": 15.0},
            {"card_id": "card_ok", "card_count_60s": 2.0},
        ]
    )
    actions, reasons = evaluate_rules_batch(cfg, df)
    assert list(actions) == ["decline", "challenge", ""]
    assert reasons[0] == "rule:blocklisted_card"


def test_evaluation_report_smoke(tmp_path: Path) -> None:
    from pathlib import Path as _Path

    from tollgate.evaluation.report import run_evaluation
    from tollgate.features.offline import build_features_from_sim
    from tollgate.simulator.config import load_simulator_config
    from tollgate.simulator.generator import run_simulation
    from tollgate.training.train import run_training

    cfg, cfg_hash = load_simulator_config(_Path("configs/simulator_ci.yaml"))
    sim_dir = tmp_path / "sim"
    run_simulation(cfg, sim_dir, config_hash=cfg_hash)
    feat_path = build_features_from_sim(sim_dir, tmp_path / "features.parquet")
    model_dir = tmp_path / "models"
    run_training(
        config_path=_Path("configs/training_ci.yaml"),
        features_path=feat_path,
        sim_dir=sim_dir,
        model_dir=model_dir,
        rf_estimators=15,
        num_boost_round=40,
    )
    out_md = tmp_path / "reports" / "evaluation.md"
    result_path = run_evaluation(
        policy_path=_Path("configs/policy.yaml"),
        rules_path=_Path("configs/rules.yaml"),
        model_dir=model_dir,
        out_path=out_md,
    )
    assert result_path.exists()
    text = result_path.read_text(encoding="utf-8")
    assert "Strategy Comparison" in text
    assert "Cost Sensitivity Analysis" in text
    assert (tmp_path / "reports" / "eval_pr_calibration.png").exists()
    assert (tmp_path / "reports" / "eval_savings.png").exists()
