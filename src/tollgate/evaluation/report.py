"""Markdown and matplotlib evaluation report generator."""

from __future__ import annotations

import os
import platform
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pyarrow.parquet as pq
from numpy.typing import NDArray
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

from tollgate.config import PolicyConfig, RulesConfig, config_sha256, load_yaml_config
from tollgate.decision.policy import decide_batch, realized_cost_batch
from tollgate.decision.rules import evaluate_rules_batch
from tollgate.evaluation.metrics import StrategyMetrics, compute_strategy_metrics
from tollgate.training.registry import ModelRegistry

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _combine_rules_and_ml(
    rule_actions: NDArray[np.str_],
    probs: NDArray[np.float64],
    amounts: NDArray[np.float64],
    policy_cfg: PolicyConfig,
) -> NDArray[np.str_]:
    ml_decisions, _ = decide_batch(probs, amounts, policy_cfg)
    has_rule = rule_actions != ""
    return np.where(has_rule, rule_actions, ml_decisions)


def _fmt(val: float | None, spec: str = ".4f") -> str:
    return "—" if val is None else format(val, spec)


def _save_plots(
    out_dir: Path,
    y_true: NDArray[np.int64],
    prob_map: dict[str, NDArray[np.float64]],
    results: list[StrategyMetrics],
    sensitivity_rows: list[dict[str, Any]],
) -> tuple[str, str]:
    pr_cal_name = "eval_pr_calibration.png"
    savings_name = "eval_savings.png"

    # 1. PR Curve & Reliability Diagram
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, probs in prob_map.items():
        if len(np.unique(y_true)) >= 2:
            prec, rec, _ = precision_recall_curve(y_true, probs)
            axes[0].plot(rec, prec, label=name, linewidth=1.4)
    axes[0].set_title("Precision-Recall Curves (Temporal Holdout)")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    for name, probs in prob_map.items():
        if len(np.unique(y_true)) >= 2:
            p_true, p_pred = calibration_curve(
                y_true, np.clip(probs, 0.0, 1.0), n_bins=10, strategy="quantile"
            )
            axes[1].plot(p_pred, p_true, marker="o", label=name, linewidth=1.3)
    axes[1].set_title("Reliability Curves (Post-Isotonic)")
    axes[1].set_xlabel("Mean predicted probability")
    axes[1].set_ylabel("Observed fraud rate")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / pr_cal_name, dpi=150)
    plt.close(fig)

    # 2. Net Savings by Strategy & Sensitivity
    fig2, axes2 = plt.subplots(1, 2, figsize=(13, 4.5))
    names = [r.strategy for r in results]
    savings = [r.net_savings_eur for r in results]
    axes2[0].bar(names, savings)
    axes2[0].axhline(0.0, color="black", linewidth=0.8)
    axes2[0].set_title("Net Savings vs Always-Approve (EUR)")
    axes2[0].set_ylabel("Net Savings (EUR)")
    axes2[0].tick_params(axis="x", rotation=25)
    axes2[0].grid(axis="y", alpha=0.3)

    s_labels = [row["scenario"] for row in sensitivity_rows]
    s_vals = [row["lgbm_savings_eur"] for row in sensitivity_rows]
    axes2[1].barh(s_labels, s_vals)
    axes2[1].set_title("LightGBM-Full Net Savings Sensitivity (EUR)")
    axes2[1].set_xlabel("Net Savings (EUR)")
    axes2[1].invert_yaxis()
    axes2[1].grid(axis="x", alpha=0.3)

    fig2.tight_layout()
    fig2.savefig(out_dir / savings_name, dpi=150)
    plt.close(fig2)

    return pr_cal_name, savings_name


def run_evaluation(
    *,
    policy_path: Path = Path("configs/policy.yaml"),
    rules_path: Path = Path("configs/rules.yaml"),
    model_dir: Path = Path("artifacts/models"),
    out_path: Path = Path("reports/evaluation.md"),
    version: str | None = None,
    command_str: str = "uv run tollgate evaluate",
) -> Path:
    """Evaluate champion models and cost-policy sensitivity, writing markdown + PNGs."""
    policy_cfg = load_yaml_config(policy_path, PolicyConfig)
    rules_cfg = load_yaml_config(rules_path, RulesConfig)
    registry = ModelRegistry(model_dir)
    target_version = version or registry.get_champion_version()
    if target_version is None:
        msg = f"No champion model registered in {model_dir}"
        raise ValueError(msg)

    v_dir = registry.version_dir(target_version)
    metadata = registry.load_metadata(target_version)
    eval_df = pq.read_table(v_dir / "eval_predictions.parquet").to_pandas()

    y_true = eval_df["target"].to_numpy(dtype=np.int64)
    amounts = eval_df["amount"].to_numpy(dtype=np.float64)
    n_rows = len(eval_df)

    always_approve_dec = np.full(n_rows, "approve", dtype="<U16")
    always_approve_cost = float(
        np.sum(realized_cost_batch(y_true, always_approve_dec, amounts, policy_cfg))
    )

    rule_actions, _ = evaluate_rules_batch(rules_cfg, eval_df, stages=(1, 2))
    rules_only_dec = np.where(rule_actions != "", rule_actions, "approve")
    rules_only_cost = float(
        np.sum(realized_cost_batch(y_true, rules_only_dec, amounts, policy_cfg))
    )

    p_lr = eval_df["p_lr"].to_numpy(dtype=np.float64)
    p_rf = eval_df["p_rf"].to_numpy(dtype=np.float64)
    p_lite = eval_df["p_lgbm_lite"].to_numpy(dtype=np.float64)
    p_full = eval_df["p_lgbm_full"].to_numpy(dtype=np.float64)

    strategies: list[tuple[str, NDArray[np.float64] | None, NDArray[Any]]] = [
        ("always_approve", None, always_approve_dec),
        ("rules_only", None, rules_only_dec),
        ("lr", p_lr, _combine_rules_and_ml(rule_actions, p_lr, amounts, policy_cfg)),
        ("rf", p_rf, _combine_rules_and_ml(rule_actions, p_rf, amounts, policy_cfg)),
        ("lgbm_lite", p_lite, _combine_rules_and_ml(rule_actions, p_lite, amounts, policy_cfg)),
        ("lgbm_full", p_full, _combine_rules_and_ml(rule_actions, p_full, amounts, policy_cfg)),
    ]

    results = [
        compute_strategy_metrics(
            strategy=name,
            y_true=y_true,
            probs=probs,
            decisions=decs,
            amounts=amounts,
            policy_cfg=policy_cfg,
            always_approve_cost_eur=always_approve_cost,
            rules_only_cost_eur=rules_only_cost,
        )
        for name, probs, decs in strategies
    ]

    # Sensitivity analysis on cost parameters
    sensitivity_configs: list[tuple[str, PolicyConfig]] = [
        ("Baseline (F=20, C=10, l=0.8, a=0.05)", policy_cfg),
        (
            "C x 0.5 (C=5)",
            policy_cfg.model_copy(update={"churn_cost": policy_cfg.churn_cost * 0.5}),
        ),
        (
            "C x 2.0 (C=20)",
            policy_cfg.model_copy(update={"churn_cost": policy_cfg.churn_cost * 2.0}),
        ),
        (
            "F x 2.0 (F=40)",
            policy_cfg.model_copy(update={"chargeback_fee": policy_cfg.chargeback_fee * 2.0}),
        ),
        ("l = 0.0 (no liability shift)", policy_cfg.model_copy(update={"liability_shift": 0.0})),
        ("l = 0.5", policy_cfg.model_copy(update={"liability_shift": 0.5})),
        ("l = 1.0 (full shift)", policy_cfg.model_copy(update={"liability_shift": 1.0})),
        ("a = 0.02 (low 3DS friction)", policy_cfg.model_copy(update={"abandonment_rate": 0.02})),
        ("a = 0.10 (high 3DS friction)", policy_cfg.model_copy(update={"abandonment_rate": 0.10})),
    ]

    sensitivity_rows: list[dict[str, Any]] = []
    for label, s_cfg in sensitivity_configs:
        s_base = float(np.sum(realized_cost_batch(y_true, always_approve_dec, amounts, s_cfg)))
        s_rules = float(np.sum(realized_cost_batch(y_true, rules_only_dec, amounts, s_cfg)))
        s_lgbm_dec = _combine_rules_and_ml(rule_actions, p_full, amounts, s_cfg)
        s_lgbm_cost = float(np.sum(realized_cost_batch(y_true, s_lgbm_dec, amounts, s_cfg)))

        rules_sav = s_base - s_rules
        lgbm_sav = s_base - s_lgbm_cost
        lift_pct = (lgbm_sav - rules_sav) / abs(rules_sav) * 100.0 if abs(rules_sav) > 1e-6 else 0.0
        sensitivity_rows.append(
            {
                "scenario": label,
                "rules_savings_eur": rules_sav,
                "lgbm_savings_eur": lgbm_sav,
                "lift_vs_rules_pct": lift_pct,
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pr_cal_png, sav_png = _save_plots(
        out_path.parent,
        y_true,
        {"LR": p_lr, "RF": p_rf, "LGBM-lite": p_lite, "LGBM-full": p_full},
        results,
        sensitivity_rows,
    )

    policy_hash = config_sha256(policy_path)
    rules_hash = config_sha256(rules_path)
    cpu_info = platform.processor() or platform.machine()
    fraud_count = int(y_true.sum())

    lines = [
        "# Tollgate Offline Evaluation Report",
        "",
        f"- **Command:** `{command_str}`",
        f"- **Model version:** `{target_version}`",
        f"- **Seed:** `{metadata.get('seed')}`",
        (
            f"- **Config hashes:** train=`{metadata.get('config_hash')}`, "
            f"policy=`{policy_hash}`, rules=`{rules_hash}`"
        ),
        f"- **Hardware:** `{cpu_info}` ({os.cpu_count()} logical CPUs)",
        (
            f"- **Test holdout:** {n_rows:,} transactions, "
            f"{fraud_count:,} frauds ({fraud_count / max(n_rows, 1) * 100:.2f}%)"
        ),
        "",
        "## Strategy Comparison",
        "",
        (
            "| Strategy | PR-AUC | ROC-AUC | Recall @ 0.5% alert | Brier | "
            "Alert rate | Realized cost (EUR) | Net savings (EUR) | vs Rules-only |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.strategy} | {_fmt(r.pr_auc)} | {_fmt(r.roc_auc)} | "
            f"{_fmt(r.recall_at_05pct)} | {_fmt(r.brier, '.5f')} | "
            f"{r.alert_rate_pct:.2f}% | {r.realized_cost_eur:,.2f} | "
            f"{r.net_savings_eur:,.2f} | {r.savings_vs_rules_pct:+.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Cost Sensitivity Analysis (LightGBM-Full vs Rules-Only)",
            "",
            (
                "| Parameter scenario | Rules-only savings (EUR) | "
                "LGBM-full savings (EUR) | Lift vs rules |"
            ),
            "|---|---:|---:|---:|",
        ]
    )
    for row in sensitivity_rows:
        lines.append(
            f"| {row['scenario']} | {row['rules_savings_eur']:,.2f} | "
            f"{row['lgbm_savings_eur']:,.2f} | {row['lift_vs_rules_pct']:+.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Plots",
            "",
            f"![PR and Calibration Curves]({pr_cal_png})",
            "",
            f"![Net Savings and Sensitivity]({sav_png})",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
