"""Capped exploration policy and inverse propensity scoring (IPS) estimator."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from tollgate.config import (
    PolicyConfig,
    RulesConfig,
    TrainingConfig,
    config_sha256,
    load_yaml_config,
)
from tollgate.decision.policy import decide_batch, realized_cost_batch
from tollgate.decision.rules import evaluate_rules_batch
from tollgate.features.specs import FEATURES_FULL
from tollgate.serving.runtime import ModelBundle
from tollgate.training.registry import ModelRegistry


@dataclass(frozen=True)
class ExplorationLog:
    """Logged actions, exact propensities, and exploration indicators."""

    executed_decisions: NDArray[np.str_]
    propensities: NDArray[np.float64]
    explored_mask: NDArray[np.bool_]
    eligible_mask: NDArray[np.bool_]


@dataclass(frozen=True)
class IPSEstimate:
    """Counterfactual savings estimates on positivity-supported traffic."""

    policy_name: str
    supported_count: int
    observed_supported_count: int
    ht_ips_savings_eur: float
    ht_ci_low_eur: float
    ht_ci_high_eur: float
    snips_savings_eur: float
    snips_ci_low_eur: float
    snips_ci_high_eur: float
    oracle_supported_savings_eur: float


@dataclass(frozen=True)
class ExplorationReportResult:
    """Summary of capped exploration run and counterfactual policy comparisons."""

    eligible_count: int
    explored_count: int
    explored_frauds: int
    direct_exploration_cost_eur: float
    estimates: list[IPSEstimate]
    unsupported_declines_count: int
    report_path: Path | None = None


def apply_capped_exploration(
    decisions: NDArray[Any],
    amounts: NDArray[np.float64],
    *,
    epsilon: float = 0.01,
    max_amount: float = 50.0,
    seed: int = 42,
) -> ExplorationLog:
    """Randomly approve ``epsilon`` fraction of would-be declines strictly below ``max_amount``.

    Propensity logging guarantees exact inverse-propensity weights:
    - Eligible decline (``decision == 'decline'`` and ``amount < max_amount``):
      - Explored (overridden to ``'approve'``): ``propensity = epsilon``
      - Kept as ``'decline'``: ``propensity = 1.0 - epsilon``
    - Ineligible (``decision != 'decline'`` or ``amount >= max_amount``):
      - Untouched, ``propensity = 1.0``
    """
    if not (0.0 < epsilon < 1.0):
        msg = f"epsilon must be in (0, 1), got {epsilon}"
        raise ValueError(msg)

    dec = np.asarray(decisions, dtype="<U16")
    amt = np.asarray(amounts, dtype=np.float64)
    eligible = (dec == "decline") & (amt < float(max_amount))

    rng = np.random.default_rng(seed)
    draws = rng.random(len(dec))
    explored = eligible & (draws < float(epsilon))

    executed = np.where(explored, np.asarray("approve", dtype="<U16"), dec)
    propensities = np.where(
        eligible,
        np.where(explored, float(epsilon), 1.0 - float(epsilon)),
        1.0,
    )
    return ExplorationLog(
        executed_decisions=np.asarray(executed, dtype="<U16"),
        propensities=np.asarray(propensities, dtype=np.float64),
        explored_mask=np.asarray(explored, dtype=bool),
        eligible_mask=np.asarray(eligible, dtype=bool),
    )


def compute_direct_exploration_cost(
    y_true: NDArray[np.int64],
    amounts: NDArray[np.float64],
    explored_mask: NDArray[np.bool_],
    policy_cfg: PolicyConfig,
) -> float:
    """Compute realized EUR cost delta from overriding ``decline`` to ``approve`` on explored tx."""
    if not np.any(explored_mask):
        return 0.0
    idx = np.flatnonzero(explored_mask)
    y_exp = y_true[idx]
    a_exp = amounts[idx]
    app_actions = np.full(len(idx), "approve", dtype="<U16")
    dec_actions = np.full(len(idx), "decline", dtype="<U16")
    cost_app = realized_cost_batch(y_exp, app_actions, a_exp, policy_cfg)
    cost_dec = realized_cost_batch(y_exp, dec_actions, a_exp, policy_cfg)
    return float(np.sum(cost_app - cost_dec))


def estimate_ips_savings(
    *,
    policy_name: str,
    y_true: NDArray[np.int64],
    logged_policy_decisions: NDArray[Any],
    executed_decisions: NDArray[Any],
    target_decisions: NDArray[Any],
    propensities: NDArray[np.float64],
    amounts: NDArray[np.float64],
    policy_cfg: PolicyConfig,
    max_amount: float = 50.0,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> IPSEstimate:
    """Estimate counterfactual net savings vs always-approve using HT-IPS and SNIPS.

    Only observed outcomes (``executed_decisions != 'decline'``) are inspected,
    within the positivity-covered support ``(amount < max_amount) | (logged_policy != 'decline')``.
    Unexplored declines are never queried for ground-truth ``y_true``.
    """
    amt = np.asarray(amounts, dtype=np.float64)
    logged_pol = np.asarray(logged_policy_decisions, dtype=str)
    exec_dec = np.asarray(executed_decisions, dtype=str)
    targ_dec = np.asarray(target_decisions, dtype=str)
    prop = np.asarray(propensities, dtype=np.float64)

    supported = (amt < float(max_amount)) | (logged_pol != "decline")
    sup_idx = np.flatnonzero(supported)
    n_sup = len(sup_idx)

    if n_sup == 0:
        return IPSEstimate(
            policy_name=policy_name,
            supported_count=0,
            observed_supported_count=0,
            ht_ips_savings_eur=0.0,
            ht_ci_low_eur=0.0,
            ht_ci_high_eur=0.0,
            snips_savings_eur=0.0,
            snips_ci_low_eur=0.0,
            snips_ci_high_eur=0.0,
            oracle_supported_savings_eur=0.0,
        )

    observed_sup_mask = exec_dec[sup_idx] != "decline"
    obs_indices = sup_idx[observed_sup_mask]

    # Ground truth only accessed on observed outcomes for IPS estimation
    y_obs = y_true[obs_indices]
    a_obs = amt[obs_indices]
    base_obs = realized_cost_batch(
        y_obs, np.full(len(obs_indices), "approve", dtype="<U16"), a_obs, policy_cfg
    )
    targ_obs = realized_cost_batch(y_obs, targ_dec[obs_indices], a_obs, policy_cfg)
    savings_obs = base_obs - targ_obs

    weights_sup = np.zeros(n_sup, dtype=np.float64)
    contrib_sup = np.zeros(n_sup, dtype=np.float64)
    weights_obs = 1.0 / prop[obs_indices]
    weights_sup[observed_sup_mask] = weights_obs
    contrib_sup[observed_sup_mask] = weights_obs * savings_obs

    ht_total = float(np.sum(contrib_sup))
    weight_sum = float(np.sum(weights_sup))
    snips_total = float(n_sup * ht_total / weight_sum) if weight_sum > 0.0 else 0.0

    # Oracle benchmark on positivity-supported region for validation in report
    base_sup = realized_cost_batch(
        y_true[sup_idx], np.full(n_sup, "approve", dtype="<U16"), amt[sup_idx], policy_cfg
    )
    targ_sup = realized_cost_batch(y_true[sup_idx], targ_dec[sup_idx], amt[sup_idx], policy_cfg)
    oracle_total = float(np.sum(base_sup - targ_sup))

    rng = np.random.default_rng(seed)
    ht_boots = np.empty(n_bootstrap, dtype=np.float64)
    snips_boots = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        sample_pos = rng.integers(0, n_sup, size=n_sup)
        w_b = weights_sup[sample_pos]
        c_b = contrib_sup[sample_pos]
        s_c = float(np.sum(c_b))
        s_w = float(np.sum(w_b))
        ht_boots[b] = s_c
        snips_boots[b] = float(n_sup * s_c / s_w) if s_w > 0.0 else 0.0

    ht_lo, ht_hi = np.percentile(ht_boots, [2.5, 97.5])
    sn_lo, sn_hi = np.percentile(snips_boots, [2.5, 97.5])

    return IPSEstimate(
        policy_name=policy_name,
        supported_count=n_sup,
        observed_supported_count=len(obs_indices),
        ht_ips_savings_eur=ht_total,
        ht_ci_low_eur=float(ht_lo),
        ht_ci_high_eur=float(ht_hi),
        snips_savings_eur=snips_total,
        snips_ci_low_eur=float(sn_lo),
        snips_ci_high_eur=float(sn_hi),
        oracle_supported_savings_eur=oracle_total,
    )


def run_exploration_experiment(
    *,
    features_path: Path = Path("data/features/features.parquet"),
    sim_dir: Path = Path("data/sim"),
    policy_path: Path = Path("configs/policy.yaml"),
    rules_path: Path = Path("configs/rules.yaml"),
    training_path: Path = Path("configs/training.yaml"),
    model_dir: Path = Path("artifacts/models"),
    out_path: Path = Path("reports/exploration_ips.md"),
    epsilon: float = 0.01,
    max_amount: float = 50.0,
    version: str | None = None,
    command_str: str = "uv run tollgate experiment exploration",
) -> ExplorationReportResult:
    """Run capped exploration and IPS counterfactual policy analysis on temporal holdout."""
    policy_cfg = load_yaml_config(policy_path, PolicyConfig)
    rules_cfg = load_yaml_config(rules_path, RulesConfig)
    train_cfg = load_yaml_config(training_path, TrainingConfig)

    registry = ModelRegistry(model_dir)
    resolved_version = version or registry.get_champion_version()
    if resolved_version is None:
        msg = f"No champion model found in {model_dir}."
        raise RuntimeError(msg)
    bundle = ModelBundle.load_version(registry, resolved_version)

    tx_path = sim_dir / "transactions.parquet"
    truth_path = sim_dir / "truth.parquet"
    f_cols = ", ".join(f"f.{c}" for c in FEATURES_FULL)
    con = duckdb.connect()
    try:
        min_ts = con.execute(
            f"SELECT MIN(event_time) FROM read_parquet('{features_path.as_posix()}')"
        ).fetchone()
        if min_ts is None or min_ts[0] is None:
            msg = f"Empty features table at {features_path}."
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

    x_full = df[bundle.features_full].to_numpy(dtype=np.float64)
    x_lite = df[bundle.features_lite].to_numpy(dtype=np.float64)
    amounts = df["amount"].to_numpy(dtype=np.float64)
    y_true = df["y_true"].to_numpy(dtype=np.int64)

    p_full = bundle.full_calibrator.predict(
        np.asarray(bundle.full_booster.predict(x_full), dtype=np.float64)
    )
    p_lite = bundle.lite_calibrator.predict(
        np.asarray(bundle.lite_booster.predict(x_lite), dtype=np.float64)
    )

    rule_actions, _ = evaluate_rules_batch(rules_cfg, df)
    ml_full_dec, _ = decide_batch(p_full, amounts, policy_cfg)
    ml_lite_dec, _ = decide_batch(p_lite, amounts, policy_cfg)
    has_rule = rule_actions != ""
    logging_decisions = np.where(has_rule, rule_actions, ml_full_dec)
    lite_decisions = np.where(has_rule, rule_actions, ml_lite_dec)

    # Candidate low-friction policy: relax declines below EUR 50 into challenges
    relaxed_small_dec = np.where(
        (logging_decisions == "decline") & (amounts < max_amount),
        np.asarray("challenge", dtype="<U16"),
        logging_decisions,
    )
    # Candidate strict policy: turn challenges >= EUR 100 with p >= 0.20 into declines
    stricter_high_dec = np.where(
        (logging_decisions == "challenge") & (amounts >= 100.0) & (p_full >= 0.20),
        np.asarray("decline", dtype="<U16"),
        logging_decisions,
    )

    exp_log = apply_capped_exploration(
        logging_decisions,
        amounts,
        epsilon=epsilon,
        max_amount=max_amount,
        seed=train_cfg.seed,
    )
    direct_cost = compute_direct_exploration_cost(
        y_true, amounts, exp_log.explored_mask, policy_cfg
    )
    explored_frauds = int(y_true[exp_log.explored_mask].sum())

    candidates: list[tuple[str, NDArray[Any]]] = [
        ("champion_logging_policy", logging_decisions),
        ("relaxed_small_tx_challenge", relaxed_small_dec),
        ("stricter_high_amt_decline", stricter_high_dec),
        ("lgbm_lite_policy", lite_decisions),
    ]
    estimates = [
        estimate_ips_savings(
            policy_name=name,
            y_true=y_true,
            logged_policy_decisions=logging_decisions,
            executed_decisions=exp_log.executed_decisions,
            target_decisions=cand_dec,
            propensities=exp_log.propensities,
            amounts=amounts,
            policy_cfg=policy_cfg,
            max_amount=max_amount,
            seed=train_cfg.seed + idx,
        )
        for idx, (name, cand_dec) in enumerate(candidates)
    ]

    unsupported_declines = int(np.sum((logging_decisions == "decline") & (amounts >= max_amount)))

    cfg_hash = (
        f"policy:{config_sha256(policy_path)[:12]},"
        f"rules:{config_sha256(rules_path)[:12]},"
        f"training:{config_sha256(training_path)[:12]}"
    )
    hw = f"{platform.system()} {platform.machine()}, {os.cpu_count()} logical CPUs"
    lines = [
        "# Capped Exploration & Counterfactual IPS Evaluation",
        "",
        f"- **Date (UTC):** {datetime.now(tz=UTC).strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Model Version:** `{resolved_version}`",
        f"- **Seed:** {train_cfg.seed}",
        f"- **Config Hash:** `{cfg_hash}`",
        f"- **Exploration Rule:** Approve {epsilon * 100:.2f}% of declines with "
        f"`amount < EUR {max_amount:.2f}`",
        f"- **Holdout Transactions (Days {train_cfg.cal_end_day}-{train_cfg.test_end_day}):** "
        f"{len(y_true):,}",
        f"- **Hardware:** {hw}",
        f"- **Command:** `{command_str}`",
        "",
        "## Exploration Coverage & Direct Cost",
        "",
        f"- **Eligible declines (`amount < EUR {max_amount:.2f}`):** "
        f"{int(exp_log.eligible_mask.sum()):,}",
        f"- **Explored approvals (p={epsilon:.2f}):** {int(exp_log.explored_mask.sum()):,}",
        f"- **True frauds exposed via exploration:** {explored_frauds:,}",
        f"- **Direct exploration cost:** EUR {direct_cost:,.2f}",
        f"- **Safety-capped declines (`amount >= EUR {max_amount:.2f}`, p=0 excluded):** "
        f"{unsupported_declines:,}",
        "",
        "## Counterfactual Net Savings (Positivity-Supported Traffic)",
        "",
        "| Candidate Policy | Supported Tx | Observed Tx | HT-IPS Savings (EUR) | "
        "HT 95% CI | SNIPS Savings (EUR) | SNIPS 95% CI | Oracle Savings (EUR) |",
        "| --- | ---: | ---: | ---: | --- | ---: | --- | ---: |",
    ]
    for est in estimates:
        lines.append(
            f"| `{est.policy_name}` | {est.supported_count:,} | {est.observed_supported_count:,} | "
            f"{est.ht_ips_savings_eur:,.2f} | "
            f"[{est.ht_ci_low_eur:,.2f}, {est.ht_ci_high_eur:,.2f}] | "
            f"{est.snips_savings_eur:,.2f} | "
            f"[{est.snips_ci_low_eur:,.2f}, {est.snips_ci_high_eur:,.2f}] | "
            f"{est.oracle_supported_savings_eur:,.2f} |"
        )
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")

    return ExplorationReportResult(
        eligible_count=int(exp_log.eligible_mask.sum()),
        explored_count=int(exp_log.explored_mask.sum()),
        explored_frauds=explored_frauds,
        direct_exploration_cost_eur=direct_cost,
        estimates=estimates,
        unsupported_declines_count=unsupported_declines,
        report_path=out_path,
    )
