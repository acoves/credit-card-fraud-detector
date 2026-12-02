"""Two-stage deterministic YAML rule engine."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from tollgate.config import RuleEntry, RulesConfig
from tollgate.decision.policy import DecisionAction


@dataclass(frozen=True)
class RuleHit:
    """First rule triggered during evaluation."""

    name: str
    action: DecisionAction
    reason: str


def _match_scalar(rule: RuleEntry, context: Mapping[str, Any], blocked_cards: set[str]) -> bool:
    val = context.get(rule.field)
    if val is None:
        return False

    if rule.operator == "in":
        targets = set(rule.value) if isinstance(rule.value, list) else set()
        if rule.field == "card_id":
            targets |= blocked_cards
        return str(val) in targets

    if isinstance(rule.value, list):
        return False
    num_val = float(val)
    if math.isnan(num_val):
        return False
    thr = float(rule.value)
    if rule.operator == "gt":
        return num_val > thr
    if rule.operator == "gte":
        return num_val >= thr
    if rule.operator == "lt":
        return num_val < thr
    if rule.operator == "lte":
        return num_val <= thr
    return False


def evaluate_rules(
    cfg: RulesConfig,
    stage: Literal[1, 2],
    context: Mapping[str, Any],
) -> RuleHit | None:
    """Evaluate all rules for the given stage in order and return the first match."""
    blocked = set(cfg.blocked_cards)
    for rule in cfg.rules:
        if rule.stage != stage:
            continue
        if _match_scalar(rule, context, blocked):
            return RuleHit(name=rule.name, action=rule.action, reason=rule.reason)
    return None


def evaluate_rules_batch(
    cfg: RulesConfig,
    df: pd.DataFrame,
    *,
    stages: tuple[Literal[1, 2], ...] = (1, 2),
) -> tuple[NDArray[np.str_], NDArray[np.str_]]:
    """Vectorized rule evaluation returning per-row action ('' if none) and reason."""
    n = len(df)
    actions = np.full(n, "", dtype="<U16")
    reasons = np.full(n, "", dtype="<U64")
    blocked = set(cfg.blocked_cards)

    for rule in cfg.rules:
        if rule.stage not in stages or rule.field not in df.columns:
            continue
        undecided = actions == ""
        if not np.any(undecided):
            break

        col = df[rule.field]
        if rule.operator == "in":
            targets = set(rule.value) if isinstance(rule.value, list) else set()
            if rule.field == "card_id":
                targets |= blocked
            if not targets:
                continue
            hit = undecided & col.astype(str).isin(targets).to_numpy()
        else:
            if isinstance(rule.value, list):
                continue
            vals = col.to_numpy(dtype=np.float64)
            thr = float(rule.value)
            if rule.operator == "gt":
                cond = vals > thr
            elif rule.operator == "gte":
                cond = vals >= thr
            elif rule.operator == "lt":
                cond = vals < thr
            elif rule.operator == "lte":
                cond = vals <= thr
            else:
                continue
            hit = undecided & (~np.isnan(vals)) & cond

        actions[hit] = rule.action
        reasons[hit] = rule.reason

    return actions, reasons
