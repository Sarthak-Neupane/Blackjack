"""
Rewards for Agent 3 tabular Q-learning derived from round outcomes.

**Design (v1)** — The simulator already exposes net **bankroll change** per round as
:class:`~core.round_manager.RoundResult`.total_reward (sum of per-hand payouts).
That value **is** economic profit for the round: positive when the player wins money,
negative when they lose. Using it as the **terminal learning signal** (possibly
spread across TD updates in the training loop) aligns the agent with the same
objective a human cares about: grow bankroll.

Intermediate time steps within a hand can use **0** reward; only the aggregate
outcome (or per-sub-hand totals if you split credit in the trainer) needs this
module. Normalization is optional so updates stay comparable when bet sizes vary.
"""

from __future__ import annotations

from typing import Literal

from core.round_manager import RoundResult

# ---------------------------------------------------------------------------
# Primary API
# ---------------------------------------------------------------------------


def learning_reward(
    round_result: RoundResult,
    *,
    normalize_by_bet: bool = False,
) -> float:
    """
    Default reward signal for learning from a completed round.

    Returns :attr:`~core.round_manager.RoundResult.total_reward`, i.e. the net
    **profit** (bankroll delta) for the round — no extra shaping.

    If ``normalize_by_bet`` is True, divides by :attr:`RoundResult.bet_size` so
    the signal is roughly “return per unit wagered” on the main spot (useful if
    you combine rounds with different minimum bets or want step sizes invariant
    to stake). The default keeps **raw dollars** so it stays easy to interpret.
    """
    profit = float(round_result.total_reward)
    if not normalize_by_bet:
        return profit
    denom = max(float(round_result.bet_size), 1e-9)
    return profit / denom


# ---------------------------------------------------------------------------
# Alternatives (swap in experiments without changing the core trainer)
# ---------------------------------------------------------------------------


def reward_raw_profit(round_result: RoundResult) -> float:
    """Unmodified net profit for the round (same as ``learning_reward`` without normalization)."""
    return float(round_result.total_reward)


def reward_scaled(round_result: RoundResult, scale: float) -> float:
    """Linear scaling of profit (e.g. down-weight noise or match Q-value magnitude)."""
    return float(round_result.total_reward) * float(scale)


def reward_risk_adjusted(
    round_result: RoundResult,
    *,
    method: Literal["per_bet", "per_hand_count"] = "per_bet",
) -> float:
    """
    Simple risk-style scaling (placeholder for richer metrics later).

    - **per_bet** — profit divided by ``bet_size`` (exposure proxy for a single spot).
    - **per_hand_count** — profit divided by number of sub-hands (splits dilute risk).

    This is not a full Sharpe ratio; it only rescales the same profit signal.
    """
    profit = float(round_result.total_reward)
    if method == "per_bet":
        return profit / max(float(round_result.bet_size), 1e-9)
    n = max(len(round_result.subhands), 1)
    return profit / n


def step_reward_zero() -> float:
    """Explicit zero reward between terminal payouts (v1 within-hand signal)."""
    return 0.0
