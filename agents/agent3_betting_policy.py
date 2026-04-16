"""
Betting policy interfaces and legal bet helpers for Agent 3.

Action play (HIT / STAND / DOUBLE) stays **tabular Q-learning**. Bet sizing is a
separate concern so a **learned** betting policy can be swapped in later
without changing the Q-table or :class:`~agents.agent3_ml.Agent3ML` play logic.

Project bet interpretation:

* Chip denominations are fixed at ``$5``, ``$10``, ``$25``.
* Table minimum is ``$15`` (config default).
* No table maximum.
* Bet cannot exceed bankroll.
* All-in is allowed (exact bankroll amount, even if not chip-constructible).

Helpers here generate legal bets under those rules.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from config import settings


DEFAULT_CHIP_DENOMINATIONS: tuple[float, ...] = (5.0, 10.0, 25.0)


@runtime_checkable
class BettingPolicy(Protocol):
    """Contract for any Agent 3 bet sizer (rule-based now, learned later)."""

    def select_bet(
        self,
        bankroll: float,
        table_min_bet: float,
        allowed_bets: Sequence[float],
        *,
        public_context: Mapping[str, object] | None = None,
    ) -> float:
        """Return one stake from ``allowed_bets`` (already discrete / legal)."""
        ...


def quantize_to_chip_increment(amount: float, *, increment: float, minimum: float) -> float:
    """Round ``amount`` up to the nearest multiple of ``increment`` at or above ``minimum``."""
    inc = float(increment)
    if inc <= 0:
        raise ValueError("increment must be positive")
    lo = float(minimum)
    if amount <= lo:
        return lo
    steps = (amount - lo) / inc
    n = int(steps) if abs(steps - int(steps)) < 1e-9 else int(steps) + 1
    return round(lo + n * inc, 2)


def default_allowed_bet_ladder(
    table_min_bet: float,
    *,
    chip_increment: float | None = None,
    max_bet: float | None = None,
) -> tuple[float, ...]:
    """
    Backward-compatible finite ladder for callers that still need a static list.

    Uses chip-constructible totals under the project denominations. ``chip_increment``
    is accepted for compatibility but ignored by design (denominations are fixed).
    """
    del chip_increment
    tmin = float(table_min_bet)
    cap = float(max_bet) if max_bet is not None else 500.0
    return tuple(constructible_bets_up_to(cap, table_min_bet=tmin))


def constructible_bets_up_to(
    max_bet: float,
    *,
    table_min_bet: float | None = None,
    chip_denominations: Sequence[float] = DEFAULT_CHIP_DENOMINATIONS,
) -> list[float]:
    """
    All chip-constructible totals in ``[table_min_bet, max_bet]``.

    Uses unbounded coin reachability in cents for correctness if denominations ever
    change. Returned values are sorted and unique.
    """
    tmin = float(settings.TABLE_MIN_BET if table_min_bet is None else table_min_bet)
    cap = float(max_bet)
    if cap + 1e-9 < tmin:
        return []
    denoms = sorted({int(round(100 * float(d))) for d in chip_denominations if float(d) > 0})
    if not denoms:
        return []

    min_c = int(round(100 * tmin))
    cap_c = int(round(100 * cap))
    reachable = [False] * (cap_c + 1)
    reachable[0] = True
    for amt in range(cap_c + 1):
        if not reachable[amt]:
            continue
        for d in denoms:
            nxt = amt + d
            if nxt <= cap_c:
                reachable[nxt] = True

    out: list[float] = []
    for c in range(min_c, cap_c + 1):
        if reachable[c]:
            out.append(round(c / 100.0, 2))
    return out


def legal_bets_for_bankroll(
    bankroll: float,
    *,
    table_min_bet: float | None = None,
    chip_denominations: Sequence[float] = DEFAULT_CHIP_DENOMINATIONS,
    allow_all_in: bool = True,
) -> list[float]:
    """
    Legal bets for a specific bankroll under project rules.

    Includes:
    - chip-constructible totals <= bankroll and >= table minimum
    - exact bankroll all-in (if ``allow_all_in`` and bankroll > 0), even when it
      does not meet table minimum or chip-constructibility.
    """
    br = round(float(bankroll), 2)
    tmin = float(settings.TABLE_MIN_BET if table_min_bet is None else table_min_bet)
    if br <= 0:
        return []
    out = constructible_bets_up_to(
        br,
        table_min_bet=tmin,
        chip_denominations=chip_denominations,
    )
    if allow_all_in and br > 0:
        if all(abs(b - br) > 1e-9 for b in out):
            out.append(br)
            out.sort()
    return out


@dataclass
class RuleBasedBettingPolicyV1:
    """
    Placeholder **rule-based** tiers (not learned).

    Tier **targets** (before intersecting ``allowed_bets``):

    * **Minimum:** ``table_min_bet`` (e.g. $15).
    * **Moderate:** ``moderate_multiplier × table_min_bet`` (default 2× → $30).
    * **Aggressive:** ``aggressive_multiplier × table_min_bet`` (default 3× → $45).

    Tier **selection** by bankroll (defaults):

    * bankroll ``<`` ``threshold_moderate`` → aim for minimum tier.
    * ``threshold_moderate`` ≤ bankroll ``<`` ``threshold_aggressive`` → moderate.
    * bankroll ≥ ``threshold_aggressive`` → aggressive (if bankroll can cover the pick).

    The final bet is the **largest** value in ``allowed_bets`` that is ≤ bankroll
    and ≤ the tier target (snapped ladder). If nothing is ≤ target, falls back to
    the smallest legal bet (table minimum in ``allowed_bets``).
    """

    chip_increment: float | None = None
    moderate_multiplier: float = 2.0
    aggressive_multiplier: float = 3.0
    threshold_moderate: float = 75.0
    threshold_aggressive: float = 200.0

    def _inc(self) -> float:
        return float(settings.BET_CHIP_INCREMENT if self.chip_increment is None else self.chip_increment)

    def tier_goal(self, table_min_bet: float, bankroll: float) -> tuple[str, float]:
        """Return (tier_name, target_amount) before intersecting allowed bets."""
        tmin = float(table_min_bet)
        inc = self._inc()
        if bankroll < self.threshold_moderate:
            return ("min", tmin)
        if bankroll < self.threshold_aggressive:
            g = quantize_to_chip_increment(
                tmin * self.moderate_multiplier,
                increment=inc,
                minimum=tmin,
            )
            return ("moderate", g)
        g = quantize_to_chip_increment(
            tmin * self.aggressive_multiplier,
            increment=inc,
            minimum=tmin,
        )
        return ("aggressive", g)

    def select_bet(
        self,
        bankroll: float,
        table_min_bet: float,
        allowed_bets: Sequence[float],
        *,
        public_context: Mapping[str, object] | None = None,
    ) -> float:
        del public_context
        br = float(bankroll)
        tmin = float(table_min_bet)
        if not allowed_bets:
            return min(tmin, br)

        legal = sorted(
            {round(float(b), 2) for b in allowed_bets if float(b) <= br + 1e-9 and float(b) + 1e-9 >= tmin}
        )
        if not legal:
            return min(round(float(b), 2) for b in allowed_bets)

        _name, goal = self.tier_goal(tmin, br)
        at_or_under = [b for b in legal if b <= goal + 1e-9]
        if at_or_under:
            return max(at_or_under)
        return legal[0]


class LearnedBettingPolicyPlaceholder:
    """
    Reserved for a future **learned** bet policy (e.g. separate Q or regression).

    Not implemented — subclass or replace with a concrete policy that implements
    :class:`BettingPolicy`.
    """

    def select_bet(
        self,
        bankroll: float,
        table_min_bet: float,
        allowed_bets: Sequence[float],
        *,
        public_context: Mapping[str, object] | None = None,
    ) -> float:
        raise NotImplementedError("Learned betting is not implemented yet; use RuleBasedBettingPolicyV1.")


__all__ = [
    "DEFAULT_CHIP_DENOMINATIONS",
    "BettingPolicy",
    "LearnedBettingPolicyPlaceholder",
    "RuleBasedBettingPolicyV1",
    "constructible_bets_up_to",
    "default_allowed_bet_ladder",
    "legal_bets_for_bankroll",
    "quantize_to_chip_increment",
]
