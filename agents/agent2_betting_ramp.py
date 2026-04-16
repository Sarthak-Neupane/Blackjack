"""
Count-based **betting ramp** for Agent 2 (Hi-Lo true count → stake size).

This module is intentionally simple so simulation reports can quote a fixed
table of “true-count band → target multiple of table minimum” without opaque
machine learning.

**Design**

1. Map the **current true count** (just before the bet) to a **target multiple**
   of the table minimum (e.g. 1× = \\$15, 2× = \\$30).
2. **Clamp** the target by **bankroll** (never bet more than you have).
3. **Snap** to the house ladder: choose the **largest** value in
   ``allowed_bets`` that is ≤ the clamped target. That respects **discrete chip
   increments** (e.g. \\$5 steps) because ``allowed_bets`` is built that way
   (see :func:`agents.agent3_betting_policy.default_allowed_bet_ladder`).

**Default ramp (floor on true count, Hi-Lo)**

The simulator should use the same true-count definition as
:class:`~agents.hilo_counter.HiLoCounter` (running count / decks remaining).

.. code-block:: text

    True count (TC)     Target = multiple × table minimum
    ----------------    -----------------------------------
    TC < 0              1×   — count unfavorable; stay at minimum
    0 ≤ TC < 2          1×   — neutral / slight edge; minimum (conservative)
    2 ≤ TC < 4          2×   — favorable
    4 ≤ TC < 6          3×   — strong
    TC ≥ 6              4×   — cap (keeps spread interpretable; adjust if needed)

With table minimum \\$15 and \\$5 chips, typical ladder picks are 15 → 30 → 45 → 60.

**Reporting**

For logs and papers, report: ``TC band``, ``target_multiplier``, ``raw_target``,
``after_bankroll_clamp``, and ``chosen_bet`` from ``allowed_bets``.
"""

from __future__ import annotations

from collections.abc import Sequence


def true_count_target_multiplier(true_count: float) -> float:
    """
    Map Hi-Lo **true count** to a **multiple of the table minimum** (before bankroll / ladder).

    Negative counts and the “neutral” band use **1×** so the player does not
    raise stakes when the remaining shoe is unfavorable or roughly fair.
    """
    tc = float(true_count)
    if tc < 0.0:
        return 1.0
    if tc < 2.0:
        return 1.0
    if tc < 4.0:
        return 2.0
    if tc < 6.0:
        return 3.0
    return 4.0


def select_bet_from_count_ramp(
    true_count: float,
    bankroll: float,
    table_min_bet: float,
    allowed_bets: Sequence[float],
    *,
    max_multiplier: float | None = None,
) -> float:
    """
    Choose one stake from ``allowed_bets`` using :func:`true_count_target_multiplier`.

    Args:
        true_count: Hi-Lo true count at bet time (after previous rounds’ counts).
        bankroll: Cash available **before** placing this bet (house may still cap).
        table_min_bet: Table minimum (e.g. 15).
        allowed_bets: Legal discrete bets, typically ascending chip increments.
        max_multiplier: Optional hard cap on the target multiple (default: ramp max 4×).

    Returns:
        One element of ``allowed_bets``, or the smallest available bet if the list
        is empty (fallback: ``table_min_bet``).
    """
    tmin = float(table_min_bet)
    br = float(bankroll)
    mult = true_count_target_multiplier(true_count)
    if max_multiplier is not None:
        mult = min(mult, float(max_multiplier))

    raw_target = tmin * mult
    # Bankroll: never propose more than we can cover for this wager.
    capped = min(raw_target, max(0.0, br))

    bets = sorted(float(b) for b in allowed_bets if float(b) <= br + 1e-9)
    if not bets:
        return tmin if tmin <= br + 1e-9 else 0.0

    chosen = bets[0]
    for b in bets:
        if b <= capped + 1e-9:
            chosen = b
    return chosen


def describe_ramp_row(true_count: float, *, table_min_bet: float | None = None) -> str:
    """One-line summary for logs (TC band → multiplier → example dollars if min given)."""
    m = true_count_target_multiplier(true_count)
    tc = float(true_count)
    band = (
        "TC<0"
        if tc < 0
        else "0≤TC<2"
        if tc < 2
        else "2≤TC<4"
        if tc < 4
        else "4≤TC<6"
        if tc < 6
        else "TC≥6"
    )
    if table_min_bet is not None:
        t = float(table_min_bet)
        return f"{band} | mult={m:.0f}× | target≈${m * t:.2f}"
    return f"{band} | mult={m:.0f}×"


__all__ = [
    "describe_ramp_row",
    "select_bet_from_count_ramp",
    "true_count_target_multiplier",
]
