"""
Multi-deck (6), S17, DAS **basic strategy** play for visible player vs dealer upcard.

Used by :class:`~agents.agent2_counting.Agent2Counting` as the default policy before
count-based deviations. Split recommendations reuse
:func:`agents.agent3_split_policy.basic_strategy_split_decision` so pair logic
matches the rest of the project.

This is not an exhaustive casino chart (no surrender; insurance ignored). It is
consistent with common Wizard-of-Odds-style tables for the configured rules.
"""

from __future__ import annotations

from core.actions import DOUBLE, HIT, PlayerAction, SPLIT, STAND
from core.hand import Hand
from core.round_manager import PlayerTurnContext
from learning.state_encoder import encode_dealer_upcard_rank

from agents.agent3_split_policy import basic_strategy_split_decision


def _coerce_to_legal(ctx: PlayerTurnContext, action: PlayerAction) -> PlayerAction:
    """If the chart asks for an illegal action, fall back to hit or stand."""
    if action is SPLIT and ctx.can_split:
        return SPLIT
    if action is SPLIT:
        action = HIT
    if action is DOUBLE:
        if ctx.can_double:
            return DOUBLE
        return HIT if ctx.can_hit else STAND
    if action is HIT and not ctx.can_hit:
        return STAND
    if action is STAND and not ctx.can_stand:
        return HIT if ctx.can_hit else STAND
    return action


# Public alias for Agent 2 and tests.
coerce_to_legal = _coerce_to_legal


def basic_strategy_action_no_split(ctx: PlayerTurnContext) -> PlayerAction:
    """
    HIT / STAND / DOUBLE only — pair/split decisions must be resolved separately.

    Callers that want full basic strategy (including split) should use
    :func:`basic_strategy_action`.
    """
    h = Hand(ctx.player_cards)
    d = encode_dealer_upcard_rank(ctx.dealer_upcard)
    can_double = ctx.can_double

    if h.is_soft() and h.best_total() <= 21:
        act = _soft_total_strategy(h.best_total(), d, can_double)
        return _coerce_to_legal(ctx, act)

    total = h.best_total()
    act = _hard_total_strategy(total, d, can_double)
    return _coerce_to_legal(ctx, act)


def basic_strategy_action(ctx: PlayerTurnContext) -> PlayerAction:
    """
    Return HIT / STAND / DOUBLE / SPLIT for one decision using basic strategy.

    Respects :attr:`~core.round_manager.PlayerTurnContext.can_double` /
    ``can_split`` / ``can_hit`` via :func:`_coerce_to_legal`.
    """
    split = basic_strategy_split_decision(ctx)
    if split is not None:
        return _coerce_to_legal(ctx, split)
    return basic_strategy_action_no_split(ctx)


def _hard_total_strategy(total: int, d: int, can_double: bool) -> PlayerAction:
    """Hard totals (pair paths already handled)."""
    if total <= 8:
        return HIT
    if total == 9:
        if can_double and 3 <= d <= 6:
            return DOUBLE
        return HIT
    if total == 10:
        if can_double and d not in (1, 10):  # double vs 2–9
            return DOUBLE
        return HIT
    if total == 11:
        return DOUBLE if can_double else HIT
    if total == 12:
        if 4 <= d <= 6:
            return STAND
        return HIT
    if 13 <= total <= 16:
        if 2 <= d <= 6:
            return STAND
        return HIT
    return STAND


def _soft_total_strategy(soft_total: int, d: int, can_double: bool) -> PlayerAction:
    """Soft 13–21 (ace counted as 11 where applicable)."""
    if soft_total <= 17:
        if soft_total in (13, 14):
            if can_double and 5 <= d <= 6:
                return DOUBLE
            return HIT
        if soft_total in (15, 16):
            if can_double and 4 <= d <= 6:
                return DOUBLE
            return HIT
        if soft_total == 17:
            if can_double and 3 <= d <= 6:
                return DOUBLE
            return HIT
    if soft_total == 18:
        if can_double and 3 <= d <= 6:
            return DOUBLE
        if d in (2, 7, 8):
            return STAND
        if d in (1, 9, 10):
            return HIT
        return STAND
    if soft_total == 19:
        if can_double and d == 6:
            return DOUBLE
        return STAND
    return STAND


def apply_count_deviations_v1(
    ctx: PlayerTurnContext,
    true_count: float,
    base_action: PlayerAction,
) -> PlayerAction:
    """
    A **small, practical** subset of count-based deviations (Hi-Lo true count).

    Version 1 applies only when the base policy is the pure basic-strategy action
    from :func:`basic_strategy_action`. These are common “Illustrious 18”-style
    plays; we intentionally omit insurance (disabled in settings) and many
    borderline index plays.

    **Deviations (true count ``TC``):**

    #. **Hard 16 vs dealer 10** (not 8,8 split — those split first): **STAND**
       if ``TC >= 0``; else keep base (usually HIT).
    #. **Hard 15 vs dealer 10**: **STAND** if ``TC >= +4``; else HIT.
    #. **Hard 10 vs dealer 10**: **DOUBLE** if ``TC >= +4`` and doubling is legal;
       else keep base (HIT).
    #. **Hard 12 vs dealer 2**: **STAND** if ``TC >= +3``; else HIT.
    #. **Hard 12 vs dealer 3**: **STAND** if ``TC >= +2``; else HIT.

    If a deviation asks for an illegal action, the caller should coerce with
    :func:`coerce_to_legal`.
    """
    h = Hand(ctx.player_cards)
    d = encode_dealer_upcard_rank(ctx.dealer_upcard)

    # Only hard-total deviation cases (split / soft paths unchanged here).
    if h.is_soft():
        return base_action

    total = h.best_total()
    # Dealer “ten” includes 10/J/Q/K.
    is_vs_ten = d == 10

    if total == 16 and is_vs_ten and true_count >= 0.0:
        return STAND

    if total == 15 and is_vs_ten and true_count >= 4.0:
        return STAND

    if total == 10 and is_vs_ten and true_count >= 4.0:
        return DOUBLE

    if total == 12 and d == 2 and true_count >= 3.0:
        return STAND

    if total == 12 and d == 3 and true_count >= 2.0:
        return STAND

    return base_action


__all__ = [
    "apply_count_deviations_v1",
    "basic_strategy_action",
    "basic_strategy_action_no_split",
    "coerce_to_legal",
]
