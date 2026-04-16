"""
Version 1 **rule-based split policy** for :class:`~agents.agent3_ml.Agent3ML`.

**Design (v1):** Tabular Q-learning covers **HIT**, **STAND**, and **DOUBLE** only.
**SPLIT** is intentionally **not** learned: when splitting is legal, we use a fixed
chart inspired by multi-deck basic strategy (aligned with common 6-deck, S17, DAS
tables). This keeps full-rule Blackjack playable while RL focuses on non-split
decisions.

**Later versions** may add SPLIT to the Q-table or a separate learned policy;
call sites should use :func:`basic_strategy_split_decision` so the chart stays
in one place.

Dealer upcard encoding matches :func:`learning.state_encoder.encode_dealer_upcard_rank`:
``1`` = ace, ``2``–``9`` = pip, ``10`` = 10/J/Q/K.

Pair buckets match :func:`core.hand.pair_split_rank_value`: ``-1`` = ace,
``2``–``9`` = pip pairs, ``10`` = any ten-value pair (10/J/Q/K).
"""

from __future__ import annotations

from core.actions import SPLIT, PlayerAction
from core.card import Card
from core.hand import pair_split_rank_value
from core.round_manager import PlayerTurnContext
from learning.state_encoder import encode_dealer_upcard_rank

# --- Simplified basic-strategy split chart (v1) ---------------------------------
#
# Always split
#   A,A ; 8,8
# Never split (play as hard / double totals instead)
#   5,5 ; 10,10 (any ten-value pair)
# Conditional (dealer upcard index 1–10 as above)
#   2,2 / 3,3     → split vs dealer 2–7
#   4,4           → split vs dealer 5–6 (DAS assumed)
#   6,6           → split vs dealer 2–6
#   7,7           → split vs dealer 2–7
#   9,9           → split vs 2–6 and 8–9 ; do **not** split vs 7, 10, or A


def pair_basic_strategy_split_v1(pair_split_bucket: int, dealer_chart_rank: int) -> bool:
    """
    Return whether the v1 chart recommends **split** for this pair vs dealer.

    ``pair_split_bucket`` is one value from :func:`~core.hand.pair_split_rank_value`
    for either card in the pair. ``dealer_chart_rank`` is
    :func:`~learning.state_encoder.encode_dealer_upcard_rank` on the upcard.
    """
    d = dealer_chart_rank

    if pair_split_bucket == -1:  # aces
        return True
    if pair_split_bucket == 8:
        return True
    if pair_split_bucket == 5 or pair_split_bucket == 10:
        return False
    if pair_split_bucket in (2, 3):
        return 2 <= d <= 7
    if pair_split_bucket == 4:
        return d in (5, 6)
    if pair_split_bucket == 6:
        return 2 <= d <= 6
    if pair_split_bucket == 7:
        return 2 <= d <= 7
    if pair_split_bucket == 9:
        return d in (2, 3, 4, 5, 6, 8, 9)

    # Unmatched bucket (should not occur for standard pairs)
    return False


def basic_strategy_split_decision(ctx: PlayerTurnContext) -> PlayerAction | None:
    """
    If splitting is legal and the v1 chart says **split**, return :data:`~core.actions.SPLIT`.

    If the chart says **do not split** (or split is illegal), return ``None`` and
    the caller should choose among **HIT / STAND / DOUBLE** via Q-learning.

    SPLIT transitions are **not** backed up in the Q-table (see Agent 3 training).
    """
    if not ctx.can_split or len(ctx.player_cards) != 2:
        return None

    a, b = ctx.player_cards[0], ctx.player_cards[1]
    if pair_split_rank_value(a) != pair_split_rank_value(b):
        return None

    bucket = pair_split_rank_value(a)
    dealer_rank = encode_dealer_upcard_rank(ctx.dealer_upcard)

    if pair_basic_strategy_split_v1(bucket, dealer_rank):
        return SPLIT
    return None


def describe_split_chart_line(pair_bucket: int, dealer_upcard: Card) -> str:
    """One-line explanation for debugging (not used in play)."""
    d = encode_dealer_upcard_rank(dealer_upcard)
    want = pair_basic_strategy_split_v1(pair_bucket, d)
    return f"pair_bucket={pair_bucket} vs dealer_rank={d} -> {'SPLIT' if want else 'no split (use Q)'}"


__all__ = [
    "basic_strategy_split_decision",
    "describe_split_chart_line",
    "pair_basic_strategy_split_v1",
]
