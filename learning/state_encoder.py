"""
Discrete state encoding for tabular Q-learning (Agent 3).

Uses only table-visible information: the player's cards (as in
:class:`~core.round_manager.PlayerTurnContext`), dealer upcard, legal actions,
and optional bankroll / bet buckets. No shoe order, penetration, or hidden cards.
"""

from __future__ import annotations

from typing import Final, TypeAlias

from config import settings
from core.card import Card
from core.hand import Hand
from core.round_manager import PlayerTurnContext

# Bump when :func:`encode_decision_state` tuple layout or semantics change (see policy files).
STATE_ENCODING_VERSION: Final[str] = "1"

# Hashable key for dicts / Q-tables: all entries are small ints.
DecisionStateTuple: TypeAlias = tuple[int, int, int, int, int, int, int, int]

# Buckets when bankroll / bet are omitted (caller does not supply them).
_BUCKET_UNKNOWN: int = -1


def encode_dealer_upcard_rank(card: Card) -> int:
    """
    Dealer upcard as a single index for strategy charts.

    Returns ``1`` for ace, ``2``–``9`` for pip cards, ``10`` for 10/J/Q/K.
    """
    if card.is_ace:
        return 1
    if card.is_ten_value:
        return 10
    return int(card.rank.value)


def _player_observable_hand(player_cards: tuple[Card, ...]) -> Hand:
    """Build a hand from visible cards only (no shoe or hole information)."""
    return Hand(player_cards)


def encode_decision_state(
    ctx: PlayerTurnContext,
    *,
    bankroll: float | None = None,
    current_bet: float | None = None,
    table_min_bet: float | None = None,
) -> DecisionStateTuple:
    """
    Encode one playing decision into a fixed-length, hashable tuple of ints.

    Components (in order):

    #. **player_total** — :meth:`~core.hand.Hand.best_total` from visible cards,
       capped at ``22`` for any bust total (22+).
    #. **is_soft** — ``1`` if the visible hand is soft, else ``0``.
    #. **is_pair** — ``1`` if two cards form a splittable pair (same rule as
       the table), else ``0``.
    #. **dealer_up** — :func:`encode_dealer_upcard_rank` on the upcard.
    #. **can_double** — ``1`` if ``ctx.can_double``, else ``0``.
    #. **can_split** — ``1`` if ``ctx.can_split``, else ``0``.
    #. **bankroll_bucket** — :func:`bucket_bankroll` or :data:`_BUCKET_UNKNOWN`.
    #. **bet_bucket** — :func:`bucket_bet_vs_table_min` or :data:`_BUCKET_UNKNOWN`.

    Uses ``ctx.player_cards`` (immutable snapshot), not the mutable hand object,
    so the encoding matches what the player can see at decision time.

    Args:
        ctx: Round-manager decision context (observable fields only).
        bankroll: Current bankroll; if omitted, bankroll bucket is ``-1``.
        current_bet: Wager on this hand; if omitted, bet bucket is ``-1``.
        table_min_bet: Table minimum for bet ratio; defaults to ``settings.TABLE_MIN_BET``.
    """
    tmin = float(settings.TABLE_MIN_BET if table_min_bet is None else table_min_bet)
    cards = ctx.player_cards
    h = _player_observable_hand(cards)
    raw_total = h.best_total()
    total = min(raw_total, 22)

    is_soft = 1 if (not h.is_bust() and h.is_soft()) else 0
    is_pair = (
        1
        if (len(cards) == 2 and h.is_pair_for_split())
        else 0
    )

    dealer = encode_dealer_upcard_rank(ctx.dealer_upcard)
    dbl = 1 if ctx.can_double else 0
    spl = 1 if ctx.can_split else 0

    br_b: int
    if bankroll is None:
        br_b = _BUCKET_UNKNOWN
    else:
        br_b = bucket_bankroll(bankroll)

    bet_b: int
    if current_bet is None:
        bet_b = _BUCKET_UNKNOWN
    else:
        bet_b = bucket_bet_vs_table_min(current_bet, tmin)

    return (total, is_soft, is_pair, dealer, dbl, spl, br_b, bet_b)


def bucket_bankroll(bankroll: float) -> int:
    """
    Coarse bankroll bins for value betting / risk shaping (0 = lowest tier).

    Edges are fixed and explainable; adjust later if training data suggests
    finer bins.
    """
    b = max(0.0, float(bankroll))
    if b < 100:
        return 0
    if b < 300:
        return 1
    if b < 600:
        return 2
    if b < 1200:
        return 3
    return 4


def bucket_bet_vs_table_min(current_bet: float, table_min_bet: float) -> int:
    """
    Bet size relative to table minimum: ``0`` ≈ min, higher = larger multiples.

    Bucket ``3`` means more than triple the posted minimum (e.g. big spreads).
    """
    tmin = max(float(table_min_bet), 1e-9)
    ratio = max(0.0, float(current_bet)) / tmin
    if ratio <= 1.0 + 1e-6:
        return 0
    if ratio <= 2.0:
        return 1
    if ratio <= 3.0:
        return 2
    return 3


def encode_bet_sizing_state(
    bankroll: float,
    table_min_bet: float,
    *,
    table_max_bet: float | None = None,
) -> tuple[int, int, int]:
    """
    Separate compact state for bet-sizing policies (no card information).

    Returns ``(bankroll_bucket, table_min_bucket, table_max_bucket)``.

    - **bankroll_bucket** — :func:`bucket_bankroll`.
    - **table_min_bucket** — quantizes ``table_min_bet`` into a few tiers.
    - **table_max_bucket** — ``0`` if ``table_max_bet`` is unknown; else a coarse bin.

    No shoe or count information; pass only what the player may know from the
    table placard and their own stack.
    """
    br = bucket_bankroll(bankroll)
    tmin_bin = _bucket_table_stake(table_min_bet)
    if table_max_bet is None:
        tmax_bin = 0
    else:
        tmax_bin = _bucket_table_stake(float(table_max_bet))
    return (br, tmin_bin, tmax_bin)


def _bucket_table_stake(stake: float) -> int:
    """Few bins for dollar amounts on table limits (explainable thresholds)."""
    s = max(0.0, float(stake))
    if s < 25:
        return 0
    if s < 100:
        return 1
    if s < 500:
        return 2
    return 3
