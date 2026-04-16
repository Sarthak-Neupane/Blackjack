"""
Hi-Lo running count and true-count helpers for multi-deck Blackjack.

This module is the counting backbone for Agent 2. It does **not** decide
bets or actions; it only tracks what a player could infer from **publicly
visible** cards.

**Hi-Lo tags (standard):**

- Ranks 2–6: +1 (low cards leave the shoe)
- Ranks 7–9: 0 (neutral)
- 10, J, Q, K, A: −1 (high cards leave the shoe)

**True count** for a *d*-deck shoe::

    TC = running_count / decks_remaining

where ``decks_remaining = cards_remaining / 52`` (one deck = 52 cards).

Call :meth:`HiLoCounter.reset` whenever the shoe is reshuffled (running count
starts over at 0). Pass ``cards_remaining`` from the live :class:`core.shoe.Shoe`
when computing true count so it stays aligned with the engine.

**Important:** Only feed cards the player is allowed to see (player hands,
dealer upcard, revealed hole card, exposed split cards, etc.). Do not pass
cards still in the shoe or other hidden information.
"""

from __future__ import annotations

from collections.abc import Iterable

from config import settings
from core.card import Card, Rank


def hi_lo_tag(card: Card) -> int:
    """
    Hi-Lo count contribution for a single card.

    Args:
        card: A visible card from the table (not from the unseen shoe).

    Returns:
        +1, 0, or -1 according to standard Hi-Lo grouping.
    """
    r = card.rank
    if r in (
        Rank.TWO,
        Rank.THREE,
        Rank.FOUR,
        Rank.FIVE,
        Rank.SIX,
    ):
        return 1
    if r in (Rank.SEVEN, Rank.EIGHT, Rank.NINE):
        return 0
    # 10, J, Q, K, A
    return -1


def decks_remaining_from_cards_left(cards_remaining: int) -> float:
    """
    Convert cards left in the shoe to fractional decks (52 cards per deck).

    Used for true-count: ``running / decks_remaining_from_cards_left(...)``.

    Args:
        cards_remaining: From :attr:`core.shoe.Shoe.cards_remaining` (or
            equivalent). Must be non-negative.

    Returns:
        Fractional number of decks still in the shoe. Returns ``0.0`` if
        ``cards_remaining <= 0`` (true count is undefined; callers should
        avoid dividing in that situation).
    """
    if cards_remaining <= 0:
        return 0.0
    return cards_remaining / 52.0


class HiLoCounter:
    """
    Running Hi-Lo count since the last reshuffle.

    Thread this object through rounds and call :meth:`observe` only for cards
    that have been **dealt and exposed** to the player. On shoe
    :meth:`core.shoe.Shoe.reset`, call :meth:`reset` on this counter as well.
    """

    __slots__ = ("_running", "_num_decks")

    def __init__(self, num_decks: int | None = None) -> None:
        """
        Args:
            num_decks: Shoe size in decks (informational; defaults to
                :data:`config.settings.NUM_DECKS`). Does not affect math;
                true count uses ``cards_remaining`` passed at query time.
        """
        self._running: int = 0
        self._num_decks: int = settings.NUM_DECKS if num_decks is None else num_decks
        if self._num_decks < 1:
            raise ValueError("num_decks must be at least 1")

    @property
    def running_count(self) -> int:
        """Hi-Lo running count (integer sum of tags since last :meth:`reset`)."""
        return self._running

    @property
    def num_decks(self) -> int:
        """Configured shoe size (full shoe at start of a fresh shuffle)."""
        return self._num_decks

    def reset(self) -> None:
        """Clear running count — call when the shoe is shuffled / rebuilt."""
        self._running = 0

    def observe(self, card: Card) -> None:
        """
        Update the running count from one newly visible card.

        Idempotent only if you never double-count the same physical card;
        the caller must track what has already been seen.
        """
        self._running += hi_lo_tag(card)

    def observe_many(self, cards: Iterable[Card]) -> None:
        """Apply :meth:`observe` to each card (e.g. initial deal snapshot)."""
        for c in cards:
            self.observe(c)

    def true_count(self, cards_remaining: int) -> float:
        """
        True count given how many cards are left **before** the next deal
        from the shoe (or immediately after updating for observed cards,
        depending on your convention — be consistent with ``cards_remaining``).

        Typical usage after observing some cards::

            # After updating running count for all visible cards on the table,
            # read shoe.cards_remaining and pass it here.
            tc = counter.true_count(shoe.cards_remaining)

        If ``decks_remaining`` would be zero (empty shoe), returns ``0.0`` to
        avoid division blow-ups; at that point play usually stops for a shuffle.
        """
        d = decks_remaining_from_cards_left(cards_remaining)
        if d <= 0.0:
            return 0.0
        return self._running / d


__all__ = [
    "HiLoCounter",
    "decks_remaining_from_cards_left",
    "hi_lo_tag",
]
