"""
Multi-deck shoe with shuffle, dealing, penetration, and reshuffle threshold.

Uses :mod:`config.settings` for deck count and when to reshuffle (e.g. 80%
of the shoe dealt). Pass a dedicated :class:`random.Random` instance for
reproducible simulations.
"""

from __future__ import annotations

import random
from config import settings
from core.card import Card, STANDARD_RANKS, STANDARD_SUITS


class Shoe:
    """
    A shuffled multi-deck shoe.

    Cards are dealt in order from the shuffled sequence. Penetration is the
    fraction of cards that have been dealt. Reshuffle is requested once
    penetration reaches ``RESHUFFLE_PENETRATION`` from settings (default 0.80).
    """

    __slots__ = (
        "_cards",
        "_dealt_count",
        "_num_decks",
        "_reshuffle_penetration",
        "_rng",
    )

    def __init__(
        self,
        num_decks: int | None = None,
        *,
        rng: random.Random | None = None,
        reshuffle_penetration: float | None = None,
    ) -> None:
        """
        Build, shuffle, and prepare a new shoe.

        Args:
            num_decks: Decks in the shoe; defaults to :data:`config.settings.NUM_DECKS`.
            rng: Random source for shuffling; default ``random.Random()``.
                 Pass ``random.Random(seed)`` for deterministic runs.
            reshuffle_penetration: Fraction of shoe dealt before
                :meth:`should_reshuffle` is True; defaults to
                :data:`config.settings.RESHUFFLE_PENETRATION`.
        """
        self._num_decks: int = settings.NUM_DECKS if num_decks is None else num_decks
        if self._num_decks < 1:
            raise ValueError("num_decks must be at least 1")

        self._rng: random.Random = rng if rng is not None else random.Random()
        self._reshuffle_penetration: float = (
            settings.RESHUFFLE_PENETRATION
            if reshuffle_penetration is None
            else reshuffle_penetration
        )
        if not 0.0 < self._reshuffle_penetration <= 1.0:
            raise ValueError("reshuffle_penetration must be in (0, 1]")

        self._cards: list[Card] = []
        self._dealt_count: int = 0
        self._build_and_shuffle()

    @property
    def num_decks(self) -> int:
        """Number of decks in this shoe."""
        return self._num_decks

    @property
    def total_cards(self) -> int:
        """Total cards in a full shoe (52 * num_decks)."""
        return len(self._cards)

    @property
    def cards_dealt(self) -> int:
        """How many cards have been dealt since the last reset."""
        return self._dealt_count

    @property
    def cards_remaining(self) -> int:
        """Cards left before the shoe is exhausted."""
        return self.total_cards - self._dealt_count

    def penetration(self) -> float:
        """
        Fraction of the shoe that has been dealt, in ``[0, 1]``.

        Returns 0 before any deal; approaches 1 as the shoe is exhausted.
        """
        if self.total_cards == 0:
            return 0.0
        return self._dealt_count / self.total_cards

    def should_reshuffle(self) -> bool:
        """
        True when penetration has reached the configured threshold (e.g. 80%).

        Also True if the shoe is empty (100% dealt).
        """
        return self.penetration() >= self._reshuffle_penetration - 1e-15

    def deal(self) -> Card:
        """
        Deal one card from the top of the shuffled shoe.

        Raises:
            IndexError: If no cards remain.
        """
        if self._dealt_count >= self.total_cards:
            raise IndexError("Cannot deal from an empty shoe")
        card = self._cards[self._dealt_count]
        self._dealt_count += 1
        return card

    def reset(self) -> None:
        """
        Rebuild the shoe with the same parameters, shuffle, and clear dealt count.

        Use after a reshuffle point in the casino simulation.
        """
        self._build_and_shuffle()

    def _build_and_shuffle(self) -> None:
        """Create all cards for ``num_decks`` standard decks and shuffle."""
        self._cards = []
        for _ in range(self._num_decks):
            for suit in STANDARD_SUITS:
                for rank in STANDARD_RANKS:
                    self._cards.append(Card(rank=rank, suit=suit))
        self._dealt_count = 0
        self._rng.shuffle(self._cards)
