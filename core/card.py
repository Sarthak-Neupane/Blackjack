"""
Playing card representation and helpers (rank, suit, Blackjack values).

Supports building hands and encoding for rules/agents. Aces expose two
possible contributions (1 and 11) so hand logic can total hands flexibly.
"""

from __future__ import annotations

from enum import Enum
from typing import Final


class Suit(str, Enum):
    """Standard French suits (short symbols for repr/logging)."""

    CLUBS = "C"
    DIAMONDS = "D"
    HEARTS = "H"
    SPADES = "S"


class Rank(str, Enum):
    """Rank labels as they appear on cards (10 is one token)."""

    ACE = "A"
    TWO = "2"
    THREE = "3"
    FOUR = "4"
    FIVE = "5"
    SIX = "6"
    SEVEN = "7"
    EIGHT = "8"
    NINE = "9"
    TEN = "10"
    JACK = "J"
    QUEEN = "Q"
    KING = "K"


# Iteration order for building a standard 52-card deck.
STANDARD_RANKS: Final[tuple[Rank, ...]] = (
    Rank.ACE,
    Rank.TWO,
    Rank.THREE,
    Rank.FOUR,
    Rank.FIVE,
    Rank.SIX,
    Rank.SEVEN,
    Rank.EIGHT,
    Rank.NINE,
    Rank.TEN,
    Rank.JACK,
    Rank.QUEEN,
    Rank.KING,
)

STANDARD_SUITS: Final[tuple[Suit, ...]] = (
    Suit.CLUBS,
    Suit.DIAMONDS,
    Suit.HEARTS,
    Suit.SPADES,
)


class Card:
    """
    One playing card: rank + suit.

    Blackjack scoring is not a single number for aces: use
    :meth:`blackjack_values` (or :attr:`is_ace`) from hand logic.
    """

    __slots__ = ("rank", "suit")

    def __init__(self, rank: Rank, suit: Suit) -> None:
        self.rank = rank
        self.suit = suit

    @property
    def is_ace(self) -> bool:
        """True if this card is an ace (flexible 1 or 11 in hand totals)."""
        return self.rank is Rank.ACE

    @property
    def is_ten_value(self) -> bool:
        """True for 10, J, Q, K (all count as 10 in Blackjack)."""
        return self.rank in (Rank.TEN, Rank.JACK, Rank.QUEEN, Rank.KING)

    def blackjack_values(self) -> tuple[int, ...]:
        """
        Possible contributions of this card to a hand total.

        Non-aces return a one-element tuple. Aces return ``(1, 11)`` so the
        caller can combine hands with soft/hard logic.
        """
        if self.is_ace:
            return (1, 11)
        if self.is_ten_value:
            return (10,)
        # Ranks TWO .. NINE: rank label matches pip value.
        return (int(self.rank.value),)

    def __repr__(self) -> str:
        return f"Card({self.rank.value}{self.suit.value})"

    def __str__(self) -> str:
        return f"{self.rank.value}{self.suit.value}"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Card):
            return NotImplemented
        return self.rank == other.rank and self.suit == other.suit

    def __hash__(self) -> int:
        return hash((self.rank, self.suit))
