"""
Player or dealer hand: cards, soft/hard totals, natural blackjack, bust, pairs.

Pure evaluation only — no betting round or dealer flow. Split eligibility
uses casino-style rank buckets (10/J/Q/K match; aces match each other).
"""

from __future__ import annotations

from collections.abc import Iterable

from core.card import Card, Rank

# Sentinel for pair-split matching: all aces share one bucket.
_PAIR_SPLIT_ACE_BUCKET: int = -1


def pair_split_rank_value(card: Card) -> int:
    """
    Rank bucket used to decide if two cards can be split as a pair.

    All ten-value cards (10, J, Q, K) map to ``10``. All aces map to the same
    bucket. Other ranks use their pip value (2–9). This matches common U.S.
    casino split rules (e.g. 10 and J may be split together).
    """
    if card.is_ace:
        return _PAIR_SPLIT_ACE_BUCKET
    if card.is_ten_value:
        return 10
    return int(card.rank.value)


class Hand:
    """
    A Blackjack hand: ordered list of cards with derived totals and flags.

    Works for both player and dealer: same scoring rules; round logic
    elsewhere decides splits, doubles, and whether a two-card 21 pays 3:2.
    """

    __slots__ = ("_cards",)

    def __init__(self, cards: Iterable[Card] | None = None) -> None:
        self._cards: list[Card] = list(cards) if cards is not None else []

    def add_card(self, card: Card) -> None:
        """Add a card to the hand (append to the visible sequence)."""
        self._cards.append(card)

    @property
    def cards(self) -> tuple[Card, ...]:
        """Current cards, in order dealt."""
        return tuple(self._cards)

    def __len__(self) -> int:
        return len(self._cards)

    def hard_total(self) -> int:
        """
        Total with every ace counting as 1 (the minimal sum configuration).

        Useful as a baseline; ``best_total`` upgrades aces when it stays at
        or below 21.
        """
        total = 0
        for card in self._cards:
            if card.is_ace:
                total += 1
            elif card.is_ten_value:
                total += 10
            else:
                total += int(card.rank.value)
        return total

    def best_total(self) -> int:
        """
        Standard casino total: start from :meth:`hard_total`, then add 10
        once per ace while the running sum stays at or below 21.

        If the hand cannot be scored at 21 or below, this value is greater
        than 21 (bust).
        """
        total = self.hard_total()
        aces = sum(1 for c in self._cards if c.is_ace)
        for _ in range(aces):
            if total + 10 <= 21:
                total += 10
        return total

    def is_soft(self) -> bool:
        """
        True if at least one ace is counted as 11 in the :meth:`best_total`
        sense and that total is at most 21.

        Empty or bust hands are not soft.
        """
        if not self._cards:
            return False
        best = self.best_total()
        if best > 21:
            return False
        return best > self.hard_total()

    def is_blackjack(self) -> bool:
        """
        Natural 21 on exactly two cards (ace + ten-value).

        After splits, a two-card 21 is usually not "blackjack" for payout —
        that distinction belongs to round/payout logic, not this class.
        """
        if len(self._cards) != 2:
            return False
        return self.best_total() == 21 and not self.is_bust()

    def is_bust(self) -> bool:
        """True if no way to score the hand at 21 or below (over 21)."""
        if not self._cards:
            return False
        return self.best_total() > 21

    def is_pair_for_split(self) -> bool:
        """
        True if the hand has exactly two cards that form a splittable pair.

        Uses :func:`pair_split_rank_value` (10/J/Q/K equivalent; aces pair).
        """
        if len(self._cards) != 2:
            return False
        a, b = self._cards[0], self._cards[1]
        return pair_split_rank_value(a) == pair_split_rank_value(b)

    def pair_split_ranks(self) -> tuple[Rank, Rank] | None:
        """If there are exactly two cards, return their ranks; else ``None``."""
        if len(self._cards) != 2:
            return None
        return (self._cards[0].rank, self._cards[1].rank)

    def pair_split_values(self) -> tuple[int, int] | None:
        """
        Pair-split bucket values for the two cards, if exactly two cards.

        Handy for debugging or agents; ``None`` if not two cards.
        """
        if len(self._cards) != 2:
            return None
        return (
            pair_split_rank_value(self._cards[0]),
            pair_split_rank_value(self._cards[1]),
        )

    def summary(self) -> str:
        """Compact human-readable line for logging (cards + totals + flags)."""
        parts = [str(c) for c in self._cards]
        cards_part = " ".join(parts) if parts else "(empty)"
        if not self._cards:
            return f"Hand({cards_part})"
        flags: list[str] = [
            f"hard={self.hard_total()}",
            f"best={self.best_total()}",
        ]
        if self.is_soft():
            flags.append("soft")
        if self.is_blackjack():
            flags.append("BJ")
        if self.is_bust():
            flags.append("bust")
        if self.is_pair_for_split():
            flags.append("pair")
        return f"Hand({cards_part}) | " + ", ".join(flags)

    def __repr__(self) -> str:
        inner = ", ".join(repr(c) for c in self._cards)
        return f"Hand([{inner}])"
