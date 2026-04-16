"""
Dealer policy: draw from the shoe until the fixed rule says to stand.

Uses :class:`core.hand.Hand` totals and :class:`core.rules.TableRules` for
S17 vs H17. **Storage order** after the initial deal is **hole first, upcard
second** (see :meth:`Dealer.upcard`) — callers may take cards off the shoe in a
different physical order (e.g. upcard before hole in multi-seat) but must call
:meth:`add_card` in hole-then-up order so the face-up card stays at index ``1``.
"""

from __future__ import annotations

from core.card import Card
from core.hand import Hand
from core.rules import TableRules, default_table_rules
from core.shoe import Shoe


class Dealer:
    """
    Dealer with one :class:`Hand` and table rules for hit/stand on 17.

    Does not manage the initial deal or peek — callers add cards (hole, then
    upcard), then call :meth:`play`.
    """

    __slots__ = ("_hand", "_rules")

    def __init__(self, rules: TableRules | None = None) -> None:
        self._hand = Hand()
        self._rules: TableRules = default_table_rules() if rules is None else rules

    @property
    def hand(self) -> Hand:
        """The dealer's current hand."""
        return self._hand

    @property
    def rules(self) -> TableRules:
        """Table rules (S17/H17) used for :meth:`play`."""
        return self._rules

    def reset_hand(self) -> None:
        """Clear the hand for a new round."""
        self._hand = Hand()

    def add_card(self, card: Card) -> None:
        """Add a dealt card to the dealer's hand (in deal order)."""
        self._hand.add_card(card)

    def upcard(self) -> Card | None:
        """
        The face-up card when at least two cards are present.

        Convention: cards are stored **hole first, upcard second** (index ``1``
        is the upcard). If fewer than two cards, returns ``None``.
        """
        cards = self._hand.cards
        if len(cards) < 2:
            return None
        return cards[1]

    def final_total(self) -> int:
        """
        Best Blackjack total after drawing (same as :meth:`Hand.best_total`).

        Values above 21 indicate a bust.
        """
        return self._hand.best_total()

    def play(self, shoe: Shoe) -> None:
        """
        Draw from ``shoe`` until the dealer must stand under the active rules.

        - Hits while total is below 17.
        - On **soft 17**, hits only if the table uses H17 (dealer does *not*
          stand on soft 17); with S17 (``dealer_stands_on_soft_17``), stands.

        Raises:
            ValueError: If the hand is empty (nothing to complete).
            IndexError: Propagated if the shoe is empty mid-play.
        """
        if len(self._hand) == 0:
            raise ValueError("Dealer cannot play with an empty hand")

        while self._must_hit():
            self.add_card(shoe.deal())

    def _must_hit(self) -> bool:
        """True if the dealer must take another card."""
        hand = self._hand
        if hand.is_bust():
            return False

        total = hand.best_total()
        if total < 17:
            return True
        if total > 17:
            return False

        # Exactly 17: hard 17 stands; soft 17 depends on S17 vs H17.
        if not hand.is_soft():
            return False
        return not self._rules.dealer_stands_on_soft_17
