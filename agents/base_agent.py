"""
Abstract base for blackjack agents: betting, per-decision play, and feedback.

Subclasses implement concrete behavior (basic strategy, counting, Q-learning, etc.).
The simulator calls these hooks in order: optional round preamble, bet sizing,
repeated :meth:`choose_action` during the round, then :meth:`observe_round_result`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

from core.actions import PlayerAction
from core.card import Card
from core.round_manager import PlayerTurnContext, RoundResult

# Alias for readability in agent code; same type the round manager passes in.
DecisionContext = PlayerTurnContext


class BaseAgent(ABC):
    """
    Interface for all player agents.

    Call sequence for a typical simulation loop (single player):

    #. :meth:`reset_for_new_shoe` — fresh shoe or reshuffle
    #. Before each round: :meth:`observe_round_start` (optional table/shoe context)
    #. :meth:`choose_bet` — stake for the coming round
    #. During the round: :meth:`choose_action` once per decision point
    #. After the round: :meth:`observe_round_result` — outcomes and rewards for learning
    """

    @abstractmethod
    def reset_for_new_shoe(self) -> None:
        """
        Clear or reinitialize internal state that depends on the current shoe.

        Card counters reset running counts; ML agents may clear per-shoe buffers.
        Not called between ordinary rounds on the same shoe.
        """

    @abstractmethod
    def observe_round_start(
        self,
        *,
        shoe_penetration: float | None = None,
        public_context: Mapping[str, Any] | None = None,
    ) -> None:
        """
        Optional hook before betting for the next round.

        ``shoe_penetration`` is the fraction of the shoe already dealt (0–1) if
        the simulator provides it. ``public_context`` holds extra table-visible
        data (e.g. true count estimates, tournament state) without leaking hidden
        cards. Basic-strategy agents can ignore both.
        """

    @abstractmethod
    def choose_bet(
        self,
        bankroll: float,
        table_min_bet: float,
        allowed_bets: Sequence[float],
        public_context: Mapping[str, Any] | None = None,
    ) -> float:
        """
        Return the wager for the upcoming round.

        Args:
            bankroll: Current bankroll before the bet is placed.
            table_min_bet: House minimum for this table.
            allowed_bets: Discrete or quantized bet sizes the house accepts; pick one
                element (or the nearest policy-defined value the caller will clamp).
            public_context: Optional shared info (e.g. count-based spread hints).

        Returns:
            Chosen bet amount (simulator may clamp to ``allowed_bets`` / bankroll).
        """

    @abstractmethod
    def choose_action(self, decision_context: DecisionContext) -> PlayerAction:
        """
        Choose HIT, STAND, DOUBLE, or SPLIT for the current decision.

        ``decision_context`` is a :class:`~core.round_manager.PlayerTurnContext`
        (aliased as :class:`DecisionContext`): visible cards, dealer upcard, and
        legal-action flags. Use :attr:`~core.round_manager.PlayerTurnContext.player_cards`
        for state encoding, not a retained reference to :attr:`player_hand`.
        """

    @abstractmethod
    def observe_round_result(self, round_result: RoundResult) -> None:
        """
        Receive the full :class:`~core.round_manager.RoundResult` after the round.

        Used for learning (rewards, per-hand outcomes) and logging. Called once per
        round after the dealer finishes and payouts are known.
        """

    def on_table_card_visible(self, card: Card) -> None:
        """
        Optional hook for **multi-agent** tables: called when a card becomes
        publicly visible to everyone at the table.

        On a shared table the shoe typically delivers: each player's first card in
        seat order, the dealer upcard, each player's second card in order, then the
        dealer hole **without** this hook (hole is unknown). The hole is passed
        here only when it is flipped, immediately before the dealer completes their
        hand; dealer hits and player hits/doubles/splits during the round are also
        notified. Default: no-op. Card counters may override to update running
        counts without accessing undealt shoe composition.
        """
