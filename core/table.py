"""
Multi-seat Blackjack table: one dealer, multiple players, **one shared shoe**.

**Initial deal (realistic strip order, three seats)** — cards leave the **same**
shoe in this order:

#. **First card** to each player in seat order (0 → 1 → 2). Public;
   :meth:`~agents.base_agent.BaseAgent.on_table_card_visible` runs for counters.
#. **Dealer upcard** — public; same hook (also
   :attr:`~core.round_manager.PlayerTurnContext.dealer_upcard` during play).
#. **Second card** to each player in seat order — public.
#. **Dealer hole** — ``shoe.deal()`` only, **no** table hook until reveal; stored
   first internally so :class:`~core.dealer.Dealer` remains **[hole, upcard]**
   and :meth:`~core.dealer.Dealer.upcard` is the face-up card (index ``1``).

Player actions proceed **seat order** (0 → 1 → 2); within a seat, split hands
use the same depth-first rules as :class:`~core.round_manager.RoundManager`.
The dealer draws **once** after all seats finish. Payouts use the same helpers
as single-player rounds.

**Fair observation:** No undealt shoe composition is exposed.
``on_table_card_visible`` only fires for cards that are actually public (and the
hole **only** at reveal, immediately before :meth:`~core.dealer.Dealer.play`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import core.round_manager as _rm
from config import settings
from core.actions import PlayerAction
from core.card import Card
from core.hand import Hand
from core.payouts import resolve_player_hand
from core.round_manager import (
    PlayerPolicy,
    PlayerTurnContext,
    RoundManager,
    RoundResult,
    SubHandOutcome,
)
from core.shoe import Shoe

_MutableSubHand = _rm._MutableSubHand

NUM_TABLE_SEATS: int = 3


class _NotifyingShoe:
    """
    Wraps a shoe so each card **dealt during play** is broadcast to the table.

    Used after the initial deal; every ``deal()`` is visible (hits, doubles,
    splits). The initial deal uses the raw shoe for the hole card so it is not
    announced until reveal time in :meth:`MultiTableRoundManager.play_three_seats`.
    """

    __slots__ = ("_agents", "_shoe")

    def __init__(self, shoe: Shoe, agents: Sequence[object]) -> None:
        self._shoe = shoe
        self._agents = agents

    def deal(self) -> Card:
        c = self._shoe.deal()
        for a in self._agents:
            fn = getattr(a, "on_table_card_visible", None)
            if callable(fn):
                fn(c)
        return c

    def __getattr__(self, name: str) -> Any:
        return getattr(self._shoe, name)


def _notify_visible(agents: Sequence[object], card: Card) -> None:
    """Notify all agents of a card that is public at the table (counting / logging)."""
    for a in agents:
        fn = getattr(a, "on_table_card_visible", None)
        if callable(fn):
            fn(card)


@dataclass(frozen=True, slots=True)
class SeatRoundResult:
    """One seat's :class:`~core.round_manager.RoundResult` for a table round."""

    seat_index: int
    round_result: RoundResult


@dataclass(frozen=True, slots=True)
class TableRoundResult:
    """One full multi-seat round: one :class:`~core.round_manager.RoundResult` per seat."""

    seat_results: tuple[SeatRoundResult, ...]
    dealer_final_hand: tuple[Card, ...]


class MultiTableRoundManager(RoundManager):
    """
    Three-player extension of :class:`~core.round_manager.RoundManager`.

    Uses the same rules, split logic, and dealer policy as the single-player
    engine; only the initial deal order and per-seat play sequencing differ.
    """

    def play_three_seats(
        self,
        shoe: Shoe,
        agents: Sequence[PlayerPolicy],
        bets: Sequence[float],
        *,
        decision_traces: tuple[list[tuple[PlayerTurnContext, PlayerAction]] | None, ...]
        | None = None,
    ) -> TableRoundResult:
        """
        Run one round for **exactly** three seats.

        **Deal sequence** (one shared shoe, realistic order):

        1. First card to seats 0, 1, 2 — each triggers ``on_table_card_visible``.
        2. Dealer upcard — ``on_table_card_visible`` (players may use it for
           decisions and counts; it is also :attr:`PlayerTurnContext.dealer_upcard`).
        3. Second card to seats 0, 1, 2 — each visible.
        4. Dealer hole — taken with ``shoe.deal()`` only (no table hook). The hole
           is appended first in :class:`~core.dealer.Dealer` storage, then the
           upcard, so ``dealer.upcard()`` is still the face-up card.

        If the dealer peeks and has blackjack, the round ends without player hits;
        the hole was never broadcast during the deal (fair for counters).

        Args:
            shoe: Shared shoe (same 6-deck source for the whole table).
            agents: One policy per seat (order matches ``bets``).
            bets: Stake per seat (each ≥ table minimum).
            decision_traces: Optional length-3 tuple of trace lists (RL / debugging).

        Returns:
            Per-seat :class:`RoundResult` objects sharing the same final dealer hand.
        """
        if len(agents) != NUM_TABLE_SEATS or len(bets) != NUM_TABLE_SEATS:
            raise ValueError(f"require exactly {NUM_TABLE_SEATS} agents and bets")
        if decision_traces is not None and len(decision_traces) != NUM_TABLE_SEATS:
            raise ValueError("decision_traces must be length 3 or None")

        for i, b in enumerate(bets):
            if float(b) < settings.TABLE_MIN_BET:
                raise ValueError(f"seat {i} bet {b} below table minimum")

        self._dealer.reset_hand()
        hands = [Hand() for _ in range(NUM_TABLE_SEATS)]

        # --- Initial deal: realistic strip order, same shoe, public vs hidden ---

        # (1) First round: one card per player, seat order — all public.
        for i in range(NUM_TABLE_SEATS):
            c = shoe.deal()
            hands[i].add_card(c)
            _notify_visible(agents, c)

        # (2) Dealer upcard — public (held until we can build [hole, up] for Dealer).
        upcard = shoe.deal()
        _notify_visible(agents, upcard)

        # (3) Second round: one card per player, seat order — all public.
        for i in range(NUM_TABLE_SEATS):
            c = shoe.deal()
            hands[i].add_card(c)
            _notify_visible(agents, c)

        # (4) Dealer hole — NOT visible via on_table_card_visible (no leak for counters).
        hole = shoe.deal()
        # Dealer API: internal list is hole then upcard so upcard() == face-up (index 1).
        self._dealer.add_card(hole)
        self._dealer.add_card(upcard)

        if self._dealer.upcard() is None:
            raise RuntimeError("Dealer upcard missing after multi-seat deal.")

        dealer_natural = self._dealer.hand.is_blackjack()

        if dealer_natural:
            seat_out: list[SeatRoundResult] = []
            for seat in range(NUM_TABLE_SEATS):
                h = hands[seat]
                pn = h.is_blackjack()
                pay = resolve_player_hand(
                    base_bet=float(bets[seat]),
                    is_doubled=False,
                    player_bust=False,
                    dealer_bust=False,
                    player_natural_blackjack=pn,
                    dealer_natural_blackjack=True,
                    player_total=h.best_total(),
                    dealer_total=self._dealer.final_total(),
                )
                sub = SubHandOutcome(
                    index=0,
                    cards_at_start=tuple(h.cards),
                    final_cards=tuple(h.cards),
                    actions=(),
                    doubled=False,
                    payout=pay,
                )
                rr = RoundResult(
                    initial_deal=tuple(h.cards),
                    subhands=(sub,),
                    dealer_final_hand=tuple(self._dealer.hand.cards),
                    bet_size=float(bets[seat]),
                    total_reward=pay.amount,
                    outcome_summary=pay.label,
                )
                seat_out.append(SeatRoundResult(seat, rr))
            return TableRoundResult(
                seat_results=tuple(seat_out),
                dealer_final_hand=tuple(self._dealer.hand.cards),
            )

        notifier = _NotifyingShoe(shoe, agents)
        seat_natural: list[SeatRoundResult | None] = [None] * NUM_TABLE_SEATS
        seat_finished: list[list[_MutableSubHand] | None] = [None] * NUM_TABLE_SEATS

        for seat in range(NUM_TABLE_SEATS):
            h = hands[seat]
            bet = float(bets[seat])
            trace = (
                decision_traces[seat]
                if decision_traces is not None and decision_traces[seat] is not None
                else None
            )

            if h.is_blackjack():
                pay = resolve_player_hand(
                    base_bet=bet,
                    is_doubled=False,
                    player_bust=False,
                    dealer_bust=False,
                    player_natural_blackjack=True,
                    dealer_natural_blackjack=False,
                    player_total=h.best_total(),
                    dealer_total=self._dealer.final_total(),
                )
                sub = SubHandOutcome(
                    index=0,
                    cards_at_start=tuple(h.cards),
                    final_cards=tuple(h.cards),
                    actions=(),
                    doubled=False,
                    payout=pay,
                )
                rr = RoundResult(
                    initial_deal=tuple(h.cards),
                    subhands=(sub,),
                    dealer_final_hand=tuple(self._dealer.hand.cards),
                    bet_size=bet,
                    total_reward=pay.amount,
                    outcome_summary=pay.label,
                )
                seat_natural[seat] = SeatRoundResult(seat, rr)
                continue

            root = _MutableSubHand(hand=h, base_bet=bet, from_split=False)
            finished: list[_MutableSubHand] = []
            total_hands: list[int] = [1]
            self._play_hand_recursive(
                shoe=notifier,
                agent=agents[seat],
                sub=root,
                finished=finished,
                total_hands=total_hands,
                hand_index=0,
                decision_trace=trace,
            )
            seat_finished[seat] = finished

        any_alive = False
        for seat in range(NUM_TABLE_SEATS):
            fins = seat_finished[seat]
            if fins is None:
                continue
            for sh in fins:
                if not sh.hand.is_bust():
                    any_alive = True
                    break
            if any_alive:
                break

        if any_alive:
            _notify_visible(agents, self._dealer.hand.cards[0])
            self._dealer.play(notifier)

        dealer_cards = tuple(self._dealer.hand.cards)

        for seat in range(NUM_TABLE_SEATS):
            if seat_natural[seat] is None:
                continue
            old = seat_natural[seat].round_result
            seat_natural[seat] = SeatRoundResult(
                seat,
                RoundResult(
                    initial_deal=old.initial_deal,
                    subhands=old.subhands,
                    dealer_final_hand=dealer_cards,
                    bet_size=old.bet_size,
                    total_reward=old.total_reward,
                    outcome_summary=old.outcome_summary,
                ),
            )

        seat_round_results: list[SeatRoundResult] = []

        for seat in range(NUM_TABLE_SEATS):
            if seat_natural[seat] is not None:
                seat_round_results.append(seat_natural[seat])
                continue

            fins = seat_finished[seat]
            assert fins is not None
            h = hands[seat]
            bet = float(bets[seat])

            total_reward = 0.0
            outcomes: list[SubHandOutcome] = []
            for idx, sh in enumerate(fins):
                started = sh.cards_at_start if sh.cards_at_start else tuple(sh.hand.cards)
                pay = resolve_player_hand(
                    base_bet=sh.base_bet,
                    is_doubled=sh.doubled,
                    player_bust=sh.hand.is_bust(),
                    dealer_bust=self._dealer.hand.is_bust(),
                    player_natural_blackjack=False,
                    dealer_natural_blackjack=self._dealer.hand.is_blackjack(),
                    player_total=sh.hand.best_total(),
                    dealer_total=self._dealer.final_total(),
                )
                total_reward += pay.amount
                outcomes.append(
                    SubHandOutcome(
                        index=idx,
                        cards_at_start=started,
                        final_cards=tuple(sh.hand.cards),
                        actions=tuple(sh.actions),
                        doubled=sh.doubled,
                        payout=pay,
                    )
                )
            summary = "+".join(o.payout.label for o in outcomes)
            rr = RoundResult(
                initial_deal=tuple(h.cards),
                subhands=tuple(outcomes),
                dealer_final_hand=dealer_cards,
                bet_size=bet,
                total_reward=total_reward,
                outcome_summary=summary,
            )
            seat_round_results.append(SeatRoundResult(seat, rr))

        return TableRoundResult(
            seat_results=tuple(seat_round_results),
            dealer_final_hand=dealer_cards,
        )


__all__ = [
    "MultiTableRoundManager",
    "NUM_TABLE_SEATS",
    "SeatRoundResult",
    "TableRoundResult",
]
