"""
Agent 2: Hi-Lo card counting with basic strategy + a small set of true-count deviations.

**Play policy (v1):**

#. **Split:** Same simplified basic-strategy split chart as Agent 3
   (:func:`agents.agent3_split_policy.basic_strategy_split_decision`). Splits are
   **not** count-adjusted in this version.
#. **Other actions:** :func:`agents.basic_strategy_play.basic_strategy_action_no_split`
   after split is declined or illegal.
#. **Deviations:** :func:`agents.basic_strategy_play.apply_count_deviations_v1`
   adjusts a few hard-total plays using the **true count** (Hi-Lo).

**Counting:** Running count uses only **table-visible** cards. Each physical
:class:`~core.card.Card` from the engine is observed at most once (tracked by
``id(card)``). The hole card and dealer hits are absorbed in
:meth:`observe_round_result` when full hands are known.

**True count** uses ``running_count / decks_remaining`` with
``decks_remaining = cards_remaining / 52``. The simulator should pass
``cards_remaining`` (from :attr:`core.shoe.Shoe.cards_remaining`) in
``public_context`` on :meth:`observe_round_start` **before** the initial deal of
each round so the estimate stays aligned with the shoe. If omitted, the agent
falls back to an internal remaining-card estimate (full shoe at reshuffle,
decremented on each observed card).

**Betting:** Uses :mod:`agents.agent2_betting_ramp` — a fixed **true-count →
stake multiple** table (minimum at neutral or negative counts, larger bets when
TC is favorable), then clamps to **bankroll** and picks the largest legal
``allowed_bets`` value on the discrete chip ladder (see module docstring there).

**Debug:** Pass ``debug=True`` to :class:`Agent2Counting` to record per-round bet
snapshots and decision lines (running count, true count, count deviations). Use
:mod:`agents.agent2_debug` to print or format reports in simulations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from agents.agent2_betting_ramp import (
    describe_ramp_row,
    select_bet_from_count_ramp,
    true_count_target_multiplier,
)
from agents.agent3_split_policy import basic_strategy_split_decision
from agents.base_agent import BaseAgent, DecisionContext
from agents.basic_strategy_play import (
    apply_count_deviations_v1,
    basic_strategy_action_no_split,
    coerce_to_legal,
)
from agents.hilo_counter import HiLoCounter, decks_remaining_from_cards_left, hi_lo_tag
from core.actions import PlayerAction
from core.card import Card
from core.round_manager import PlayerTurnContext, RoundResult

__all__ = [
    "Agent2Counting",
    "HiLoCounter",
    "decks_remaining_from_cards_left",
    "hi_lo_tag",
    "describe_ramp_row",
    "select_bet_from_count_ramp",
    "true_count_target_multiplier",
]


def _action_label(action: PlayerAction) -> str:
    return action.name


class Agent2Counting(BaseAgent):
    """
    Hi-Lo counter: basic strategy + count deviations; count-based bet ramp (:mod:`agents.agent2_betting_ramp`).
    """

    __slots__ = (
        "_counter",
        "_counted_card_ids",
        "_shoe_remaining",
        "_last_penetration",
        "_debug",
        "_debug_last_bet_record",
        "_debug_round_events",
    )

    def __init__(self, num_decks: int | None = None, *, debug: bool = False) -> None:
        self._counter = HiLoCounter(num_decks=num_decks)
        self._counted_card_ids: set[int] = set()
        self._shoe_remaining: int | None = None
        self._last_penetration: float | None = None
        self._debug: bool = debug
        self._debug_last_bet_record: dict[str, Any] | None = None
        self._debug_round_events: list[dict[str, Any]] = []

    @property
    def counter(self) -> HiLoCounter:
        """Underlying Hi-Lo running-count / true-count helper."""
        return self._counter

    def true_count(self) -> float:
        """True count from current running count and best-known shoe remainder."""
        rem = self._effective_cards_remaining()
        return self._counter.true_count(rem)

    @property
    def debug(self) -> bool:
        """When True, last bet and per-round decision lines are stored for :mod:`agents.agent2_debug`."""
        return self._debug

    def estimated_cards_remaining(self) -> int:
        """Best estimate of cards left in the shoe (for true count / debug display)."""
        return self._effective_cards_remaining()

    def estimated_decks_remaining(self) -> float:
        """Fractional decks remaining (``cards / 52``)."""
        return decks_remaining_from_cards_left(self.estimated_cards_remaining())

    @property
    def debug_last_bet_record(self) -> dict[str, Any] | None:
        """Snapshot from the last :meth:`choose_bet` when ``debug`` is enabled; else ``None``."""
        return self._debug_last_bet_record

    @property
    def debug_round_events(self) -> tuple[dict[str, Any], ...]:
        """Decision rows for the current round when ``debug`` is enabled (split / count deviation / coerce)."""
        return tuple(self._debug_round_events)

    def reset_for_new_shoe(self) -> None:
        self._counter.reset()
        self._counted_card_ids.clear()
        nd = self._counter.num_decks
        self._shoe_remaining = 52 * nd
        self._last_penetration = None
        if self._debug:
            self._debug_last_bet_record = None
            self._debug_round_events.clear()

    def observe_round_start(
        self,
        *,
        shoe_penetration: float | None = None,
        public_context: Mapping[str, Any] | None = None,
    ) -> None:
        if self._debug:
            self._debug_round_events.clear()
        self._last_penetration = shoe_penetration
        if public_context is None:
            return
        cr = public_context.get("cards_remaining")
        if cr is not None:
            self._shoe_remaining = int(cr)

    def choose_bet(
        self,
        bankroll: float,
        table_min_bet: float,
        allowed_bets: Sequence[float],
        public_context: Mapping[str, Any] | None = None,
    ) -> float:
        # Sync shoe remainder if simulator passes it (true count for betting uses this).
        if public_context and public_context.get("cards_remaining") is not None:
            self._shoe_remaining = int(public_context["cards_remaining"])
        tc = self.true_count()
        rem = self.estimated_cards_remaining()
        bet = select_bet_from_count_ramp(
            tc,
            float(bankroll),
            float(table_min_bet),
            allowed_bets,
        )
        if self._debug:
            self._debug_last_bet_record = {
                "chosen_bet": bet,
                "running_count": self._counter.running_count,
                "true_count": tc,
                "cards_remaining_estimate": rem,
                "decks_remaining_estimate": self.estimated_decks_remaining(),
                "table_min_bet": float(table_min_bet),
                "bankroll": float(bankroll),
            }
        return bet

    def choose_action(self, decision_context: DecisionContext) -> PlayerAction:
        self._observe_visible(decision_context)
        tc = self.true_count()
        rem = self.estimated_cards_remaining()
        rc = self._counter.running_count

        split = basic_strategy_split_decision(decision_context)
        if split is not None:
            if self._debug:
                self._debug_round_events.append(
                    {
                        "kind": "split_chart",
                        "action": _action_label(split),
                        "running_count": rc,
                        "true_count": tc,
                        "cards_remaining_estimate": rem,
                        "note": "basic-strategy split chart (not count-based)",
                    }
                )
            return split

        base = basic_strategy_action_no_split(decision_context)
        adjusted = apply_count_deviations_v1(decision_context, tc, base)
        final = coerce_to_legal(decision_context, adjusted)
        if self._debug:
            count_deviation = base != adjusted
            coerced = final != adjusted
            hand = decision_context.player_hand.summary()
            self._debug_round_events.append(
                {
                    "kind": "count_deviation" if count_deviation else "basic_strategy",
                    "hand": hand,
                    "running_count": rc,
                    "true_count": tc,
                    "cards_remaining_estimate": rem,
                    "base_action": _action_label(base),
                    "after_deviation": _action_label(adjusted),
                    "final_action": _action_label(final),
                    "count_deviation_triggered": count_deviation,
                    "coerced_to_legal": coerced,
                }
            )
        return final

    def on_table_card_visible(self, card: Card) -> None:
        """Hi-Lo: count each table-visible card (deduped by ``id(card)`` vs other hooks)."""
        self._observe_card(card)

    def observe_round_result(self, round_result: RoundResult) -> None:
        for c in round_result.dealer_final_hand:
            self._observe_card(c)
        for sub in round_result.subhands:
            for c in sub.final_cards:
                self._observe_card(c)

    # --- internals ---

    def _effective_cards_remaining(self) -> int:
        if self._shoe_remaining is not None:
            return max(0, self._shoe_remaining)
        if self._last_penetration is not None:
            total = 52 * self._counter.num_decks
            return max(0, int(round((1.0 - self._last_penetration) * total)))
        return max(0, 52 * self._counter.num_decks)

    def _observe_visible(self, ctx: PlayerTurnContext) -> None:
        for c in ctx.player_cards:
            self._observe_card(c)
        self._observe_card(ctx.dealer_upcard)

    def _observe_card(self, card: Card) -> None:
        cid = id(card)
        if cid in self._counted_card_ids:
            return
        self._counted_card_ids.add(cid)
        self._counter.observe(card)
        if self._shoe_remaining is not None:
            self._shoe_remaining = max(0, self._shoe_remaining - 1)
