"""
Agent 1: **basic-strategy baseline** — chart-based play only, no counting, no learning.

Use this agent as the project reference for “how a fixed policy plays” before
comparing to counting (:mod:`agents.agent2_counting`) or learned play
(:mod:`agents.agent3_ml`).

**Play:** Delegates to :func:`agents.basic_strategy_play.basic_strategy_action`,
which covers HIT, STAND, DOUBLE, and SPLIT under the same multi-deck S17 DAS
assumptions as the rest of the codebase.

**Betting (weak baseline, not optimal):**

* ``"flat_minimum"`` (default): always the **smallest** value in ``allowed_bets``
  that does not exceed ``bankroll`` — fully **deterministic**.
* ``"mild_random"``: uniformly samples among **affordable** bets that are at most
  **2× table minimum** (if any such entries exist in ``allowed_bets``); otherwise
  falls back to the same rule as flat minimum. Uses a private
  :class:`random.Random` instance (override with ``rng=`` for reproducible
  simulations).

This keeps stakes small and simple so aggregate results mainly reflect **play**
quality, not bet sizing skill.

**Debug:** Pass ``debug=True`` to print each chosen bet and action (default stream:
``sys.stderr``; override with ``debug_file=``). Lines use an ``[Agent1]`` prefix; play
lines include a **strategy category**: ``pair-split chart``, ``soft-total chart``, or
``hard-total chart`` (for logs only — play still uses :func:`basic_strategy_action`).
"""

from __future__ import annotations

import random
import sys
from collections.abc import Mapping, Sequence
from typing import Any, Literal, TextIO, TypeAlias

from agents.agent3_split_policy import basic_strategy_split_decision
from agents.base_agent import BaseAgent, DecisionContext
from agents.basic_strategy_play import basic_strategy_action
from core.actions import PlayerAction, SPLIT
from core.hand import Hand
from core.round_manager import RoundResult

BettingMode: TypeAlias = Literal["flat_minimum", "mild_random"]


def _basic_strategy_category(ctx: DecisionContext, action: PlayerAction) -> str:
    """Short label for which chart drove the decision (pair vs soft vs hard)."""
    chart_split = basic_strategy_split_decision(ctx)
    if chart_split is not None and action is SPLIT:
        return "pair-split chart"
    h = Hand(ctx.player_cards)
    if h.is_soft():
        return "soft-total chart"
    return "hard-total chart"


class Agent1Basic(BaseAgent):
    """
    Baseline player: basic strategy only; optional mild randomization for bet size.
    """

    __slots__ = ("_betting_mode", "_rng", "_debug", "_debug_file")

    def __init__(
        self,
        *,
        betting_mode: BettingMode = "flat_minimum",
        rng: random.Random | None = None,
        debug: bool = False,
        debug_file: TextIO | None = None,
    ) -> None:
        """
        Args:
            betting_mode: ``"flat_minimum"`` or ``"mild_random"`` (see module docstring).
            rng: Used only for ``"mild_random"``; default ``random.Random()``.
            debug: If True, print chosen bet and action with a strategy category.
            debug_file: Stream for debug lines (default ``sys.stderr``).
        """
        if betting_mode not in ("flat_minimum", "mild_random"):
            raise ValueError('betting_mode must be "flat_minimum" or "mild_random"')
        self._betting_mode: BettingMode = betting_mode
        self._rng: random.Random = rng if rng is not None else random.Random()
        self._debug: bool = debug
        self._debug_file: TextIO = debug_file if debug_file is not None else sys.stderr

    @property
    def betting_mode(self) -> BettingMode:
        """``flat_minimum`` or ``mild_random`` (see module docstring)."""
        return self._betting_mode

    @property
    def debug(self) -> bool:
        """Whether :meth:`choose_bet` / :meth:`choose_action` emit debug lines."""
        return self._debug

    def reset_for_new_shoe(self) -> None:
        """No shoe-local state (basic strategy is memoryless)."""

    def observe_round_start(
        self,
        *,
        shoe_penetration: float | None = None,
        public_context: Mapping[str, Any] | None = None,
    ) -> None:
        """Ignores penetration and context — no counting."""

    def choose_bet(
        self,
        bankroll: float,
        table_min_bet: float,
        allowed_bets: Sequence[float],
        public_context: Mapping[str, Any] | None = None,
    ) -> float:
        br = float(bankroll)
        tmin = float(table_min_bet)
        legal = sorted(float(b) for b in allowed_bets if float(b) <= br + 1e-9)
        if not legal:
            return tmin if tmin <= br + 1e-9 else 0.0

        if self._betting_mode == "flat_minimum":
            bet = legal[0]
        else:
            # mild_random: only among bets ≤ 2× table min (when such options exist).
            cap = 2.0 * tmin
            pool = [b for b in legal if b <= cap + 1e-9]
            bet = legal[0] if not pool else self._rng.choice(pool)

        if self._debug:
            print(
                f"[Agent1] bet={bet} betting_mode={self._betting_mode}",
                file=self._debug_file,
            )
        return bet

    def choose_action(self, decision_context: DecisionContext) -> PlayerAction:
        """Return basic-strategy HIT / STAND / DOUBLE / SPLIT."""
        action = basic_strategy_action(decision_context)
        if self._debug:
            cat = _basic_strategy_category(decision_context, action)
            print(
                f"[Agent1] action={action.name} category={cat}",
                file=self._debug_file,
            )
        return action

    def observe_round_result(self, round_result: RoundResult) -> None:
        """No learning — baseline ignores outcomes beyond the simulator’s use."""


__all__ = ["Agent1Basic", "BettingMode"]
