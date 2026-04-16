"""
Agent 3: tabular Q-learning with two decision layers.

1) **Play layer** (existing): Q over HIT / STAND / DOUBLE at each action decision.
2) **Bet layer** (new): separate Q-table over a small pre-deal bet action set
   (min / medium / high / all-in), using only public, pre-deal information.

Split handling remains rule-based via :mod:`agents.agent3_split_policy`; SPLIT is
not learned in either layer.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Literal, TypeAlias

from agents.agent3_betting_policy import BettingPolicy, RuleBasedBettingPolicyV1
from agents.agent3_split_policy import basic_strategy_split_decision
from agents.base_agent import BaseAgent, DecisionContext
from core.actions import DOUBLE, HIT, PlayerAction, SPLIT, STAND
from core.round_manager import PlayerTurnContext, RoundResult
from learning.q_table import QTable
from learning.state_encoder import DecisionStateTuple, encode_decision_state

BettingMode: TypeAlias = Literal["rule_based", "q_learning", "flat_minimum"]
BetAction: TypeAlias = Literal["min", "medium", "high", "all_in"]
BetStateTuple: TypeAlias = tuple[int, int, int]

_BET_ACTIONS: tuple[BetAction, ...] = ("min", "medium", "high", "all_in")


def _encode_state(ctx: PlayerTurnContext) -> DecisionStateTuple:
    """Observable decision state only (no shoe, no hole card)."""
    return encode_decision_state(ctx, bankroll=None, current_bet=None)


def _q_learning_actions(ctx: PlayerTurnContext) -> list[PlayerAction]:
    """Legal actions that have Q-values (hit / stand / double only)."""
    out: list[PlayerAction] = []
    if ctx.can_hit:
        out.append(HIT)
    if ctx.can_stand:
        out.append(STAND)
    if ctx.can_double:
        out.append(DOUBLE)
    return out


def q_learning_legal_actions(ctx: PlayerTurnContext) -> list[PlayerAction]:
    """Public alias for inspection tools: legal HIT / STAND / DOUBLE at this decision."""
    return _q_learning_actions(ctx)


def split_heuristic_action(ctx: PlayerTurnContext) -> PlayerAction | None:
    """
    Rule-based split choice (v1 chart), or ``None`` if the chart defers to Q-learning.

    Same as :func:`agents.agent3_split_policy.basic_strategy_split_decision`.
    """
    return basic_strategy_split_decision(ctx)


def _bankroll_bucket(bankroll: float, table_min_bet: float) -> int:
    """
    Small bankroll abstraction for pre-deal bet decisions.

    Buckets are based on bankroll measured in table-min units:
    0: <2x, 1: [2x,4x), 2: [4x,8x), 3: [8x,16x), 4: >=16x.
    """
    tmin = max(float(table_min_bet), 1e-9)
    u = float(bankroll) / tmin
    if u < 2.0:
        return 0
    if u < 4.0:
        return 1
    if u < 8.0:
        return 2
    if u < 16.0:
        return 3
    return 4


def _trend_bucket(last_round_reward: float | None, table_min_bet: float) -> int:
    """
    Coarse trend from the previous round reward.

    -1: clearly negative, 0: near-flat, +1: clearly positive.
    """
    if last_round_reward is None:
        return 0
    band = 0.5 * max(float(table_min_bet), 1e-9)
    if last_round_reward > band:
        return 1
    if last_round_reward < -band:
        return -1
    return 0


def _penetration_bucket(
    shoe_penetration: float | None, public_context: Mapping[str, object] | None
) -> int:
    """
    Pre-deal shoe phase: early / mid / late as 0/1/2.

    Uses ``shoe_penetration`` when provided; otherwise defaults to early.
    """
    p = 0.0 if shoe_penetration is None else float(shoe_penetration)
    del public_context
    if p < 0.33:
        return 0
    if p < 0.66:
        return 1
    return 2


def _encode_bet_state(
    *,
    bankroll: float,
    table_min_bet: float,
    last_round_reward: float | None,
    shoe_penetration: float | None,
    public_context: Mapping[str, object] | None,
) -> BetStateTuple:
    """
    Tiny betting state with no dealer upcard/hole information.

    State = (bankroll bucket, trend bucket, shoe phase bucket).
    """
    return (
        _bankroll_bucket(bankroll, table_min_bet),
        _trend_bucket(last_round_reward, table_min_bet),
        _penetration_bucket(shoe_penetration, public_context),
    )


def _snap_target_to_legal(target: float, legal_bets: Sequence[float]) -> float:
    """Pick the largest legal rung <= target; fallback to smallest legal."""
    under = [b for b in legal_bets if b <= target + 1e-9]
    if under:
        return max(under)
    return min(legal_bets)


def _bet_action_to_amount(
    action: BetAction,
    *,
    bankroll: float,
    table_min_bet: float,
    legal_bets: Sequence[float],
) -> float:
    """
    Map abstract bet action to one legal discrete bet.

    Targets before snapping:
    - min: table minimum
    - medium: 2x minimum
    - high: 4x minimum
    - all_in: bankroll
    """
    tmin = float(table_min_bet)
    br = float(bankroll)
    if action == "min":
        target = tmin
    elif action == "medium":
        target = min(br, 2.0 * tmin)
    elif action == "high":
        target = min(br, 4.0 * tmin)
    else:
        target = br
    return _snap_target_to_legal(target, legal_bets)


class Agent3ML(BaseAgent):
    """
    Tabular Q-learning agent for playing actions.

    * **Betting:** either flat-minimum, rule-based (v1 tiers), or a separate tabular Q-policy
      over ``min/medium/high/all_in``. Betting uses only pre-deal public context
      (bankroll, coarse shoe phase, previous round trend), never dealer upcard.
    * **Split:** fixed basic-strategy chart — not learned (v1); see
      :mod:`agents.agent3_split_policy`.
    * **Other actions:** epsilon-greedy Q over HIT / STAND / DOUBLE when training;
      greedy when evaluating.
    * **Learning:** call :meth:`observe_transition` after each environment step
      when learning (SPLIT steps do not update Q).
    """

    __slots__ = (
        "_alpha",
        "_betting_policy",
        "_bet_epsilon",
        "_bet_mode",
        "_bet_q",
        "_betting_policy",
        "_epsilon",
        "_gamma",
        "_last_penetration",
        "_last_public_context",
        "_last_selected_bet_action",
        "_last_round_reward",
        "_pending_bet_action",
        "_pending_bet_state",
        "_q",
        "_rng",
        "_training",
    )

    def __init__(
        self,
        *,
        training: bool = True,
        epsilon: float = 0.1,
        alpha: float = 0.1,
        gamma: float = 0.99,
        default_q: float = 0.0,
        rng: random.Random | None = None,
        betting_policy: BettingPolicy | None = None,
        betting_mode: BettingMode = "rule_based",
        betting_epsilon: float | None = None,
    ) -> None:
        self._training = training
        self._epsilon = float(epsilon)
        self._bet_epsilon = float(epsilon if betting_epsilon is None else betting_epsilon)
        self._alpha = float(alpha)
        self._gamma = float(gamma)
        self._rng = rng if rng is not None else random.Random()
        self._q = QTable(default_q=default_q, rng=self._rng)
        self._bet_q = QTable(default_q=default_q, rng=self._rng)
        self._last_round_reward: float | None = None
        self._last_penetration: float | None = None
        self._last_public_context: Mapping[str, object] | None = None
        self._last_selected_bet_action: BetAction | None = None
        self._pending_bet_state: BetStateTuple | None = None
        self._pending_bet_action: BetAction | None = None
        if betting_mode not in ("rule_based", "q_learning", "flat_minimum"):
            raise ValueError('betting_mode must be "rule_based", "q_learning", or "flat_minimum"')
        self._bet_mode: BettingMode = betting_mode
        self._betting_policy: BettingPolicy = (
            betting_policy if betting_policy is not None else RuleBasedBettingPolicyV1()
        )

    @property
    def training(self) -> bool:
        return self._training

    @training.setter
    def training(self, value: bool) -> None:
        self._training = bool(value)

    @property
    def epsilon(self) -> float:
        """Exploration rate for epsilon-greedy (training)."""
        return self._epsilon

    @epsilon.setter
    def epsilon(self, value: float) -> None:
        self._epsilon = float(value)

    @property
    def q_table(self) -> QTable:
        """Underlying tabular Q-values."""
        return self._q

    @property
    def betting_q_table(self) -> QTable:
        """Separate Q-table for pre-deal betting decisions."""
        return self._bet_q

    @property
    def betting_mode(self) -> BettingMode:
        """``flat_minimum``, ``rule_based``, or ``q_learning`` for bet sizing."""
        return self._bet_mode

    def set_betting_mode(self, mode: BettingMode) -> None:
        """Switch betting mode for debugging/evaluation experiments."""
        if mode not in ("rule_based", "q_learning", "flat_minimum"):
            raise ValueError('mode must be "rule_based", "q_learning", or "flat_minimum"')
        self._bet_mode = mode

    @property
    def betting_epsilon(self) -> float:
        """Exploration rate for the betting Q-layer."""
        return self._bet_epsilon

    @betting_epsilon.setter
    def betting_epsilon(self, value: float) -> None:
        self._bet_epsilon = float(value)

    @property
    def last_selected_bet_action(self) -> BetAction | None:
        """Most recent abstract bet action (q-learning mode), if any."""
        return self._last_selected_bet_action

    @property
    def betting_policy(self) -> BettingPolicy:
        """Rule policy used when ``betting_mode == 'rule_based'``."""
        return self._betting_policy

    def reset_for_new_shoe(self) -> None:
        """Q-tables persist; clear round-local observables for the next shoe."""
        self._last_round_reward = None
        self._last_penetration = None
        self._last_public_context = None
        self._last_selected_bet_action = None
        self._pending_bet_state = None
        self._pending_bet_action = None

    def observe_round_start(
        self,
        *,
        shoe_penetration: float | None = None,
        public_context: Mapping[str, object] | None = None,
    ) -> None:
        """
        Cache pre-deal public context for the betting layer.

        This is intentionally pre-deal information only (no dealer upcard / hole).
        """
        self._last_penetration = shoe_penetration
        self._last_public_context = public_context

    def choose_bet(
        self,
        bankroll: float,
        table_min_bet: float,
        allowed_bets: Sequence[float],
        public_context: Mapping[str, object] | None = None,
    ) -> float:
        """Pick one legal stake from ``allowed_bets`` using the configured bet layer."""
        bets = [float(b) for b in allowed_bets]
        if not bets:
            return float(table_min_bet)
        br = float(bankroll)
        tmin = float(table_min_bet)
        legal = sorted(b for b in bets if b <= br + 1e-9 and b + 1e-9 >= tmin)
        if not legal:
            self._pending_bet_state = None
            self._pending_bet_action = None
            return min(bets)

        if self._bet_mode == "flat_minimum":
            self._pending_bet_state = None
            self._pending_bet_action = None
            self._last_selected_bet_action = None
            return min(legal)

        if self._bet_mode == "rule_based":
            self._pending_bet_state = None
            self._pending_bet_action = None
            self._last_selected_bet_action = None
            return self._betting_policy.select_bet(
                br,
                tmin,
                legal,
                public_context=public_context,
            )

        state = _encode_bet_state(
            bankroll=br,
            table_min_bet=tmin,
            last_round_reward=self._last_round_reward,
            shoe_penetration=self._last_penetration,
            public_context=public_context if public_context is not None else self._last_public_context,
        )
        eps = self._bet_epsilon if self._training else 0.0
        action = self._bet_q.select_action_epsilon_greedy(state, _BET_ACTIONS, eps)
        chosen = _bet_action_to_amount(
            action,
            bankroll=br,
            table_min_bet=tmin,
            legal_bets=legal,
        )
        self._pending_bet_state = state
        self._pending_bet_action = action
        self._last_selected_bet_action = action
        return chosen

    def choose_action(self, decision_context: DecisionContext) -> PlayerAction:
        chart_split = basic_strategy_split_decision(decision_context)
        if chart_split is not None:
            return chart_split

        actions = _q_learning_actions(decision_context)
        if not actions:
            return STAND

        state = _encode_state(decision_context)
        if self._training:
            return self._q.select_action_epsilon_greedy(
                state, actions, self._epsilon
            )
        return self._q.select_action_epsilon_greedy(state, actions, 0.0)

    def q_values_for_decision(self, decision_context: DecisionContext) -> dict[PlayerAction, float]:
        """
        Tabular Q-values for each legal hit/stand/double at this decision.

        **SPLIT** is not in the Q-table. When split is legal, consult
        :func:`~agents.agent3_split_policy.basic_strategy_split_decision` first;
        if it returns :data:`~core.actions.SPLIT`, that action overrides Q.
        """
        st = _encode_state(decision_context)
        return {a: self._q.get_q_value(st, a) for a in _q_learning_actions(decision_context)}

    def observe_round_result(self, round_result: RoundResult) -> None:
        """
        Store aggregate reward and apply a one-step terminal backup to bet-Q.

        Betting learning is intentionally simple/contextual: one pre-deal action
        gets the final round reward, no bootstrap into a future bet state.
        """
        reward = float(round_result.total_reward)
        self._last_round_reward = reward
        if (
            self._training
            and self._bet_mode == "q_learning"
            and self._pending_bet_state is not None
            and self._pending_bet_action is not None
        ):
            self._bet_q.update(
                self._pending_bet_state,
                self._pending_bet_action,
                reward,
                self._pending_bet_state,
                (),
                self._alpha,
                self._gamma,
                True,
            )
        self._pending_bet_state = None
        self._pending_bet_action = None

    @property
    def last_round_reward(self) -> float | None:
        """Total reward from the last completed round, if any."""
        return self._last_round_reward

    def observe_transition(
        self,
        state: DecisionStateTuple,
        action: PlayerAction,
        reward: float,
        next_ctx: PlayerTurnContext | None,
        done: bool,
    ) -> None:
        """
        One-step Q-learning backup when ``training`` is True.

        Call after each step with the **encoded** state before ``action``, the
        reward for that transition, and the **next** decision context if play
        continues. Pass ``next_ctx=None`` when ``done`` is True.

        **SPLIT** actions are skipped — only HIT / STAND / DOUBLE are learned.

        Bootstrap uses only actions returned by :func:`_q_learning_actions` on
        ``next_ctx`` (hit / stand / double), never split.
        """
        if not self._training:
            return

        if action is SPLIT:
            return

        if done or next_ctx is None:
            next_legal: list[PlayerAction] = []
            placeholder_next = state
        else:
            placeholder_next = _encode_state(next_ctx)
            next_legal = _q_learning_actions(next_ctx)

        self._q.update(
            state,
            action,
            float(reward),
            placeholder_next,
            next_legal,
            self._alpha,
            self._gamma,
            done,
        )
