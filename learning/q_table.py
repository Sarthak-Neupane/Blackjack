"""
Tabular Q-learning storage: arbitrary hashable states and actions, dict-backed.

Usable for play decisions (hit/stand/…) or bet sizing if actions are encoded
consistently. Bootstrap targets use the maximum over **only** legal next actions.
"""

from __future__ import annotations

import random
from collections.abc import Hashable, Sequence
from typing import Any


class QTable:
    """
    Maps each state to per-action Q-values. Missing entries read as ``default_q``.

    Internal shape: ``dict[state, dict[action, float]]``.
    """

    __slots__ = ("_default_q", "_q", "_rng")

    def __init__(
        self,
        default_q: float = 0.0,
        *,
        rng: random.Random | None = None,
    ) -> None:
        """
        Args:
            default_q: Initial and fallback Q for unseen (state, action) pairs.
            rng: Random source for epsilon-greedy; default ``random.Random()``.
        """
        self._default_q: float = float(default_q)
        self._q: dict[Hashable, dict[Hashable, float]] = {}
        self._rng: random.Random = rng if rng is not None else random.Random()

    @property
    def default_q(self) -> float:
        """Q-value used when a state or (state, action) has never been stored."""
        return self._default_q

    def set_default_q(self, value: float) -> None:
        """Change the default for *new* lookups; existing stored values unchanged."""
        self._default_q = float(value)

    def get_q_value(self, state: Hashable, action: Hashable) -> float:
        """Single Q(state, action), or ``default_q`` if unseen."""
        row = self._q.get(state)
        if row is None:
            return self._default_q
        return float(row.get(action, self._default_q))

    def get_q_values(self, state: Hashable, actions: Sequence[Hashable]) -> list[float]:
        """Q(state, a) for each ``a`` in ``actions`` (same order as ``actions``)."""
        return [self.get_q_value(state, a) for a in actions]

    def set_q_value(self, state: Hashable, action: Hashable, value: float) -> None:
        """Directly set Q(state, action) (e.g. for debugging or init)."""
        if state not in self._q:
            self._q[state] = {}
        self._q[state][action] = float(value)

    def select_action_epsilon_greedy(
        self,
        state: Hashable,
        legal_actions: Sequence[Hashable],
        epsilon: float,
    ) -> Hashable:
        """
        With probability ``epsilon``, pick uniformly from ``legal_actions``;
        otherwise pick an action with maximal Q (ties broken uniformly at random).

        Raises:
            ValueError: If ``legal_actions`` is empty.
        """
        acts = tuple(legal_actions)
        if not acts:
            raise ValueError("legal_actions must be non-empty")

        if self._rng.random() < float(epsilon):
            return self._rng.choice(acts)

        best_q = max(self.get_q_value(state, a) for a in acts)
        best = [a for a in acts if self.get_q_value(state, a) == best_q]
        return self._rng.choice(best)

    def update(
        self,
        state: Hashable,
        action: Hashable,
        reward: float,
        next_state: Hashable,
        next_legal_actions: Sequence[Hashable],
        alpha: float,
        gamma: float,
        done: bool,
    ) -> None:
        """
        One-step Q-learning backup.

        ::

            target = reward                           if done
            target = reward + gamma * max_a' Q(s', a') otherwise, a' in next_legal_actions

            Q(s,a) <- Q(s,a) + alpha * (target - Q(s,a))

        If ``done`` is True, no bootstrap. If not ``done`` and ``next_legal_actions``
        is empty, ``max_a'`` is taken as ``default_q`` (degenerate case).
        """
        current = self.get_q_value(state, action)
        if done:
            target = float(reward)
        else:
            next_acts = tuple(next_legal_actions)
            if not next_acts:
                max_next = self._default_q
            else:
                max_next = max(self.get_q_value(next_state, a) for a in next_acts)
            target = float(reward) + float(gamma) * max_next

        new_q = current + float(alpha) * (target - current)
        self.set_q_value(state, action, new_q)

    def as_dict(self) -> dict[Any, dict[Any, float]]:
        """Shallow copy of the underlying table (for save/load)."""
        return {s: dict(av) for s, av in self._q.items()}

    def load_from_dict(self, data: dict[Any, dict[Any, float]], *, clear: bool = True) -> None:
        """Replace or merge from a nested dict of floats."""
        if clear:
            self._q.clear()
        for s, av in data.items():
            if s not in self._q:
                self._q[s] = {}
            self._q[s].update((a, float(v)) for a, v in av.items())
