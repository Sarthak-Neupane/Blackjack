"""
Per-agent bankroll history for simulations and reports.

Tracks starting bankroll (default matches :data:`config.settings.INITIAL_BANKROLL`),
per-round profit/loss, running balance, and optional **maximum drawdown** (largest
peak-to-trough drop in bankroll over the recorded path).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

from config import settings

DEFAULT_STARTING_BANKROLL: Final[float] = float(settings.INITIAL_BANKROLL)


@dataclass
class _Ledger:
    """Internal state for one named agent."""

    starting_bankroll: float
    deltas: list[float] = field(default_factory=list)
    balances_after: list[float] = field(default_factory=list)

    @property
    def current_balance(self) -> float:
        if not self.balances_after:
            return self.starting_bankroll
        return self.balances_after[-1]


class BankrollTracker:
    """
    Record bankroll over time for one or more agents (by string id).

    Call :meth:`record_round` after each round with that round's signed profit
    (same sign as :attr:`core.round_manager.RoundResult.total_reward`).
    """

    __slots__ = ("_default_start", "_ledgers")

    def __init__(self, default_starting_bankroll: float | None = None) -> None:
        self._default_start: float = (
            float(default_starting_bankroll)
            if default_starting_bankroll is not None
            else DEFAULT_STARTING_BANKROLL
        )
        self._ledgers: dict[str, _Ledger] = {}

    def register_agent(self, agent_id: str, starting_bankroll: float | None = None) -> None:
        """
        Initialize an agent's ledger if missing.

        Does not reset an existing agent — use :meth:`reset` for a full clear.
        """
        if agent_id in self._ledgers:
            return
        start = float(starting_bankroll) if starting_bankroll is not None else self._default_start
        self._ledgers[agent_id] = _Ledger(starting_bankroll=start)

    def record_round(self, agent_id: str, round_delta: float) -> float:
        """
        Apply one round's bankroll change and return the new balance.

        The agent is auto-registered with the default starting bankroll if unknown.
        """
        self.register_agent(agent_id)
        led = self._ledgers[agent_id]
        led.deltas.append(float(round_delta))
        new_bal = led.current_balance + float(round_delta)
        led.balances_after.append(new_bal)
        return new_bal

    def starting_bankroll(self, agent_id: str) -> float:
        """Configured starting bankroll for this agent (after registration)."""
        self.register_agent(agent_id)
        return self._ledgers[agent_id].starting_bankroll

    def current_bankroll(self, agent_id: str) -> float:
        """Balance after the last recorded round (or starting bankroll if none)."""
        self.register_agent(agent_id)
        return self._ledgers[agent_id].current_balance

    def deltas(self, agent_id: str) -> tuple[float, ...]:
        """Per-round profit/loss in order."""
        self.register_agent(agent_id)
        return tuple(self._ledgers[agent_id].deltas)

    def balances_after_round(self, agent_id: str) -> tuple[float, ...]:
        """Bankroll at end of each round (same length as :meth:`deltas`)."""
        self.register_agent(agent_id)
        return tuple(self._ledgers[agent_id].balances_after)

    def bankroll_path(self, agent_id: str) -> tuple[float, ...]:
        """
        Full path including starting bankroll then after each round — length ``n_rounds + 1``.
        """
        self.register_agent(agent_id)
        led = self._ledgers[agent_id]
        out: list[float] = [led.starting_bankroll]
        out.extend(led.balances_after)
        return tuple(out)

    def max_drawdown(self, agent_id: str) -> float:
        """
        Largest drop (in bankroll units) from a running peak to a later balance.

        Zero if the balance never falls below a prior peak. Uses the path from
        :meth:`bankroll_path`.
        """
        path = self.bankroll_path(agent_id)
        peak = path[0]
        max_dd = 0.0
        for b in path:
            peak = max(peak, b)
            max_dd = max(max_dd, peak - b)
        return max_dd

    def max_drawdown_fraction(self, agent_id: str) -> float:
        """
        Max drawdown as a fraction of the **peak** at the time of the trough (0–1).

        Returns ``0.0`` if the peak never exceeds zero.
        """
        path = self.bankroll_path(agent_id)
        peak = path[0]
        max_dd_frac = 0.0
        for b in path:
            peak = max(peak, b)
            if peak > 0:
                max_dd_frac = max(max_dd_frac, (peak - b) / peak)
        return max_dd_frac

    def n_rounds_recorded(self, agent_id: str) -> int:
        self.register_agent(agent_id)
        return len(self._ledgers[agent_id].deltas)

    def reset(self, agent_id: str | None = None) -> None:
        """
        Clear history. If ``agent_id`` is ``None``, remove all agents; otherwise
        only that agent's ledger (re-register on next :meth:`record_round`).
        """
        if agent_id is None:
            self._ledgers.clear()
            return
        self._ledgers.pop(agent_id, None)

    def summary_line(self, agent_id: str) -> str:
        """One-line report for notebooks / logs."""
        self.register_agent(agent_id)
        led = self._ledgers[agent_id]
        return (
            f"{agent_id}: start={led.starting_bankroll:.2f} end={led.current_balance:.2f} "
            f"rounds={len(led.deltas)} max_dd={self.max_drawdown(agent_id):.2f}"
        )


__all__ = [
    "BankrollTracker",
    "DEFAULT_STARTING_BANKROLL",
]
