"""
Report-friendly metrics for comparing agents over a shared or parallel simulation.

Inputs are sequences of :class:`core.round_manager.RoundResult` plus optional
:class:`~simulation.bankroll_tracker.BankrollTracker` balances. Rates are
**per round** (one result object per round per agent).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from core.payouts import PayoutOutcome
from core.round_manager import RoundResult

from simulation.bankroll_tracker import BankrollTracker


@dataclass(frozen=True, slots=True)
class AgentMetrics:
    """Comparable snapshot for tables, CSV export, or paper summaries."""

    agent_id: str
    n_rounds: int
    total_profit_loss: float
    starting_bankroll: float
    ending_bankroll: float
    average_profit_per_round: float
    win_rate: float
    loss_rate: float
    push_rate: float
    natural_blackjacks: int
    doubles: int
    splits: int

    def as_dict(self) -> dict[str, float | int | str]:
        """Row-oriented dict for JSON/CSV (numeric types preserved where possible)."""
        return {
            "agent_id": self.agent_id,
            "n_rounds": self.n_rounds,
            "total_profit_loss": self.total_profit_loss,
            "starting_bankroll": self.starting_bankroll,
            "ending_bankroll": self.ending_bankroll,
            "average_profit_per_round": self.average_profit_per_round,
            "win_rate": self.win_rate,
            "loss_rate": self.loss_rate,
            "push_rate": self.push_rate,
            "natural_blackjacks": self.natural_blackjacks,
            "doubles": self.doubles,
            "splits": self.splits,
        }

    def format_report_block(self) -> str:
        """Fixed-width friendly block for text reports."""
        lines = [
            f"Agent: {self.agent_id}",
            f"  Rounds:                  {self.n_rounds}",
            f"  Total P/L:               {self.total_profit_loss:+.2f}",
            f"  Starting / ending BR:    {self.starting_bankroll:.2f} → {self.ending_bankroll:.2f}",
            f"  Avg profit / round:      {self.average_profit_per_round:+.4f}",
            f"  Win / loss / push rate:  {self.win_rate:.4f} / {self.loss_rate:.4f} / {self.push_rate:.4f}",
            f"  Naturals (BJ):           {self.natural_blackjacks}",
            f"  Doubles (hands):         {self.doubles}",
            f"  Splits (decisions):      {self.splits}",
        ]
        return "\n".join(lines)


def _round_outcome_bucket(total_reward: float) -> str:
    if total_reward > 0:
        return "win"
    if total_reward < 0:
        return "loss"
    return "push"


def _aggregate_round_features(rounds: Sequence[RoundResult]) -> dict[str, int | float]:
    wins = losses = pushes = 0
    bj = doubles = 0
    total_pl = 0.0
    # The engine does not append SPLIT to sub-hand action lists; count split *decisions*
    # as extra sub-hands beyond the first (one decision per additional hand in the tree).
    splits = 0
    for r in rounds:
        total_pl += r.total_reward
        bucket = _round_outcome_bucket(r.total_reward)
        if bucket == "win":
            wins += 1
        elif bucket == "loss":
            losses += 1
        else:
            pushes += 1
        splits += max(0, len(r.subhands) - 1)
        for sh in r.subhands:
            if sh.payout.outcome == PayoutOutcome.NATURAL_BLACKJACK:
                bj += 1
            if sh.doubled:
                doubles += 1
    n = len(rounds)
    return {
        "n_rounds": n,
        "total_profit_loss": total_pl,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "natural_blackjacks": bj,
        "doubles": doubles,
        "splits": splits,
    }


def compute_agent_metrics(
    agent_id: str,
    rounds: Sequence[RoundResult],
    *,
    starting_bankroll: float,
    ending_bankroll: float | None = None,
) -> AgentMetrics:
    """
    Build :class:`AgentMetrics` from round results and bankroll endpoints.

    If ``ending_bankroll`` is omitted, it defaults to ``starting_bankroll + total_profit_loss``.
    """
    agg = _aggregate_round_features(rounds)
    n = int(agg["n_rounds"])
    total_pl = float(agg["total_profit_loss"])
    end = float(ending_bankroll) if ending_bankroll is not None else starting_bankroll + total_pl
    denom = max(n, 1)
    wr = agg["wins"] / denom
    lr = agg["losses"] / denom
    pr = agg["pushes"] / denom
    return AgentMetrics(
        agent_id=agent_id,
        n_rounds=n,
        total_profit_loss=total_pl,
        starting_bankroll=float(starting_bankroll),
        ending_bankroll=end,
        average_profit_per_round=total_pl / denom,
        win_rate=wr,
        loss_rate=lr,
        push_rate=pr,
        natural_blackjacks=int(agg["natural_blackjacks"]),
        doubles=int(agg["doubles"]),
        splits=int(agg["splits"]),
    )


def compute_agent_metrics_with_tracker(
    agent_id: str,
    rounds: Sequence[RoundResult],
    tracker: BankrollTracker,
) -> AgentMetrics:
    """
    Same as :func:`compute_agent_metrics`, but reads starting/ending bankroll from
    :class:`~simulation.bankroll_tracker.BankrollTracker` (must have recorded the same rounds).
    """
    start = tracker.starting_bankroll(agent_id)
    end = tracker.current_bankroll(agent_id)
    return compute_agent_metrics(agent_id, rounds, starting_bankroll=start, ending_bankroll=end)


def format_comparison_table(metrics: Sequence[AgentMetrics]) -> str:
    """Simple text table for quick comparison of several agents."""
    headers = (
        "agent",
        "rounds",
        "P/L",
        "end_BR",
        "win%",
        "loss%",
        "push%",
        "BJ",
        "dbl",
        "splt",
    )
    rows: list[str] = ["\t".join(headers)]
    for m in metrics:
        rows.append(
            "\t".join(
                [
                    m.agent_id,
                    str(m.n_rounds),
                    f"{m.total_profit_loss:+.2f}",
                    f"{m.ending_bankroll:.2f}",
                    f"{100 * m.win_rate:.1f}",
                    f"{100 * m.loss_rate:.1f}",
                    f"{100 * m.push_rate:.1f}",
                    str(m.natural_blackjacks),
                    str(m.doubles),
                    str(m.splits),
                ]
            )
        )
    return "\n".join(rows)


__all__ = [
    "AgentMetrics",
    "compute_agent_metrics",
    "compute_agent_metrics_with_tracker",
    "format_comparison_table",
]
