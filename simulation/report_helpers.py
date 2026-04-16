"""
Console tables and optional CSV export for three-agent comparison runs.

Works with :class:`~simulation.simulate_three_agents.MultiTrialRunResult` and/or
concatenated :class:`~core.round_manager.RoundResult` lists per seat (for bet
size and action frequencies).
"""

from __future__ import annotations

import csv
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from config import settings
from core.actions import DOUBLE, HIT, SPLIT, STAND
from core.round_manager import RoundResult
from simulation.simulate_three_agents import MultiTrialRunResult, SingleShoeRunResult


def default_reports_dir(project_root: Path | None = None) -> Path:
    """``<project>/outputs/reports`` (creatable by callers)."""
    root = project_root if project_root is not None else Path(__file__).resolve().parent.parent
    return root / "outputs" / "reports"


def concatenate_shoe_trials(
    trials: Sequence[SingleShoeRunResult],
) -> tuple[list[RoundResult], list[RoundResult], list[RoundResult]]:
    """
    Concatenate per-seat round lists from many independent shoes (same seat order).

    Use after running multiple :func:`~simulation.simulate_three_agents.run_multi_trial_comparison`
    trials if you collect each :class:`~simulation.simulate_three_agents.SingleShoeRunResult`.
    """
    a0: list[RoundResult] = []
    a1: list[RoundResult] = []
    a2: list[RoundResult] = []
    for t in trials:
        a0.extend(t.round_results_by_seat[0])
        a1.extend(t.round_results_by_seat[1])
        a2.extend(t.round_results_by_seat[2])
    return a0, a1, a2


@dataclass(frozen=True, slots=True)
class BettingBehaviorSummary:
    """Aggregated stake patterns from ``RoundResult.bet_size`` and sub-hands."""

    n_rounds: int
    mean_bet: float
    stdev_bet: float
    min_bet: float
    max_bet: float
    pct_rounds_at_table_min: float
    pct_rounds_with_double: float
    mean_subhands_per_round: float


@dataclass(frozen=True, slots=True)
class ActionFrequencySummary:
    """
    Player decisions across rounds.

    **Split:** engine records split *decisions* via extra sub-hands (see
    :mod:`simulation.metrics`); ``split_decisions`` matches that definition.
    HIT/STAND/DOUBLE come from :attr:`SubHandOutcome.actions`.
    """

    hit: int
    stand: int
    double: int
    split_decisions: int

    @property
    def total_decisions(self) -> int:
        """Hits, stands, doubles, and split decisions (comparable denominator for mix %)."""
        return self.hit + self.stand + self.double + self.split_decisions

    def pct(self, kind: str) -> float:
        """Share of ``total_decisions`` for ``'hit'|'stand'|'double'|'split'``."""
        d = self.total_decisions
        if d == 0:
            return 0.0
        key = kind.lower()
        if key == "hit":
            return self.hit / d
        if key == "stand":
            return self.stand / d
        if key == "double":
            return self.double / d
        if key == "split":
            return self.split_decisions / d
        raise ValueError(f"unknown kind: {kind!r}")


def _mean_stdev(xs: Sequence[float]) -> tuple[float, float]:
    if not xs:
        return 0.0, 0.0
    m = float(statistics.mean(xs))
    if len(xs) < 2:
        return m, 0.0
    return m, float(statistics.stdev(xs))


def compute_betting_behavior(
    rounds: Sequence[RoundResult],
    *,
    table_min_bet: float | None = None,
) -> BettingBehaviorSummary:
    """Mean/std/min/max bet size, share at table min, doubles, sub-hands per round."""
    tmin = float(settings.TABLE_MIN_BET if table_min_bet is None else table_min_bet)
    if not rounds:
        return BettingBehaviorSummary(
            n_rounds=0,
            mean_bet=0.0,
            stdev_bet=0.0,
            min_bet=0.0,
            max_bet=0.0,
            pct_rounds_at_table_min=0.0,
            pct_rounds_with_double=0.0,
            mean_subhands_per_round=0.0,
        )

    bets = [float(r.bet_size) for r in rounds]
    m, s = _mean_stdev(bets)
    at_min = sum(1 for b in bets if abs(b - tmin) < 1e-6)
    with_dbl = sum(
        1
        for r in rounds
        if any(sh.doubled for sh in r.subhands)
    )
    sub_avg = statistics.mean(len(r.subhands) for r in rounds)
    n = len(rounds)
    return BettingBehaviorSummary(
        n_rounds=n,
        mean_bet=m,
        stdev_bet=s,
        min_bet=min(bets),
        max_bet=max(bets),
        pct_rounds_at_table_min=at_min / n,
        pct_rounds_with_double=with_dbl / n,
        mean_subhands_per_round=float(sub_avg),
    )


def compute_action_frequencies(rounds: Sequence[RoundResult]) -> ActionFrequencySummary:
    """Count HIT/STAND/DOUBLE from sub-hand action traces and split decisions from tree shape."""
    hit = stand = dbl = 0
    split_decisions = 0
    for r in rounds:
        split_decisions += max(0, len(r.subhands) - 1)
        for sh in r.subhands:
            for a in sh.actions:
                if a is HIT:
                    hit += 1
                elif a is STAND:
                    stand += 1
                elif a is DOUBLE:
                    dbl += 1
                elif a is SPLIT:
                    # Defensive: split is usually not stored on sub-hands.
                    split_decisions += 1
    return ActionFrequencySummary(
        hit=hit,
        stand=stand,
        double=dbl,
        split_decisions=split_decisions,
    )


def _fmt_pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def format_financial_summary_table(
    multi: MultiTrialRunResult,
) -> str:
    """Fixed-width table: mean ending bankroll, mean P/L, mean win/loss/push (multi-trial)."""
    headers = (
        "agent",
        "trials",
        "mean_end_BR",
        "σ_BR",
        "mean_P/L",
        "σ_P/L",
        "win%",
        "loss%",
        "push%",
    )
    rows: list[str] = [
        "Financial summary (averages across independent shoes)",
        "-" * 100,
        "  ".join(f"{h:>12}" for h in headers),
        "-" * 100,
    ]
    for a in multi.agent_stats:
        rows.append(
            "  ".join(
                [
                    f"{a.agent_id:>12}",
                    f"{a.n_trials:>12}",
                    f"{a.mean_ending_bankroll:>12.2f}",
                    f"{a.stdev_ending_bankroll:>12.2f}",
                    f"{a.mean_profit_loss:>+12.2f}",
                    f"{a.stdev_profit_loss:>12.2f}",
                    f"{100 * a.mean_win_rate:>11.1f}%",
                    f"{100 * a.mean_loss_rate:>11.1f}%",
                    f"{100 * a.mean_push_rate:>11.1f}%",
                ]
            )
        )
    rows.append("")
    rows.append(
        f"Mean rounds per shoe: {multi.mean_rounds_played:.2f} (σ={multi.stdev_rounds_played:.2f})  |  "
        f"trials @ penetration: {multi.trials_stopped_at_penetration}/{multi.n_trials}  |  "
        f"trials @ bankroll stop: {multi.trials_stopped_at_bankroll}/{multi.n_trials}"
    )
    return "\n".join(rows)


def format_betting_behavior_table(
    agent_ids: Sequence[str],
    per_agent_rounds: tuple[Sequence[RoundResult], Sequence[RoundResult], Sequence[RoundResult]],
    *,
    table_min_bet: float | None = None,
) -> str:
    """Table of stake behavior (mean bet, spread, % at min, % rounds doubled)."""
    tmin = float(settings.TABLE_MIN_BET if table_min_bet is None else table_min_bet)
    headers = (
        "agent",
        "rounds",
        "mean_bet",
        "σ_bet",
        "min",
        "max",
        "@min",
        "rnd_dbl%",
        "sub/rnd",
    )
    lines = [
        "Bet size behavior (per round; table min = "
        f"{tmin:.0f})",
        "-" * 100,
        "  ".join(f"{h:>12}" for h in headers),
        "-" * 100,
    ]
    for i, aid in enumerate(agent_ids):
        b = compute_betting_behavior(per_agent_rounds[i], table_min_bet=tmin)
        lines.append(
            "  ".join(
                [
                    f"{aid:>12}",
                    f"{b.n_rounds:>12}",
                    f"{b.mean_bet:>12.2f}",
                    f"{b.stdev_bet:>12.2f}",
                    f"{b.min_bet:>12.2f}",
                    f"{b.max_bet:>12.2f}",
                    f"{_fmt_pct(b.pct_rounds_at_table_min):>12}",
                    f"{_fmt_pct(b.pct_rounds_with_double):>12}",
                    f"{b.mean_subhands_per_round:>12.2f}",
                ]
            )
        )
    lines.append("")
    return "\n".join(lines)


def format_action_frequency_table(
    agent_ids: Sequence[str],
    per_agent_rounds: tuple[Sequence[RoundResult], Sequence[RoundResult], Sequence[RoundResult]],
) -> str:
    """Table of HIT/STAND/DOUBLE/SPLIT mix (counts and % of all decisions)."""
    headers = ("agent", "HIT", "STAND", "DBL", "SPLIT", "total", "H%", "St%", "D%", "Sp%")
    lines = [
        "Action frequencies (sub-hand traces + split decisions)",
        "-" * 100,
        "  ".join(f"{h:>10}" for h in headers),
        "-" * 100,
    ]
    for i, aid in enumerate(agent_ids):
        af = compute_action_frequencies(per_agent_rounds[i])
        t = af.total_decisions
        lines.append(
            "  ".join(
                [
                    f"{aid:>10}",
                    f"{af.hit:>10}",
                    f"{af.stand:>10}",
                    f"{af.double:>10}",
                    f"{af.split_decisions:>10}",
                    f"{t:>10}",
                    f"{_fmt_pct(af.pct('hit')):>10}",
                    f"{_fmt_pct(af.pct('stand')):>10}",
                    f"{_fmt_pct(af.pct('double')):>10}",
                    f"{_fmt_pct(af.pct('split')):>10}",
                ]
            )
        )
    lines.append("")
    return "\n".join(lines)


def build_three_agent_console_report(
    *,
    multi: MultiTrialRunResult,
    per_agent_rounds: tuple[Sequence[RoundResult], Sequence[RoundResult], Sequence[RoundResult]],
    agent_ids: Sequence[str],
    table_min_bet: float | None = None,
    title: str | None = None,
) -> str:
    """
    Full console report: financial summary, betting behavior, action frequencies.

    ``per_agent_rounds`` should include **all** rounds across all shoes you want
    summarized (e.g. from :func:`concatenate_shoe_trials`).
    """
    if len(agent_ids) != 3 or len(per_agent_rounds) != 3:
        raise ValueError("require three agent ids and three round lists")
    head = title or "Three-agent comparison report"
    parts = [
        "=" * 100,
        head,
        "=" * 100,
        "",
        format_financial_summary_table(multi),
        "",
        format_betting_behavior_table(agent_ids, per_agent_rounds, table_min_bet=table_min_bet),
        format_action_frequency_table(agent_ids, per_agent_rounds),
    ]
    return "\n".join(parts).rstrip() + "\n"


def save_three_agent_report_csvs(
    *,
    multi: MultiTrialRunResult,
    per_agent_rounds: tuple[Sequence[RoundResult], Sequence[RoundResult], Sequence[RoundResult]],
    agent_ids: Sequence[str],
    stem: str = "three_agent_report",
    output_dir: Path | None = None,
    table_min_bet: float | None = None,
) -> list[Path]:
    """
    Write CSVs under ``outputs/reports/`` (or ``output_dir``): summary, betting, actions.

    Returns paths created.
    """
    if len(agent_ids) != 3 or len(per_agent_rounds) != 3:
        raise ValueError("require three agent ids and three round lists")
    out = default_reports_dir() if output_dir is None else Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmin = float(settings.TABLE_MIN_BET if table_min_bet is None else table_min_bet)
    written: list[Path] = []

    summary_path = out / f"{stem}_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "agent_id",
                "n_trials",
                "starting_bankroll",
                "mean_ending_bankroll",
                "stdev_ending_bankroll",
                "mean_profit_loss",
                "stdev_profit_loss",
                "variance_profit_loss",
                "mean_win_rate",
                "mean_loss_rate",
                "mean_push_rate",
            ]
        )
        for a in multi.agent_stats:
            w.writerow(
                [
                    a.agent_id,
                    a.n_trials,
                    multi.starting_bankroll,
                    f"{a.mean_ending_bankroll:.6f}",
                    f"{a.stdev_ending_bankroll:.6f}",
                    f"{a.mean_profit_loss:.6f}",
                    f"{a.stdev_profit_loss:.6f}",
                    f"{a.variance_profit_loss:.6f}",
                    f"{a.mean_win_rate:.6f}",
                    f"{a.mean_loss_rate:.6f}",
                    f"{a.mean_push_rate:.6f}",
                ]
            )
        w.writerow([])
        w.writerow(
            [
                "meta_mean_rounds_per_shoe",
                multi.mean_rounds_played,
                "meta_stdev_rounds_per_shoe",
                multi.stdev_rounds_played,
                "trials_at_penetration",
                multi.trials_stopped_at_penetration,
                "trials_at_bankroll_stop",
                multi.trials_stopped_at_bankroll,
            ]
        )
    written.append(summary_path)

    bet_path = out / f"{stem}_betting_behavior.csv"
    with bet_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "agent_id",
                "n_rounds",
                "table_min_bet",
                "mean_bet",
                "stdev_bet",
                "min_bet",
                "max_bet",
                "pct_rounds_at_table_min",
                "pct_rounds_with_any_double",
                "mean_subhands_per_round",
            ]
        )
        for i, aid in enumerate(agent_ids):
            b = compute_betting_behavior(per_agent_rounds[i], table_min_bet=tmin)
            w.writerow(
                [
                    aid,
                    b.n_rounds,
                    tmin,
                    f"{b.mean_bet:.6f}",
                    f"{b.stdev_bet:.6f}",
                    f"{b.min_bet:.6f}",
                    f"{b.max_bet:.6f}",
                    f"{b.pct_rounds_at_table_min:.6f}",
                    f"{b.pct_rounds_with_double:.6f}",
                    f"{b.mean_subhands_per_round:.6f}",
                ]
            )
    written.append(bet_path)

    act_path = out / f"{stem}_action_frequencies.csv"
    with act_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "agent_id",
                "hit",
                "stand",
                "double",
                "split_decisions",
                "total_decisions",
                "pct_hit",
                "pct_stand",
                "pct_double",
                "pct_split",
            ]
        )
        for i, aid in enumerate(agent_ids):
            af = compute_action_frequencies(per_agent_rounds[i])
            w.writerow(
                [
                    aid,
                    af.hit,
                    af.stand,
                    af.double,
                    af.split_decisions,
                    af.total_decisions,
                    f"{af.pct('hit'):.6f}",
                    f"{af.pct('stand'):.6f}",
                    f"{af.pct('double'):.6f}",
                    f"{af.pct('split'):.6f}",
                ]
            )
    written.append(act_path)

    return written


__all__ = [
    "ActionFrequencySummary",
    "BettingBehaviorSummary",
    "build_three_agent_console_report",
    "compute_action_frequencies",
    "compute_betting_behavior",
    "concatenate_shoe_trials",
    "default_reports_dir",
    "format_action_frequency_table",
    "format_betting_behavior_table",
    "format_financial_summary_table",
    "save_three_agent_report_csvs",
]
