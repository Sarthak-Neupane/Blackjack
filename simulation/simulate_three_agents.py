"""
Shared-table simulation: three agents, one dealer, one 6-deck shoe.

**Main entry:** :func:`main` — compares Agent 1 (basic strategy), Agent 2 (Hi-Lo),
and Agent 3 (tabular Q from a saved policy). Use ``--trials N`` for many independent
shoes and :func:`run_multi_trial_comparison` aggregates (mean P/L, σ, rates).

Each shoe runs until :meth:`~core.shoe.Shoe.should_reshuffle` (default **80%**
penetration) or until a seat cannot cover the table minimum. Does not reshuffle
mid-session; each trial is a fresh shoe.
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from agents.agent1_basic import Agent1Basic
from agents.agent2_counting import Agent2Counting
from agents.agent3_ml import Agent3ML, BettingMode
from agents.agent3_betting_policy import legal_bets_for_bankroll
from agents.base_agent import BaseAgent
from config import settings
from core.round_manager import RoundResult
from core.shoe import Shoe
from core.table import MultiTableRoundManager, NUM_TABLE_SEATS
from learning.evaluate_agent3 import load_agent3_policy
from simulation.bankroll_tracker import BankrollTracker
from simulation.metrics import AgentMetrics, compute_agent_metrics, format_comparison_table


def _clamp_bet_to_ladder(chosen: float, bankroll: float, allowed_bets: Sequence[float]) -> float:
    """Snap ``chosen`` to an affordable rung: max legal bet ≤ chosen, else smallest affordable."""
    br = float(bankroll)
    c = float(chosen)
    legal = sorted(float(b) for b in allowed_bets if float(b) <= br + 1e-9)
    if not legal:
        return 0.0
    at_or_below = [x for x in legal if x <= c + 1e-9]
    if at_or_below:
        return max(at_or_below)
    return legal[0]


@dataclass(frozen=True, slots=True)
class SingleShoeRunResult:
    """Outcome of one full shoe at the three-seat table (no reshuffle)."""

    final_bankrolls: tuple[float, float, float]
    rounds_played: int
    round_results_by_seat: tuple[list[RoundResult], list[RoundResult], list[RoundResult]]
    #: ``"penetration"`` — reached reshuffle threshold; ``"bankroll"`` — stopped because a seat could not cover the table minimum.
    stop_reason: str


def _mean_stdev(xs: Sequence[float]) -> tuple[float, float]:
    """Sample mean and standard deviation; stdev is 0 when fewer than two values."""
    if not xs:
        return 0.0, 0.0
    m = float(statistics.mean(xs))
    if len(xs) < 2:
        return m, 0.0
    return m, float(statistics.stdev(xs))


@dataclass(frozen=True, slots=True)
class AggregatedAgentTrialStats:
    """Mean and spread of per-shoe outcomes for one agent over many trials."""

    agent_id: str
    n_trials: int
    mean_ending_bankroll: float
    stdev_ending_bankroll: float
    mean_profit_loss: float
    stdev_profit_loss: float
    variance_profit_loss: float
    mean_win_rate: float
    stdev_win_rate: float
    mean_loss_rate: float
    stdev_loss_rate: float
    mean_push_rate: float
    stdev_push_rate: float

    def format_report_block(self) -> str:
        lines = [
            f"Agent: {self.agent_id}",
            f"  Trials:                  {self.n_trials}",
            f"  Mean ending bankroll:    {self.mean_ending_bankroll:.2f}  (σ={self.stdev_ending_bankroll:.2f})",
            f"  Mean P/L:                {self.mean_profit_loss:+.2f}  (σ={self.stdev_profit_loss:.2f}, Var={self.variance_profit_loss:.2f})",
            f"  Mean win / loss / push:  {self.mean_win_rate:.4f} / {self.mean_loss_rate:.4f} / {self.mean_push_rate:.4f}",
            f"  Stdev win / loss / push: {self.stdev_win_rate:.4f} / {self.stdev_loss_rate:.4f} / {self.stdev_push_rate:.4f}",
        ]
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class MultiTrialRunResult:
    """Aggregate over independent single-shoe runs (fresh shoe and bankroll each trial)."""

    n_trials: int
    starting_bankroll: float
    agent_stats: tuple[AggregatedAgentTrialStats, AggregatedAgentTrialStats, AggregatedAgentTrialStats]
    mean_rounds_played: float
    stdev_rounds_played: float
    trials_stopped_at_penetration: int
    trials_stopped_at_bankroll: int


def run_multi_trial_comparison(
    n_trials: int,
    agents: Sequence[BaseAgent],
    rng: random.Random,
    *,
    starting_bankroll: float,
    agent_ids: Sequence[str],
    table_min_bet: float | None = None,
    max_bet_ladder: float | None = None,
) -> MultiTrialRunResult:
    """
    Run :func:`run_three_agent_simulation` ``n_trials`` times.

    Each trial uses a newly shuffled 6-deck shoe, resets agents via
    ``reset_for_new_shoe``, and starts each seat at ``starting_bankroll``.
    Stops each trial at reshuffle penetration (or early if a seat cannot cover
    the table minimum).
    """
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")
    if len(agent_ids) != NUM_TABLE_SEATS:
        raise ValueError("agent_ids must have length 3")

    br0 = float(starting_bankroll)
    starts = (br0, br0, br0)

    # Per-trial scalars (shared table → same rounds count for all agents).
    rounds_each: list[float] = []
    stop_pen = 0
    stop_br = 0

    # Per agent, per trial: metrics for aggregation.
    end_br: list[list[float]] = [[], [], []]
    pl: list[list[float]] = [[], [], []]
    wr: list[list[float]] = [[], [], []]
    lr: list[list[float]] = [[], [], []]
    pr: list[list[float]] = [[], [], []]

    for _ in range(n_trials):
        shoe = Shoe(rng=rng)
        run = run_three_agent_simulation(
            agents,
            shoe=shoe,
            rng=None,
            starting_bankrolls=starts,
            agent_ids=agent_ids,
            table_min_bet=table_min_bet,
            max_bet_ladder=max_bet_ladder,
        )
        rounds_each.append(float(run.rounds_played))
        if run.stop_reason == "penetration":
            stop_pen += 1
        else:
            stop_br += 1

        per_m = compute_comparison_metrics(
            run, agent_ids=agent_ids, starting_bankroll=br0
        )
        for seat in range(NUM_TABLE_SEATS):
            m = per_m[seat]
            end_br[seat].append(m.ending_bankroll)
            pl[seat].append(m.total_profit_loss)
            wr[seat].append(m.win_rate)
            lr[seat].append(m.loss_rate)
            pr[seat].append(m.push_rate)

    mean_r, sd_r = _mean_stdev(rounds_each)

    agg: list[AggregatedAgentTrialStats] = []
    for seat in range(NUM_TABLE_SEATS):
        m_br, s_br = _mean_stdev(end_br[seat])
        m_pl, s_pl = _mean_stdev(pl[seat])
        m_wr, s_wr = _mean_stdev(wr[seat])
        m_lr, s_lr = _mean_stdev(lr[seat])
        m_pr, s_pr = _mean_stdev(pr[seat])
        agg.append(
            AggregatedAgentTrialStats(
                agent_id=agent_ids[seat],
                n_trials=n_trials,
                mean_ending_bankroll=m_br,
                stdev_ending_bankroll=s_br,
                mean_profit_loss=m_pl,
                stdev_profit_loss=s_pl,
                variance_profit_loss=s_pl * s_pl,
                mean_win_rate=m_wr,
                stdev_win_rate=s_wr,
                mean_loss_rate=m_lr,
                stdev_loss_rate=s_lr,
                mean_push_rate=m_pr,
                stdev_push_rate=s_pr,
            )
        )

    return MultiTrialRunResult(
        n_trials=n_trials,
        starting_bankroll=br0,
        agent_stats=(agg[0], agg[1], agg[2]),
        mean_rounds_played=mean_r,
        stdev_rounds_played=sd_r,
        trials_stopped_at_penetration=stop_pen,
        trials_stopped_at_bankroll=stop_br,
    )


def format_multi_trial_report(
    result: MultiTrialRunResult,
    *,
    penetration: float,
    policy_path: Path,
    base_seed: int | None,
) -> str:
    """Text summary for multi-trial aggregation."""
    lines: list[str] = [
        "=" * 72,
        f"Multi-trial comparison ({result.n_trials} independent shoes, 3 seats each)",
        "=" * 72,
        f"Starting bankroll per agent per trial: {result.starting_bankroll:.2f}",
        f"Target stop: reshuffle at {100 * penetration:.0f}% penetration (or bankroll stop)",
        f"Policy (Agent 3): {policy_path}",
    ]
    if base_seed is not None:
        lines.append(f"Base RNG seed: {base_seed}")
    lines.extend(
        [
            "",
            "Trials completed at reshuffle penetration: "
            f"{result.trials_stopped_at_penetration} / {result.n_trials}",
            "Trials stopped early (seat below table min): "
            f"{result.trials_stopped_at_bankroll} / {result.n_trials}",
            "",
            "Rounds per shoe (same for all three seats in a trial): "
            f"mean={result.mean_rounds_played:.2f}, σ={result.stdev_rounds_played:.2f}",
            "",
            "Per-agent aggregates (mean ± σ across trials)",
            "-" * 72,
        ]
    )
    for a in result.agent_stats:
        lines.append(a.format_report_block())
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def run_three_agent_simulation(
    agents: Sequence[BaseAgent],
    *,
    shoe: Shoe | None = None,
    rng: random.Random | None = None,
    starting_bankrolls: Sequence[float] | None = None,
    bankroll_tracker: BankrollTracker | None = None,
    agent_ids: Sequence[str] | None = None,
    table_min_bet: float | None = None,
    max_bet_ladder: float | None = None,
) -> SingleShoeRunResult:
    """
    Play **one** shoe at a three-seat table until penetration hits the reshuffle
    threshold (e.g. 80%). Does not reshuffle or continue.

    Args:
        agents: Exactly three agents: typically Agent 1, Agent 2, Agent 3 in order.
        shoe: Shared 6-deck shoe; built with ``rng`` if omitted.
        rng: Shuffle seed when ``shoe`` is omitted.
        starting_bankrolls: One balance per seat (default ``INITIAL_BANKROLL``).
        bankroll_tracker: Optional ledger for per-round deltas.
        agent_ids: Labels for the tracker (default ``seat0`` … ``seat2``).
        table_min_bet: Table minimum (defaults to settings).
        max_bet_ladder: Cap for :func:`agents.agent3_betting_policy.default_allowed_bet_ladder`.

    Returns:
        Final bankrolls, round count, and per-seat :class:`~core.round_manager.RoundResult`
        lists for metrics.

    Raises:
        ValueError: If agent count is wrong or any seat cannot cover the table minimum.
    """
    if len(agents) != NUM_TABLE_SEATS:
        raise ValueError(f"need exactly {NUM_TABLE_SEATS} agents, got {len(agents)}")

    tmin = float(settings.TABLE_MIN_BET if table_min_bet is None else table_min_bet)

    shoe = shoe if shoe is not None else Shoe(rng=rng or random.Random())
    mgr = MultiTableRoundManager()

    if starting_bankrolls is None:
        brs = [float(settings.INITIAL_BANKROLL)] * NUM_TABLE_SEATS
    else:
        if len(starting_bankrolls) != NUM_TABLE_SEATS:
            raise ValueError("starting_bankrolls must have length 3")
        brs = [float(x) for x in starting_bankrolls]

    ids: tuple[str, ...]
    if agent_ids is None:
        ids = tuple(f"seat{i}" for i in range(NUM_TABLE_SEATS))
    else:
        if len(agent_ids) != NUM_TABLE_SEATS:
            raise ValueError("agent_ids must have length 3")
        ids = tuple(agent_ids)

    if bankroll_tracker is not None:
        for i, aid in enumerate(ids):
            bankroll_tracker.register_agent(aid, starting_bankroll=brs[i])

    history: list[list[RoundResult]] = [[], [], []]

    for a in agents:
        a.reset_for_new_shoe()

    stop_reason = "penetration"
    while not shoe.should_reshuffle():
        if any(br < tmin - 1e-9 for br in brs):
            stop_reason = "bankroll"
            break
        for i, agent in enumerate(agents):
            pub: dict[str, Any] = {"cards_remaining": shoe.cards_remaining}
            agent.observe_round_start(
                shoe_penetration=shoe.penetration(),
                public_context=pub,
            )

        bets: list[float] = []
        for i, agent in enumerate(agents):
            legal = legal_bets_for_bankroll(
                brs[i],
                table_min_bet=tmin,
                allow_all_in=True,
            )
            raw = agent.choose_bet(
                bankroll=brs[i],
                table_min_bet=tmin,
                allowed_bets=legal,
                public_context={"cards_remaining": shoe.cards_remaining},
            )
            b = _clamp_bet_to_ladder(raw, brs[i], legal)
            if b < tmin - 1e-9:
                raise ValueError(
                    f"seat {i} cannot cover table minimum {tmin} (bankroll {brs[i]}); "
                    "increase starting bankroll or relax policy."
                )
            bets.append(b)

        table_result = mgr.play_three_seats(shoe, agents, bets)

        for seat_idx, seat_rr in enumerate(table_result.seat_results):
            rr = seat_rr.round_result
            history[seat_idx].append(rr)
            agents[seat_idx].observe_round_result(rr)
            brs[seat_idx] += rr.total_reward
            if bankroll_tracker is not None:
                bankroll_tracker.record_round(ids[seat_idx], rr.total_reward)

    n = len(history[0])
    return SingleShoeRunResult(
        final_bankrolls=(brs[0], brs[1], brs[2]),
        rounds_played=n,
        round_results_by_seat=(history[0], history[1], history[2]),
        stop_reason=stop_reason,
    )


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_agent3_policy_path() -> Path:
    """``<project>/outputs/models/agent3_qtable.pkl`` (same convention as :mod:`learning.evaluate_agent3`)."""
    return _project_root() / "outputs" / "models" / "agent3_qtable.pkl"


def build_comparison_agents(
    *,
    rng: random.Random,
    agent3_policy_path: Path,
    agent3_betting_mode: BettingMode | None = None,
) -> tuple[Agent1Basic, Agent2Counting, Agent3ML]:
    """
    Agent 1 (basic), Agent 2 (Hi-Lo + ramp), Agent 3 (greedy Q from pickle).

    Raises:
        FileNotFoundError: If ``agent3_policy_path`` is missing.
    """
    a1 = Agent1Basic(rng=random.Random(rng.randint(0, 2**31)))
    a2 = Agent2Counting(num_decks=settings.NUM_DECKS, debug=False)
    a3, _meta = load_agent3_policy(agent3_policy_path, seed=rng.randint(0, 2**31))
    if agent3_betting_mode is not None:
        a3.set_betting_mode(agent3_betting_mode)
    return a1, a2, a3


def compute_comparison_metrics(
    run: SingleShoeRunResult,
    *,
    agent_ids: Sequence[str],
    starting_bankroll: float,
) -> tuple[AgentMetrics, AgentMetrics, AgentMetrics]:
    """Per-agent :class:`~simulation.metrics.AgentMetrics` for one shoe."""
    if len(agent_ids) != NUM_TABLE_SEATS:
        raise ValueError("agent_ids must have length 3")
    out: list[AgentMetrics] = []
    for i, aid in enumerate(agent_ids):
        rounds = run.round_results_by_seat[i]
        end = run.final_bankrolls[i]
        out.append(
            compute_agent_metrics(
                aid,
                rounds,
                starting_bankroll=starting_bankroll,
                ending_bankroll=end,
            )
        )
    return out[0], out[1], out[2]


def format_single_shoe_report(
    run: SingleShoeRunResult,
    *,
    agent_ids: Sequence[str],
    starting_bankroll: float,
    penetration: float,
    seed: int | None,
    policy_path: Path,
    shoe_penetration_at_end: float,
) -> str:
    """Human-readable report: aggregate line, comparison table, per-agent blocks."""
    m1, m2, m3 = compute_comparison_metrics(
        run, agent_ids=agent_ids, starting_bankroll=starting_bankroll
    )
    metrics = (m1, m2, m3)

    stop_note = (
        "Stopped at reshuffle penetration (single shoe, no continuation)."
        if run.stop_reason == "penetration"
        else "Stopped early: at least one seat could not cover the table minimum "
        "(bankroll below minimum bet — shoe not exhausted to penetration)."
    )
    lines: list[str] = [
        "=" * 72,
        "Single-shoe comparison (3 seats, shared 6-deck shoe)",
        "=" * 72,
        f"Target reshuffle penetration: {100 * penetration:.0f}% (this script does not reshuffle and deal a second shoe)",
        f"Shoe penetration at end: {100 * shoe_penetration_at_end:.2f}%",
        stop_note,
        f"Policy (Agent 3): {policy_path}",
    ]
    if seed is not None:
        lines.append(f"RNG seed: {seed}")
    lines.append(f"Rounds played (table rounds): {run.rounds_played}")
    lines.append("")
    lines.append("Summary table")
    lines.append("-" * 72)
    lines.append(format_comparison_table(metrics))
    lines.append("")
    for m in metrics:
        lines.append(m.format_report_block())
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    """Run one or many comparison shoes and print results to stdout."""
    default_policy = default_agent3_policy_path()
    p = argparse.ArgumentParser(
        description=(
            "Compare Agent 1 (basic), Agent 2 (counting), and Agent 3 (ML) on a "
            "shared table. Use --trials for repeated independent shoes and aggregate stats."
        )
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for shuffles (default: OS entropy).",
    )
    p.add_argument(
        "--trials",
        type=int,
        default=1,
        metavar="N",
        help="Number of independent shoes (each: fresh shuffle, bankroll reset). Default: 1.",
    )
    p.add_argument(
        "--starting-bankroll",
        type=float,
        default=500.0,
        help="Starting bankroll per agent per trial (default: 500).",
    )
    p.add_argument(
        "--agent3-policy",
        type=Path,
        default=default_policy,
        help=f"Pickled Q-table (default: {default_policy})",
    )
    p.add_argument(
        "--agent3-betting-mode",
        type=str,
        default="from_policy",
        choices=["from_policy", "flat_minimum", "rule_based", "q_learning"],
        help="Override Agent 3 betting mode for experiments/debugging.",
    )
    args = p.parse_args(argv)

    if args.trials < 1:
        print("--trials must be at least 1.", file=sys.stderr)
        return 1

    rng = random.Random(args.seed) if args.seed is not None else random.Random()
    br0 = float(args.starting_bankroll)
    policy_path = args.agent3_policy.resolve()

    if not policy_path.is_file():
        print(
            f"Missing Agent 3 policy file:\n  {policy_path}\n\n"
            "Train and save a policy first, e.g.:\n"
            "  python3 -m learning.train_agent3\n"
            "or pass --agent3-policy to a pickle from learning.policy_io.save_q_table_pickle.",
            file=sys.stderr,
        )
        return 1

    mode_override: BettingMode | None
    if args.agent3_betting_mode == "from_policy":
        mode_override = None
    else:
        mode_override = cast(BettingMode, args.agent3_betting_mode)

    agents = build_comparison_agents(
        rng=rng,
        agent3_policy_path=policy_path,
        agent3_betting_mode=mode_override,
    )
    agent_ids = ("agent1_basic", "agent2_counting", "agent3_ml")

    if args.trials == 1:
        shoe = Shoe(rng=rng)
        run = run_three_agent_simulation(
            agents,
            shoe=shoe,
            starting_bankrolls=(br0, br0, br0),
            agent_ids=agent_ids,
        )
        report = format_single_shoe_report(
            run,
            agent_ids=agent_ids,
            starting_bankroll=br0,
            penetration=settings.RESHUFFLE_PENETRATION,
            seed=args.seed,
            policy_path=policy_path,
            shoe_penetration_at_end=shoe.penetration(),
        )
        print(report, end="")
        return 0

    multi = run_multi_trial_comparison(
        args.trials,
        agents,
        rng,
        starting_bankroll=br0,
        agent_ids=agent_ids,
    )
    report = format_multi_trial_report(
        multi,
        penetration=settings.RESHUFFLE_PENETRATION,
        policy_path=policy_path,
        base_seed=args.seed,
    )
    print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
