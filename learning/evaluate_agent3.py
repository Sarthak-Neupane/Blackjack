"""
Evaluate a saved Agent 3 policy on the live engine (greedy, no learning).

Loads a pickle written by :func:`learning.policy_io.save_agent3_policy_pickle`
(default: ``outputs/models/agent3_qtable.pkl``), runs many rounds with the same
6-deck shoe and table rules as training, and reports aggregate stats.

Optional inspection (see :mod:`learning.agent3_inspect`): ``--inspect-q`` prints
Q-values for canonical states; ``--inspect-rounds N`` runs 1-10 greedy sample
rounds with legal actions and Q logged per step.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from agents.agent3_betting_policy import legal_bets_for_bankroll
from agents.agent3_ml import Agent3ML
from config import settings
from core.actions import PlayerAction
from core.hand import Hand
from core.round_manager import PlayerTurnContext, RoundManager
from core.shoe import Shoe
from learning.agent3_inspect import print_q_values_for_states, run_greedy_inspection_rounds
from learning.policy_io import DEFAULT_MODELS_DIR, load_agent3_policy_pickle


@dataclass
class EvalMetrics:
    """Aggregates from a fixed-policy evaluation run."""

    eval_rounds: int = 0
    wins: int = 0
    losses: int = 0
    pushes: int = 0
    win_rate: float = 0.0
    loss_rate: float = 0.0
    push_rate: float = 0.0
    cumulative_reward: float = 0.0
    avg_bankroll_delta_per_hand: float = 0.0
    final_bankroll: float = 0.0
    shoes_played: int = 0
    bankroll_after_each_shoe: list[float] = field(default_factory=list)
    policy_path: str = ""
    seed: int = 0
    avg_bet_size: float = 0.0
    action_q_states: int = 0
    action_q_entries: int = 0
    betting_q_states: int = 0
    betting_q_entries: int = 0
    bet_mode: str = "rule_based"
    bet_action_counts: dict[str, int] = field(default_factory=dict)


def load_agent3_policy(
    path: str | Path,
    *,
    seed: int = 0,
) -> tuple[Agent3ML, dict[str, object]]:
    """
    Load action + betting Q-tables into :class:`Agent3ML` (greedy, no learning).

    Uses ``default_q`` from saved metadata when present so unseen states behave
    like training.
    """
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"No saved policy at {path}. Train first: python3 -m learning.train_agent3"
        )
    action_q_data, bet_q_data, meta = load_agent3_policy_pickle(path)
    default_q = float(meta.get("default_q", 0.0))
    bet_mode = str(meta.get("betting_mode", "q_learning"))
    if bet_mode not in ("q_learning", "rule_based"):
        bet_mode = "q_learning"

    agent = Agent3ML(
        training=False,
        epsilon=0.0,
        alpha=0.0,
        gamma=0.0,
        default_q=default_q,
        rng=random.Random(seed),
        betting_mode=bet_mode,
        betting_epsilon=0.0,
    )
    agent.q_table.load_from_dict(action_q_data, clear=True)
    agent.betting_q_table.load_from_dict(bet_q_data, clear=True)
    return agent, meta


def _profit_bucket(profit: float) -> str:
    if profit > 1e-9:
        return "win"
    if profit < -1e-9:
        return "loss"
    return "push"


def _debug_print_round(
    round_index: int,
    round_result,
    trace: list[tuple[PlayerTurnContext, PlayerAction]],
) -> None:
    """Pretty-print one round for inspection (opening hand, decisions, payout)."""
    print(f"\n--- Debug round {round_index + 1} ---")
    print(f"Opening player cards: {[str(c) for c in round_result.initial_deal]}")
    if trace:
        first_ctx, _ = trace[0]
        print(f"Dealer upcard (visible): {first_ctx.dealer_upcard}")
    elif len(round_result.dealer_final_hand) >= 2:
        print(
            "Dealer upcard (visible): "
            f"{round_result.dealer_final_hand[1]} "
            "(hole was hidden during play)"
        )

    if not trace:
        print("(No player decisions — natural or immediate settlement.)")
    else:
        for step, (ctx, action) in enumerate(trace):
            ph = Hand(ctx.player_cards)
            print(
                f"  Step {step + 1}: total={ph.best_total()} soft={ph.is_soft()} "
                f"pair={len(ctx.player_cards) == 2 and ph.is_pair_for_split()} "
                f"dealer_up={ctx.dealer_upcard.rank.value} "
                f"can_double={ctx.can_double} can_split={ctx.can_split} "
                f"-> {action.name}"
            )

    print(f"Dealer final: {[str(c) for c in round_result.dealer_final_hand]}")
    for sub in round_result.subhands:
        print(
            f"  Hand {sub.index}: cards={[str(c) for c in sub.final_cards]} "
            f"payout={sub.payout.outcome.name} delta={sub.payout.bankroll_delta:.2f}"
        )
    print(
        f"Round total_reward={round_result.total_reward:.2f} "
        f"({_profit_bucket(round_result.total_reward)})"
    )


def evaluate_agent3(
    *,
    policy_path: str | Path = DEFAULT_MODELS_DIR / "agent3_qtable.pkl",
    eval_rounds: int = 10_000,
    seed: int = 123,
    initial_bankroll: float | None = None,
    table_min_bet: float | None = None,
    debug_rounds: int = 0,
    inspect_q: bool = False,
    inspect_rounds: int = 0,
    quiet: bool = False,
) -> tuple[EvalMetrics, Agent3ML]:
    """
    Run greedy evaluation (no Q updates) for ``eval_rounds`` hands.

    Reshuffles when penetration reaches the configured threshold (same as
    training). If bankroll drops below the table minimum, it resets to
    ``INITIAL_BANKROLL`` so the run completes the requested number of rounds.

    Args:
        policy_path: Pickle written by :func:`learning.policy_io.save_q_table_pickle`.
        eval_rounds: Number of completed betting rounds.
        seed: RNG seed for the shoe (and tie-breaking in greedy action pick).
        initial_bankroll: Starting bankroll (defaults to config).
        table_min_bet: Wager per round (defaults to config table minimum).
        debug_rounds: If > 0, print this many rounds step-by-step at the start (lightweight;
            no Q-values; see ``inspect_rounds`` for full inspection).
        inspect_q: Print Q-values for :data:`~learning.agent3_inspect.CANONICAL_Q_STATES`.
        inspect_rounds: If 1–10, run that many greedy sample rounds with legal actions and Q
            logged each step (uses a dedicated shoe; does not consume the evaluation shoe).
        quiet: If True, skip load confirmation lines (policy_io path still used).
    """
    policy_path = Path(policy_path).resolve()
    tmin = float(settings.TABLE_MIN_BET if table_min_bet is None else table_min_bet)
    bankroll = float(settings.INITIAL_BANKROLL if initial_bankroll is None else initial_bankroll)

    agent, meta = load_agent3_policy(policy_path, seed=seed + 1)
    if not quiet:
        print("Evaluating Agent 3 (greedy, no learning)")
        print(f"  Loaded Q-table (pickle): {policy_path}")
        print(f"  state_encoding_version={meta.get('state_encoding_version', '?')}")

    if inspect_q:
        print_q_values_for_states(agent)
    if inspect_rounds > 0:
        run_greedy_inspection_rounds(
            agent,
            n_rounds=inspect_rounds,
            shoe_seed=seed,
            table_min_bet=tmin,
            initial_bankroll=bankroll,
            round_label="Greedy inspection (manual)",
        )

    rng = random.Random(seed)
    shoe = Shoe(rng=rng)
    rm = RoundManager()

    metrics = EvalMetrics(policy_path=str(policy_path), seed=seed)
    wins = losses = pushes = 0
    cumulative = 0.0
    shoes = 0
    sum_bets = 0.0
    bet_counts: dict[str, int] = {}

    for ridx in range(eval_rounds):
        if shoe.should_reshuffle():
            metrics.bankroll_after_each_shoe.append(bankroll)
            shoe.reset()
            agent.reset_for_new_shoe()
            shoes += 1

        if bankroll < tmin:
            bankroll = float(settings.INITIAL_BANKROLL)

        legal_bets = legal_bets_for_bankroll(bankroll, table_min_bet=tmin, allow_all_in=True)
        bet = agent.choose_bet(bankroll, tmin, legal_bets)
        sum_bets += float(bet)
        ba = agent.last_selected_bet_action
        if ba is not None:
            bet_counts[str(ba)] = bet_counts.get(str(ba), 0) + 1

        use_trace = debug_rounds > 0 and ridx < debug_rounds
        trace: list[tuple[PlayerTurnContext, PlayerAction]] | None = [] if use_trace else None

        rr = rm.play_round(shoe=shoe, agent=agent, base_bet=bet, decision_trace=trace)

        if use_trace and trace is not None:
            _debug_print_round(ridx, rr, trace)

        profit = float(rr.total_reward)
        cumulative += profit
        bankroll += profit

        if profit > 1e-9:
            wins += 1
        elif profit < -1e-9:
            losses += 1
        else:
            pushes += 1

        if bankroll <= 0 or bankroll < tmin:
            bankroll = float(settings.INITIAL_BANKROLL)

        agent.observe_round_result(rr)

    metrics.eval_rounds = eval_rounds
    metrics.wins = wins
    metrics.losses = losses
    metrics.pushes = pushes
    n = max(eval_rounds, 1)
    metrics.win_rate = wins / n
    metrics.loss_rate = losses / n
    metrics.push_rate = pushes / n
    metrics.cumulative_reward = cumulative
    metrics.avg_bankroll_delta_per_hand = cumulative / n
    metrics.avg_bet_size = sum_bets / n
    metrics.final_bankroll = bankroll
    metrics.shoes_played = shoes
    if not metrics.bankroll_after_each_shoe:
        metrics.bankroll_after_each_shoe.append(bankroll)
    metrics.bet_mode = agent.betting_mode
    metrics.bet_action_counts = dict(sorted(bet_counts.items()))
    a_tbl = agent.q_table.as_dict()
    b_tbl = agent.betting_q_table.as_dict()
    metrics.action_q_states = len(a_tbl)
    metrics.action_q_entries = sum(len(v) for v in a_tbl.values())
    metrics.betting_q_states = len(b_tbl)
    metrics.betting_q_entries = sum(len(v) for v in b_tbl.values())

    if not quiet:
        print(
            "Action policy diagnostics: "
            f"states={metrics.action_q_states}, entries={metrics.action_q_entries}, "
            f"avg_reward/hand={metrics.avg_bankroll_delta_per_hand:+.4f}"
        )
        print(
            "Bet policy diagnostics: "
            f"mode={metrics.bet_mode}, states={metrics.betting_q_states}, "
            f"entries={metrics.betting_q_entries}, avg_bet={metrics.avg_bet_size:.2f}, "
            f"actions={metrics.bet_action_counts}"
        )

    return metrics, agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Agent 3 (greedy, no learning).")
    parser.add_argument(
        "--policy",
        type=str,
        default=str(DEFAULT_MODELS_DIR / "agent3_qtable.pkl"),
        help=f"Pickle from policy_io (default: {DEFAULT_MODELS_DIR}/agent3_qtable.pkl).",
    )
    parser.add_argument("--rounds", type=int, default=10_000, help="Number of evaluation hands.")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--debug-rounds",
        type=int,
        default=0,
        metavar="N",
        help="First N rounds: light step trace only (no Q-values). Default: 0.",
    )
    parser.add_argument(
        "--inspect-q",
        action="store_true",
        help="Print Q(s,a) for canonical encoded states (see agent3_inspect.CANONICAL_Q_STATES).",
    )
    parser.add_argument(
        "--inspect-rounds",
        type=int,
        default=0,
        metavar="N",
        help="Greedy sample rounds (1–10) with legal actions + Q-values each step. Default: 0.",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Skip bulk evaluation; only run --inspect-q / --inspect-rounds if set.",
    )
    args = parser.parse_args()

    bulk_rounds = 0 if args.inspect_only else args.rounds

    metrics, _agent = evaluate_agent3(
        policy_path=args.policy,
        eval_rounds=bulk_rounds,
        seed=args.seed,
        debug_rounds=args.debug_rounds,
        inspect_q=args.inspect_q,
        inspect_rounds=args.inspect_rounds,
    )

    print("Evaluation summary (greedy policy)")
    print(asdict(metrics))
    if metrics.bankroll_after_each_shoe:
        last_shoe_bankroll = metrics.bankroll_after_each_shoe[-1]
        print(f"Ending bankroll after last recorded shoe boundary: {last_shoe_bankroll:.2f}")


if __name__ == "__main__":
    main()
