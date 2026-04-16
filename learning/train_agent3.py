"""
Train Agent 3 with tabular Q-learning on the live engine (single player vs dealer).

Uses :class:`~core.round_manager.RoundManager` with optional ``decision_trace`` for
TD(0) backups. Agent 3 learns:

* **Action Q-table** for hit/stand/double transitions via TD(0) along trace.
* **Betting Q-table** (separate) with one terminal update per round.

Bet sizing rewards come from
:func:`~learning.reward_design.learning_reward` (bankroll delta per round).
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
from core.round_manager import PlayerTurnContext, RoundManager
from core.shoe import Shoe
from learning.policy_io import (
    DEFAULT_MODELS_DIR,
    save_agent3_policy_pickle,
    merge_policy_metadata,
    save_metadata_json,
)
from learning.reward_design import learning_reward
from learning.state_encoder import DecisionStateTuple, encode_decision_state


def _apply_td_trace(
    agent: Agent3ML,
    trace: list[tuple[PlayerTurnContext, PlayerAction]],
    round_reward: float,
) -> None:
    """
    One-step Q backups along the round's decisions.

    Intermediate rewards are 0; the final transition carries the full round
    profit. States are encoded only from observable context (``player_cards``,
    upcard, flags) — same encoding as :meth:`Agent3ML.choose_action` uses.
    """
    if not agent.training or not trace:
        return

    n = len(trace)
    for i, (ctx, action) in enumerate(trace):
        state: DecisionStateTuple = encode_decision_state(
            ctx, bankroll=None, current_bet=None
        )
        terminal = i == n - 1
        if terminal:
            agent.observe_transition(state, action, round_reward, None, True)
        else:
            next_ctx = trace[i + 1][0]
            agent.observe_transition(state, action, 0.0, next_ctx, False)


@dataclass
class TrainingMetrics:
    """Aggregates printed and saved after training."""

    total_rounds: int = 0
    total_shoe_reshuffles: int = 0
    cumulative_reward: float = 0.0
    wins: int = 0
    losses: int = 0
    pushes: int = 0
    bankroll_resets: int = 0
    epsilon_start: float = 0.1
    epsilon_end: float = 0.01
    final_epsilon: float = 0.0
    final_bankroll: float = 0.0
    avg_reward_per_round: float = 0.0
    win_rate: float = 0.0
    loss_rate: float = 0.0
    push_rate: float = 0.0
    bankroll_samples: list[float] = field(default_factory=list)
    avg_bet_size: float = 0.0
    bet_mode: str = ""
    final_bet_epsilon: float = 0.0
    bet_action_counts: dict[str, int] = field(default_factory=dict)
    action_q_states: int = 0
    action_q_entries: int = 0
    betting_q_states: int = 0
    betting_q_entries: int = 0


def _epsilon_at_round(round_index: int, total_rounds: int, start: float, end: float) -> float:
    if total_rounds <= 1:
        return float(end)
    t = round_index / max(total_rounds - 1, 1)
    return float(start + (end - start) * t)


def train_agent3(
    *,
    total_rounds: int = 5_000,
    seed: int = 42,
    initial_bankroll: float | None = None,
    table_min_bet: float | None = None,
    epsilon_start: float = 0.15,
    epsilon_end: float = 0.02,
    alpha: float = 0.1,
    gamma: float = 0.99,
    default_q: float = 0.0,
    bet_epsilon_start: float | None = None,
    bet_epsilon_end: float | None = None,
    betting_mode: str = "q_learning",
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    save_prefix: str = "agent3",
    bankroll_history_stride: int = 100,
    quiet: bool = False,
) -> tuple[Agent3ML, TrainingMetrics]:
    """
    Run tabular Q-learning for ``total_rounds`` rounds.

    Reshuffles the shoe when penetration reaches the configured threshold (same
    shoe object :meth:`~core.shoe.Shoe.reset`). If bankroll falls below the minimum bet or to zero, it resets to
    ``INITIAL_BANKROLL`` so training continues. Each round the agent picks a legal
    bet from :func:`agents.agent3_betting_policy.default_allowed_bet_ladder` via
    the selected betting layer (``q_learning`` by default).

    Returns the trained agent and filled :class:`TrainingMetrics`.

    Persists the Q-table and JSON metadata via :mod:`learning.policy_io` under
    ``models_dir``. When ``quiet`` is False, prints absolute paths for both files.
    """
    rng = random.Random(seed)
    tmin = float(settings.TABLE_MIN_BET if table_min_bet is None else table_min_bet)
    bankroll = float(settings.INITIAL_BANKROLL if initial_bankroll is None else initial_bankroll)

    agent = Agent3ML(
        training=True,
        epsilon=epsilon_start,
        alpha=alpha,
        gamma=gamma,
        default_q=default_q,
        rng=random.Random(seed + 1),
        betting_mode=betting_mode,
        betting_epsilon=epsilon_start if bet_epsilon_start is None else bet_epsilon_start,
    )
    shoe = Shoe(rng=rng)
    rm = RoundManager()
    metrics = TrainingMetrics(
        epsilon_start=epsilon_start,
        epsilon_end=epsilon_end,
        bet_mode=betting_mode,
    )

    bet_eps_start = epsilon_start if bet_epsilon_start is None else float(bet_epsilon_start)
    bet_eps_end = epsilon_end if bet_epsilon_end is None else float(bet_epsilon_end)
    sum_bets = 0.0
    bet_counts: dict[str, int] = {}

    for ridx in range(total_rounds):
        eps = _epsilon_at_round(ridx, total_rounds, epsilon_start, epsilon_end)
        bet_eps = _epsilon_at_round(ridx, total_rounds, bet_eps_start, bet_eps_end)
        agent.epsilon = eps
        agent.betting_epsilon = bet_eps

        if shoe.should_reshuffle():
            shoe.reset()
            agent.reset_for_new_shoe()
            metrics.total_shoe_reshuffles += 1

        if bankroll < tmin:
            bankroll = float(settings.INITIAL_BANKROLL)
            metrics.bankroll_resets += 1

        legal_bets = legal_bets_for_bankroll(bankroll, table_min_bet=tmin, allow_all_in=True)
        bet = agent.choose_bet(bankroll, tmin, legal_bets)
        sum_bets += float(bet)
        ba = agent.last_selected_bet_action
        if ba is not None:
            bet_counts[str(ba)] = bet_counts.get(str(ba), 0) + 1

        trace: list[tuple[PlayerTurnContext, PlayerAction]] = []
        round_result = rm.play_round(
            shoe=shoe,
            agent=agent,
            base_bet=bet,
            decision_trace=trace,
        )

        rr = learning_reward(round_result)
        _apply_td_trace(agent, trace, rr)

        profit = float(round_result.total_reward)
        bankroll += profit
        if bankroll <= 0 or bankroll < tmin:
            bankroll = float(settings.INITIAL_BANKROLL)
            metrics.bankroll_resets += 1

        metrics.total_rounds += 1
        metrics.cumulative_reward += profit
        if profit > 1e-9:
            metrics.wins += 1
        elif profit < -1e-9:
            metrics.losses += 1
        else:
            metrics.pushes += 1

        agent.observe_round_result(round_result)

        if bankroll_history_stride > 0 and (ridx + 1) % bankroll_history_stride == 0:
            metrics.bankroll_samples.append(bankroll)

    metrics.final_bankroll = bankroll
    metrics.final_epsilon = float(agent.epsilon)
    metrics.final_bet_epsilon = float(agent.betting_epsilon)
    n = max(metrics.total_rounds, 1)
    metrics.avg_reward_per_round = metrics.cumulative_reward / n
    metrics.avg_bet_size = sum_bets / n
    metrics.win_rate = metrics.wins / n
    metrics.loss_rate = metrics.losses / n
    metrics.push_rate = metrics.pushes / n
    metrics.bet_action_counts = dict(sorted(bet_counts.items()))

    act = agent.q_table.as_dict()
    bq = agent.betting_q_table.as_dict()
    metrics.action_q_states = len(act)
    metrics.action_q_entries = sum(len(v) for v in act.values())
    metrics.betting_q_states = len(bq)
    metrics.betting_q_entries = sum(len(v) for v in bq.values())

    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pkl_path = out_dir / f"{save_prefix}_qtable.pkl"
    meta_path = out_dir / f"{save_prefix}_training.json"

    meta = merge_policy_metadata(
        {
            "total_rounds": metrics.total_rounds,
            "seed": seed,
            "epsilon_start": epsilon_start,
            "epsilon_end": epsilon_end,
            "alpha": alpha,
            "gamma": gamma,
            "default_q": default_q,
            "betting_mode": betting_mode,
            "bet_epsilon_start": bet_eps_start,
            "bet_epsilon_end": bet_eps_end,
            "table_min_bet": tmin,
            "initial_bankroll": float(settings.INITIAL_BANKROLL),
            "shoe_reshuffles": metrics.total_shoe_reshuffles,
            "bankroll_resets": metrics.bankroll_resets,
            "cumulative_reward": metrics.cumulative_reward,
            "avg_reward_per_round": metrics.avg_reward_per_round,
            "win_rate": metrics.win_rate,
            "loss_rate": metrics.loss_rate,
            "push_rate": metrics.push_rate,
            "final_bankroll": metrics.final_bankroll,
            "bankroll_samples": metrics.bankroll_samples,
            "avg_bet_size": metrics.avg_bet_size,
            "bet_action_counts": metrics.bet_action_counts,
            "action_q_states": metrics.action_q_states,
            "action_q_entries": metrics.action_q_entries,
            "betting_q_states": metrics.betting_q_states,
            "betting_q_entries": metrics.betting_q_entries,
        }
    )
    save_agent3_policy_pickle(
        pkl_path,
        action_q_table=agent.q_table,
        betting_q_table=agent.betting_q_table,
        metadata=meta,
    )
    save_metadata_json(meta_path, meta)

    if not quiet:
        print(f"Saved Agent 3 policy (pickle): {pkl_path.resolve()}")
        print(f"Saved training metadata (JSON): {meta_path.resolve()}")
        print(
            "Action learning diagnostics: "
            f"epsilon={metrics.final_epsilon:.4f}, states={metrics.action_q_states}, "
            f"entries={metrics.action_q_entries}, avg_reward/round={metrics.avg_reward_per_round:+.4f}"
        )
        print(
            "Bet learning diagnostics: "
            f"mode={metrics.bet_mode}, epsilon={metrics.final_bet_epsilon:.4f}, "
            f"states={metrics.betting_q_states}, entries={metrics.betting_q_entries}, "
            f"avg_bet={metrics.avg_bet_size:.2f}, actions={metrics.bet_action_counts}"
        )

    return agent, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Agent 3 (tabular Q-learning).")
    parser.add_argument("--rounds", type=int, default=3_000, help="Number of rounds to simulate.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epsilon-start", type=float, default=0.15)
    parser.add_argument("--epsilon-end", type=float, default=0.02)
    parser.add_argument("--bet-epsilon-start", type=float, default=None)
    parser.add_argument("--bet-epsilon-end", type=float, default=None)
    parser.add_argument(
        "--betting-mode",
        type=str,
        default="q_learning",
        choices=["q_learning", "rule_based"],
        help="Bet layer mode during training.",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=str(DEFAULT_MODELS_DIR),
        help=f"Directory for policy_io outputs (default: {DEFAULT_MODELS_DIR}).",
    )
    args = parser.parse_args()

    print("Training Agent 3 (tabular Q-learning)…")
    agent, metrics = train_agent3(
        total_rounds=args.rounds,
        seed=args.seed,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        bet_epsilon_start=args.bet_epsilon_start,
        bet_epsilon_end=args.bet_epsilon_end,
        betting_mode=args.betting_mode,
        models_dir=args.models_dir,
    )
    print("Training complete.")
    print(asdict(metrics))
    del agent


if __name__ == "__main__":
    main()
