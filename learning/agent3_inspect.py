"""
Manual inspection helpers for Agent 3: Q-table lookups and greedy play traces.

Use from the CLI via :mod:`learning.evaluate_agent3` or import in notebooks.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from agents.agent3_betting_policy import legal_bets_for_bankroll
from agents.agent3_ml import Agent3ML, q_learning_legal_actions
from agents.agent3_split_policy import basic_strategy_split_decision
from config import settings
from core.actions import DOUBLE, HIT, SPLIT, STAND, PlayerAction
from core.hand import Hand
from core.round_manager import PlayerTurnContext, RoundManager
from core.shoe import Shoe
from learning.state_encoder import DecisionStateTuple

# --- Canonical encoded states (see :func:`learning.state_encoder.encode_decision_state`) ---
# Tuple layout:
#   player_total, is_soft, is_pair, dealer_up, can_double, can_split, bankroll_b, bet_b
# Use -1 for unknown bankroll/bet buckets (training default).

CANONICAL_Q_STATES: list[tuple[str, DecisionStateTuple]] = [
    ("hard 12 vs 4, no double", (12, 0, 0, 4, 0, 0, -1, -1)),
    ("hard 16 vs 10, can double", (16, 0, 0, 10, 1, 0, -1, -1)),
    ("soft 17 vs A, can double", (17, 1, 0, 1, 1, 0, -1, -1)),
    ("hard 11 vs 6, can double", (11, 0, 0, 6, 1, 0, -1, -1)),
    ("pair 8,8 vs 10, can split & double", (16, 0, 1, 10, 1, 1, -1, -1)),
    ("hard 20 vs A (no split flag)", (20, 0, 0, 1, 0, 0, -1, -1)),
]


def print_q_values_for_states(
    agent: Agent3ML,
    states: Sequence[tuple[str, DecisionStateTuple]] | None = None,
    *,
    actions: tuple[PlayerAction, ...] = (HIT, STAND, DOUBLE),
) -> None:
    """
    Print Q(s, a) for fixed encoded states (no live hand).

    Useful to see what the table stored for typical strategy-chart cells. SPLIT
    is not stored in Q; split uses :func:`basic_strategy_split_decision` (v1 chart).
    """
    rows = list(states) if states is not None else list(CANONICAL_Q_STATES)
    print("\n--- Q-table lookup (canonical encoded states) ---")
    print(
        "Tuple layout: (player_total, soft, pair, dealer_up, can_double, can_split, "
        "bankroll_bucket, bet_bucket); -1 = unknown bucket."
    )
    for label, st in rows:
        parts = [f"{a.name}={agent.q_table.get_q_value(st, a):.4f}" for a in actions]
        print(f"  {label}")
        print(f"    encoded {st}")
        print(f"    {'  '.join(parts)}")
    print("--- end Q-table lookup ---\n")


def _format_decision_line(ctx: PlayerTurnContext) -> str:
    h = Hand(ctx.player_cards)
    pair = len(ctx.player_cards) == 2 and h.is_pair_for_split()
    return (
        f"total={h.best_total()} soft={h.is_soft()} pair={pair} "
        f"dealer_up={ctx.dealer_upcard.rank.value} "
        f"can_double={ctx.can_double} can_split={ctx.can_split}"
    )


def run_greedy_inspection_rounds(
    agent: Agent3ML,
    *,
    n_rounds: int = 5,
    shoe_seed: int = 0,
    table_min_bet: float | None = None,
    initial_bankroll: float | None = None,
    base_bet: float | None = None,
    round_label: str = "Greedy inspection",
) -> None:
    """
    Play ``n_rounds`` (clamped to 1–10) with greedy policy and log each decision.

    Uses :meth:`~agents.agent3_ml.Agent3ML.choose_bet` on
    :func:`agents.agent3_betting_policy.legal_bets_for_bankroll` unless ``base_bet`` is set (fixed stake for
    debugging). Bankroll updates after each round when using the betting policy.

    For every step: legal HIT/STAND/DOUBLE, Q-value per action, heuristic SPLIT
    note if applicable, and the action actually taken (including SPLIT).
    """
    n = max(1, min(10, int(n_rounds)))
    tmin = float(settings.TABLE_MIN_BET if table_min_bet is None else table_min_bet)
    br = float(settings.INITIAL_BANKROLL if initial_bankroll is None else initial_bankroll)
    rng = random.Random(shoe_seed)
    shoe = Shoe(rng=rng)
    rm = RoundManager()

    mode = f"fixed base_bet={base_bet}" if base_bet is not None else f"rule-based betting, bankroll_start={br}"
    print(f"\n--- {round_label}: {n} sample round(s), shoe_seed={shoe_seed}, {mode} ---")

    for ridx in range(n):
        if base_bet is not None:
            bet = float(base_bet)
        else:
            legal_bets = legal_bets_for_bankroll(br, table_min_bet=tmin, allow_all_in=True)
            bet = agent.choose_bet(br, tmin, legal_bets)
        trace: list[tuple[PlayerTurnContext, PlayerAction]] = []
        rr = rm.play_round(shoe=shoe, agent=agent, base_bet=bet, decision_trace=trace)

        print(
            f"\n  Round {ridx + 1}/{n}  bet={bet:.2f}  total_reward={rr.total_reward:.2f}  ({rr.outcome_summary})"
        )
        if base_bet is None:
            br += float(rr.total_reward)

        if not trace:
            print("    (no decisions — naturals or immediate settlement)")
            print(f"    dealer: {[str(c) for c in rr.dealer_final_hand]}")
            agent.observe_round_result(rr)
            continue

        for step, (ctx, taken) in enumerate(trace):
            legal = q_learning_legal_actions(ctx)
            qmap = agent.q_values_for_decision(ctx)
            chart_split = basic_strategy_split_decision(ctx)

            q_str = "  ".join(f"{a.name}={qmap.get(a, float('nan')):.4f}" for a in legal)
            print(f"    Step {step + 1}: {_format_decision_line(ctx)}")
            print(f"      legal Q-actions: {[a.name for a in legal]}")
            print(f"      Q: {q_str}")
            if chart_split is SPLIT:
                print(
                    "      basic-strategy split (v1 chart): SPLIT; "
                    f"executed {taken.name} (not from Q-table)"
                )
            else:
                print(f"      chosen action: {taken.name}  (greedy max Q over legal Q-actions)")

        print(f"    dealer final: {[str(c) for c in rr.dealer_final_hand]}")
        for sub in rr.subhands:
            print(
                f"    hand {sub.index}: {[str(c) for c in sub.final_cards]} "
                f"-> {sub.payout.outcome.name} ({sub.payout.bankroll_delta:+.2f})"
            )

        agent.observe_round_result(rr)

    print(f"--- end {round_label} ---\n")
