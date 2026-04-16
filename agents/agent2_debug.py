"""
Validation and debug printing for :class:`~agents.agent2_counting.Agent2Counting`.

Enable debug mode when constructing the agent (``Agent2Counting(debug=True)``).
The agent then records:

* Last :meth:`~agents.agent2_counting.Agent2Counting.choose_bet` snapshot
  (running count, estimated true count, chosen bet, shoe estimates).
* Per-decision rows in :attr:`~agents.agent2_counting.Agent2Counting.debug_round_events`
  (split-chart plays vs count deviations vs plain basic strategy).

Typical simulation loop::

    agent = Agent2Counting(debug=True)
    ...
    agent.observe_round_start(..., public_context={"cards_remaining": shoe.cards_remaining})
    bet = agent.choose_bet(...)
    if verbose:
        print_agent2_count_snapshot(agent, label="pre-round")
    ...
    # after the round
    if verbose:
        print_agent2_round_decisions(agent)
"""

from __future__ import annotations

from typing import Any, TextIO

from agents.agent2_counting import Agent2Counting
from agents.hilo_counter import decks_remaining_from_cards_left


def format_count_snapshot(agent: Agent2Counting, *, label: str = "") -> str:
    """
    One block of text: running count, estimated true count, cards/decks remaining.

    Does not require ``debug=True`` — uses the agent's current counter and shoe
    estimates as they stand when called.
    """
    rc = agent.counter.running_count
    tc = agent.true_count()
    rem = agent.estimated_cards_remaining()
    dr = decks_remaining_from_cards_left(rem)
    head = f"[Agent2{(' ' + label) if label else ''}]"
    lines = [
        head,
        f"  running_count:           {rc:+d}",
        f"  estimated_true_count:    {tc:.3f}",
        f"  cards_remaining (est.):  {rem}",
        f"  decks_remaining (est.):    {dr:.4f}",
    ]
    return "\n".join(lines)


def format_last_bet_debug(agent: Agent2Counting) -> str:
    """Format :attr:`~agents.agent2_counting.Agent2Counting.debug_last_bet_record` or a short notice."""
    rec = agent.debug_last_bet_record
    if rec is None:
        return "[Agent2 bet] (no debug record — enable Agent2Counting(debug=True) and call choose_bet)"
    lines = [
        "[Agent2 last bet]",
        f"  chosen_bet:                {rec['chosen_bet']}",
        f"  running_count @ bet:       {rec['running_count']:+d}",
        f"  true_count @ bet:          {rec['true_count']:.3f}",
        f"  cards_remaining (est.):   {rec['cards_remaining_estimate']}",
        f"  decks_remaining (est.):    {rec['decks_remaining_estimate']:.4f}",
        f"  table_min / bankroll:      {rec['table_min_bet']} / {rec['bankroll']}",
    ]
    return "\n".join(lines)


def format_round_events(agent: Agent2Counting) -> str:
    """Format :attr:`~agents.agent2_counting.Agent2Counting.debug_round_events`."""
    events = agent.debug_round_events
    if not events:
        return "[Agent2 decisions] (empty — enable debug=True; log clears each observe_round_start)"
    lines: list[str] = ["[Agent2 decisions this round]"]
    for i, ev in enumerate(events, start=1):
        lines.append(_format_one_event(i, ev))
    return "\n".join(lines)


def _format_one_event(index: int, ev: dict[str, Any]) -> str:
    kind = ev.get("kind", "?")
    if kind == "split_chart":
        return (
            f"  {index}. SPLIT (chart) → {ev['action']} | RC={ev['running_count']:+d} "
            f"TC={ev['true_count']:.3f} | {ev.get('note', '')}"
        )
    parts = [
        f"  {index}. {kind}",
        f"hand={ev.get('hand', '')}",
        f"RC={ev['running_count']:+d}",
        f"TC={ev['true_count']:.3f}",
        f"base={ev['base_action']}",
        f"after_dev={ev['after_deviation']}",
        f"final={ev['final_action']}",
    ]
    if ev.get("count_deviation_triggered"):
        parts.append("[COUNT DEVIATION]")
    if ev.get("coerced_to_legal"):
        parts.append("(coerced to legal)")
    return " | ".join(parts)


def print_agent2_count_snapshot(
    agent: Agent2Counting,
    *,
    label: str = "",
    file: TextIO | None = None,
) -> None:
    """Print :func:`format_count_snapshot` to ``file`` (default stdout)."""
    print(format_count_snapshot(agent, label=label), file=file)


def print_agent2_last_bet(agent: Agent2Counting, *, file: TextIO | None = None) -> None:
    """Print :func:`format_last_bet_debug`."""
    print(format_last_bet_debug(agent), file=file)


def print_agent2_round_decisions(agent: Agent2Counting, *, file: TextIO | None = None) -> None:
    """Print :func:`format_round_events`."""
    print(format_round_events(agent), file=file)


def print_agent2_debug_bundle(
    agent: Agent2Counting,
    *,
    label: str = "",
    file: TextIO | None = None,
) -> None:
    """
    Print snapshot, last bet record, and this round's decision lines (debug mode).

    Intended for a single well-placed call after a round (or before/after bet).
    """
    print(format_count_snapshot(agent, label=label), file=file)
    print(format_last_bet_debug(agent), file=file)
    print(format_round_events(agent), file=file)


__all__ = [
    "format_count_snapshot",
    "format_last_bet_debug",
    "format_round_events",
    "print_agent2_count_snapshot",
    "print_agent2_debug_bundle",
    "print_agent2_last_bet",
    "print_agent2_round_decisions",
]
