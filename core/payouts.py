"""
Bet resolution: wins, losses, pushes, natural Blackjack (3:2), doubles, splits.

Pure functions — no round orchestration. Callers supply bust flags, totals, and
whether the player had a **natural** two-card Blackjack (eligible for 3:2).
Split-derived two-card 21 is **not** natural; it is resolved like any other 21
vs the dealer (even money on the wager for that hand).

Insurance and surrender are not implemented (see project settings).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from config import settings


class PayoutOutcome(str, Enum):
    """High-level result for one player hand vs the dealer."""

    LOSS = "loss"
    WIN = "win"
    PUSH = "push"
    NATURAL_BLACKJACK = "natural_blackjack"


@dataclass(frozen=True, slots=True)
class PayoutResult:
    """
    Settlement for a single player hand.

    ``amount`` and ``bankroll_delta`` are the same for this module: signed net
    change from the player’s perspective (profit positive, loss negative). The
    duplicate field keeps reports explicit when you later aggregate spots.
    """

    outcome: PayoutOutcome
    amount: float
    bankroll_delta: float

    @property
    def label(self) -> str:
        """Same as ``outcome.value`` for stable logging / APIs."""
        return self.outcome.value

    def as_dict(self) -> dict[str, float | str]:
        """Readable serialisation (e.g. logs or reports)."""
        return {
            "outcome": self.outcome.value,
            "amount": self.amount,
            "bankroll_delta": self.bankroll_delta,
        }


def total_wager(base_bet: float, *, is_doubled: bool = False) -> float:
    """Money at risk on this hand (double down doubles the stake)."""
    if base_bet <= 0:
        raise ValueError("base_bet must be positive")
    w = float(base_bet)
    return w * 2.0 if is_doubled else w


def _result(outcome: PayoutOutcome, delta: float) -> PayoutResult:
    return PayoutResult(outcome=outcome, amount=delta, bankroll_delta=delta)


def resolve_player_hand(
    *,
    base_bet: float,
    is_doubled: bool = False,
    player_bust: bool = False,
    dealer_bust: bool = False,
    player_natural_blackjack: bool = False,
    dealer_natural_blackjack: bool = False,
    player_total: int = 0,
    dealer_total: int = 0,
    blackjack_payout_multiplier: float | None = None,
) -> PayoutResult:
    """
    Resolve one player hand against the dealer (no insurance, no surrender).

    **Call conventions**

    - ``player_natural_blackjack`` is ``True`` only for a two-card natural on
      the **original** (non-split) hand. Split hands that make 21 with two
      cards should use ``False`` here; they pay even money like a normal 21.
    - ``dealer_natural_blackjack`` means the dealer’s hand is a natural
      (two-card 21) when relevant to beating the player.
    - ``is_doubled`` scales the stake; natural Blackjack never doubles in
      casino rules — if both are ever true, the natural path ignores the
      double (callers should avoid sending that).

    **Profit convention**

    - Even-money win: profit equals the **total wager** on that hand.
    - Natural (3:2): profit equals ``base_bet * blackjack_payout_multiplier``
      (typically 1.5 × base bet), not multiplied by ``is_doubled``.

    Args:
        base_bet: Stake for this hand before doubling.
        is_doubled: If ``True``, total wager is ``2 * base_bet``.
        player_bust / dealer_bust: Whether that side went over 21.
        player_natural_blackjack: Two-card natural on a non-split opening hand.
        dealer_natural_blackjack: Dealer natural Blackjack.
        player_total / dealer_total: Best totals when not bust (ignored if bust
            for that side, except dealer_total when dealer bust is True is unused).
        blackjack_payout_multiplier: Defaults to :data:`config.settings.BLACKJACK_PAYOUT`.

    Returns:
        :class:`PayoutResult` with outcome label and signed bankroll change.
    """
    if base_bet <= 0:
        raise ValueError("base_bet must be positive")

    mult = (
        settings.BLACKJACK_PAYOUT
        if blackjack_payout_multiplier is None
        else blackjack_payout_multiplier
    )
    wager = base_bet * (2.0 if is_doubled else 1.0)

    # 1) Player bust — lose full wager (covers doubled stake).
    if player_bust:
        return _result(PayoutOutcome.LOSS, -wager)

    # 2) Dealer natural — beats any non-natural player total (incl. multi-card 21).
    if dealer_natural_blackjack:
        if player_natural_blackjack:
            return _result(PayoutOutcome.PUSH, 0.0)
        return _result(PayoutOutcome.LOSS, -wager)

    # 3) Player natural vs non-natural dealer — pays 3:2 on **base** bet only.
    if player_natural_blackjack:
        profit = float(base_bet) * float(mult)
        return _result(PayoutOutcome.NATURAL_BLACKJACK, profit)

    # 4) No player natural from here; remaining cases use even money on ``wager``.
    if dealer_bust:
        return _result(PayoutOutcome.WIN, wager)

    if player_total > dealer_total:
        return _result(PayoutOutcome.WIN, wager)
    if player_total < dealer_total:
        return _result(PayoutOutcome.LOSS, -wager)
    return _result(PayoutOutcome.PUSH, 0.0)
