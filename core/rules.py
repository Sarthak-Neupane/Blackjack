"""
Table rule set for casino-style Blackjack.

Bundles flags and numeric parameters loaded from project settings.
No hand-level or legal-move logic here — only “what the table allows.”
"""

from __future__ import annotations

from dataclasses import dataclass

from config import settings


@dataclass(frozen=True, slots=True)
class TableRules:
    """
    Immutable snapshot of table configuration.

    Use :func:`default_table_rules` for the active project defaults from
    ``config.settings``.
    """

    num_decks: int
    reshuffle_penetration: float
    dealer_stands_on_soft_17: bool
    blackjack_payout: float
    allow_double: bool
    allow_double_after_split: bool
    allow_resplit: bool
    allow_split_aces: bool
    allow_surrender: bool
    allow_insurance: bool
    initial_bankroll: int
    table_min_bet: int

    def dealer_hits_soft_17(self) -> bool:
        """True if the dealer must hit soft 17 (S17 rule off)."""
        return not self.dealer_stands_on_soft_17


def default_table_rules() -> TableRules:
    """Build :class:`TableRules` from :mod:`config.settings` (project defaults)."""
    return TableRules(
        num_decks=settings.NUM_DECKS,
        reshuffle_penetration=settings.RESHUFFLE_PENETRATION,
        dealer_stands_on_soft_17=settings.DEALER_STANDS_ON_SOFT_17,
        blackjack_payout=settings.BLACKJACK_PAYOUT,
        allow_double=settings.ALLOW_DOUBLE,
        allow_double_after_split=settings.ALLOW_DOUBLE_AFTER_SPLIT,
        allow_resplit=settings.ALLOW_RESPLIT,
        allow_split_aces=settings.ALLOW_SPLIT_ACES,
        allow_surrender=settings.ALLOW_SURRENDER,
        allow_insurance=settings.ALLOW_INSURANCE,
        initial_bankroll=settings.INITIAL_BANKROLL,
        table_min_bet=settings.TABLE_MIN_BET,
    )


def is_double_allowed(rules: TableRules) -> bool:
    """Whether doubling down is permitted when rules allow it."""
    return rules.allow_double


def is_surrender_allowed(rules: TableRules) -> bool:
    """Whether late/early surrender is active for this table."""
    return rules.allow_surrender


def is_insurance_allowed(rules: TableRules) -> bool:
    """Whether the insurance side bet is offered."""
    return rules.allow_insurance
