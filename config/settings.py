"""
Central configuration for the Blackjack simulation.

Project-wide defaults for shoe size, penetration, table rules, and bankroll.
"""

from typing import Final

# --- Shoe ---
NUM_DECKS: Final[int] = 6
RESHUFFLE_PENETRATION: Final[float] = 0.80

# --- Dealer ---
DEALER_STANDS_ON_SOFT_17: Final[bool] = True

# --- Payouts ---
# Natural Blackjack pays this multiple of the main bet (e.g. 1.5 == 3:2).
BLACKJACK_PAYOUT: Final[float] = 1.5

# --- Player options ---
ALLOW_DOUBLE: Final[bool] = True
ALLOW_DOUBLE_AFTER_SPLIT: Final[bool] = True
ALLOW_RESPLIT: Final[bool] = True
ALLOW_SPLIT_ACES: Final[bool] = True
ALLOW_SURRENDER: Final[bool] = False
ALLOW_INSURANCE: Final[bool] = False

# --- Table / bankroll ---
INITIAL_BANKROLL: Final[int] = 500
TABLE_MIN_BET: Final[int] = 15
# Smallest chip increment for discrete allowed bet ladders (Agent 3 betting v1).
BET_CHIP_INCREMENT: Final[int] = 5
