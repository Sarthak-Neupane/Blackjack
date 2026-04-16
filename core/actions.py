"""
Player actions shared across rules, agents, and learning.

Single definition of HIT, STAND, DOUBLE, SPLIT for consistent comparisons
and (optional) integer indices for tabular methods.
"""

from __future__ import annotations

from enum import IntEnum


class PlayerAction(IntEnum):
    """Discrete actions available to the player when the rules allow them."""

    HIT = 0
    STAND = 1
    DOUBLE = 2
    SPLIT = 3


# Convenience aliases (same objects as enum members).
HIT = PlayerAction.HIT
STAND = PlayerAction.STAND
DOUBLE = PlayerAction.DOUBLE
SPLIT = PlayerAction.SPLIT

__all__ = ["PlayerAction", "HIT", "STAND", "DOUBLE", "SPLIT"]
