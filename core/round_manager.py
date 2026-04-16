"""
Orchestrates a single round: deal, player turns (including splits), dealer, payouts.

Single player; multiple sub-hands after splits. Bankroll is not mutated here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from config import settings
from core.actions import PlayerAction
from core.card import Card
from core.dealer import Dealer
from core.hand import Hand
from core.payouts import PayoutResult, resolve_player_hand
from core.rules import TableRules, default_table_rules
from core.shoe import Shoe

# Most U.S. shoe games allow at most four hands from repeated splits.
MAX_SPLIT_HANDS: int = 4


@dataclass(frozen=True, slots=True)
class PlayerTurnContext:
    """
    Observable state for one decision on the active sub-hand.

    The dealer hole card is never exposed. Use :attr:`player_cards` for policy
    or encoders — it is an immutable snapshot; :attr:`player_hand` is the same
    cards but may be mutated by the engine after :meth:`choose_action` returns.
    """

    player_hand: Hand
    player_cards: tuple[Card, ...]
    dealer_upcard: Card
    can_hit: bool
    can_stand: bool
    can_double: bool
    can_split: bool
    hand_index: int
    num_subhands: int


@runtime_checkable
class PlayerPolicy(Protocol):
    """Minimal agent surface for one decision in the round."""

    def choose_action(self, ctx: PlayerTurnContext) -> PlayerAction:
        """Return the next action given the visible game state."""
        ...


@dataclass(frozen=True, slots=True)
class SubHandOutcome:
    """One player spot after the round (possibly from a split)."""

    index: int
    cards_at_start: tuple[Card, ...]
    final_cards: tuple[Card, ...]
    actions: tuple[PlayerAction, ...]
    doubled: bool
    payout: PayoutResult


@dataclass(frozen=True, slots=True)
class RoundResult:
    """Full round: opening deal, every sub-hand, dealer, and combined profit."""

    initial_deal: tuple[Card, ...]
    subhands: tuple[SubHandOutcome, ...]
    dealer_final_hand: tuple[Card, ...]
    bet_size: float
    total_reward: float
    outcome_summary: str


@dataclass
class _MutableSubHand:
    """Working state for one player spot."""

    hand: Hand
    base_bet: float
    doubled: bool = False
    actions: list[PlayerAction] = field(default_factory=list)
    from_split: bool = False
    # Split aces: one draw then stand (no hit), except resplitting another A,A.
    is_ace_split_line: bool = False
    cards_at_start: tuple[Card, ...] = ()


class RoundManager:
    """
    Runs one betting round for one player against the house.

    Deal order: player, dealer hole, player, dealer upcard. Naturals settle
    before play. Sub-hands are finished depth-first (left split before right).
    The dealer acts once after all sub-hands finish. If every sub-hand busts,
    the dealer does not draw.
    """

    __slots__ = ("_rules", "_dealer")

    def __init__(self, rules: TableRules | None = None) -> None:
        self._rules: TableRules = default_table_rules() if rules is None else rules
        self._dealer = Dealer(rules=self._rules)

    @property
    def dealer(self) -> Dealer:
        return self._dealer

    def play_round(
        self,
        *,
        shoe: Shoe,
        agent: PlayerPolicy,
        base_bet: float,
        decision_trace: list[tuple[PlayerTurnContext, PlayerAction]] | None = None,
    ) -> RoundResult:
        """
        Play one full round.

        If ``decision_trace`` is a list, append ``(context, action)`` for each
        player choice (for RL training). Contexts are immutable snapshots at
        decision time.
        """
        if base_bet < settings.TABLE_MIN_BET:
            raise ValueError(
                f"base_bet {base_bet} is below table minimum {settings.TABLE_MIN_BET}"
            )

        self._dealer.reset_hand()
        player = Hand()
        player.add_card(shoe.deal())
        self._dealer.add_card(shoe.deal())
        player.add_card(shoe.deal())
        self._dealer.add_card(shoe.deal())

        initial_deal = tuple(player.cards)
        if self._dealer.upcard() is None:
            raise RuntimeError("Dealer should have an upcard after the initial deal.")

        player_natural = player.is_blackjack()
        dealer_natural = self._dealer.hand.is_blackjack()

        if player_natural or dealer_natural:
            payout = resolve_player_hand(
                base_bet=base_bet,
                is_doubled=False,
                player_bust=False,
                dealer_bust=False,
                player_natural_blackjack=player_natural,
                dealer_natural_blackjack=dealer_natural,
                player_total=player.best_total(),
                dealer_total=self._dealer.final_total(),
            )
            sub = SubHandOutcome(
                index=0,
                cards_at_start=initial_deal,
                final_cards=tuple(player.cards),
                actions=(),
                doubled=False,
                payout=payout,
            )
            return RoundResult(
                initial_deal=initial_deal,
                subhands=(sub,),
                dealer_final_hand=tuple(self._dealer.hand.cards),
                bet_size=base_bet,
                total_reward=payout.amount,
                outcome_summary=sub.payout.label,
            )

        root = _MutableSubHand(hand=player, base_bet=base_bet, from_split=False)
        finished: list[_MutableSubHand] = []
        # One spot on the table; each split increases this by one (1 → 2 → …).
        total_hands: list[int] = [1]

        self._play_hand_recursive(
            shoe=shoe,
            agent=agent,
            sub=root,
            finished=finished,
            total_hands=total_hands,
            hand_index=0,
            decision_trace=decision_trace,
        )

        any_alive = any(not sh.hand.is_bust() for sh in finished)
        if any_alive:
            self._dealer.play(shoe)

        outcomes: list[SubHandOutcome] = []
        total_reward = 0.0
        for idx, sh in enumerate(finished):
            started = sh.cards_at_start if sh.cards_at_start else tuple(sh.hand.cards)
            pay = resolve_player_hand(
                base_bet=sh.base_bet,
                is_doubled=sh.doubled,
                player_bust=sh.hand.is_bust(),
                dealer_bust=self._dealer.hand.is_bust(),
                player_natural_blackjack=False,
                dealer_natural_blackjack=self._dealer.hand.is_blackjack(),
                player_total=sh.hand.best_total(),
                dealer_total=self._dealer.final_total(),
            )
            total_reward += pay.amount
            outcomes.append(
                SubHandOutcome(
                    index=idx,
                    cards_at_start=started,
                    final_cards=tuple(sh.hand.cards),
                    actions=tuple(sh.actions),
                    doubled=sh.doubled,
                    payout=pay,
                )
            )

        summary = "+".join(o.payout.label for o in outcomes)
        return RoundResult(
            initial_deal=initial_deal,
            subhands=tuple(outcomes),
            dealer_final_hand=tuple(self._dealer.hand.cards),
            bet_size=base_bet,
            total_reward=total_reward,
            outcome_summary=summary,
        )

    def _play_hand_recursive(
        self,
        *,
        shoe: Shoe,
        agent: PlayerPolicy,
        sub: _MutableSubHand,
        finished: list[_MutableSubHand],
        total_hands: list[int],
        hand_index: int,
        decision_trace: list[tuple[PlayerTurnContext, PlayerAction]] | None = None,
    ) -> None:
        """Play one logical hand; on split, finish left then right (depth-first)."""
        if not sub.cards_at_start:
            sub.cards_at_start = tuple(sub.hand.cards)

        while True:
            if self._terminal_without_action(sub, total_hands[0]):
                finished.append(sub)
                return

            h = sub.hand
            if h.is_bust() or h.best_total() == 21:
                finished.append(sub)
                return

            ctx = self._make_context(
                sub=sub,
                total_hands=total_hands[0],
                hand_index=hand_index,
            )
            action = agent.choose_action(ctx)
            if decision_trace is not None:
                decision_trace.append((ctx, action))

            if action is PlayerAction.SPLIT:
                if not ctx.can_split:
                    raise ValueError("Split is not allowed for this hand.")
                left, right = self._split_pair(shoe, sub)
                total_hands[0] += 1
                self._play_hand_recursive(
                    shoe=shoe,
                    agent=agent,
                    sub=left,
                    finished=finished,
                    total_hands=total_hands,
                    hand_index=hand_index,
                    decision_trace=decision_trace,
                )
                self._play_hand_recursive(
                    shoe=shoe,
                    agent=agent,
                    sub=right,
                    finished=finished,
                    total_hands=total_hands,
                    hand_index=hand_index + 1,
                    decision_trace=decision_trace,
                )
                return

            if action is PlayerAction.DOUBLE:
                if not ctx.can_double:
                    raise ValueError("Double is not allowed for this hand.")
                sub.doubled = True
                sub.actions.append(PlayerAction.DOUBLE)
                sub.hand.add_card(shoe.deal())
                finished.append(sub)
                return

            if action is PlayerAction.HIT:
                if not ctx.can_hit:
                    raise ValueError("Hit is not allowed (bust or 21).")
                sub.actions.append(PlayerAction.HIT)
                sub.hand.add_card(shoe.deal())
                if sub.hand.is_bust() or sub.hand.best_total() == 21:
                    finished.append(sub)
                    return
                continue

            if action is PlayerAction.STAND:
                sub.actions.append(PlayerAction.STAND)
                finished.append(sub)
                return

            raise ValueError(f"Unknown action: {action!r}")

    def _terminal_without_action(self, sub: _MutableSubHand, total_hands: int) -> bool:
        """Ace split one-card rule (auto-stand) unless another A,A resplit is legal."""
        h = sub.hand
        if h.is_bust():
            return True
        if h.best_total() == 21:
            return True
        if not sub.is_ace_split_line:
            return False
        if len(h) != 2:
            return True
        if h.is_pair_for_split() and self._can_split_hand(h, total_hands):
            return False
        return True

    def _split_pair(self, shoe: Shoe, sub: _MutableSubHand) -> tuple[_MutableSubHand, _MutableSubHand]:
        h = sub.hand
        c0, c1 = h.cards[0], h.cards[1]
        ace_pair = c0.is_ace and c1.is_ace

        left = Hand([c0])
        right = Hand([c1])
        left.add_card(shoe.deal())
        right.add_card(shoe.deal())

        left_sub = _MutableSubHand(
            hand=left,
            base_bet=sub.base_bet,
            from_split=True,
            is_ace_split_line=ace_pair,
        )
        right_sub = _MutableSubHand(
            hand=right,
            base_bet=sub.base_bet,
            from_split=True,
            is_ace_split_line=ace_pair,
        )
        return left_sub, right_sub

    def _can_split_hand(self, hand: Hand, total_hands: int) -> bool:
        if total_hands >= MAX_SPLIT_HANDS:
            return False
        if len(hand) != 2 or not hand.is_pair_for_split():
            return False
        a, b = hand.cards[0], hand.cards[1]
        if (a.is_ace or b.is_ace) and not self._rules.allow_split_aces:
            return False
        if total_hands > 1 and not self._rules.allow_resplit:
            return False
        return True

    def _make_context(
        self,
        *,
        sub: _MutableSubHand,
        total_hands: int,
        hand_index: int,
    ) -> PlayerTurnContext:
        up = self._dealer.upcard()
        if up is None:
            raise RuntimeError("Dealer upcard missing during player decision.")
        h = sub.hand
        bust = h.is_bust()
        total = h.best_total()

        can_hit = (not bust) and (total < 21) and (not sub.is_ace_split_line)
        can_stand = not bust
        das_ok = (not sub.from_split) or self._rules.allow_double_after_split
        can_double = (
            self._rules.allow_double
            and len(h) == 2
            and not sub.doubled
            and das_ok
            and (not sub.is_ace_split_line)
        )
        can_split = self._can_split_hand(h, total_hands)

        return PlayerTurnContext(
            player_hand=h,
            player_cards=tuple(h.cards),
            dealer_upcard=up,
            can_hit=can_hit,
            can_stand=can_stand,
            can_double=can_double,
            can_split=can_split,
            hand_index=hand_index,
            num_subhands=total_hands,
        )
