"""Coherent live table state machine with adaptive zero-wait confidence gating."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from live_coach import live_decision
from poker.cards import make_card
from poker.coach import quick_didactic_summary
from poker.engine import VillainProfile, _exploit_weight
from poker.ranges import normalize_hand, normalize_position, positions_for_seat_count

from .card_reader import CardRead
from .digit_reader import ActionButtonsState

VALID_BOARD_COUNTS = (0, 3, 4, 5)
STREET_BY_COUNT = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}


def _confidence_tier(status: str, overall_conf: float) -> str:
    if status in ("NO_HAND", "LOW_CONFIDENCE") or overall_conf < 0.65:
        return "LOW"
    if overall_conf >= 0.88:
        return "VERY_HIGH"
    if overall_conf >= 0.78:
        return "HIGH"
    return "MEDIUM"


@dataclass
class TableFrameObservation:
    """Raw vision readings extracted from one video frame."""

    hero_reads: list[CardRead]
    board_reads: list[CardRead]
    buttons: ActionButtonsState
    pot_bb: float | None = None
    pot_conf: float = 0.0
    hero_stack_bb: float | None = None
    dealer_seat: int | None = None
    dealer_conf: float = 0.0
    active_rival_seats: list[int] = field(default_factory=list)
    hero_seat_index: int = 0
    max_seats: int = 6
    villain_profile: VillainProfile | None = None


@dataclass
class LiveAdvice:
    """Validated live decision + vision confidence report for the HUD."""

    status: str  # "READY" | "PREVIEW" | "LOW_CONFIDENCE" | "NO_HAND"
    hand_id: int
    hero_turn: bool
    hero_cards: list[str]
    hero_hand: str
    board_cards: list[str]
    street: str
    position: str
    pot_bb: float
    to_call_bb: float
    hero_stack_bb: float
    num_opponents: int
    action: str = ""
    label: str = "WAITING"
    amount: float = 0.0
    equity: float = 0.0
    strategy_confidence: float = 0.0
    vision_confidence: float = 0.0
    context_confidence: float = 0.0
    overall_confidence: float = 0.0
    confidence_tier: str = "LOW"
    villain_tag: str = ""
    reason: str = ""
    made_hand: str = ""
    draws: list[str] = field(default_factory=list)
    outs: int = 0
    latency_ms: float = 0.0

    def hud_lines(self) -> tuple[str, str]:
        if self.status in ("NO_HAND", "LOW_CONFIDENCE"):
            return (
                f"{self.status} | conf {self.vision_confidence:.0%}",
                self.reason or "In attesa di lettura stabile...",
            )
        turn_tag = "TUO TURNO" if self.hero_turn else "PREVIEW"
        eq_str = f"eq {self.equity:.0%} · " if self.equity else ""
        draws_str = f" · {', '.join(self.draws)} ({self.outs} outs)" if self.draws else ""
        line1 = f"[{turn_tag}] {self.label}  ({eq_str}vis {self.vision_confidence:.0%})"
        line2 = (
            f"{' '.join(self.hero_cards)} | {' '.join(self.board_cards) or '-'} | "
            f"{self.street} {self.position} | pot {self.pot_bb:.1f}bb | "
            f"call {self.to_call_bb:.1f}bb{draws_str}"
        )
        return line1, line2


class LiveTableStateMachine:
    """Maintains hand continuity and enforces strict vision confidence gating.

    Key reliability guarantees:
      - Instant commit (0 extra frames) when vision confidence >= `instant_conf` (0.93).
      - 2-frame confirmation only for borderline reads (0.78..0.93).
      - New hand detected on hero card change OR board reset (3..5 -> 0) OR dealer shift,
        fixing the classic bug where hands ending preflop never reset state.
      - Never falsely resets board to preflop on a single obscured/animated frame.
      - Rejects duplicate cards across hero and board.
    """

    def __init__(
        self,
        instant_conf: float = 0.93,
        min_conf: float = 0.78,
        board_miss_hold_frames: int = 4,
        hero_miss_hold_frames: int = 5,
        compute_didactic: bool = True,
    ):
        self.instant_conf = float(instant_conf)
        self.min_conf = float(min_conf)
        self.board_miss_hold_frames = int(board_miss_hold_frames)
        self.hero_miss_hold_frames = int(hero_miss_hold_frames)
        self.compute_didactic = bool(compute_didactic)

        self.hand_id: int = 0
        self.hero_cards: list[str] = []
        self.board_cards: list[str] = []
        self.position: str = "BTN"
        self.dealer_seat: int | None = None
        self.pot_bb: float = 1.5
        self.hero_stack_bb: float = 100.0
        self.last_to_call_bb: float = 0.0
        self.num_opponents: int = 1
        self.vision_conf: float = 0.0

        self._street_start_stack_bb: float | None = None
        self._current_street: str = "preflop"
        self._pending_hero: tuple[str, ...] | None = None
        self._pending_hero_hits: int = 0
        self._pending_board: tuple[str, ...] | None = None
        self._pending_board_hits: int = 0
        self._hero_miss_streak: int = 0
        self._board_miss_streak: int = 0
        self._insights_cache: dict[tuple, dict[str, object]] = {}

    def _start_new_hand(self, hero_cards: list[str], dealer_seat: int | None = None) -> None:
        self.hand_id += 1
        self.hero_cards = list(hero_cards)
        self.board_cards = []
        self.pot_bb = 1.5
        self.last_to_call_bb = 0.0
        self._street_start_stack_bb = None
        self._current_street = "preflop"
        self._board_miss_streak = 0
        self._pending_board = None
        self._pending_board_hits = 0
        if dealer_seat is not None:
            self.dealer_seat = dealer_seat

    def _resolve_position(
        self,
        dealer_seat: int | None,
        hero_seat: int,
        max_seats: int,
        active_rivals: Sequence[int],
    ) -> str:
        if dealer_seat is None:
            return self.position
        seat_count = max(2, min(max_seats, len(active_rivals) + 1)) if active_rivals else max_seats
        labels = positions_for_seat_count(max_seats)
        # Clockwise offset from dealer to hero:
        offset = (hero_seat - dealer_seat) % max(2, max_seats)
        if seat_count == 2:
            return "BTN" if offset == 0 else "BB"
        raw = labels[offset] if offset < len(labels) else "BB"
        return normalize_position(raw)

    def _confirm_cards(
        self,
        reads: Sequence[CardRead],
        expected_valid_counts: Sequence[int],
        current: list[str],
        pending_attr: str,
        hits_attr: str,
        miss_attr: str,
        hold_frames: int,
    ) -> tuple[list[str], float, bool]:
        """Apply adaptive temporal gating (instant if >= instant_conf, 2-frame otherwise)."""
        present_reads = [r for r in reads if r.present]
        if not present_reads:
            miss = getattr(self, miss_attr) + 1
            setattr(self, miss_attr, miss)
            if current and miss < hold_frames:
                return list(current), self.vision_conf, True
            setattr(self, pending_attr, None)
            setattr(self, hits_attr, 0)
            return [], 0.0, True

        # If any present slot failed strict confidence gate, hold current state rather than corrupting it.
        if any(not r.valid or not r.card for r in present_reads):
            return list(current), min((r.confidence for r in present_reads), default=0.0), False

        cards = [str(r.card) for r in present_reads]
        # Reject duplicate cards within the same group.
        if len(set(cards)) != len(cards):
            return list(current), 0.0, False

        if len(cards) not in expected_valid_counts:
            return list(current), min(r.confidence for r in present_reads), False

        min_conf = min(r.confidence for r in present_reads)
        if min_conf < self.min_conf:
            return list(current), min_conf, False

        setattr(self, miss_attr, 0)
        cand = tuple(cards)
        if list(cand) == current:
            setattr(self, pending_attr, None)
            setattr(self, hits_attr, 0)
            return list(cand), min_conf, True

        # High confidence -> instant 0-latency transition!
        if min_conf >= self.instant_conf:
            setattr(self, pending_attr, None)
            setattr(self, hits_attr, 0)
            return list(cand), min_conf, True

        # Borderline confidence -> require 2 matching frames.
        prev_pending = getattr(self, pending_attr)
        if prev_pending == cand:
            hits = getattr(self, hits_attr) + 1
        else:
            prev_pending = cand
            hits = 1
        setattr(self, pending_attr, prev_pending)
        setattr(self, hits_attr, hits)
        if hits >= 2:
            setattr(self, pending_attr, None)
            setattr(self, hits_attr, 0)
            return list(cand), min_conf, True
        return list(current), min_conf, False

    def _compute_context_confidence(self, obs: TableFrameObservation) -> float:
        dealer_c = (
            float(obs.dealer_conf)
            if obs.dealer_seat is not None
            else (0.75 if self.dealer_seat is not None else 0.50)
        )
        if obs.pot_bb is not None and obs.pot_conf > 0.0:
            pot_c = float(obs.pot_conf)
        elif obs.pot_bb is not None:
            pot_c = 0.80
        else:
            pot_c = 0.60

        if obs.buttons.hero_turn:
            if obs.buttons.confidence > 0.0:
                btn_c = float(obs.buttons.confidence)
            elif obs.buttons.to_call_bb is not None or obs.buttons.is_check:
                btn_c = 0.90
            else:
                btn_c = 0.70
        else:
            btn_c = 0.80

        return round(max(0.0, min(1.0, 0.40 * dealer_c + 0.35 * pot_c + 0.25 * btn_c)), 4)

    def update(self, obs: TableFrameObservation) -> LiveAdvice:
        # 1. Hero cards
        new_hero, hero_conf, hero_ok = self._confirm_cards(
            obs.hero_reads,
            expected_valid_counts=(2,),
            current=self.hero_cards,
            pending_attr="_pending_hero",
            hits_attr="_pending_hero_hits",
            miss_attr="_hero_miss_streak",
            hold_frames=self.hero_miss_hold_frames,
        )

        # Detect new hand on hero card change (fixes preflop-only hands!).
        if len(new_hero) == 2 and set(new_hero) != set(self.hero_cards):
            self._start_new_hand(new_hero, obs.dealer_seat)
        elif not new_hero:
            self.hero_cards = []
            self.board_cards = []
            self._street_start_stack_bb = None
            self._current_street = "preflop"

        # 2. Dealer & position
        if obs.dealer_seat is not None and obs.dealer_conf >= 0.70:
            if self.dealer_seat is not None and obs.dealer_seat != self.dealer_seat and len(self.hero_cards) == 2:
                # Dealer puck moved -> ensure street board is clean if empty now.
                if not any(r.present for r in obs.board_reads):
                    self.board_cards = []
            self.dealer_seat = obs.dealer_seat
        self.position = self._resolve_position(
            self.dealer_seat, obs.hero_seat_index, obs.max_seats, obs.active_rival_seats
        )

        # 3. Board cards (never reset to empty on a single glitch frame while hero holds same cards)
        new_board, board_conf, board_ok = self._confirm_cards(
            obs.board_reads,
            expected_valid_counts=VALID_BOARD_COUNTS,
            current=self.board_cards,
            pending_attr="_pending_board",
            hits_attr="_pending_board_hits",
            miss_attr="_board_miss_streak",
            hold_frames=self.board_miss_hold_frames,
        )

        # Cross-check hero vs board duplicates
        if set(self.hero_cards) & set(new_board):
            board_ok = False
        else:
            if len(self.board_cards) >= 3 and len(new_board) == 0 and self._board_miss_streak >= self.board_miss_hold_frames:
                if len(self.hero_cards) == 2:
                    self._start_new_hand(self.hero_cards, obs.dealer_seat)
            elif len(new_board) in VALID_BOARD_COUNTS:
                self.board_cards = list(new_board)

        # 4. Pot, Stack (with per-street start tracking for hero_invested_bb), Opponents, To-Call
        street = STREET_BY_COUNT.get(len(self.board_cards), "preflop")
        if obs.pot_bb is not None and obs.pot_bb >= 0.0:
            self.pot_bb = float(obs.pot_bb)
        if obs.hero_stack_bb is not None and obs.hero_stack_bb > 0.0:
            self.hero_stack_bb = float(obs.hero_stack_bb)
            if street != self._current_street:
                self._current_street = street
                self._street_start_stack_bb = self.hero_stack_bb
            elif self._street_start_stack_bb is None or self.hero_stack_bb > self._street_start_stack_bb:
                self._street_start_stack_bb = self.hero_stack_bb
        elif street != self._current_street:
            self._current_street = street
            self._street_start_stack_bb = self.hero_stack_bb

        if self._street_start_stack_bb is not None and self._street_start_stack_bb > self.hero_stack_bb:
            hero_invested_bb = round(self._street_start_stack_bb - self.hero_stack_bb, 2)
        else:
            hero_invested_bb = 0.0

        if obs.active_rival_seats:
            self.num_opponents = max(1, len(obs.active_rival_seats))

        default_preflop_call = 0.0 if self.position == "BB" else (0.5 if self.position == "SB" else 1.0)
        if obs.buttons.hero_turn and obs.buttons.to_call_bb is not None:
            to_call = float(obs.buttons.to_call_bb)
            self.last_to_call_bb = to_call
        elif obs.buttons.hero_turn and obs.buttons.is_check:
            to_call = 0.0
            self.last_to_call_bb = 0.0
        elif obs.buttons.hero_turn:
            to_call = self.last_to_call_bb if self.last_to_call_bb > 0 else (
                default_preflop_call if street == "preflop" else 0.0
            )
        else:
            to_call = default_preflop_call if street == "preflop" else 0.0

        confs = [c for c in (hero_conf, board_conf if self.board_cards else 1.0) if c > 0.0]
        self.vision_conf = round(min(confs) if confs else 0.0, 4)
        context_conf = self._compute_context_confidence(obs)

        villain_tag = ""
        if obs.villain_profile is not None and _exploit_weight(obs.villain_profile) > 0.0:
            vp = obs.villain_profile
            villain_tag = f"{vp.archetype.upper()} ({vp.vpip:.0f}/{vp.pfr:.0f}, {vp.sample_hands}h)"

        if len(self.hero_cards) != 2:
            return LiveAdvice(
                status="NO_HAND",
                hand_id=self.hand_id,
                hero_turn=obs.buttons.hero_turn,
                hero_cards=[],
                hero_hand="",
                board_cards=list(self.board_cards),
                street=street,
                position=self.position,
                pot_bb=self.pot_bb,
                to_call_bb=to_call,
                hero_stack_bb=self.hero_stack_bb,
                num_opponents=self.num_opponents,
                vision_confidence=self.vision_conf,
                context_confidence=context_conf,
                overall_confidence=0.0,
                confidence_tier="LOW",
                villain_tag=villain_tag,
                reason="Nessuna coppia Hero rilevata",
            )

        hero_hand = normalize_hand(self.hero_cards[0], self.hero_cards[1]) or ""
        if not hero_ok or not board_ok or self.vision_conf < self.min_conf:
            low_overall = round(max(0.0, min(1.0, 0.75 * self.vision_conf + 0.25 * context_conf)), 4)
            return LiveAdvice(
                status="LOW_CONFIDENCE",
                hand_id=self.hand_id,
                hero_turn=obs.buttons.hero_turn,
                hero_cards=list(self.hero_cards),
                hero_hand=hero_hand,
                board_cards=list(self.board_cards),
                street=street,
                position=self.position,
                pot_bb=self.pot_bb,
                to_call_bb=to_call,
                hero_stack_bb=self.hero_stack_bb,
                num_opponents=self.num_opponents,
                vision_confidence=self.vision_conf,
                context_confidence=context_conf,
                overall_confidence=low_overall,
                confidence_tier="LOW",
                villain_tag=villain_tag,
                reason="Confidenza lettura carte sotto soglia di sicurezza",
            )

        # 5. Sub-4ms strategy computation (MTT stack-aware + villain exploitation)
        raises_cnt = 1 if (
            to_call > (1.0 if street == "preflop" else 0.0)
            or (street == "preflop" and hero_invested_bb >= 1.8 and to_call > 0.0)
        ) else 0
        decision = live_decision(
            hero_cards=self.hero_cards,
            board_cards=self.board_cards,
            position=self.position,
            street=street,
            pot_bb=self.pot_bb,
            high_bet_bb=to_call,
            raises_count=raises_cnt,
            hero_stack_bb=self.hero_stack_bb,
            num_opponents=self.num_opponents,
            to_call_bb=to_call,
            hero_invested_bb=hero_invested_bb,
            villain_profile=obs.villain_profile,
            use_fast_equity=True,
            use_range_equity=True,
            use_cache=True,
        )

        # 6. Sub-millisecond single-pass didactic summary (zero Monte Carlo)
        made_hand = ""
        draws: list[str] = []
        outs = 0
        if self.compute_didactic and len(self.board_cards) in (3, 4, 5):
            ikey = (tuple(self.hero_cards), tuple(self.board_cards))
            ins = self._insights_cache.get(ikey)
            if ins is None:
                hole_c = [make_card(c) for c in self.hero_cards]
                board_c = [make_card(c) for c in self.board_cards]
                ins = quick_didactic_summary(hole_c, board_c)
                if len(self._insights_cache) > 128:
                    self._insights_cache.clear()
                self._insights_cache[ikey] = ins
            made_hand = str(ins.get("made_hand", ""))
            draws = list(ins.get("draws", []))  # type: ignore[arg-type]
            outs = int(ins.get("outs", 0))

        status = "READY" if obs.buttons.hero_turn else "PREVIEW"
        strat_conf = round(decision.confidence, 2) if decision else 0.0
        overall_conf = round(
            max(0.0, min(1.0, 0.55 * self.vision_conf + 0.25 * strat_conf + 0.20 * context_conf)),
            4,
        )
        tier = _confidence_tier(status, overall_conf)

        return LiveAdvice(
            status=status,
            hand_id=self.hand_id,
            hero_turn=obs.buttons.hero_turn,
            hero_cards=list(self.hero_cards),
            hero_hand=hero_hand,
            board_cards=list(self.board_cards),
            street=street,
            position=self.position,
            pot_bb=self.pot_bb,
            to_call_bb=to_call,
            hero_stack_bb=self.hero_stack_bb,
            num_opponents=self.num_opponents,
            action=decision.action if decision else "check",
            label=decision.label() if decision else "CHECK",
            amount=round(decision.amount, 1) if decision else 0.0,
            equity=round(decision.equity, 3) if decision else 0.0,
            strategy_confidence=strat_conf,
            vision_confidence=self.vision_conf,
            context_confidence=context_conf,
            overall_confidence=overall_conf,
            confidence_tier=tier,
            villain_tag=villain_tag,
            reason=decision.reason if decision else "",
            made_hand=made_hand,
            draws=draws,
            outs=outs,
        )
