"""
Decision engine.

Combines a preflop range layer (including stack-depth MTT preflop play) with a
postflop equity/pot-odds + exploitative profiling layer to return a structured
decision: action, sizing (in chips), equity estimate, confidence and a short
human-readable reason.

This is the single source of truth for "what should hero do" and is used both
by the bots in the simulator and by the live overlay coach.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Sequence

from .cards import Card
from .equity import equity
from .ranges import (
    BB_DEFEND_MINRAISE,
    CALL_RAISE,
    CALL_SHOVE_10BB,
    CALL_SHOVE_15BB,
    CALL_SHOVE_DEEP,
    CALL_THREE_BET,
    FOUR_BET_SHOVE_MID,
    FOUR_BET_VALUE,
    OPEN_RAISE,
    OPEN_RAISE_ANTE_ADD,
    PUSH_FOLD_10BB,
    PUSH_FOLD_15BB,
    THREE_BET,
    THREE_BET_SHOVE_15BB,
    THREE_BET_SHOVE_22BB,
    in_range,
    normalize_hand,
    normalize_position,
)

Action = str  # "fold" | "check" | "call" | "raise"

# ── Engine tuning (P4: stronger, less exploitable) ────────────────────
EQUITY_ITERS = 600
VALUE_THRESHOLD = 0.56        # equity to value-bet/raise heads-up
VALUE_PER_OPP = 0.045         # tighten value range per extra opponent
SEMIBLUFF_LO = 0.30           # min equity to consider a bluff (fold equity + outs)
SEMIBLUFF_HI = 0.52           # below value but enough to barrel
BLUFF_FREQ = 0.30             # how often to fire a bet as a bluff when checked to
BLUFF_RAISE_FREQ = 0.12       # how often to turn a marginal hand into a raise
CALL_MARGIN = 0.0             # extra equity over pot-odds required to call
THREE_BET_BLUFF = {           # suited wheel/blocker hands used as 3bet bluffs
    "CO": {"A5s", "A4s", "KJs"},
    "BTN": {"A5s", "A4s", "A3s", "KJs", "KTs", "QTs"},
    "SB": {"A5s", "A4s", "KJs"},
    "BB": {"A5s", "A4s", "K9s"},
}


@dataclass
class VillainProfile:
    """Aggregated opponent or table profile used for sample-weighted exploitation."""

    archetype: str = "REG"
    vpip: float = 25.0
    pfr: float = 18.0
    af: float = 1.8
    sample_hands: int = 0


def _exploit_weight(profile: VillainProfile | None) -> float:
    """Return clamped [0.0, 1.0] exploitation weight based on sample size & archetype."""
    if profile is None or profile.sample_hands < 8:
        return 0.0
    arch = (profile.archetype or "").strip().upper()
    if arch in ("", "SAMPLE", "REG"):
        return 0.0
    return min(1.0, max(0.0, float(profile.sample_hands) / 40.0))


def _rng(s) -> random.Random:
    return s.rng if s.rng is not None else random


# When True, postflop equity uses the numpy-vectorised path (much faster for
# large simulations). Default False keeps the scalar, seedable path used by the
# deterministic test-suite.
USE_FAST_EQUITY = False

# N3: when True, equity facing a bet is computed vs a *continuing range* rather
# than vs a random hand, modelling that bettors hold stronger cards. More
# accurate, a bit slower; off by default to keep the fast sims fast.
USE_RANGE_EQUITY = False


def _villain_range_key(profile: VillainProfile | None, weight: float) -> str:
    """Map villain archetype to a pre-expanded betting range bucket."""
    if profile is None or weight <= 0.0:
        return "STRONG"
    arch = (profile.archetype or "").strip().upper()
    if arch == "NIT":
        return "NIT"
    if arch == "MANIAC":
        return "WIDE"
    if arch in ("LAG", "STATION"):
        return "LOOSE"
    return "STRONG"


def _range_equity_vs_bettor(
    hole,
    board,
    rng,
    range_key: str = "STRONG",
    use_fast: bool | None = None,
    iterations: int | None = None,
):
    """Equity vs a plausible value/betting range (N3). Falls back gracefully."""
    effective_fast = USE_FAST_EQUITY if use_fast is None else bool(use_fast)
    try:
        if effective_fast and rng is None:
            try:
                from .fast_equity import (
                    equity_vs_range_idx_fast,
                    get_villain_range_indices,
                )

                r_idx = get_villain_range_indices(range_key)
                iters = iterations if iterations is not None else 1000
                return equity_vs_range_idx_fast(hole, r_idx, board, iterations=iters)
            except Exception:
                pass
        from .range_model import STRONG_BETTING_RANGE, equity_vs_range, expand_range

        vr = expand_range(STRONG_BETTING_RANGE)
        iters = iterations if iterations is not None else 800
        return equity_vs_range(hole, vr, board, iterations=iters, rng=rng)
    except Exception:
        return None


def _equity(
    hole,
    board,
    opponents,
    iterations,
    rng,
    use_fast: bool | None = None,
    respect_iters: bool = False,
):
    effective_fast = USE_FAST_EQUITY if use_fast is None else bool(use_fast)
    if effective_fast:
        try:
            from .fast_equity import equity_fast

            fast_iters = iterations if respect_iters else max(iterations, 1000)
            return equity_fast(hole, board, opponents=opponents, iterations=fast_iters)
        except Exception:
            pass
    return equity(hole, board, opponents=opponents, iterations=iterations, rng=rng)


@dataclass
class Decision:
    action: Action
    amount: float = 0.0          # total chips to put in this action (for raise: target to-call)
    equity: float = 0.0
    confidence: float = 0.0
    reason: str = ""

    def label(self) -> str:
        if self.action == "raise":
            return f"RAISE to {self.amount:.0f}"
        if self.action == "call":
            return f"CALL {self.amount:.0f}"
        return self.action.upper()


@dataclass
class Situation:
    """Everything the engine needs to make a decision."""

    hole: Sequence[Card]
    board: Sequence[Card]
    position: str                 # UTG/MP/CO/BTN/SB/BB
    street: str                   # preflop/flop/turn/river
    pot: float                    # chips already in the pot
    to_call: float                # chips hero must add to continue
    hero_stack: float             # hero remaining chips
    big_blind: float = 1.0
    num_opponents: int = 1
    facing_raise: bool = False    # preflop: someone has raised before hero
    street_invested: float = 0.0  # chips hero already put in THIS street
    rng: random.Random | None = field(default=None)
    villain_profile: VillainProfile | None = None
    stack_aware: bool = False
    use_fast_equity: bool | None = None
    use_range_equity: bool | None = None
    equity_iters: int | None = None


def _confidence(equity_val: float, threshold: float) -> float:
    """How far equity sits from the break-even point, mapped to [0.5, 0.99]."""
    gap = abs(equity_val - threshold)
    return round(min(0.99, 0.5 + gap * 1.6), 2)


def decide(s: Situation) -> Decision:
    if len(s.hole) != 2:
        return Decision("fold", reason="carte hero non valide")

    if s.street == "preflop":
        if s.stack_aware:
            return decide_preflop_mtt(s)
        return _decide_preflop(s)
    return _decide_postflop(s)


def _decide_preflop(s: Situation) -> Decision:
    hand = normalize_hand(s.hole[0], s.hole[1])
    if hand is None:
        return Decision("fold", reason="mano non riconosciuta")

    if s.facing_raise:
        if in_range(hand, THREE_BET, s.position):
            size = max(s.to_call * 3.0, 3 * s.big_blind)
            return Decision("raise", min(size, s.hero_stack), 0.0, 0.85,
                            f"{hand}: 3bet value da {s.position}")
        # Balanced 3bet bluffs with blockers (suited wheel aces, etc.)
        if hand in THREE_BET_BLUFF.get(s.position, set()) and _rng(s).random() < 0.55:
            size = max(s.to_call * 3.0, 3 * s.big_blind)
            return Decision("raise", min(size, s.hero_stack), 0.0, 0.6,
                            f"{hand}: 3bet bluff (blocker) da {s.position}")
        if in_range(hand, CALL_RAISE, s.position):
            return Decision("call", s.to_call, 0.0, 0.7, f"{hand}: flat call vs raise")
        return Decision("fold", reason=f"{hand}: fuori range vs raise da {s.position}")

    # No raise before us
    if in_range(hand, OPEN_RAISE, s.position):
        size = max(2.5 * s.big_blind, s.to_call * 2.5)
        return Decision("raise", min(size, s.hero_stack), 0.0, 0.8,
                        f"{hand}: open raise da {s.position}")
    if s.to_call <= 0:
        return Decision("check", reason=f"{hand}: check (nessuna puntata)")
    return Decision("fold", reason=f"{hand}: fuori range open da {s.position}")


OOP_POSITIONS = {"SB", "BB", "UTG"}   # out of position postflop (act early)


def decide_preflop_mtt(s: Situation) -> Decision:
    """Stack-depth and villain-aware MTT preflop decision layer."""
    hand = normalize_hand(s.hole[0], s.hole[1])
    if hand is None:
        return Decision("fold", 0.0, 0.0, 0.90, "mano non riconosciuta")

    pos = normalize_position(s.position)
    bb = max(0.01, float(s.big_blind or 1.0))
    stack_bb = max(0.0, float(s.hero_stack) / bb)
    to_call_bb = max(0.0, float(s.to_call) / bb)
    invested_bb = max(0.0, float(s.street_invested) / bb)
    eff_stack_bb = stack_bb + invested_bb

    w = _exploit_weight(s.villain_profile)
    arch = (s.villain_profile.archetype or "").strip().upper() if (s.villain_profile and w > 0.0) else ""
    tag = f" [vs {arch}]" if w > 0.0 else ""

    # ── 1. Facing Shove (all-in or commitment >= 65% of remaining stack) ──
    facing_shove = s.facing_raise and (
        to_call_bb >= max(0.01, 0.65 * stack_bb)
        or (to_call_bb >= stack_bb - 1e-6 and to_call_bb > 0.0)
        or (invested_bb < 1.8 and to_call_bb >= 9.0)
    )
    if facing_shove:
        eff_shove_bb = min(eff_stack_bb, to_call_bb + invested_bb)
        tiers = [CALL_SHOVE_10BB, CALL_SHOVE_15BB, CALL_SHOVE_DEEP]
        if eff_shove_bb <= 11.5:
            tier_idx = 0
        elif eff_shove_bb <= 18.0:
            tier_idx = 1
        else:
            tier_idx = 2

        # Villain shift: tighten vs NIT, widen vs LAG/MANIAC.
        if arch == "NIT" and w >= 0.35:
            tier_idx = min(2, tier_idx + 1)
        elif arch in ("LAG", "MANIAC") and w >= 0.35:
            tier_idx = max(0, tier_idx - 1)

        call_table = tiers[tier_idx]
        call_set = set(call_table.get(pos, set()))
        if arch == "NIT" and tier_idx == 2 and w >= 0.5:
            call_set = {"AA", "KK", "QQ", "AKs"}
        elif arch == "MANIAC" and tier_idx == 0 and w >= 0.5:
            call_set |= {"22", "33", "44", "A9s", "A8s", "A7s", "A9o", "KQo", "KJo"}

        if hand in call_set:
            conf = 0.93 if hand in FOUR_BET_VALUE else 0.80
            return Decision(
                "call",
                round(min(s.to_call, s.hero_stack), 1),
                0.0,
                conf,
                f"{hand}: call ALL-IN ({eff_shove_bb:.0f}BB) da {pos}{tag}",
            )
        return Decision(
            "fold",
            0.0,
            0.0,
            0.86,
            f"{hand}: fold vs ALL-IN ({eff_shove_bb:.0f}BB) da {pos}{tag}",
        )

    # ── 2. Facing 3-Bet (hero already opened >= 1.8 BB or faces big 3bet) ──
    facing_three_bet = s.facing_raise and (
        (invested_bb >= 1.8 and to_call_bb > 0.0)
        or (to_call_bb >= 6.5 and stack_bb > 15.0)
    )
    if facing_three_bet:
        ip = pos in ("BTN", "CO")
        if eff_stack_bb <= 35.0:
            jam_set = FOUR_BET_VALUE if (arch == "NIT" and w >= 0.4) else FOUR_BET_SHOVE_MID
            if hand in jam_set:
                return Decision(
                    "raise",
                    round(s.hero_stack, 1),
                    0.0,
                    0.88 if hand in FOUR_BET_VALUE else 0.78,
                    f"{hand}: 4bet ALL-IN ({eff_stack_bb:.0f}BB) vs 3bet da {pos}{tag}",
                )
        else:
            if hand in FOUR_BET_VALUE:
                target = max(s.to_call * 2.4 + s.street_invested, 22.0 * bb)
                size = round(min(s.hero_stack, target), 1)
                return Decision(
                    "raise",
                    size,
                    0.0,
                    0.91,
                    f"{hand}: 4bet value vs 3bet da {pos}{tag}",
                )

        call_key = "IP" if ip else "OOP"
        call_3b = set(CALL_THREE_BET[call_key])
        if arch == "NIT" and w >= 0.4:
            call_3b &= {"QQ", "JJ", "TT", "AQs", "AJs", "KQs", "AQo"}
        elif arch in ("LAG", "MANIAC") and w >= 0.4:
            call_3b |= CALL_THREE_BET["IP"]

        if hand in call_3b:
            return Decision(
                "call",
                round(min(s.to_call, s.hero_stack), 1),
                0.0,
                0.76 if ip else 0.70,
                f"{hand}: call 3bet ({call_key}) da {pos}{tag}",
            )
        return Decision(
            "fold",
            0.0,
            0.0,
            0.84,
            f"{hand}: fold vs 3bet da {pos}{tag}",
        )

    # ── 3. Facing Open Raise ───────────────────────────────────────────────
    if s.facing_raise:
        # 3a. Short stack (<= 15 BB): 3-bet jam or fold (plus cheap BB min-defend)
        if eff_stack_bb <= 15.0:
            shove_table = THREE_BET_SHOVE_22BB if (arch == "NIT" and w >= 0.4) else THREE_BET_SHOVE_15BB
            if in_range(hand, shove_table, pos):
                return Decision(
                    "raise",
                    round(s.hero_stack, 1),
                    0.0,
                    0.87,
                    f"{hand}: 3bet ALL-IN ({eff_stack_bb:.0f}BB) vs open da {pos}{tag}",
                )
            if pos == "BB" and to_call_bb <= 1.5 and hand in BB_DEFEND_MINRAISE and in_range(hand, CALL_RAISE, "BB"):
                return Decision(
                    "call",
                    round(min(s.to_call, s.hero_stack), 1),
                    0.0,
                    0.70,
                    f"{hand}: BB defend short vs minraise{tag}",
                )
            return Decision(
                "fold",
                0.0,
                0.0,
                0.84,
                f"{hand}: fold ({eff_stack_bb:.0f}BB) vs open da {pos}{tag}",
            )

        # 3b. Mid stack (15-30 BB): re-jam at <=22BB, value 3-bet, BB minraise defend, or flat
        if eff_stack_bb <= 30.0:
            if eff_stack_bb <= 22.0 and in_range(hand, THREE_BET_SHOVE_22BB, pos):
                return Decision(
                    "raise",
                    round(s.hero_stack, 1),
                    0.0,
                    0.85,
                    f"{hand}: 3bet ALL-IN ({eff_stack_bb:.0f}BB) vs open da {pos}{tag}",
                )
            if in_range(hand, THREE_BET, pos):
                size = round(min(s.hero_stack, max(s.to_call * 3.0, 6.5 * bb)), 1)
                if size >= 0.45 * s.hero_stack:
                    return Decision(
                        "raise",
                        round(s.hero_stack, 1),
                        0.0,
                        0.86,
                        f"{hand}: 3bet ALL-IN ({eff_stack_bb:.0f}BB) da {pos}{tag}",
                    )
                return Decision(
                    "raise",
                    size,
                    0.0,
                    0.84,
                    f"{hand}: 3bet value ({eff_stack_bb:.0f}BB) da {pos}{tag}",
                )
            if pos == "BB" and to_call_bb <= 1.5 and hand in BB_DEFEND_MINRAISE:
                return Decision(
                    "call",
                    round(min(s.to_call, s.hero_stack), 1),
                    0.0,
                    0.74,
                    f"{hand}: BB defend vs minraise{tag}",
                )
            if in_range(hand, CALL_RAISE, pos):
                return Decision(
                    "call",
                    round(min(s.to_call, s.hero_stack), 1),
                    0.0,
                    0.72,
                    f"{hand}: flat call ({eff_stack_bb:.0f}BB) vs open da {pos}{tag}",
                )
            return Decision(
                "fold",
                0.0,
                0.0,
                0.83,
                f"{hand}: fold ({eff_stack_bb:.0f}BB) vs open da {pos}{tag}",
            )

        # 3c. Deep stack (> 30 BB)
        if in_range(hand, THREE_BET, pos):
            size = round(min(s.hero_stack, max(s.to_call * 3.0, 7.5 * bb)), 1)
            return Decision(
                "raise",
                size,
                0.0,
                0.86,
                f"{hand}: 3bet value da {pos}{tag}",
            )
        bluff_p = 0.55
        if arch == "STATION":
            bluff_p *= max(0.05, 1.0 - 0.85 * w)
        elif arch == "MANIAC":
            bluff_p *= max(0.15, 1.0 - 0.65 * w)
        elif arch == "NIT":
            bluff_p = min(0.80, bluff_p * (1.0 + 0.35 * w))
        if hand in THREE_BET_BLUFF.get(pos, set()) and _rng(s).random() < bluff_p:
            size = round(min(s.hero_stack, max(s.to_call * 3.0, 7.5 * bb)), 1)
            return Decision(
                "raise",
                size,
                0.0,
                0.65,
                f"{hand}: 3bet bluff (blocker) da {pos}{tag}",
            )
        if pos == "BB" and to_call_bb <= 1.5 and hand in BB_DEFEND_MINRAISE:
            return Decision(
                "call",
                round(min(s.to_call, s.hero_stack), 1),
                0.0,
                0.75,
                f"{hand}: BB defend vs minraise{tag}",
            )
        if in_range(hand, CALL_RAISE, pos):
            return Decision(
                "call",
                round(min(s.to_call, s.hero_stack), 1),
                0.0,
                0.73,
                f"{hand}: flat call vs raise da {pos}{tag}",
            )
        return Decision(
            "fold",
            0.0,
            0.0,
            0.84,
            f"{hand}: fuori range vs raise da {pos}{tag}",
        )

    # ── 4. Unopened Pot ────────────────────────────────────────────────────
    if eff_stack_bb <= 10.0:
        if in_range(hand, PUSH_FOLD_10BB, pos):
            return Decision(
                "raise",
                round(s.hero_stack, 1),
                0.0,
                0.91,
                f"{hand}: ALL-IN push ({eff_stack_bb:.0f}BB) da {pos}{tag}",
            )
        if s.to_call <= 0:
            return Decision(
                "check",
                0.0,
                0.0,
                0.78,
                f"{hand}: check BB ({eff_stack_bb:.0f}BB){tag}",
            )
        return Decision(
            "fold",
            0.0,
            0.0,
            0.86,
            f"{hand}: fold push/fold ({eff_stack_bb:.0f}BB) da {pos}{tag}",
        )

    if eff_stack_bb <= 15.0:
        if in_range(hand, PUSH_FOLD_15BB, pos):
            return Decision(
                "raise",
                round(s.hero_stack, 1),
                0.0,
                0.88,
                f"{hand}: ALL-IN push ({eff_stack_bb:.0f}BB) da {pos}{tag}",
            )
        if s.to_call <= 0:
            return Decision(
                "check",
                0.0,
                0.0,
                0.76,
                f"{hand}: check BB ({eff_stack_bb:.0f}BB){tag}",
            )
        return Decision(
            "fold",
            0.0,
            0.0,
            0.85,
            f"{hand}: fold push/fold ({eff_stack_bb:.0f}BB) da {pos}{tag}",
        )

    has_ante = (float(s.pot) / bb) > 1.55
    open_set = set(OPEN_RAISE.get(pos, set()))
    if has_ante or (arch == "NIT" and w >= 0.4):
        open_set |= OPEN_RAISE_ANTE_ADD.get(pos, set())

    if eff_stack_bb <= 30.0:
        if hand in open_set:
            size = round(min(s.hero_stack, 2.1 * bb), 1)
            return Decision(
                "raise",
                size,
                0.0,
                0.83,
                f"{hand}: MTT open 2.1x ({eff_stack_bb:.0f}BB) da {pos}{tag}",
            )
        if s.to_call <= 0:
            return Decision(
                "check",
                0.0,
                0.0,
                0.76,
                f"{hand}: check (nessuna puntata){tag}",
            )
        return Decision(
            "fold",
            0.0,
            0.0,
            0.83,
            f"{hand}: fuori range open ({eff_stack_bb:.0f}BB) da {pos}{tag}",
        )

    # > 30 BB deep open (2.2x CO/BTN, 2.5x EP/blinds)
    if hand in open_set:
        mult = 2.2 if pos in ("CO", "BTN") else 2.5
        size = round(min(s.hero_stack, max(mult * bb, s.to_call * 2.5)), 1)
        return Decision(
            "raise",
            size,
            0.0,
            0.84,
            f"{hand}: open raise {mult:.1f}x da {pos}{tag}",
        )
    if s.to_call <= 0:
        return Decision(
            "check",
            0.0,
            0.0,
            0.78,
            f"{hand}: check (nessuna puntata){tag}",
        )
    return Decision(
        "fold",
        0.0,
        0.0,
        0.84,
        f"{hand}: fuori range open da {pos}{tag}",
    )


def _decide_postflop(s: Situation) -> Decision:
    effective_use_fast = USE_FAST_EQUITY if s.use_fast_equity is None else bool(s.use_fast_equity)
    effective_use_range = USE_RANGE_EQUITY if s.use_range_equity is None else bool(s.use_range_equity)
    effective_iters = EQUITY_ITERS if s.equity_iters is None else max(100, int(s.equity_iters))
    respect_iters = s.equity_iters is not None

    w = _exploit_weight(s.villain_profile)
    arch = (s.villain_profile.archetype or "").strip().upper() if (s.villain_profile and w > 0.0) else ""
    tag = f" [vs {arch}]" if w > 0.0 else ""

    commit_ratio = s.to_call / max(s.pot, s.big_blind) if s.to_call > 0 else 0.0
    range_penalty = 0.13 * min(1.5, commit_ratio) if s.to_call > 0 else 0.0

    # Skip redundant random-hand _equity() call when facing a meaningful bet with
    # range equity enabled: compute range equity directly, falling back only if None.
    eq: float | None = None
    if s.to_call > 0 and effective_use_range and commit_ratio >= 0.5:
        range_key = _villain_range_key(s.villain_profile, w)
        req = _range_equity_vs_bettor(
            s.hole,
            s.board,
            s.rng,
            range_key=range_key,
            use_fast=effective_use_fast,
            iterations=effective_iters if respect_iters else None,
        )
        if req is not None:
            eq = req
            range_penalty = 0.0

    if eq is None:
        eq = _equity(
            s.hole,
            s.board,
            max(1, s.num_opponents),
            effective_iters,
            s.rng,
            use_fast=effective_use_fast,
            respect_iters=respect_iters,
        )

    rng = _rng(s)

    # N1: out-of-position discipline. OOP we realise less equity, bluffs get
    # floated/called more, so tighten value and cut bluffing.
    oop = s.position in OOP_POSITIONS
    oop_value_bump = 0.04 if oop else 0.0
    oop_bluff_mult = 0.45 if oop else 1.0

    pot_odds = s.to_call / (s.pot + s.to_call) if s.to_call > 0 else 0.0
    # Value range tightens vs more opponents (less folds-out, more showdowns).
    value_threshold = VALUE_THRESHOLD + VALUE_PER_OPP * max(0, s.num_opponents - 1) + oop_value_bump
    # Bluffs work worse multiway and out of position.
    bluff_freq = BLUFF_FREQ / max(1, s.num_opponents) * oop_bluff_mult
    bluff_raise_mult = 1.0
    call_adj = 0.0
    raise_adj = 0.0

    # Sample-weighted clamped exploitative adjustments.
    if w > 0.0:
        if arch == "NIT":
            call_adj += 0.06 * w
            raise_adj += 0.05 * w
            bluff_freq *= (1.0 + 0.50 * w)
            value_threshold -= 0.02 * w
        elif arch == "TAG":
            call_adj += 0.02 * w
            bluff_freq *= (1.0 - 0.15 * w)
        elif arch == "STATION":
            value_threshold -= 0.07 * w
            call_adj += 0.04 * w
            bluff_freq *= max(0.05, 1.0 - 0.85 * w)
            bluff_raise_mult *= max(0.05, 1.0 - 0.90 * w)
        elif arch == "LAG":
            call_adj -= 0.05 * w
            value_threshold -= 0.03 * w
            bluff_freq *= (1.0 - 0.35 * w)
            bluff_raise_mult *= (1.0 - 0.30 * w)
        elif arch == "MANIAC":
            call_adj -= 0.09 * w
            value_threshold -= 0.05 * w
            raise_adj -= 0.04 * w
            bluff_freq *= max(0.10, 1.0 - 0.75 * w)
            bluff_raise_mult *= max(0.10, 1.0 - 0.70 * w)

        value_threshold = max(0.45, min(0.85, value_threshold))
        bluff_freq = max(0.0, min(0.65, bluff_freq))

    def cap(size: float) -> float:
        return round(min(max(size, s.big_blind), s.hero_stack), 1)

    if s.to_call <= 0:
        # Checked to us: value bet, bluff, or check behind.
        if eq >= value_threshold:
            size = cap(0.7 * s.pot)
            return Decision("raise", size, eq, _confidence(eq, value_threshold),
                            f"value bet {size:.0f}: equity {eq:.0%}{tag}")
        if SEMIBLUFF_LO <= eq <= SEMIBLUFF_HI and rng.random() < bluff_freq:
            size = cap(0.5 * s.pot)
            return Decision("raise", size, eq, 0.55,
                            f"(semi)bluff {size:.0f}: equity {eq:.0%} + fold equity{tag}")
        return Decision("check", 0.0, eq, _confidence(eq, 0.40),
                        f"check: equity {eq:.0%}{tag}")

    # Facing a bet.
    oop_call_penalty = 0.03 if oop else 0.0                     # realise less OOP
    needed_call = pot_odds + range_penalty + CALL_MARGIN + oop_call_penalty + call_adj
    needed_raise = value_threshold + 0.15 + 0.15 * min(1.5, commit_ratio) + raise_adj
    if w > 0.0:
        min_call_floor = pot_odds * (0.65 if arch == "MANIAC" else 0.75)
        needed_call = max(min_call_floor, min(0.90, needed_call))
        needed_raise = max(value_threshold + 0.06, min(0.95, needed_raise))

    # A single, capped pot-sized raise — never an uncapped re-raise spiral.
    call_total = s.street_invested + s.to_call
    raise_target = cap(call_total + 0.8 * (s.pot + s.to_call))

    if eq >= needed_raise and s.hero_stack > s.to_call and raise_target > call_total:
        return Decision("raise", raise_target, eq, _confidence(eq, needed_raise),
                        f"raise value {raise_target:.0f}: equity {eq:.0%} (need {needed_raise:.0%}){tag}")
    # Bluff-raise only for cheap bets (low commit_ratio) with semibluff equity.
    bluff_raise_p = BLUFF_RAISE_FREQ / max(1, s.num_opponents) * oop_bluff_mult * bluff_raise_mult
    if (SEMIBLUFF_LO <= eq <= SEMIBLUFF_HI and commit_ratio <= 0.6
            and s.hero_stack > 3 * s.to_call and raise_target > call_total
            and rng.random() < bluff_raise_p):
        return Decision("raise", raise_target, eq, 0.52,
                        f"bluff-raise {raise_target:.0f}: semibluff {eq:.0%}{tag}")
    if eq >= needed_call:
        return Decision("call", s.to_call, eq, _confidence(eq, needed_call),
                        f"call: equity {eq:.0%} >= need {needed_call:.0%} (odds {pot_odds:.0%}){tag}")
    return Decision("fold", 0.0, eq, _confidence(eq, needed_call),
                    f"fold: equity {eq:.0%} < need {needed_call:.0%}{tag}")
