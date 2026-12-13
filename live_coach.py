"""
Live-vision coach adapter (M3 + Piano B zero-latency upgrade).

Bridges live game state read from the screen into the self-contained decision
engine in `poker/` with:
  - exact `to_call_bb` support (from direct action-button reading)
  - fixed preflop `to_call` and BB/SB/3-bet facing-raise detection
  - position normalization across 2-max..9-max tables
  - stack-depth MTT preflop strategy (`stack_aware=True`)
  - sample-weighted exploitative villain profiling (`VillainProfile`)
  - sub-5ms vectorized fast equity via per-Situation flags (zero global mutation)
    + deterministic LRU caching (0ms on repeat frames, zero advice flicker)
"""

from __future__ import annotations

from collections import OrderedDict

from poker.cards import make_card
from poker.engine import Decision, Situation, VillainProfile, _exploit_weight, decide
from poker.ranges import normalize_position

# Live street label -> engine street.
_STREET = {"preflop": "preflop", "flop": "flop", "turn": "turn", "river": "river"}

# Bounded LRU cache so identical live frames return in <0.02ms with zero flicker.
_DECISION_CACHE: OrderedDict[tuple, Decision] = OrderedDict()
_DECISION_CACHE_MAX = 512


def clear_decision_cache() -> None:
    _DECISION_CACHE.clear()


def _parse_cards(names):
    out = []
    seen = set()
    for n in names or []:
        try:
            # Live class names: 'As','Td','Tc'... normalise 'tc'/'Tc' -> 'Tc'.
            if not n or len(str(n).strip()) != 2:
                continue
            card = make_card(str(n).strip())
            if card not in seen:
                seen.add(card)
                out.append(card)
        except Exception:
            continue
    return out


def _stack_bucket_key(stack_bb: float, eff_stack_bb: float) -> tuple[str, float]:
    """Bucket effective stack across MTT regime thresholds (<=10, <=15, <=30, >30)."""
    if eff_stack_bb <= 10.0:
        return ("<=10", round(stack_bb))
    if eff_stack_bb <= 15.0:
        return ("<=15", round(stack_bb))
    if eff_stack_bb <= 30.0:
        return ("<=30", round(stack_bb / 5.0) * 5.0)
    return (">30", round(stack_bb / 10.0) * 10.0)


def live_decision(
    hero_cards,
    board_cards,
    position,
    street,
    pot_bb,
    high_bet_bb,
    raises_count,
    hero_stack_bb,
    num_opponents,
    big_blind: float = 1.0,
    to_call_bb: float | None = None,
    hero_invested_bb: float = 0.0,
    villain_profile: VillainProfile | None = None,
    use_fast_equity: bool = True,
    use_range_equity: bool = True,
    use_cache: bool = True,
):
    """Return an engine Decision for the current live spot, or None if unusable."""
    hole = _parse_cards(hero_cards)
    if len(hole) != 2:
        return None
    board = _parse_cards(board_cards)
    # Reject duplicate card between hole and board.
    if set(hole) & set(board):
        return None
    eng_street = _STREET.get((street or "preflop").lower(), "preflop")
    if eng_street != "preflop" and len(board) not in (3, 4, 5):
        if len(board) == 0:
            eng_street = "preflop"
        else:
            return None

    pos = normalize_position(position if position and position != "?" else "BB")
    bb = max(0.1, float(big_blind or 1.0))
    pot = max(0.0, float(pot_bb or 0.0))
    stack = max(bb, float(hero_stack_bb or (100.0 * bb)))
    opps = max(1, int(num_opponents or 1))
    invested = max(0.0, float(hero_invested_bb or 0.0))

    if to_call_bb is not None:
        to_call = max(0.0, float(to_call_bb))
        if eng_street == "preflop":
            if invested >= 1.5 * bb and to_call > 0.0:
                facing = True
            elif pos == "BB":
                facing = to_call > 0.0
            elif pos == "SB":
                facing = to_call > 0.55 * bb
            else:
                facing = to_call > bb
        else:
            facing = to_call > 0.0
    else:
        facing = bool(raises_count) or (high_bet_bb or 0.0) > bb
        if eng_street == "preflop":
            if facing:
                to_call = max(0.0, float(high_bet_bb or bb) - invested)
            else:
                # Unopened pot: BB checks for free, SB calls 0.5 BB, others face 1 BB.
                if pos == "BB":
                    to_call = 0.0
                elif pos == "SB":
                    to_call = max(0.0, 0.5 * bb - invested)
                else:
                    to_call = max(0.0, bb - invested)
        else:
            raw_high = float(high_bet_bb or 0.0)
            to_call = max(0.0, raw_high - invested) if (raises_count or raw_high > invested) else 0.0

    w = _exploit_weight(villain_profile)
    arch_key = (
        (villain_profile.archetype or "REG").strip().upper()
        if (villain_profile is not None and w > 0.0)
        else "REG"
    )
    stack_bb = stack / bb
    eff_stack_bb = (stack + invested) / bb

    # Quantize continuous values in cache key to prevent micro-jitter recomputes
    # while respecting MTT stack buckets, hero invested (3-bet detection), and villain profile.
    cache_key = (
        tuple(sorted(str(c) for c in hole)),
        tuple(sorted(str(c) for c in board)),
        pos,
        eng_street,
        round(pot * 2.0) / 2.0,
        round(to_call * 2.0) / 2.0,
        round(invested * 2.0) / 2.0,
        _stack_bucket_key(stack_bb, eff_stack_bb),
        opps,
        bool(facing),
        bool(use_fast_equity),
        bool(use_range_equity),
        (arch_key, round(w, 1)),
    )
    if use_cache and cache_key in _DECISION_CACHE:
        _DECISION_CACHE.move_to_end(cache_key)
        return _DECISION_CACHE[cache_key]

    sit = Situation(
        hole=hole,
        board=board,
        position=pos,
        street=eng_street,
        pot=pot,
        to_call=to_call,
        hero_stack=stack,
        big_blind=bb,
        num_opponents=opps,
        facing_raise=facing,
        street_invested=invested,
        villain_profile=villain_profile,
        stack_aware=True,
        use_fast_equity=use_fast_equity,
        use_range_equity=use_range_equity,
        equity_iters=600,
    )

    try:
        result = decide(sit)
    except Exception:
        return None

    if use_cache and result is not None:
        _DECISION_CACHE[cache_key] = result
        if len(_DECISION_CACHE) > _DECISION_CACHE_MAX:
            _DECISION_CACHE.popitem(last=False)
    return result


def format_suggestion(decision, hero_hand: str) -> str:
    """Human-readable coach line for overlay/console."""
    if decision is None:
        return f"{hero_hand} - CHECK"
    label = decision.label()
    if decision.equity:
        return f"{label}  ({decision.reason}, eq {decision.equity:.0%})"
    return f"{label}  ({decision.reason})"
