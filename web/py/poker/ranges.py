"""
Preflop hand notation and position-based opening ranges.

Hand notation: pairs "AA".."22", suited "AKs", offsuit "AKo" (high card first).
Ranges are intentionally ABC/solid (not a full solver) but cover all 6 common
positions and are used as the preflop layer of the decision engine.
"""

from __future__ import annotations

from .cards import Card, RANK_VALUE

POSITIONS = ["UTG", "MP", "CO", "BTN", "SB", "BB"]


def normalize_hand(card1: Card | str, card2: Card | str) -> str | None:
    """Convert two cards to canonical notation, e.g. 'AKs', 'AKo', 'AA'."""
    def _rs(c: Card | str) -> tuple[str, str]:
        if isinstance(c, Card):
            return c.rank, c.suit
        c = c.strip()
        if len(c) != 2:
            raise ValueError(f"bad card {c!r}")
        return c[0].upper(), c[1].lower()

    r1, s1 = _rs(card1)
    r2, s2 = _rs(card2)
    if r1 not in RANK_VALUE or r2 not in RANK_VALUE:
        return None
    if RANK_VALUE[r1] < RANK_VALUE[r2]:
        r1, r2, s1, s2 = r2, r1, s2, s1
    if r1 == r2:
        return f"{r1}{r2}"
    return f"{r1}{r2}{'s' if s1 == s2 else 'o'}"


# OPEN = hands we open-raise when folded to. 3BET = value/bluff 3bet vs a raise.
# CALL = hands we flat vs a raise.
OPEN_RAISE = {
    "UTG": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88",
        "AKs", "AQs", "AJs", "ATs", "KQs", "KJs", "QJs", "JTs",
        "AKo", "AQo",
    },
    "MP": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77",
        "AKs", "AQs", "AJs", "ATs", "A9s", "KQs", "KJs", "KTs", "QJs", "QTs", "JTs", "T9s",
        "AKo", "AQo", "AJo", "KQo",
    },
    "CO": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A5s", "A4s",
        "KQs", "KJs", "KTs", "K9s", "QJs", "QTs", "JTs", "J9s", "T9s", "98s", "87s", "76s",
        "AKo", "AQo", "AJo", "ATo", "KQo", "KJo", "QJo",
    },
    "BTN": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55", "44", "33", "22",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
        "KQs", "KJs", "KTs", "K9s", "K8s", "K7s", "QJs", "QTs", "Q9s", "JTs", "J9s",
        "T9s", "T8s", "98s", "97s", "87s", "76s", "65s", "54s",
        "AKo", "AQo", "AJo", "ATo", "A9o", "KQo", "KJo", "KTo", "QJo", "QTo", "JTo",
    },
    "SB": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55", "44",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A5s", "A4s",
        "KQs", "KJs", "KTs", "K9s", "QJs", "QTs", "JTs", "J9s", "T9s", "98s", "87s", "76s",
        "AKo", "AQo", "AJo", "ATo", "KQo", "KJo", "QJo",
    },
    "BB": {  # used as a default open range when first to act in limped pots
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77",
        "AKs", "AQs", "AJs", "ATs", "KQs", "KJs", "QJs", "JTs",
        "AKo", "AQo", "AJo", "KQo",
    },
}

THREE_BET = {
    "UTG": {"AA", "KK", "QQ", "AKs", "AKo"},
    "MP": {"AA", "KK", "QQ", "JJ", "AKs", "AQs", "AKo"},
    "CO": {"AA", "KK", "QQ", "JJ", "AKs", "AQs", "AKo", "A5s"},
    "BTN": {"AA", "KK", "QQ", "JJ", "TT", "AKs", "AQs", "AKo", "A5s", "A4s"},
    "SB": {"AA", "KK", "QQ", "JJ", "AKs", "AQs", "AKo", "A5s"},
    "BB": {"AA", "KK", "QQ", "JJ", "TT", "AKs", "AQs", "AKo", "A5s", "KQs"},
}

CALL_RAISE = {
    "UTG": {"AA", "KK", "QQ", "JJ", "TT", "AKs", "AQs", "AJs", "KQs"},
    "MP": {"JJ", "TT", "99", "AQs", "AJs", "ATs", "KQs", "KJs", "QJs", "AQo"},
    "CO": {"TT", "99", "88", "77", "AJs", "ATs", "KQs", "KJs", "QJs", "JTs", "AQo", "AJo"},
    "BTN": {"TT", "99", "88", "77", "66", "AJs", "ATs", "KQs", "KJs", "QJs", "JTs", "T9s", "98s", "AQo", "AJo", "KQo"},
    "SB": {"TT", "99", "88", "AQs", "AJs", "KQs", "KJs", "QJs", "AQo"},
    "BB": {  # tightened: OOP defends disciplined, not the kitchen sink
        "TT", "99", "88", "77", "66",
        "AQs", "AJs", "ATs", "KQs", "KJs", "QJs", "JTs", "T9s",
        "AQo", "AJo", "KQo",
    },
}


_POSITION_ALIAS = {
    "UTG": "UTG",
    "UTG+1": "UTG",
    "UTG+2": "UTG",
    "EP": "UTG",
    "EP1": "UTG",
    "EP2": "UTG",
    "LJ": "MP",
    "HJ": "MP",
    "MP": "MP",
    "MP1": "MP",
    "MP2": "MP",
    "CO": "CO",
    "BTN": "BTN",
    "BU": "BTN",
    "DEALER": "BTN",
    "SB": "SB",
    "BB": "BB",
}


def normalize_position(position: str | None) -> str:
    """Map any table position label (2-max..9-max) to canonical 6-max range key."""
    if not position:
        return "BB"
    key = str(position).strip().upper()
    return _POSITION_ALIAS.get(key, "BB")


def positions_for_seat_count(num_players: int) -> list[str]:
    """Return seat-order position labels starting at the dealer (offset 0 = BTN).

    Correctly handles 2-max (Heads-Up where BTN posts SB and opponent is BB)
    through 9-max without assigning out-of-order labels.
    """
    n = max(2, int(num_players))
    if n == 2:
        return ["BTN", "BB"]
    if n == 3:
        return ["BTN", "SB", "BB"]
    if n == 4:
        return ["BTN", "SB", "BB", "CO"]
    if n == 5:
        return ["BTN", "SB", "BB", "MP", "CO"]
    if n == 6:
        return ["BTN", "SB", "BB", "UTG", "MP", "CO"]
    if n == 7:
        return ["BTN", "SB", "BB", "UTG", "UTG+1", "MP", "CO"]
    if n == 8:
        return ["BTN", "SB", "BB", "UTG", "UTG+1", "MP", "HJ", "CO"]
    if n == 9:
        return ["BTN", "SB", "BB", "UTG", "UTG+1", "UTG+2", "MP", "HJ", "CO"]
    return ["BTN", "SB", "BB", "UTG", "UTG+1", "UTG+2", "MP", "HJ", "CO"] + [
        f"Pos{i}" for i in range(9, n)
    ]


# Short-stack (<= 15 BB) tournament push/fold opening ranges (approximate Nash).
PUSH_FOLD_15BB = {
    "UTG": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A5s",
        "KQs", "KJs", "KTs", "QJs", "JTs",
        "AKo", "AQo", "AJo", "ATo", "KQo",
    },
    "MP": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55", "44",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A5s", "A4s",
        "KQs", "KJs", "KTs", "K9s", "QJs", "QTs", "JTs", "T9s",
        "AKo", "AQo", "AJo", "ATo", "KQo", "KJo",
    },
    "CO": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55", "44", "33", "22",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
        "KQs", "KJs", "KTs", "K9s", "K8s", "QJs", "QTs", "Q9s", "JTs", "J9s", "T9s", "98s", "87s",
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "KQo", "KJo", "KTo", "QJo",
    },
    "BTN": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55", "44", "33", "22",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
        "KQs", "KJs", "KTs", "K9s", "K8s", "K7s", "K6s", "K5s", "K4s", "K3s", "K2s",
        "QJs", "QTs", "Q9s", "Q8s", "Q7s", "JTs", "J9s", "J8s", "T9s", "T8s", "98s", "87s", "76s", "65s",
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "A7o", "A6o", "A5o", "A4o", "A3o", "A2o",
        "KQo", "KJo", "KTo", "K9o", "K8o", "QJo", "QTo", "Q9o", "JTo", "J9o", "T9o",
    },
    "SB": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55", "44", "33", "22",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
        "KQs", "KJs", "KTs", "K9s", "K8s", "K7s", "K6s", "K5s", "K4s", "K3s", "K2s",
        "QJs", "QTs", "Q9s", "Q8s", "Q7s", "Q6s", "JTs", "J9s", "J8s", "T9s", "T8s", "98s", "87s", "76s",
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "A7o", "A6o", "A5o", "A4o", "A3o", "A2o",
        "KQo", "KJo", "KTo", "K9o", "K8o", "K7o", "QJo", "QTo", "Q9o", "JTo", "J9o", "T9o",
    },
    "BB": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55", "44",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A5s", "A4s",
        "KQs", "KJs", "KTs", "K9s", "QJs", "QTs", "JTs", "T9s",
        "AKo", "AQo", "AJo", "ATo", "A9o", "KQo", "KJo", "QJo",
    },
}


# Ultra-short-stack (<= 10 BB) tournament push/fold opening ranges (approx. Nash w/ ante).
PUSH_FOLD_10BB = {
    "UTG": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55", "44", "33",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
        "KQs", "KJs", "KTs", "K9s", "QJs", "QTs", "JTs", "T9s",
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "KQo", "KJo",
    },
    "MP": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55", "44", "33", "22",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
        "KQs", "KJs", "KTs", "K9s", "K8s", "QJs", "QTs", "Q9s", "JTs", "J9s", "T9s", "98s",
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "A7o", "KQo", "KJo", "KTo", "QJo",
    },
    "CO": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55", "44", "33", "22",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
        "KQs", "KJs", "KTs", "K9s", "K8s", "K7s", "K6s", "K5s", "K4s", "K3s", "K2s",
        "QJs", "QTs", "Q9s", "Q8s", "Q7s", "Q6s", "JTs", "J9s", "J8s", "J7s",
        "T9s", "T8s", "98s", "97s", "87s", "76s", "65s",
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "A7o", "A6o", "A5o", "A4o", "A3o", "A2o",
        "KQo", "KJo", "KTo", "K9o", "K8o", "QJo", "QTo", "Q9o", "JTo", "J9o",
    },
    "BTN": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55", "44", "33", "22",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
        "KQs", "KJs", "KTs", "K9s", "K8s", "K7s", "K6s", "K5s", "K4s", "K3s", "K2s",
        "QJs", "QTs", "Q9s", "Q8s", "Q7s", "Q6s", "Q5s", "Q4s", "Q3s", "Q2s",
        "JTs", "J9s", "J8s", "J7s", "J6s", "J5s", "T9s", "T8s", "T7s", "T6s",
        "98s", "97s", "96s", "87s", "86s", "76s", "75s", "65s", "64s", "54s",
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "A7o", "A6o", "A5o", "A4o", "A3o", "A2o",
        "KQo", "KJo", "KTo", "K9o", "K8o", "K7o", "K6o", "K5o", "K4o",
        "QJo", "QTo", "Q9o", "Q8o", "Q7o", "JTo", "J9o", "J8o", "T9o", "T8o", "98o",
    },
    "SB": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55", "44", "33", "22",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
        "KQs", "KJs", "KTs", "K9s", "K8s", "K7s", "K6s", "K5s", "K4s", "K3s", "K2s",
        "QJs", "QTs", "Q9s", "Q8s", "Q7s", "Q6s", "Q5s", "Q4s", "Q3s", "Q2s",
        "JTs", "J9s", "J8s", "J7s", "J6s", "J5s", "J4s", "J3s", "J2s",
        "T9s", "T8s", "T7s", "T6s", "T5s", "98s", "97s", "96s", "87s", "86s", "76s", "75s", "65s", "54s",
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "A7o", "A6o", "A5o", "A4o", "A3o", "A2o",
        "KQo", "KJo", "KTo", "K9o", "K8o", "K7o", "K6o", "K5o", "K4o", "K3o", "K2o",
        "QJo", "QTo", "Q9o", "Q8o", "Q7o", "Q6o", "JTo", "J9o", "J8o", "J7o", "T9o", "T8o", "98o", "87o",
    },
    "BB": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55", "44", "33", "22",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
        "KQs", "KJs", "KTs", "K9s", "K8s", "QJs", "QTs", "Q9s", "JTs", "J9s", "T9s", "98s",
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "A7o", "KQo", "KJo", "KTo", "QJo", "QTo",
    },
}

# Calling ranges when facing an all-in shove (~10 BB effective).
CALL_SHOVE_10BB = {
    "UTG": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66",
        "AKs", "AQs", "AJs", "ATs", "A9s", "KQs",
        "AKo", "AQo", "AJo", "ATo",
    },
    "MP": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66",
        "AKs", "AQs", "AJs", "ATs", "A9s", "KQs", "KJs",
        "AKo", "AQo", "AJo", "ATo", "KQo",
    },
    "CO": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "KQs", "KJs", "QJs",
        "AKo", "AQo", "AJo", "ATo", "A9o", "KQo",
    },
    "BTN": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55", "44",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A5s", "KQs", "KJs", "KTs", "QJs",
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "KQo", "KJo",
    },
    "SB": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55", "44",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A6s", "A5s",
        "KQs", "KJs", "KTs", "QJs", "QTs",
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "KQo", "KJo",
    },
    "BB": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55", "44", "33", "22",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
        "KQs", "KJs", "KTs", "K9s", "K8s", "QJs", "QTs", "Q9s", "JTs",
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "A7o", "A6o", "A5o",
        "KQo", "KJo", "KTo", "QJo",
    },
}

# Calling ranges when facing an all-in shove (~15 BB effective).
CALL_SHOVE_15BB = {
    "UTG": {"AA", "KK", "QQ", "JJ", "TT", "99", "88", "AKs", "AQs", "AJs", "AKo", "AQo"},
    "MP": {"AA", "KK", "QQ", "JJ", "TT", "99", "88", "AKs", "AQs", "AJs", "ATs", "KQs", "AKo", "AQo"},
    "CO": {"AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "AKs", "AQs", "AJs", "ATs", "KQs", "AKo", "AQo", "AJo"},
    "BTN": {"AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "AKs", "AQs", "AJs", "ATs", "A9s", "KQs", "AKo", "AQo", "AJo"},
    "SB": {"AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "AKs", "AQs", "AJs", "ATs", "A9s", "KQs", "AKo", "AQo", "AJo"},
    "BB": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "KQs", "KJs", "QJs",
        "AKo", "AQo", "AJo", "ATo", "KQo",
    },
}

# Calling ranges when facing a deep all-in shove (> 20 BB effective).
CALL_SHOVE_DEEP = {
    "UTG": {"AA", "KK", "QQ", "AKs", "AKo"},
    "MP": {"AA", "KK", "QQ", "AKs", "AKo"},
    "CO": {"AA", "KK", "QQ", "JJ", "AKs", "AKo"},
    "BTN": {"AA", "KK", "QQ", "JJ", "AKs", "AQs", "AKo"},
    "SB": {"AA", "KK", "QQ", "JJ", "AKs", "AQs", "AKo"},
    "BB": {"AA", "KK", "QQ", "JJ", "TT", "AKs", "AQs", "AKo"},
}

# 3-bet all-in re-steal / value jam ranges at <= 15 BB over an open raise.
THREE_BET_SHOVE_15BB = {
    "UTG": {"AA", "KK", "QQ", "JJ", "TT", "99", "88", "AKs", "AQs", "AJs", "ATs", "KQs", "AKo", "AQo"},
    "MP": {"AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "AKs", "AQs", "AJs", "ATs", "KQs", "KJs", "AKo", "AQo", "AJo"},
    "CO": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A5s", "KQs", "KJs", "QJs",
        "AKo", "AQo", "AJo", "KQo",
    },
    "BTN": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A5s", "A4s", "KQs", "KJs", "KTs", "QJs",
        "AKo", "AQo", "AJo", "ATo", "KQo",
    },
    "SB": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A5s", "A4s", "KQs", "KJs", "KTs", "QJs",
        "AKo", "AQo", "AJo", "ATo", "KQo",
    },
    "BB": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A5s", "KQs", "KJs",
        "AKo", "AQo", "AJo", "KQo",
    },
}

# 3-bet all-in re-jam ranges at 15-22 BB over an open raise.
THREE_BET_SHOVE_22BB = {
    "UTG": {"AA", "KK", "QQ", "JJ", "TT", "99", "AKs", "AQs", "AKo"},
    "MP": {"AA", "KK", "QQ", "JJ", "TT", "99", "88", "AKs", "AQs", "AJs", "AKo", "AQo"},
    "CO": {"AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "AKs", "AQs", "AJs", "ATs", "A5s", "KQs", "AKo", "AQo"},
    "BTN": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66",
        "AKs", "AQs", "AJs", "ATs", "A5s", "A4s", "KQs", "AKo", "AQo", "AJo",
    },
    "SB": {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66",
        "AKs", "AQs", "AJs", "ATs", "A5s", "A4s", "KQs", "AKo", "AQo", "AJo",
    },
    "BB": {"AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "AKs", "AQs", "AJs", "ATs", "A5s", "KQs", "AKo", "AQo"},
}

# Deep-stack 4-bet for value vs a 3-bet.
FOUR_BET_VALUE = {"AA", "KK", "QQ", "AKs", "AKo"}

# Mid-stack (20-35 BB) 4-bet all-in jam vs a 3-bet.
FOUR_BET_SHOVE_MID = {"AA", "KK", "QQ", "JJ", "TT", "AKs", "AQs", "AKo", "A5s"}

# Calling ranges when facing a 3-bet, split by IP vs OOP.
CALL_THREE_BET = {
    "IP": {
        "QQ", "JJ", "TT", "99", "88", "77",
        "AQs", "AJs", "ATs", "KQs", "KJs", "QJs", "JTs", "T9s", "98s",
        "AQo", "KQo",
    },
    "OOP": {
        "QQ", "JJ", "TT", "99",
        "AQs", "AJs", "KQs", "QJs", "JTs",
        "AQo",
    },
}

# Wide BB defense range when getting great pot odds vs a 2x-2.3x min-raise.
BB_DEFEND_MINRAISE = {
    "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55", "44", "33", "22",
    "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
    "KQs", "KJs", "KTs", "K9s", "K8s", "K7s", "K6s", "K5s", "K4s", "K3s", "K2s",
    "QJs", "QTs", "Q9s", "Q8s", "Q7s", "Q6s", "Q5s",
    "JTs", "J9s", "J8s", "J7s",
    "T9s", "T8s", "T7s", "98s", "97s", "87s", "86s", "76s", "75s", "65s", "54s",
    "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "A7o",
    "KQo", "KJo", "KTo", "K9o", "QJo", "QTo", "Q9o", "JTo", "J9o", "T9o",
}

# Additional hands added to OPEN_RAISE when antes are in play (MTT pots > 1.5 BB).
OPEN_RAISE_ANTE_ADD = {
    "UTG": {"77", "A9s", "KTs", "QTs", "T9s", "AJo", "KQo"},
    "MP": {"66", "55", "A8s", "A5s", "A4s", "K9s", "J9s", "98s", "ATo", "KJo"},
    "CO": {"44", "33", "A7s", "A6s", "A3s", "A2s", "K8s", "Q9s", "T8s", "65s", "A9o", "KTo", "QTo", "JTo"},
    "BTN": {
        "K6s", "K5s", "K4s", "Q8s", "Q7s", "J8s", "J7s", "96s", "86s", "75s", "53s",
        "A8o", "A7o", "A5o", "K9o", "Q9o", "J9o", "T9o",
    },
    "SB": {
        "33", "22", "A7s", "A6s", "A3s", "A2s", "K8s", "K7s", "Q9s", "Q8s", "J8s", "T8s",
        "65s", "54s", "A9o", "A8o", "KTo", "QTo", "JTo",
    },
    "BB": {"66", "55", "A9s", "A5s", "KTs", "QTs", "T9s", "ATo", "KJo"},
}


def in_range(hand: str, table: dict | set | frozenset, position: str) -> bool:
    if not hand:
        return False
    if isinstance(table, (set, frozenset)):
        return hand in table
    pos = position if position in table else normalize_position(position)
    return hand in table.get(pos, set())


