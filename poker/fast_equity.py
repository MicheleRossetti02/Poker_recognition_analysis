"""
Vectorised Monte Carlo equity with numpy (N2).

A batched 7-card evaluator that scores thousands of hands at once, producing a
single int64 per hand whose ordering matches the pure-python `evaluate7`
tuple ordering. Used to run very large simulations (50k+ trials) in a fraction
of the time of the scalar path, and sub-2ms live equity queries.

Score packing (high bits first): category(4b) then 5 tiebreak ranks (4b each).
Higher int == better hand, consistent with evaluator.evaluate7.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .cards import Card, full_deck

# Card index 0..51 -> rank value (2..14), suit (0..3), and bitboard encodings.
_DECK = full_deck()
_CARD_INDEX = {c: i for i, c in enumerate(_DECK)}
_IDX_RANK = np.array([c.value for c in _DECK], dtype=np.int64)
_IDX_SUIT = np.array(["shdc".index(c.suit) for c in _DECK], dtype=np.int64)
_IDX_RANK_BIT = np.int64(1) << (_IDX_RANK - 2)      # bits 0..12 for ranks 2..14
_IDX_SUIT_NIB = np.int64(1) << (_IDX_SUIT << 2)     # 4-bit nibble per suit 0..3


def _build_luts() -> tuple[np.ndarray, ...]:
    """Precompute 13-bit rank-mask lookup tables (8192 entries, <300 KB)."""
    masks = np.arange(8192, dtype=np.int64)
    top = np.zeros((8192, 5), dtype=np.int64)
    filled = np.zeros(8192, dtype=np.int64)
    for b in range(12, -1, -1):
        rank = b + 2
        have = ((masks >> b) & 1).astype(bool) & (filled < 5)
        idx = np.flatnonzero(have)
        top[idx, filled[idx]] = rank
        filled[idx] += 1

    top1 = top[:, 0].copy()
    top2_hi = top[:, 0].copy()
    top2_lo = top[:, 1].copy()
    top2_kick = (top[:, 0] << 12) | (top[:, 1] << 8)
    top3_kick = (top[:, 0] << 12) | (top[:, 1] << 8) | (top[:, 2] << 4)
    top5_packed = (
        (top[:, 0] << 16)
        | (top[:, 1] << 12)
        | (top[:, 2] << 8)
        | (top[:, 3] << 4)
        | top[:, 4]
    )

    bits_ace = (masks << 2) | ((masks >> 11) & 2)
    s5 = (
        bits_ace
        & (bits_ace >> 1)
        & (bits_ace >> 2)
        & (bits_ace >> 3)
        & (bits_ace >> 4)
    )
    straight = np.zeros(8192, dtype=np.int64)
    for b in range(10, 0, -1):
        hit = ((s5 >> b) & 1).astype(bool) & (straight == 0)
        straight[hit] = b + 4

    return top1, top2_hi, top2_lo, top2_kick, top3_kick, top5_packed, straight


(
    _TOP1_LUT,
    _TOP2_HI_LUT,
    _TOP2_LO_LUT,
    _TOP2_KICK_PACKED,
    _TOP3_KICK_PACKED,
    _TOP5_PACKED,
    _STRAIGHT_13_LUT,
) = _build_luts()


def score7_batch(card_idx: np.ndarray) -> np.ndarray:
    """card_idx: (N,7) int in 0..51 (distinct per row). Returns (N,) int64 scores."""
    N = card_idx.shape[0]
    if N == 0:
        return np.empty(0, dtype=np.int64)

    # Accumulate rank multiplicity bitmasks across the 7 cards:
    # m1 = count >= 1, m2 = count >= 2, m3 = count >= 3, m4 = count == 4.
    rb = _IDX_RANK_BIT[card_idx]  # (N, 7)
    m1 = rb[:, 0].copy()
    m2 = np.zeros(N, dtype=np.int64)
    m3 = np.zeros(N, dtype=np.int64)
    m4 = np.zeros(N, dtype=np.int64)
    for k in range(1, 7):
        b = rb[:, k]
        m4 |= m3 & b
        m3 |= m2 & b
        m2 |= m1 & b
        m1 |= b

    # Pack 4 suit counts into 4-bit nibbles of a single int64 per hand.
    sn = _IDX_SUIT_NIB[card_idx]
    sc = sn[:, 0] + sn[:, 1] + sn[:, 2] + sn[:, 3] + sn[:, 4] + sn[:, 5] + sn[:, 6]
    c0 = sc & 0xF
    c1 = (sc >> 4) & 0xF
    c2 = (sc >> 8) & 0xF
    c3 = (sc >> 12) & 0xF
    has_flush = (c0 >= 5) | (c1 >= 5) | (c2 >= 5) | (c3 >= 5)

    exactly_2 = m2 & ~m3
    exactly_3 = m3 & ~m4
    has_pair = exactly_2 != 0
    two_plus_pairs = (exactly_2 & (exactly_2 - 1)) != 0
    has_trips = exactly_3 != 0
    two_trips = (exactly_3 & (exactly_3 - 1)) != 0
    has_quad = m4 != 0

    # Category 0: High card (base score for all hands)
    score = _TOP5_PACKED[m1].copy()

    # Category 1: One pair
    idx = np.flatnonzero(has_pair & ~two_plus_pairs & ~has_trips & ~has_quad)
    if idx.size:
        p_mask = exactly_2[idx]
        pair = _TOP1_LUT[p_mask]
        score[idx] = (1 << 20) | (pair << 16) | _TOP3_KICK_PACKED[m1[idx] & ~p_mask]

    # Category 2: Two pair
    idx = np.flatnonzero(two_plus_pairs & ~has_trips & ~has_quad)
    if idx.size:
        p_mask = exactly_2[idx]
        hp = _TOP2_HI_LUT[p_mask]
        lp = _TOP2_LO_LUT[p_mask]
        used = (np.int64(1) << (hp - 2)) | (np.int64(1) << (lp - 2))
        kick = _TOP1_LUT[m1[idx] & ~used]
        score[idx] = (2 << 20) | (hp << 16) | (lp << 12) | (kick << 8)

    # Category 3: Three of a kind
    idx = np.flatnonzero(has_trips & ~has_pair & ~two_trips & ~has_quad)
    if idx.size:
        t_mask = exactly_3[idx]
        t = _TOP1_LUT[t_mask]
        score[idx] = (3 << 20) | (t << 16) | _TOP2_KICK_PACKED[m1[idx] & ~t_mask]

    # Category 4: Straight
    straight_high = _STRAIGHT_13_LUT[m1]
    idx = np.flatnonzero(straight_high > 0)
    if idx.size:
        score[idx] = (4 << 20) | (straight_high[idx] << 16)

    # Category 5: Flush (and extract straight-flush candidates on flush slice only)
    sf_idx: np.ndarray | None = None
    sf_vals: np.ndarray | None = None
    f_idx = np.flatnonzero(has_flush)
    if f_idx.size:
        fs = np.where(
            c0[f_idx] >= 5,
            0,
            np.where(c1[f_idx] >= 5, 1, np.where(c2[f_idx] >= 5, 2, 3)),
        )
        f_suits = _IDX_SUIT[card_idx[f_idx]]
        f_rb = rb[f_idx]
        in_fs = f_suits == fs[:, None]
        flush_mask = np.zeros(f_idx.size, dtype=np.int64)
        for k in range(7):
            flush_mask |= np.where(in_fs[:, k], f_rb[:, k], 0)
        score[f_idx] = (5 << 20) | _TOP5_PACKED[flush_mask]
        sf_high = _STRAIGHT_13_LUT[flush_mask]
        sf_sub = np.flatnonzero(sf_high > 0)
        if sf_sub.size:
            sf_idx = f_idx[sf_sub]
            sf_vals = sf_high[sf_sub]

    # Category 6: Full house
    idx = np.flatnonzero(has_trips & (has_pair | two_trips) & ~has_quad)
    if idx.size:
        t = _TOP1_LUT[exactly_3[idx]]
        rem_pairs = (exactly_2[idx] | exactly_3[idx]) & ~(np.int64(1) << (t - 2))
        p = _TOP1_LUT[rem_pairs]
        score[idx] = (6 << 20) | (t << 16) | (p << 12)

    # Category 7: Four of a kind
    idx = np.flatnonzero(has_quad)
    if idx.size:
        q_mask = m4[idx]
        q = _TOP1_LUT[q_mask]
        kick = _TOP1_LUT[m1[idx] & ~q_mask]
        score[idx] = (7 << 20) | (q << 16) | (kick << 12)

    # Category 8: Straight flush
    if sf_idx is not None and sf_vals is not None:
        score[sf_idx] = (8 << 20) | (sf_vals << 16)

    return score


# Pre-expanded cached villain betting range tokens -> (M, 2) card-index arrays.
_VILLAIN_RANGE_TOKENS: dict[str, list[str]] = {
    "NIT": ["AA", "KK", "QQ", "JJ", "TT", "AKs", "AQs", "AKo"],
    "STRONG": [
        "AA", "KK", "QQ", "JJ", "TT", "99",
        "AKs", "AQs", "AJs", "KQs", "AKo", "AQo",
    ],
    "LOOSE": [
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A5s",
        "KQs", "KJs", "KTs", "QJs", "QTs", "JTs", "T9s", "98s",
        "AKo", "AQo", "AJo", "ATo", "KQo", "KJo",
    ],
    "WIDE": [
        "22+", "A2s+", "K6s+", "Q8s+", "J8s+", "T8s+", "97s+", "87s", "76s", "65s",
        "A7o+", "K9o+", "Q9o+", "J9o+", "T9o",
    ],
}
_VILLAIN_RANGE_CACHE: dict[str, np.ndarray] = {}


def get_villain_range_indices(range_key: str = "STRONG") -> np.ndarray:
    """Return cached (M, 2) int64 card-index array for a named villain betting range."""
    key = (range_key or "STRONG").strip().upper()
    if key not in _VILLAIN_RANGE_TOKENS:
        key = "STRONG"
    cached = _VILLAIN_RANGE_CACHE.get(key)
    if cached is not None:
        return cached

    from .range_model import expand_range

    combos = expand_range(_VILLAIN_RANGE_TOKENS[key])
    arr = np.array(
        [(_CARD_INDEX[c0], _CARD_INDEX[c1]) for c0, c1 in combos],
        dtype=np.int64,
    )
    _VILLAIN_RANGE_CACHE[key] = arr
    return arr


def equity_fast(
    hole: Sequence[Card],
    board: Sequence[Card] = (),
    opponents: int = 1,
    iterations: int = 20000,
    seed: int | None = None,
) -> float:
    """Vectorised hero equity vs `opponents` random hands. Ties count 1/2."""
    if len(hole) != 2:
        raise ValueError("hole must be exactly 2 cards")
    rng = np.random.default_rng(seed)

    known = set(hole) | set(board)
    avail = np.array([_CARD_INDEX[c] for c in _DECK if c not in known], dtype=np.int64)
    hole_idx = np.array([_CARD_INDEX[c] for c in hole], dtype=np.int64)
    board_idx = np.array([_CARD_INDEX[c] for c in board], dtype=np.int64)
    need_board = 5 - len(board)
    draws = need_board + 2 * opponents

    N = max(1, int(iterations))
    keys = rng.random((N, avail.size))
    pick = np.argpartition(keys, draws, axis=1)[:, :draws]
    sampled = avail[pick]                       # (N, draws)

    board_full = np.broadcast_to(board_idx, (N, len(board)))
    new_board = sampled[:, :need_board]
    full_board = np.concatenate([board_full, new_board], axis=1)  # (N,5)

    hero_cards = np.concatenate(
        [np.broadcast_to(hole_idx, (N, 2)), full_board], axis=1
    )  # (N,7)
    hero_score = score7_batch(hero_cards)

    best_opp = np.full(N, -1, dtype=np.int64)
    off = need_board
    for _ in range(opponents):
        opp_hole = sampled[:, off:off + 2]
        off += 2
        opp_cards = np.concatenate([opp_hole, full_board], axis=1)
        best_opp = np.maximum(best_opp, score7_batch(opp_cards))

    wins = (hero_score > best_opp).sum()
    ties = (hero_score == best_opp).sum()
    return float(wins + 0.5 * ties) / N


def equity_breakdown_fast(
    hole: Sequence[Card],
    board: Sequence[Card] = (),
    opponents: int = 1,
    iterations: int = 1500,
    seed: int | None = None,
) -> dict[str, float]:
    """Vectorised win/tie/loss breakdown for sub-5ms live coach UI."""
    if len(hole) != 2:
        raise ValueError("hole must be exactly 2 cards")
    if opponents < 1:
        raise ValueError("opponents must be >= 1")
    rng = np.random.default_rng(seed)

    known = set(hole) | set(board)
    avail = np.array([_CARD_INDEX[c] for c in _DECK if c not in known], dtype=np.int64)
    hole_idx = np.array([_CARD_INDEX[c] for c in hole], dtype=np.int64)
    board_idx = np.array([_CARD_INDEX[c] for c in board], dtype=np.int64)
    need_board = 5 - len(board)
    draws = need_board + 2 * opponents

    N = max(1, int(iterations))
    keys = rng.random((N, avail.size))
    pick = np.argpartition(keys, draws, axis=1)[:, :draws]
    sampled = avail[pick]

    board_full = np.broadcast_to(board_idx, (N, len(board)))
    new_board = sampled[:, :need_board]
    full_board = np.concatenate([board_full, new_board], axis=1)

    hero_cards = np.concatenate(
        [np.broadcast_to(hole_idx, (N, 2)), full_board], axis=1
    )
    hero_score = score7_batch(hero_cards)

    best_opp = np.full(N, -1, dtype=np.int64)
    off = need_board
    for _ in range(opponents):
        opp_hole = sampled[:, off:off + 2]
        off += 2
        opp_cards = np.concatenate([opp_hole, full_board], axis=1)
        best_opp = np.maximum(best_opp, score7_batch(opp_cards))

    wins = float((hero_score > best_opp).sum())
    ties = float((hero_score == best_opp).sum())
    win_pct = wins / N
    tie_pct = ties / N
    lose_pct = max(0.0, 1.0 - win_pct - tie_pct)
    return {
        "equity": win_pct + 0.5 * tie_pct,
        "win_pct": win_pct,
        "tie_pct": tie_pct,
        "lose_pct": lose_pct,
    }


def equity_vs_range_idx_fast(
    hole: Sequence[Card],
    range_idx_arr: np.ndarray,
    board: Sequence[Card] = (),
    iterations: int = 600,
    seed: int | None = None,
) -> float:
    """Sub-4ms vectorised hero equity vs a pre-expanded (M, 2) int64 range array."""
    if len(hole) != 2:
        raise ValueError("hole must be exactly 2 cards")
    if range_idx_arr.size == 0:
        return 0.5

    hole_idx = np.array([_CARD_INDEX[hole[0]], _CARD_INDEX[hole[1]]], dtype=np.int64)
    board_idx = np.array([_CARD_INDEX[c] for c in board], dtype=np.int64)

    blocked_mask = np.zeros(52, dtype=bool)
    blocked_mask[hole_idx] = True
    if board_idx.size:
        blocked_mask[board_idx] = True

    c0 = range_idx_arr[:, 0]
    c1 = range_idx_arr[:, 1]
    legal_arr = range_idx_arr[~blocked_mask[c0] & ~blocked_mask[c1] & (c0 != c1)]
    if legal_arr.shape[0] == 0:
        return 0.5

    rng = np.random.default_rng(seed)
    avail_base = np.flatnonzero(~blocked_mask)
    need_board = 5 - len(board)

    N = max(1, int(iterations))
    chosen_idx = rng.integers(0, legal_arr.shape[0], size=N)
    opp_hole = legal_arr[chosen_idx]  # (N, 2)

    if need_board > 0:
        keys = rng.random((N, avail_base.size))
        clash = (avail_base[None, :] == opp_hole[:, 0:1]) | (
            avail_base[None, :] == opp_hole[:, 1:2]
        )
        keys[clash] = 2.0
        pick = np.argpartition(keys, need_board, axis=1)[:, :need_board]
        new_board = avail_base[pick]
        if board_idx.size:
            full_board = np.concatenate(
                [np.broadcast_to(board_idx, (N, board_idx.size)), new_board], axis=1
            )
        else:
            full_board = new_board
    else:
        full_board = np.broadcast_to(board_idx, (N, 5))

    hero_cards = np.concatenate([np.broadcast_to(hole_idx, (N, 2)), full_board], axis=1)
    opp_cards = np.concatenate([opp_hole, full_board], axis=1)
    hero_score = score7_batch(hero_cards)
    opp_score = score7_batch(opp_cards)

    wins = float((hero_score > opp_score).sum())
    ties = float((hero_score == opp_score).sum())
    return (wins + 0.5 * ties) / N


def equity_vs_range_fast(
    hole: Sequence[Card],
    villain_range: Sequence[tuple[Card, Card]],
    board: Sequence[Card] = (),
    iterations: int = 1200,
    seed: int | None = None,
) -> float:
    """Vectorised hero equity vs a villain hand range (~1-2ms for 1200 trials)."""
    if len(hole) != 2:
        raise ValueError("hole must be exactly 2 cards")
    if not villain_range:
        return 0.5
    range_idx_arr = np.array(
        [(_CARD_INDEX[vr[0]], _CARD_INDEX[vr[1]]) for vr in villain_range],
        dtype=np.int64,
    )
    return equity_vs_range_idx_fast(
        hole, range_idx_arr, board=board, iterations=iterations, seed=seed
    )
