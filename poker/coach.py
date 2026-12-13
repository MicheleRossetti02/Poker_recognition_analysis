"""
Didactic coach helpers for the web/UI layer.

These functions explain a spot without changing the engine's action logic:
made hand, draw labels, outs-to-improve and a small equity breakdown.
"""

from __future__ import annotations

import random
from collections import Counter
from itertools import combinations
from typing import Sequence

from .cards import Card, full_deck
from .equity import equity
from .evaluator import category_name, evaluate


def _available_cards(hole: Sequence[Card], board: Sequence[Card]) -> list[Card]:
    used = set(hole) | set(board)
    return [c for c in full_deck() if c not in used]


def _straight_outs(hole: Sequence[Card], board: Sequence[Card]) -> list[Card]:
    if len(board) < 3:
        return []
    current = evaluate(list(hole) + list(board))
    if current[0] >= 4:
        return []
    outs = []
    for card in _available_cards(hole, board):
        score = evaluate(list(hole) + list(board) + [card])
        if score[0] >= 4:
            outs.append(card)
    return outs


def _draw_labels(hole: Sequence[Card], board: Sequence[Card]) -> list[str]:
    cards = list(hole) + list(board)
    labels: list[str] = []
    if len(cards) < 5:
        return labels

    suit_counts = Counter(c.suit for c in cards)
    best_suit = max(suit_counts.values(), default=0)
    if best_suit >= 4:
        labels.append("flush draw")
    elif len(board) == 3 and best_suit == 3:
        labels.append("backdoor flush draw")

    straight_outs = _straight_outs(hole, board)
    straight_out_count = len(straight_outs)
    if straight_out_count >= 8:
        labels.append("open-ended straight draw")
    elif straight_out_count >= 4:
        labels.append("gutshot straight draw")

    current = evaluate(cards)
    if current[0] == 0 and board:
        board_high = max(c.value for c in board)
        overcards = sum(1 for c in hole if c.value > board_high)
        if overcards == 2:
            labels.append("two overcards")
        elif overcards == 1:
            labels.append("one overcard")

    return labels


def _outs_to_improve(hole: Sequence[Card], board: Sequence[Card]) -> list[Card]:
    if len(board) >= 5 or len(board) < 3:
        return []
    current = evaluate(list(hole) + list(board))
    outs = []
    for card in _available_cards(hole, board):
        if evaluate(list(hole) + list(board) + [card])[0] > current[0]:
            outs.append(card)
    return outs


def _improve_by_river_pct(hole: Sequence[Card], board: Sequence[Card]) -> float:
    if len(board) >= 5 or len(board) < 3:
        return 0.0
    current_cat = evaluate(list(hole) + list(board))[0]
    available = _available_cards(hole, board)
    if len(board) == 4:
        hits = sum(1 for card in available if evaluate(list(hole) + list(board) + [card])[0] > current_cat)
        return hits / len(available) if available else 0.0

    # Exact flop->river improvement across all C(47,2)=1081 runouts.
    # Use vectorised score7_batch when numpy is available (~0.6ms vs ~90ms scalar).
    try:
        import numpy as np
        from .fast_equity import _CARD_INDEX, score7_batch

        base_idx = [_CARD_INDEX[c] for c in hole] + [_CARD_INDEX[c] for c in board]
        avail_idx = [_CARD_INDEX[c] for c in available]
        pairs = list(combinations(avail_idx, 2))
        if not pairs:
            return 0.0
        n = len(pairs)
        batch = np.empty((n, 7), dtype=np.int64)
        batch[:, :5] = base_idx
        batch[:, 5:] = pairs
        scores = score7_batch(batch)
        cats = scores >> 20
        return float((cats > current_cat).sum()) / n
    except Exception:
        pass

    total = 0
    hits = 0
    for c1, c2 in combinations(available, 2):
        total += 1
        if evaluate(list(hole) + list(board) + [c1, c2])[0] > current_cat:
            hits += 1
    return hits / total if total else 0.0


def equity_breakdown(
    hole: Sequence[Card],
    board: Sequence[Card] = (),
    opponents: int = 1,
    iterations: int = 250,
    rng: random.Random | None = None,
    fast: bool = False,
) -> dict[str, float]:
    """Win/tie/loss percentages for the current spot."""
    if len(hole) != 2:
        raise ValueError("hole must contain exactly 2 cards")
    if opponents < 1:
        raise ValueError("opponents must be >= 1")

    if fast and rng is None:
        try:
            from .fast_equity import equity_breakdown_fast

            return equity_breakdown_fast(
                hole, board, opponents=opponents, iterations=max(iterations, 600)
            )
        except Exception:
            pass

    rng = rng or random.Random()
    known = set(hole) | set(board)
    available = [c for c in full_deck() if c not in known]
    board = list(board)
    need_board = 5 - len(board)

    wins = 0
    ties = 0
    for _ in range(iterations):
        rng.shuffle(available)
        idx = 0
        sampled_board = board + available[idx: idx + need_board]
        idx += need_board

        opp_hands = []
        for _ in range(opponents):
            opp_hands.append(available[idx: idx + 2])
            idx += 2

        hero_score = evaluate(list(hole) + sampled_board)
        best_opp = max(evaluate(opp + sampled_board) for opp in opp_hands)
        if hero_score > best_opp:
            wins += 1
        elif hero_score == best_opp:
            ties += 1

    win_pct = wins / iterations if iterations else 0.0
    tie_pct = ties / iterations if iterations else 0.0
    lose_pct = max(0.0, 1.0 - win_pct - tie_pct)
    return {
        "equity": win_pct + tie_pct * 0.5,
        "win_pct": win_pct,
        "tie_pct": tie_pct,
        "lose_pct": lose_pct,
    }


def coach_insights(
    hole: Sequence[Card],
    board: Sequence[Card],
    opponents: int,
    facing_raise: bool = False,
    iterations: int = 250,
    rng: random.Random | None = None,
    fast: bool = False,
) -> dict[str, object]:
    """Explain a spot for the didactic coach UI."""
    cards = list(hole) + list(board)
    current_name = category_name(evaluate(cards)) if len(cards) >= 5 else "Preflop"
    outs = _outs_to_improve(hole, board)
    breakdown = equity_breakdown(
        hole, board, opponents=max(1, opponents), iterations=iterations, rng=rng, fast=fast
    )

    out = {
        "made_hand": current_name,
        "draws": _draw_labels(hole, board),
        "outs": {
            "count": len(outs),
            "next_card_pct": (len(outs) / len(_available_cards(hole, board))) if len(board) < 5 else 0.0,
            "by_river_pct": _improve_by_river_pct(hole, board),
        },
        "equity_breakdown": breakdown,
    }

    if opponents > 1:
        if fast and rng is None:
            try:
                from .fast_equity import equity_fast

                out["heads_up_equity"] = equity_fast(
                    hole, board, opponents=1, iterations=max(600, iterations)
                )
            except Exception:
                out["heads_up_equity"] = equity(
                    hole, board, opponents=1, iterations=max(150, iterations), rng=rng
                )
        else:
            out["heads_up_equity"] = equity(
                hole, board, opponents=1, iterations=max(150, iterations), rng=rng
            )

    if facing_raise and board:
        try:
            if fast and rng is None:
                from .fast_equity import equity_vs_range_fast
                from .range_model import STRONG_BETTING_RANGE, expand_range

                out["vs_betting_range_equity"] = equity_vs_range_fast(
                    hole, expand_range(STRONG_BETTING_RANGE), board, iterations=max(600, iterations)
                )
            else:
                from .engine import _range_equity_vs_bettor

                range_eq = _range_equity_vs_bettor(hole, board, rng)
                if range_eq is not None:
                    out["vs_betting_range_equity"] = range_eq
        except Exception:
            pass

    return out


def _has_straight_bitmask(mask: int) -> bool:
    """Return True if a rank bitmask (bits 2..14, plus bit 1 for ace-low) has a 5-card run."""
    return bool(mask & (mask >> 1) & (mask >> 2) & (mask >> 3) & (mask >> 4))


def quick_didactic_summary(
    hole: Sequence[Card],
    board: Sequence[Card],
) -> dict[str, object]:
    """Single-pass (<1ms, zero Monte Carlo) made hand, draw labels, and outs count."""
    cards = list(hole) + list(board)
    if len(cards) < 5:
        return {"made_hand": "Preflop", "draws": [], "outs": 0}

    current = evaluate(cards)
    current_cat = current[0]
    made_hand = category_name(current)

    rank_counts: Counter[int] = Counter(c.value for c in cards)
    suit_counts: Counter[str] = Counter(c.suit for c in cards)
    rank_mask = 0
    suit_masks: dict[str, int] = {"s": 0, "h": 0, "d": 0, "c": 0}
    for c in cards:
        bit = (1 << c.value) | (2 if c.value == 14 else 0)
        rank_mask |= bit
        suit_masks[c.suit] |= bit

    labels: list[str] = []
    if len(board) < 5:
        best_suit = max(suit_counts.values(), default=0)
        if best_suit == 4:
            labels.append("flush draw")
        elif len(board) == 3 and best_suit == 3:
            labels.append("backdoor flush draw")

        if current_cat < 4:
            straight_out_count = 0
            for r in range(2, 15):
                rem = 4 - rank_counts[r]
                if rem <= 0:
                    continue
                rbit = (1 << r) | (2 if r == 14 else 0)
                if _has_straight_bitmask(rank_mask | rbit):
                    straight_out_count += rem
            if straight_out_count >= 8:
                labels.append("open-ended straight draw")
            elif straight_out_count >= 4:
                labels.append("gutshot straight draw")

    if current_cat == 0 and board:
        board_high = max(c.value for c in board)
        overcards = sum(1 for c in hole if c.value > board_high)
        if overcards == 2:
            labels.append("two overcards")
        elif overcards == 1:
            labels.append("one overcard")

    outs = 0
    if len(board) in (3, 4):
        n_pairs = sum(1 for cnt in rank_counts.values() if cnt == 2)
        n_trips = sum(1 for cnt in rank_counts.values() if cnt == 3)
        used = set(cards)
        for c in full_deck():
            if c in used:
                continue
            r = c.value
            s = c.suit
            rbit = (1 << r) | (2 if r == 14 else 0)
            rc = rank_counts[r]
            sc = suit_counts[s]

            new_cat = current_cat
            if sc >= 4 and _has_straight_bitmask(suit_masks[s] | rbit):
                new_cat = 8
            elif rc == 3:
                if 7 > new_cat:
                    new_cat = 7
            elif (rc == 2 and (n_pairs >= 2 or n_trips >= 1)) or (rc == 1 and n_trips >= 1):
                if 6 > new_cat:
                    new_cat = 6
            elif sc == 4:
                if 5 > new_cat:
                    new_cat = 5
            elif current_cat < 4 and _has_straight_bitmask(rank_mask | rbit):
                if 4 > new_cat:
                    new_cat = 4
            elif rc == 2:
                if 3 > new_cat:
                    new_cat = 3
            elif rc == 1 and n_pairs >= 1:
                if 2 > new_cat:
                    new_cat = 2
            elif rc == 1:
                if 1 > new_cat:
                    new_cat = 1

            if new_cat > current_cat:
                outs += 1

    return {
        "made_hand": made_hand,
        "draws": labels,
        "outs": outs,
    }


