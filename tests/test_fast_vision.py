"""Tests for Piano B zero-latency deterministic vision, HH watcher, and live fixes.

Runs with pure numpy + pytest (no torch / easyocr / cv2 / PyQt6 required).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gto_engine import normalize_hand as legacy_normalize_hand
from live_coach import clear_decision_cache, live_decision
from overlay_vision import classify_card_detections
from poker.cards import make_card
from poker.coach import coach_insights
from poker.fast_equity import equity_breakdown_fast, equity_vs_range_fast
from poker.range_model import STRONG_BETTING_RANGE, expand_range
from poker.ranges import normalize_position, positions_for_seat_count
from poker_vision_fast.card_reader import (
    CardRead,
    DeterministicCardReader,
    TemplateBank,
    classify_suit_4color,
)
from poker_vision_fast.digit_reader import (
    ActionButtonReader,
    ActionButtonsState,
    DealerButtonReader,
    DigitTemplateBank,
    FastNumericReader,
    parse_bb_amount,
)
from poker_vision_fast.dirty_gate import DirtyRectGate
from poker_vision_fast.hh_watcher import PokerStarsHHWatcher, parse_hand_history_block
from poker_vision_fast.layout import NormalizedROI, TableLayout, default_pokerstars_layout
from poker_vision_fast.pipeline import FastLivePipeline
from poker_vision_fast.state_machine import LiveTableStateMachine, TableFrameObservation


def _make_card_image(
    rank_pattern: np.ndarray,
    suit_rgb: tuple[int, int, int],
    h: int = 64,
    w: int = 48,
) -> np.ndarray:
    """Render a crisp synthetic digital poker card (white face + rank + suit)."""
    img = np.full((h, w, 3), 248, dtype=np.uint8)
    # Place rank pattern in top-left rank_sub region
    rh, rw = rank_pattern.shape
    y1, x1 = 5, 4
    for ch in range(3):
        img[y1:y1 + rh, x1:x1 + rw, ch] = np.where(rank_pattern > 0.5, suit_rgb[ch], 248)
    # Place crisp suit blob in suit_sub region
    img[32:48, 6:18, 0] = suit_rgb[0]
    img[32:48, 6:18, 1] = suit_rgb[1]
    img[32:48, 6:18, 2] = suit_rgb[2]
    return img


def _synthetic_rank_patterns() -> dict[str, np.ndarray]:
    """Distinct synthetic glyph patterns for testing NCC rank matching & margins."""
    pats = {}
    # A: triangle-like top + bar
    a = np.zeros((18, 12), dtype=np.float32)
    a[1:4, 4:8] = 1.0
    a[4:17, 2:4] = 1.0
    a[4:17, 8:10] = 1.0
    a[9:11, 3:9] = 1.0
    pats["A"] = a

    # K: vertical bar + diagonals
    k = np.zeros((18, 12), dtype=np.float32)
    k[1:17, 1:3] = 1.0
    for i in range(8):
        k[1 + i, 10 - i] = 1.0
        k[9 + i, 3 + i] = 1.0
    pats["K"] = k

    # Q: full oval + tail
    q = np.zeros((18, 12), dtype=np.float32)
    q[1:3, 2:10] = 1.0
    q[14:16, 2:10] = 1.0
    q[2:15, 1:3] = 1.0
    q[2:15, 9:11] = 1.0
    q[12:17, 7:11] = 1.0
    pats["Q"] = q

    # 7: top bar + diagonal
    s7 = np.zeros((18, 12), dtype=np.float32)
    s7[1:3, 1:11] = 1.0
    for i in range(14):
        col = max(1, 10 - int(i * 0.6))
        s7[3 + i, col:col + 2] = 1.0
    pats["7"] = s7
    return pats


# ---- Core bugfix regressions -------------------------------------------
def test_tc_lowercase_normalization_and_positions():
    assert legacy_normalize_hand("tc", "As") == "ATo"
    assert legacy_normalize_hand("tc", "Ac") == "ATs"
    assert positions_for_seat_count(2) == ["BTN", "BB"]
    assert positions_for_seat_count(4) == ["BTN", "SB", "BB", "CO"]
    assert positions_for_seat_count(6) == ["BTN", "SB", "BB", "UTG", "MP", "CO"]
    assert positions_for_seat_count(9)[0:6] == ["BTN", "SB", "BB", "UTG", "UTG+1", "UTG+2"]
    assert normalize_position("UTG+2") == "UTG"
    assert normalize_position("HJ") == "MP"


def test_live_decision_fixes_preflop_to_call_short_stack_and_cache():
    clear_decision_cache()
    # Unopened BTN with 72o must FOLD (never false CHECK from to_call=0).
    d_trash = live_decision(["7c", "2d"], [], "BTN", "preflop", 1.5, 1.0, 0, 50.0, 2)
    assert d_trash is not None and d_trash.action == "fold"

    # Short-stack (10 BB) BTN with A9o should shove all-in.
    d_push = live_decision(["As", "9d"], [], "BTN", "preflop", 1.5, 1.0, 0, 10.0, 2)
    assert d_push is not None and d_push.action == "raise" and d_push.amount == 10.0

    # Duplicate hero/board card rejected safely.
    assert live_decision(["As", "Kh"], ["As", "7c", "2d"], "BTN", "flop", 6.0, 2.0, 1, 50.0, 1) is None

    # Cache hit must be sub-millisecond and identical.
    d1 = live_decision(["Ah", "Kh"], ["Qh", "7c", "2h"], "BTN", "flop", 6.0, 2.0, 1, 98.0, 1, to_call_bb=2.0)
    t0 = time.perf_counter()
    d2 = live_decision(["Ah", "Kh"], ["Qh", "7c", "2h"], "BTN", "flop", 6.0, 2.0, 1, 98.0, 1, to_call_bb=2.0)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert d1 == d2
    assert dt_ms < 2.0


def test_fast_equity_breakdown_and_range_equity():
    hole = [make_card("Ah"), make_card("Kh")]
    board = [make_card("Qh"), make_card("7c"), make_card("2h")]
    bd = equity_breakdown_fast(hole, board, opponents=1, iterations=800, seed=42)
    assert abs((bd["win_pct"] + bd["tie_pct"] + bd["lose_pct"]) - 1.0) < 1e-6
    assert bd["equity"] > 0.55

    vr = expand_range(STRONG_BETTING_RANGE)
    req = equity_vs_range_fast(hole, vr, board, iterations=800, seed=42)
    assert 0.35 < req < 0.75

    ins = coach_insights(hole, board, opponents=1, facing_raise=True, iterations=400, fast=True)
    assert "flush draw" in ins["draws"]
    assert ins["outs"]["count"] >= 9
    assert "vs_betting_range_equity" in ins


def test_overlay_vision_retina_2x_zone_scaling_and_badge_filter():
    # Logical window is 900x650, captured Retina image is 1800x1300 (2x).
    state = classify_card_detections(
        [
            {"name": "As", "conf": 0.92, "box": [800, 1020, 890, 1150]},
            {"name": "Kh", "conf": 0.90, "box": [900, 1020, 990, 1150]},
            # Tiny avatar badge (44) should be filtered out by box size gate
            {"name": "4c", "conf": 0.85, "box": [700, 1040, 725, 1065]},
        ],
        width=1800,
        height=1300,
        zones={"hero": {"x": 380, "y": 490, "width": 140, "height": 100}},
        logical_size=(900, 650),
    )
    assert state["hero_cards"] == ["As", "Kh"]


# ---- Deterministic Vision (Piano B) ------------------------------------
def test_layout_normalization_and_roundtrip(tmp_path):
    layout = default_pokerstars_layout(four_color_deck=True)
    path = layout.save(tmp_path / "layout.json")
    loaded = TableLayout.load(path)
    assert loaded is not None
    assert loaded.name == layout.name
    assert len(loaded.hero_cards) == 2
    assert len(loaded.board_cards) == 5

    # NormalizedROI scales identically on 1x and 2x frames
    roi = NormalizedROI(0.25, 0.5, 0.1, 0.2)
    assert roi.to_pixels(1000, 500) == (250, 250, 350, 350)
    assert roi.to_pixels(2000, 1000) == (500, 500, 700, 700)


def test_dirty_rect_gate_skips_unchanged_and_flags_changed():
    layout = default_pokerstars_layout()
    gate = DirtyRectGate(threshold=3.0)
    frame = np.full((600, 900, 3), 25, dtype=np.uint8)

    d1 = gate.inspect(frame, layout)
    assert d1.any_changed is True

    d2 = gate.inspect(frame, layout)
    assert d2.any_changed is False

    # Mutate only the pot ROI
    frame2 = frame.copy()
    x1, y1, x2, y2 = layout.pot_roi.to_pixels(900, 600)
    frame2[y1:y2, x1:x2] = 240
    d3 = gate.inspect(frame2, layout)
    assert d3.pot is True
    assert d3.hero is False
    assert d3.board is False


def test_deterministic_card_reader_4color_and_confidence_gate(tmp_path):
    pats = _synthetic_rank_patterns()
    bank = TemplateBank()
    reader = DeterministicCardReader(bank, four_color_deck=True)

    # Calibrate 4 ranks from crisp synthetic cards
    suit_colors = {
        "s": (20, 20, 20),
        "h": (210, 25, 25),
        "d": (25, 75, 220),
        "c": (25, 165, 45),
    }
    for rank, pat in pats.items():
        sample = _make_card_image(pat, suit_colors["s"])
        assert reader.calibrate_card(f"{rank}s", sample)

    # Save & reload bank
    saved = bank.save(tmp_path / "bank.npz")
    reloaded = TemplateBank.load(saved)
    assert reloaded is not None
    reader2 = DeterministicCardReader(reloaded, four_color_deck=True)

    # Test all 4 suits + all calibrated ranks
    for rank, suit in [("A", "s"), ("K", "h"), ("Q", "d"), ("7", "c")]:
        img = _make_card_image(pats[rank], suit_colors[suit])
        res = reader2.read_slot(img)
        assert res.valid is True
        assert res.card == f"{rank}{suit}"
        assert res.confidence >= 0.90

    # Empty dark green felt must return present=False
    felt = np.full((64, 48, 3), (35, 95, 50), dtype=np.uint8)
    empty_res = reader2.read_slot(felt)
    assert empty_res.present is False
    assert empty_res.valid is False

    # Verify 4-color suit classifier directly
    for s, col in suit_colors.items():
        patch = np.full((24, 24, 3), 248, dtype=np.uint8)
        patch[6:18, 6:18] = col
        got, conf = classify_suit_4color(patch)
        assert got == s and conf >= 0.90


def test_parse_bb_amount_and_action_button_reader():
    assert parse_bb_amount("Piatto: 2,2 BB") == 2.2
    assert parse_bb_amount("Chiama 1 BB") == 1.0
    assert parse_bb_amount("Chiama 12,5 BB") == 12.5
    assert parse_bb_amount("56,1 BB") == 56.1
    assert parse_bb_amount("Check") == 0.0
    assert parse_bb_amount("1.250") == 1250.0

    # Synthetic frame with crimson PokerStars Fold & Call buttons
    layout = default_pokerstars_layout()
    frame = np.full((600, 900, 3), 24, dtype=np.uint8)
    for roi in (layout.action_fold_roi, layout.action_call_roi, layout.action_raise_roi):
        x1, y1, x2, y2 = roi.to_pixels(900, 600)
        frame[y1:y2, x1:x2] = (180, 35, 35)

    reader = ActionButtonReader(FastNumericReader(ocr_fn=lambda _: "Chiama 2,5 BB", use_apple_vision=False))
    btn = reader.read(frame, layout.action_fold_roi, layout.action_call_roi, layout.action_raise_roi)
    assert btn.hero_turn is True
    assert btn.to_call_bb == 2.5

    # Blue desktop background should NOT trigger hero_turn
    blue_frame = np.full((600, 900, 3), (50, 95, 185), dtype=np.uint8)
    btn_off = reader.read(blue_frame, layout.action_fold_roi, layout.action_call_roi, layout.action_raise_roi)
    assert btn_off.hero_turn is False


def test_digit_template_bank_reads_synthetic_digits():
    # Render 2 distinct bright glyphs on dark background and verify DigitTemplateBank
    bank = DigitTemplateBank()
    # Provide all 10 digits with distinct bar signatures so ready==True
    for d in range(10):
        pat = np.zeros((18, 12), dtype=np.float32)
        pat[1:17, 1 + (d % 5):3 + (d % 5)] = 1.0
        pat[2 + d:5 + d, 2:10] = 1.0
        bank.set_template(str(d), pat)
    assert bank.ready is True

    # Build a synthetic single-line image containing digits '2' and '5'
    img = np.full((24, 42, 3), 20, dtype=np.uint8)
    for idx, ch in enumerate(("2", "5")):
        x0 = 4 + idx * 18
        glyph = (bank.templates[ch] > 0.5).astype(np.uint8) * 235 + 20
        for c in range(3):
            img[3:21, x0:x0 + 12, c] = glyph
    text, conf = bank.read_text(img, bright_on_dark=True, min_score=0.70)
    assert text == "25"
    assert conf >= 0.90


def test_pokerstars_hh_watcher_it_and_en(tmp_path):
    hh_text = """Mano PokerStars #251000001: Torneo #12345, €1 NL Hold'em - Livello I (10/20)
Tavolo '12345 1' 6-max Il bottone è al posto 1
Posto 1: MicheleR02 (1000 in chips)
Posto 2: MassimoAAAA (1200 in chips)
Posto 3: Gionnybravo88 (900 in chips)
*** CARTE COPERTE ***
Distribuite a MicheleR02 [As Kh]
Gionnybravo88: rilancia 40 fino a 60
MicheleR02: rilancia 120 fino a 180
MassimoAAAA: folda
Gionnybravo88: chiama 120
*** FLOP *** [Qh 7c 2h]
Gionnybravo88: fa check
MicheleR02: punta 140
Gionnybravo88: chiama 140
*** RIASSUNTO ***
"""
    parsed = parse_hand_history_block(hh_text)
    assert parsed is not None
    assert "Gionnybravo88" in parsed["vpip"]
    assert "Gionnybravo88" in parsed["pfr"]
    assert "MicheleR02" in parsed["three_bet"]
    assert "MassimoAAAA" not in parsed["vpip"]

    # Incremental file polling
    hh_file = tmp_path / "HH_table.txt"
    hh_file.write_text(hh_text, encoding="utf-8")
    watcher = PokerStarsHHWatcher([tmp_path])
    assert watcher.poll() == 1
    assert watcher.poll() == 0  # No new bytes
    assert watcher.stats["MicheleR02"].three_bet == 100.0
    assert watcher.stats["Gionnybravo88"].vpip == 100.0
    assert watcher.stats["Gionnybravo88"].postflop_calls == 1


def test_state_machine_preflop_new_hand_and_occlusion_guard():
    sm = LiveTableStateMachine(instant_conf=0.93, min_conf=0.78, board_miss_hold_frames=3)

    def mk_card(c: str, conf: float = 0.97) -> CardRead:
        return CardRead(c, present=True, valid=True, rank=c[0], suit=c[1], confidence=conf)

    # Hand 1 preflop: As Kh on BTN, Hero turn -> instant commit (0 extra frames)
    adv1 = sm.update(
        TableFrameObservation(
            hero_reads=[mk_card("As"), mk_card("Kh")],
            board_reads=[],
            buttons=ActionButtonsState(hero_turn=True, to_call_bb=1.0),
            pot_bb=1.5,
            dealer_seat=0,
            dealer_conf=0.95,
            active_rival_seats=[1, 2],
        )
    )
    assert adv1.status == "READY"
    assert adv1.hand_id == 1
    assert adv1.action == "raise"

    # Hand 2 preflop (no flop ever seen!): new hero cards 7c 2d -> must increment hand_id!
    adv2 = sm.update(
        TableFrameObservation(
            hero_reads=[mk_card("7c"), mk_card("2d")],
            board_reads=[],
            buttons=ActionButtonsState(hero_turn=True, to_call_bb=1.0),
            pot_bb=1.5,
            dealer_seat=1,
            dealer_conf=0.95,
            active_rival_seats=[1, 2],
        )
    )
    assert adv2.hand_id == 2
    assert adv2.action == "fold"

    # Flop arrives -> then 1 single obscured frame with empty board must NOT wipe flop!
    sm.update(
        TableFrameObservation(
            hero_reads=[mk_card("Ah"), mk_card("Kh")],
            board_reads=[mk_card("Qh"), mk_card("7c"), mk_card("2h")],
            buttons=ActionButtonsState(hero_turn=True, to_call_bb=2.0),
            pot_bb=6.0,
            dealer_seat=0,
            dealer_conf=0.95,
        )
    )
    adv_occluded = sm.update(
        TableFrameObservation(
            hero_reads=[mk_card("Ah"), mk_card("Kh")],
            board_reads=[],
            buttons=ActionButtonsState(hero_turn=True, to_call_bb=2.0),
            pot_bb=6.0,
            dealer_seat=0,
            dealer_conf=0.95,
        )
    )
    assert adv_occluded.street == "flop"
    assert adv_occluded.board_cards == ["Qh", "7c", "2h"]


def test_calibration_screenshot_end_to_end_under_25ms():
    """Real PokerStars screenshot test: reads Qs 6h + dealer BTN with p95 < 25ms."""
    img_path = ROOT / "calibration_test.png"
    if not img_path.exists():
        return
    from PIL import Image

    frame = np.asarray(Image.open(str(img_path)).convert("RGB"), dtype=np.uint8)
    layout = default_pokerstars_layout(four_color_deck=True)
    bank = TemplateBank()
    reader = DeterministicCardReader(
        bank, four_color_deck=True, rank_sub=layout.rank_sub, suit_sub=layout.suit_sub
    )
    assert reader.calibrate_card("Qs", layout.hero_cards[0].crop(frame))
    assert reader.calibrate_card("6h", layout.hero_cards[1].crop(frame))

    dealer_seat, dealer_conf = DealerButtonReader().detect_seat(frame, layout.dealer_seat_rois)
    assert dealer_seat == 0 and dealer_conf >= 0.70

    pipe = FastLivePipeline(
        layout=layout,
        template_bank=bank,
        numeric_reader=FastNumericReader(use_apple_vision=False),
    )
    advice = None
    for i in range(40):
        advice = pipe.process_frame(frame, bgr=False, force=(i % 5 == 0))

    assert advice is not None
    assert advice.hero_cards == ["Qs", "6h"]
    assert advice.position == "BTN"
    assert advice.vision_confidence >= 0.95
    stats = pipe.latency_stats()
    assert stats.p95_ms < 25.0
