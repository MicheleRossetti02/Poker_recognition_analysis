"""QA & integration tests for zero-manual-labeling auto-calibration and auto-align."""

from __future__ import annotations

import builtins
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from poker_vision_fast.auto_align import (
    auto_align_layout,
    detect_felt_bounds,
    detect_hero_card_twins,
)
from poker_vision_fast.auto_calibrate import LiveAutoCalibrator
from poker_vision_fast.card_reader import DeterministicCardReader, TemplateBank
from poker_vision_fast.digit_reader import DigitTemplateBank
from poker_vision_fast.hh_watcher import CompletedHand, PokerStarsHHWatcher
from poker_vision_fast.layout import default_pokerstars_layout
from poker_vision_fast.starter_templates import (
    build_starter_card_bank,
    build_starter_digit_bank,
    load_or_build_card_bank,
    render_rank_glyph,
)
from tools.auto_calibrate_folder import (
    apply_remap_spec,
    assign_unique_ranks,
    build_template_bank_from_clusters,
    cluster_rank_crops,
    kuhn_munkres_maximize,
    load_cluster_cache,
    render_calibration_sheet,
    save_cluster_cache,
    scan_folder_crops,
)


def _load_calibration_frame() -> np.ndarray | None:
    path = ROOT / "calibration_test.png"
    if not path.exists():
        return None
    from PIL import Image

    return np.asarray(Image.open(str(path)).convert("RGB"), dtype=np.uint8)


def test_starter_templates_day0_banks_and_no_pil_fallback(monkeypatch):
    bank = build_starter_card_bank()
    assert len(bank.rank_templates) == 13
    assert bank.calibrated_rank_count == 0
    assert bank.starter_rank_count == 13
    for r in ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"):
        assert bank.rank_source(r) == "starter"
        assert bank.rank_count(r) == 0

    # Render 'T' cleanly (as compact '10')
    t_mask = render_rank_glyph("T")
    assert t_mask.shape == (22, 16)
    assert float(t_mask.max()) > 0.5

    # Pure-NumPy fallback bitmaps must work even if PIL is completely unavailable
    orig_import = builtins.__import__

    def _no_pil(name, *args, **kwargs):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("PIL disabled for test")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_pil)
    fallback_cards = build_starter_card_bank()
    fallback_digits = build_starter_digit_bank()
    assert len(fallback_cards.rank_templates) == 13
    assert fallback_digits.ready is True


def test_starter_digit_bank_reads_real_pot_and_stack_on_calibration_png():
    frame = _load_calibration_frame()
    if frame is None:
        return
    layout = default_pokerstars_layout(four_color_deck=True)
    dbank = build_starter_digit_bank()
    assert dbank.ready is True

    pot_text, pot_conf = dbank.read_text(layout.pot_roi.crop(frame), bright_on_dark=True)
    stack_text, stack_conf = dbank.read_text(layout.hero_stack_roi.crop(frame), bright_on_dark=True)

    from poker_vision_fast.digit_reader import parse_bb_amount

    assert parse_bb_amount(pot_text) == 2.2
    assert pot_conf >= 0.70
    assert parse_bb_amount(stack_text) == 56.1
    assert stack_conf >= 0.70


def test_auto_align_recovers_shifts_and_felt_ignores_secondary_window():
    frame = _load_calibration_frame()
    if frame is None:
        return
    h, w = frame.shape[:2]
    base = default_pokerstars_layout(four_color_deck=True)

    # Exact detection on unshifted frame under 15ms
    t0 = time.perf_counter()
    res0 = auto_align_layout(frame, base=base)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert res0.aligned is True
    assert res0.method == "hero_twins"
    assert dt_ms < 15.0

    # Synthetic +/- 22px X and Y shifts (simulating different macOS titlebar/window chrome)
    for dy_px, dx_px in [(22, 0), (-20, 0), (15, -18), (-16, 16)]:
        shifted = np.full_like(frame, 20)
        sy1 = max(0, dy_px)
        sy2 = min(h, h + dy_px)
        sx1 = max(0, dx_px)
        sx2 = min(w, w + dx_px)
        shifted[sy1:sy2, sx1:sx2] = frame[sy1 - dy_px:sy2 - dy_px, sx1 - dx_px:sx2 - dx_px]

        res = auto_align_layout(shifted, base=base)
        assert res.aligned is True
        assert res.method == "hero_twins"
        ref_x1, ref_y1, _, _ = res0.layout.hero_cards[0].to_pixels(w, h)
        got_x1, got_y1, _, _ = res.layout.hero_cards[0].to_pixels(w, h)
        assert abs((got_x1 - ref_x1) - dx_px) <= 4
        assert abs((got_y1 - ref_y1) - dy_px) <= 4

    # Felt bounds fallback when hero cards are masked out must ignore the right-side popup preview
    masked = frame.copy()
    masked[int(h * 0.56):int(h * 0.78), int(w * 0.35):int(w * 0.65)] = 25
    assert detect_hero_card_twins(masked) is None
    felt = detect_felt_bounds(masked)
    assert felt is not None
    felt_box, felt_conf = felt
    fx1, fy1, fx2, fy2 = felt_box
    assert felt_conf >= 0.70
    assert fx2 <= int(w * 0.82)


def test_live_auto_calibrator_learns_from_hh_and_rejects_bad_hands(tmp_path):
    frame = _load_calibration_frame()
    if frame is None:
        return
    layout = default_pokerstars_layout(four_color_deck=True)
    card_path = tmp_path / "cards.npz"
    digit_path = tmp_path / "digits.npz"

    bank = build_starter_card_bank()
    dbank = build_starter_digit_bank()
    reader = DeterministicCardReader(
        bank, four_color_deck=True, rank_sub=layout.rank_sub, suit_sub=layout.suit_sub
    )
    cal = LiveAutoCalibrator(
        card_bank=bank,
        digit_bank=dbank,
        card_bank_path=card_path,
        digit_bank_path=digit_path,
        four_color_deck=True,
    )

    # Observe two stable frames of calibration_test.png (Qs 6h, stack 56,1 BB)
    hero_reads = [reader.read_slot(r.crop(frame)) for r in layout.hero_cards]
    board_reads = [reader.read_slot(r.crop(frame)) for r in layout.board_cards]
    cal.observe_frame(frame, layout, hero_reads, board_reads, now=100.0)
    cal.observe_frame(frame, layout, hero_reads, board_reads, now=100.2)

    # 1. Mismatched suits (Qh 6s reversed) -> MUST reject!
    wrong_suits = CompletedHand(
        hand_id="9002",
        timestamp="",
        hero_name="MicheleR02",
        hero_cards=["Qh", "6s"],
        board_cards=[],
        pot_bb=2.2,
        players=["MicheleR02", "V1"],
        big_blind=1.0,
        is_tournament=True,
        dealer_seat_hh=1,
    )
    assert cal.on_completed_hand(wrong_suits, now=105.0) == 0
    assert bank.calibrated_rank_count == 0

    # 2. Matching hand upgrades Q and 6 cleanly from starter -> calibrated + persists atomically
    good_hand = CompletedHand(
        hand_id="9003",
        timestamp="",
        hero_name="MicheleR02",
        hero_cards=["Qs", "6h"],
        board_cards=[],
        pot_bb=2.2,
        players=["MicheleR02", "V1"],
        big_blind=1.0,
        is_tournament=True,
        dealer_seat_hh=1,
        stacks_bb={"MicheleR02": 56.1},
    )
    learned = cal.on_completed_hand(good_hand, now=106.0)
    assert learned >= 2
    assert bank.rank_source("Q") == "calibrated"
    assert bank.rank_count("Q") == 1
    assert bank.rank_source("6") == "calibrated"
    assert card_path.exists()

    # Reload from disk and verify >=98% confidence on Qs 6h
    reloaded = load_or_build_card_bank(card_path)
    assert reloaded.rank_source("Q") == "calibrated"
    reader2 = DeterministicCardReader(
        reloaded, four_color_deck=True, rank_sub=layout.rank_sub, suit_sub=layout.suit_sub
    )
    r0 = reader2.read_slot(layout.hero_cards[0].crop(frame))
    r1 = reader2.read_slot(layout.hero_cards[1].crop(frame))
    assert r0.valid and r0.card == "Qs" and r0.confidence >= 0.98
    assert r1.valid and r1.card == "6h" and r1.confidence >= 0.98


def test_folder_auto_calibrator_hungarian_clustering_sheet_and_remap(tmp_path):
    # Verify exact Kuhn-Munkres assignment on rectangular matrix
    scores = np.array(
        [
            [0.9, 0.2, 0.1, 0.0],
            [0.85, 0.8, 0.1, 0.0],
            [0.1, 0.2, 0.95, 0.3],
        ],
        dtype=np.float64,
    )
    assign = dict(kuhn_munkres_maximize(scores))
    assert assign == {0: 0, 1: 1, 2: 2}

    frame = _load_calibration_frame()
    if frame is None:
        return
    from PIL import Image

    screens_dir = tmp_path / "screens"
    screens_dir.mkdir()
    Image.fromarray(frame).save(screens_dir / "shot_01.png")

    crops = scan_folder_crops(screens_dir, layout=default_pokerstars_layout(True), auto_align=True)
    assert len(crops) >= 2
    clusters = cluster_rank_crops(crops, min_cluster_size=1)
    assert len(clusters) == 2

    assign_unique_ranks(clusters, starter_bank=build_starter_card_bank())
    sheet_path = render_calibration_sheet(clusters, tmp_path / "sheet.png")
    assert sheet_path.exists() and sheet_path.stat().st_size > 1000

    cache_path = save_cluster_cache(clusters, tmp_path / "clusters.npz")
    reloaded_clusters = load_cluster_cache(cache_path)
    assert len(reloaded_clusters) == 2

    apply_remap_spec(reloaded_clusters, "0=Q,1=6")
    bank = build_template_bank_from_clusters(reloaded_clusters)
    assert "Q" in bank.rank_templates and "6" in bank.rank_templates
    tpl_path = bank.save(tmp_path / "out_templates.npz")
    assert tpl_path.exists()
