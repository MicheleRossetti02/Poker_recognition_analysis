"""Tests & 6-table latency benchmark for multi-table live overlay, GX deck import, and bank merge."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from multi_overlay_hud import compute_pill_geometry, format_pill_content
from poker_vision_fast.capture import MultiReplayCapture, WindowInfo, is_poker_table_window
from poker_vision_fast.card_reader import TemplateBank
from poker_vision_fast.deck_profiles import DeckProfileRegistry, merge_template_banks
from poker_vision_fast.hh_watcher import PokerStarsHHWatcher, parse_completed_hand
from poker_vision_fast.layout import default_pokerstars_layout
from poker_vision_fast.multi_table import MultiTableLiveManager
from poker_vision_fast.starter_templates import (
    build_starter_card_bank,
    build_starter_digit_bank,
    render_rank_glyph,
)
from poker_vision_fast.state_machine import LiveAdvice
from tools.import_pokerstars_deck import (
    import_deck_from_card_images,
    import_deck_from_sprite_sheet,
)


def _render_synthetic_card_tile(rank: str, suit_rgb: tuple[int, int, int], h: int = 72, w: int = 52) -> np.ndarray:
    img = np.full((h, w, 3), 248, dtype=np.uint8)
    glyph = render_rank_glyph(rank)  # (22, 16) float32 in [0, 1]
    for ch in range(3):
        img[5:27, 4:20, ch] = np.where(glyph > 0.35, suit_rgb[ch], 248)
    img[34:50, 6:18, 0] = suit_rgb[0]
    img[34:50, 6:18, 1] = suit_rgb[1]
    img[34:50, 6:18, 2] = suit_rgb[2]
    return img


def test_window_filter_accepts_tables_and_rejects_lobby_and_overlays():
    assert is_poker_table_window("Power Path STEP-2: €1 NLHE [Hyper-Turbo]", "PokerStars", 960, 680)
    assert is_poker_table_window("Klumpkea II - No Limit Hold'em", "PokerStars", 800, 600)
    assert not is_poker_table_window("PokerStars Lobby", "PokerStars", 1200, 800)
    assert not is_poker_table_window("Cassa - PokerStars", "PokerStars", 800, 600)
    assert not is_poker_table_window("Poker Coach Multi-Table", "Python", 500, 300)
    assert not is_poker_table_window("PokerStars - Chrome", "Google Chrome", 1200, 800)
    assert not is_poker_table_window("NLHE Tiny", "PokerStars", 180, 120)


def test_merge_template_banks_and_multi_deck_profile_selection(tmp_path):
    # Machine A calibrated A & K; Machine B calibrated K (same font) & Q (plus starter A)
    bank_a = build_starter_card_bank()
    bank_b = build_starter_card_bank()
    mask_a = render_rank_glyph("A")
    mask_k = render_rank_glyph("K")
    mask_q = render_rank_glyph("Q")

    bank_a.set_rank_template("A", mask_a, source="calibrated", count=5)
    bank_a.set_rank_template("K", mask_k, source="calibrated", count=4)
    bank_b.set_rank_template("K", mask_k, source="calibrated", count=6)
    bank_b.set_rank_template("Q", mask_q, source="calibrated", count=3)

    merged, report = merge_template_banks(bank_a, bank_b)
    assert report.ranks_merged == 1  # K averaged cleanly
    assert report.ranks_conflict_skipped == []
    assert merged.rank_source("A") == "calibrated"
    assert merged.rank_source("K") == "calibrated"
    assert merged.rank_count("K") == 10
    assert merged.rank_source("Q") == "calibrated"
    assert merged.calibrated_rank_count == 3

    # Incompatible font conflict on '7' must be caught and NOT averaged into mush
    bank_c = TemplateBank()
    bank_d = TemplateBank()
    m1 = np.zeros((22, 16), dtype=np.float32)
    m1[2:6, 2:14] = 1.0
    m2 = np.zeros((22, 16), dtype=np.float32)
    m2[16:20, 2:14] = 1.0
    bank_c.set_rank_template("7", m1, source="calibrated", count=8)
    bank_d.set_rank_template("7", m2, source="calibrated", count=2)
    merged_cd, rep_cd = merge_template_banks(bank_c, bank_d)
    assert "7" in rep_cd.ranks_conflict_skipped
    assert merged_cd.rank_count("7") == 8

    # DeckProfileRegistry save/load/auto-select
    reg = DeckProfileRegistry(tmp_path / "decks")
    reg.save_profile("pokerstars_custom", merged)
    reg.load_all(include_starter=True)
    assert "pokerstars_custom" in reg.profiles
    card_crop = _render_synthetic_card_tile("K", (210, 25, 25))
    best_name, _, best_score = reg.select_best_profile([card_crop])
    assert best_name == "pokerstars_custom"
    assert best_score >= 0.80


def test_pokerstars_gx_deck_importer_folder_and_sprite_sheet(tmp_path):
    from PIL import Image

    # 1. Per-card folder (As.png, 10c.png, Qh.png)
    deck_dir = tmp_path / "simple_deck"
    deck_dir.mkdir()
    Image.fromarray(_render_synthetic_card_tile("A", (20, 20, 20))).save(deck_dir / "As.png")
    Image.fromarray(_render_synthetic_card_tile("T", (25, 165, 45))).save(deck_dir / "10c.png")
    Image.fromarray(_render_synthetic_card_tile("Q", (210, 25, 25))).save(deck_dir / "Qh.png")
    bank_dir, imported = import_deck_from_card_images(deck_dir)
    assert imported == 3
    assert bank_dir.calibrated_rank_count == 3
    assert {"A", "T", "Q"} <= set(bank_dir.rank_templates.keys())

    # 2. 13x4 sprite sheet (all 52 cards -> 13 ranks + 4 suits)
    ranks = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
    suit_colors = [(25, 165, 45), (25, 75, 220), (210, 25, 25), (20, 20, 20)]
    ch, cw = 72, 52
    sheet = np.full((4 * ch, 13 * cw, 3), 248, dtype=np.uint8)
    for r_i, col in enumerate(suit_colors):
        for c_i, rk in enumerate(ranks):
            sheet[r_i * ch:(r_i + 1) * ch, c_i * cw:(c_i + 1) * cw] = _render_synthetic_card_tile(rk, col, ch, cw)
    sheet_path = tmp_path / "mercury_sheet.png"
    Image.fromarray(sheet).save(sheet_path)

    bank_sheet, count = import_deck_from_sprite_sheet(sheet_path)
    assert count == 52
    assert bank_sheet.calibrated_rank_count == 13
    assert len(bank_sheet.suit_templates) == 4


def test_minimalist_pill_content_and_anchoring():
    win = WindowInfo(101, "Torneo #1001", "PokerStars", x=100, y=50, width=640, height=460)
    x, y, w, h = compute_pill_geometry(win, anchor="top_left")
    assert win.x <= x < win.x + win.width and win.y <= y < win.y + win.height
    assert w <= 232 and h == 48

    adv_turn = LiveAdvice(
        status="READY",
        hand_id=1,
        hero_turn=True,
        hero_cards=["Ah", "Kh"],
        hero_hand="AKs",
        board_cards=["Qh", "7c", "2h"],
        street="flop",
        position="BTN",
        pot_bb=6.0,
        to_call_bb=2.0,
        hero_stack_bb=45.0,
        num_opponents=1,
        action="raise",
        label="RAISE to 8",
        equity=0.74,
        vision_confidence=0.99,
        overall_confidence=0.95,
        draws=["flush draw"],
        outs=9,
        villain_tag="STATION (48/6, 22h)",
    )
    spec_turn = format_pill_content(adv_turn, only_on_turn=True)
    assert spec_turn.visible is True
    assert spec_turn.accent_hex == "#22c55e"
    assert "RAISE to 8" in spec_turn.primary_text
    assert "vs STATION" in spec_turn.secondary_text

    # Not Hero's turn: hidden when only_on_turn=True, subtle preview when False
    adv_wait = LiveAdvice(
        status="PREVIEW",
        hand_id=1,
        hero_turn=False,
        hero_cards=["Qs", "6h"],
        hero_hand="Q6o",
        board_cards=[],
        street="preflop",
        position="BTN",
        pot_bb=2.2,
        to_call_bb=1.0,
        hero_stack_bb=56.1,
        num_opponents=2,
        action="fold",
        label="FOLD",
        vision_confidence=0.99,
    )
    assert format_pill_content(adv_wait, only_on_turn=True).visible is False
    spec_prev = format_pill_content(adv_wait, only_on_turn=False)
    assert spec_prev.visible is True and spec_prev.opacity < 0.75


def test_six_simultaneous_tournaments_hh_routing_and_latency_under_20ms(tmp_path):
    """Simulate 6 open tiled tournament tables simultaneously: verify HH routing & p95 < 20ms."""
    img_path = ROOT / "calibration_test.png"
    if not img_path.exists():
        return
    from PIL import Image

    frame = np.asarray(Image.open(str(img_path)).convert("RGB"), dtype=np.uint8)
    tables = []
    for idx in range(6):
        col = idx % 3
        row = idx // 3
        win = WindowInfo(
            window_id=1000 + idx,
            title=f"Torneo #{5000 + idx} - Power Path NLHE [Hyper-Turbo]",
            owner="PokerStars",
            x=col * 640,
            y=row * 460,
            width=640,
            height=460,
            source="replay",
        )
        tables.append((win, [frame]))

    cap = MultiReplayCapture(tables, loop=True)
    hh_dir = tmp_path / "hh"
    hh_dir.mkdir()
    hh_watcher = PokerStarsHHWatcher([hh_dir])

    mgr = MultiTableLiveManager(
        capture=cap,
        base_layout=default_pokerstars_layout(four_color_deck=True),
        template_bank=build_starter_card_bank(),
        digit_bank=build_starter_digit_bank(),
        template_path=tmp_path / "shared_cards.npz",
        digit_template_path=tmp_path / "shared_digits.npz",
        decks_dir=tmp_path / "decks",
        hh_watcher=hh_watcher,
        auto_align=True,
        auto_calibrate=True,
        use_apple_vision=False,
        hh_poll_interval=0.0,
    )

    # Initial 2 steps align all 6 tables independently and populate crop buffers
    snap1 = mgr.step(force=True)
    mgr.step(force=True)
    assert len(snap1.sessions) == 6
    assert all(s.last_advice is not None and s.last_advice.pot_bb == 2.2 for s in snap1.sessions.values())

    # Write HH specifically for Torneo #5002 -> must route ONLY to table window_id=1002
    hh_block = """Mano PokerStars #888002: Torneo #5002, €1 NL Hold'em - Livello I (10/20)
Tavolo '5002 1' 6-max Il bottone è al posto 1
Posto 1: MicheleR02 (1122 in chips)
Posto 2: GrinderX (900 in chips)
*** CARTE COPERTE ***
Distribuite a MicheleR02 [Qs 6h]
GrinderX: chiama 20
MicheleR02: fa check
*** RIASSUNTO ***
Piatto totale 44 | Rake 0
"""
    ch = parse_completed_hand(hh_block)
    assert ch is not None and ch.tournament_id == "5002" and ch.table_name == "5002 1"
    (hh_dir / "HH_5002.txt").write_text(hh_block, encoding="utf-8")

    # Trigger HH routing + live auto-calibration on Torneo #5002
    mgr.step(force=True)
    assert mgr.sessions[1002].hands_calibrated == 1
    assert mgr.sessions[1000].hands_calibrated == 0  # Zero cross-table bleed!
    assert mgr.card_bank.calibrated_rank_count >= 2

    # All 6 tables now share the newly calibrated Q & 6 templates immediately!
    snap_post = mgr.step(force=True)
    for wid, sess in snap_post.sessions.items():
        assert sess.last_advice is not None
        assert sess.last_advice.hero_cards == ["Qs", "6h"]
        assert sess.last_advice.vision_confidence >= 0.98

    # Measure steady-state 6-table live streaming (50 ticks = 300 table frames)
    mgr._tick_latencies_ms.clear()
    snap = None
    for _ in range(50):
        snap = mgr.step(force=False)
    assert snap is not None
    assert snap.p50_ms < 6.0
    assert snap.p95_ms < 15.0
