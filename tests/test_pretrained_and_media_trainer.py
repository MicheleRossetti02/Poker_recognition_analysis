"""Tests for bundled pretrained PokerStars decks, Day-0 auto-selection, and media trainer.

Pure-NumPy + pytest safe (works with or without OpenCV / PIL / yt-dlp / ffmpeg).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from poker_vision_fast.card_reader import (
    RANKS,
    SUITS,
    TemplateBank,
    card_index_region,
    extract_glyph_mask,
)
from poker_vision_fast.deck_profiles import PRETRAINED_DECKS_DIR, DeckProfileRegistry
from poker_vision_fast.layout import default_pokerstars_layout
from poker_vision_fast.pipeline import FastLivePipeline
from poker_vision_fast.starter_templates import render_rank_glyph
from tools.auto_train_from_media import (
    _extract_auto_polarity_glyph,
    import_glyph_folder,
    iter_gif_frames,
    iter_media_source_frames,
    train_from_frames,
)


def _render_synthetic_table_frame(
    hero_cards: list[tuple[str, tuple[int, int, int]]],
    board_cards: list[tuple[str, tuple[int, int, int]]],
    w: int = 900,
    h: int = 640,
) -> np.ndarray:
    """Render a clean synthetic PokerStars-like table with crisp hero + board cards."""
    frame = np.full((h, w, 3), (26, 78, 42), dtype=np.uint8)
    layout = default_pokerstars_layout(four_color_deck=True)

    def draw_card(roi, rank: str, rgb: tuple[int, int, int]) -> None:
        x1, y1, x2, y2 = roi.to_pixels(w, h)
        cw, ch = x2 - x1, y2 - y1
        frame[y1:y2, x1:x2] = 248
        # Place crisp rank in top-left corner inside card_index_region
        h_eff = min(ch, max(16, int(round(cw * 0.88))))
        glyph = render_rank_glyph(rank, out_shape=(max(12, int(h_eff * 0.40)), max(8, int(cw * 0.24))))
        gh, gw = glyph.shape
        gy1 = y1 + max(2, int(h_eff * 0.06))
        gx1 = x1 + max(2, int(cw * 0.05))
        for c_i in range(3):
            patch = frame[gy1:gy1 + gh, gx1:gx1 + gw, c_i]
            frame[gy1:gy1 + gh, gx1:gx1 + gw, c_i] = np.where(glyph > 0.35, rgb[c_i], patch)
        # Place colored suit blob below rank
        sy1 = y1 + int(h_eff * 0.56)
        sy2 = min(y2 - 2, y1 + int(h_eff * 0.86))
        sx1 = x1 + max(3, int(cw * 0.07))
        sx2 = min(x2 - 2, x1 + int(cw * 0.28))
        frame[sy1:sy2, sx1:sx2] = rgb

    for idx, (rk, rgb) in enumerate(hero_cards):
        draw_card(layout.hero_cards[idx], rk, rgb)
    for idx, (rk, rgb) in enumerate(board_cards):
        draw_card(layout.board_cards[idx], rk, rgb)
    return frame


def test_bundled_pretrained_pokerstars_profiles_exist_and_load():
    assert (PRETRAINED_DECKS_DIR / "pokerstars_simple.npz").is_file()
    assert (PRETRAINED_DECKS_DIR / "pokerstars_classic.npz").is_file()

    reg = DeckProfileRegistry()
    profiles = reg.load_all(include_starter=True, include_pretrained=True)
    assert "pokerstars_simple" in profiles
    assert "pokerstars_classic" in profiles
    assert "starter" in profiles

    for name in ("pokerstars_simple", "pokerstars_classic"):
        bank = profiles[name]
        assert bank.pretrained_rank_count == 13
        assert bank.calibrated_rank_count == 0
        assert set(bank.rank_templates.keys()) == set(RANKS)
        assert set(bank.suit_templates.keys()) == set(SUITS)


def test_pretrained_cleanly_upgrades_to_calibrated_on_first_local_sample():
    reg = DeckProfileRegistry()
    reg.load_all(include_starter=False, include_pretrained=True)
    bank = reg.profiles["pokerstars_simple"]

    assert bank.rank_source("A") == "pretrained"
    assert bank.rank_count("A") == 0
    local_mask = render_rank_glyph("A")
    assert bank.add_rank_mask("A", local_mask)
    assert bank.rank_source("A") == "calibrated"
    assert bank.rank_count("A") == 1
    # Replaced cleanly (not blended with old pretrained mask)
    assert bank.match_rank_score("A", local_mask) >= 0.999


def test_color_invariant_min_rgb_glyph_extraction_for_green_and_red_ink():
    """Verify green clubs and red hearts extract with >=0.95 NCC identical to black ink."""
    glyph = render_rank_glyph("6", out_shape=(20, 14))
    masks = {}
    for name, color in (("black", (15, 15, 15)), ("green", (15, 145, 30)), ("red", (215, 25, 25)), ("blue", (20, 85, 215))):
        crop = np.full((28, 22, 3), 250, dtype=np.uint8)
        for ch in range(3):
            crop[4:24, 4:18, ch] = np.where(glyph > 0.35, color[ch], 250)
        m, ink = extract_glyph_mask(crop)
        assert m is not None and ink > 0.05
        masks[name] = m

    bank = TemplateBank()
    bank.set_rank_template("6", masks["black"], source="calibrated", count=1)
    for name in ("green", "red", "blue"):
        assert bank.match_rank_score("6", masks[name]) >= 0.98


def test_day0_cold_start_auto_selects_pokerstars_classic_on_calibration_png(tmp_path):
    """Real PokerStars Classic screenshot works on Day-0 with ZERO local templates & p95 < 20ms."""
    img_path = ROOT / "calibration_test.png"
    if not img_path.exists():
        return
    try:
        from PIL import Image
    except ImportError:
        return

    frame = np.asarray(Image.open(str(img_path)).convert("RGB"), dtype=np.uint8)
    pipe = FastLivePipeline(
        layout=default_pokerstars_layout(four_color_deck=False),
        template_path=tmp_path / "missing_cards.npz",
        digit_template_path=tmp_path / "missing_digits.npz",
        auto_align=True,
        auto_calibrate=False,
        auto_deck_select=True,
    )
    advice = None
    for i in range(60):
        advice = pipe.process_frame(frame, bgr=False, force=(i < 2 or i % 10 == 0))

    assert advice is not None
    assert pipe.calibration_status()["deck_profile"] == "pokerstars_classic"
    assert advice.hero_cards == ["Qs", "6h"]
    assert advice.position == "BTN"
    assert advice.pot_bb == 2.2
    assert advice.hero_stack_bb == 56.1
    assert advice.vision_confidence >= 0.78
    assert pipe.latency_stats().p95_ms < 20.0


def test_media_trainer_trains_from_synthetic_stream_and_gif(tmp_path):
    """Verify train_from_frames + animated GIF + auto-polarity glyph import end-to-end."""
    # 1. Synthetic multi-hand stream (Hero + Board cards, including duplicate frames to test dedup)
    hands = [
        ([("A", (15, 15, 15)), ("K", (215, 25, 25))], [("Q", (20, 85, 215)), ("J", (15, 145, 30)), ("7", (215, 25, 25))]),
        ([("Q", (15, 15, 15)), ("7", (20, 85, 215))], [("A", (15, 145, 30)), ("K", (20, 85, 215)), ("J", (15, 15, 15))]),
        ([("J", (215, 25, 25)), ("A", (20, 85, 215))], [("K", (15, 15, 15)), ("Q", (15, 145, 30)), ("7", (15, 15, 15))]),
    ]
    stream = []
    for idx, (h_cards, b_cards) in enumerate(hands):
        fr = _render_synthetic_table_frame(h_cards, b_cards)
        stream.append((f"hand_{idx}_a", fr))
        stream.append((f"hand_{idx}_dup", fr.copy()))  # Must be deduplicated!

    bank, clusters, report = train_from_frames(
        iter(stream),
        source_label="synthetic_stream",
        profile_name="unit_test_media",
        four_color_deck=True,
        auto_align=False,
        decks_dir=tmp_path / "decks",
        sheet_path=tmp_path / "sheet.png",
        cache_path=tmp_path / "cache.npz",
    )
    assert report.frames_read == 6
    assert report.unique_frames == 3  # Exact deduplication of identical frames!
    assert report.crops_extracted == 15
    assert report.calibrated_ranks == 5
    found = {cl.assigned_rank for cl in clusters if cl.assigned_rank}
    assert found == {"A", "K", "Q", "J", "7"}
    assert report.profile_path is not None and report.profile_path.is_file()

    # 2. Animated GIF frame sampling + auto-polarity inverted glyph import (when PIL available)
    try:
        from PIL import Image
    except ImportError:
        return

    gif_path = tmp_path / "sample.gif"
    pil_frames = [Image.fromarray(fr) for _, fr in stream[:3:2]]
    pil_frames[0].save(str(gif_path), save_all=True, append_images=pil_frames[1:], duration=100, loop=0)
    sampled = list(iter_gif_frames(gif_path, step=1, max_frames=10))
    assert len(sampled) == 2

    # Auto-polarity check: inverted bright glyph on gray background (PokerVision style)
    g_dir = tmp_path / "glyphs"
    g_dir.mkdir()
    inv = np.full((30, 22, 3), 120, dtype=np.uint8)
    g_mask = render_rank_glyph("Q", out_shape=(22, 16))
    for ch in range(3):
        inv[4:26, 3:19, ch] = np.clip(120.0 + g_mask * 128.0, 0, 255).astype(np.uint8)
    Image.fromarray(inv).save(str(g_dir / "Q.png"))
    imp_bank, r_cnt, _ = import_glyph_folder(g_dir)
    assert r_cnt == 1 and "Q" in imp_bank.rank_templates
    assert imp_bank.match_rank_score("Q", g_mask) >= 0.95
