"""Zero-configuration bundled starter templates for cards & UI digits.

Generates clean, resolution-independent starter rank, suit, and digit templates
on first launch so the fast deterministic pipeline works immediately before
zero-label live self-calibration replaces them with exact client-pixel templates.

Pure-NumPy safe: uses PIL + system bold sans-serif TTF fonts when available, and
falls back automatically to embedded crisp ASCII bitmaps and procedural geometric
suit masks when PIL or system fonts are absent (e.g. minimal CI environments).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .card_reader import (
    DEFAULT_TEMPLATE_PATH,
    RANK_SHAPE,
    RANKS,
    SUIT_SHAPE,
    SUITS,
    TemplateBank,
    _resize_bilinear,
)
from .digit_reader import (
    DEFAULT_DIGIT_TEMPLATE_PATH,
    DIGIT_CHARS,
    DIGIT_SHAPE,
    DigitTemplateBank,
    normalize_digit_glyph,
)

# Ordered preference of bold sans-serif system fonts across macOS, Linux, Windows.
_CANDIDATE_FONTS: tuple[str, ...] = (
    # macOS
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/SFCompact.ttf",
    # Linux
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
    # Windows
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/calibrib.ttf",
)

# Compact 11x8 embedded ASCII fallback bitmaps (pure NumPy, zero PIL/TTF required).
_ASCII_GLYPHS: dict[str, tuple[str, ...]] = {
    "0": (
        "..####..",
        ".##..##.",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        ".##..##.",
        "..####..",
    ),
    "1": (
        "....##..",
        "...###..",
        "..####..",
        ".##.##..",
        "....##..",
        "....##..",
        "....##..",
        "....##..",
        "....##..",
        "....##..",
        "....##..",
    ),
    "2": (
        ".######.",
        "##....##",
        "......##",
        "......##",
        ".....##.",
        "....##..",
        "...##...",
        "..##....",
        ".##.....",
        "##......",
        "########",
    ),
    "3": (
        ".######.",
        "##....##",
        "......##",
        "......##",
        "..#####.",
        "......##",
        "......##",
        "......##",
        "......##",
        "##....##",
        ".######.",
    ),
    "4": (
        ".....##.",
        "....###.",
        "...####.",
        "..##.##.",
        ".##..##.",
        "##...##.",
        "########",
        ".....##.",
        ".....##.",
        ".....##.",
        ".....##.",
    ),
    "5": (
        "########",
        "##......",
        "##......",
        "#######.",
        "......##",
        "......##",
        "......##",
        "......##",
        "......##",
        "##....##",
        ".######.",
    ),
    "6": (
        "..#####.",
        ".##...##",
        "##......",
        "##......",
        "#######.",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        ".##..##.",
        "..####..",
    ),
    "7": (
        "########",
        "......##",
        ".....##.",
        ".....##.",
        "....##..",
        "....##..",
        "...##...",
        "...##...",
        "..##....",
        "..##....",
        "..##....",
    ),
    "8": (
        ".######.",
        "##....##",
        "##....##",
        "##....##",
        ".######.",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        ".######.",
    ),
    "9": (
        "..####..",
        ".##..##.",
        "##....##",
        "##....##",
        "##....##",
        ".#######",
        "......##",
        "......##",
        ".....##.",
        ".##..##.",
        "..####..",
    ),
    "T": (
        ".#..###.",
        "##.##.##",
        ".#.##.##",
        ".#.##.##",
        ".#.##.##",
        ".#.##.##",
        ".#.##.##",
        ".#.##.##",
        ".#.##.##",
        ".#.##.##",
        ".#..###.",
    ),
    "J": (
        "....####",
        "......##",
        "......##",
        "......##",
        "......##",
        "......##",
        "......##",
        "##....##",
        "##....##",
        ".##..##.",
        "..####..",
    ),
    "Q": (
        "..####..",
        ".##..##.",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        "##.##.##",
        "##..###.",
        ".##.###.",
        "..###.##",
    ),
    "K": (
        "##....##",
        "##...##.",
        "##..##..",
        "##.##...",
        "####....",
        "####....",
        "##.##...",
        "##..##..",
        "##...##.",
        "##....##",
        "##....##",
    ),
    "A": (
        "...##...",
        "..####..",
        "..####..",
        ".##..##.",
        ".##..##.",
        "##....##",
        "########",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
    ),
    "B": (
        "#######.",
        "##....##",
        "##....##",
        "##....##",
        "#######.",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        "#######.",
    ),
    "M": (
        "##....##",
        "###..###",
        "########",
        "##.##.##",
        "##.##.##",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
    ),
    ",": (
        "........",
        "........",
        "........",
        "........",
        "........",
        "........",
        "........",
        "...##...",
        "...##...",
        "..##....",
        ".##.....",
    ),
    ".": (
        "........",
        "........",
        "........",
        "........",
        "........",
        "........",
        "........",
        "........",
        "...##...",
        "...##...",
        "........",
    ),
}


def find_starter_font() -> str | None:
    """Locate a crisp system bold sans-serif TTF/OTF font if installed."""
    for candidate in _CANDIDATE_FONTS:
        if Path(candidate).is_file():
            return candidate
    return None


def _soft_aa_blend(mask: np.ndarray, weight: float = 0.16) -> np.ndarray:
    """Apply subtle 3x3 anti-aliasing smoothing to reduce binary/real-pixel mismatch."""
    if mask.shape[0] < 3 or mask.shape[1] < 3 or weight <= 0.0:
        return mask.astype(np.float32, copy=False)
    p = np.pad(mask.astype(np.float32), 1, mode="edge")
    blur = (
        p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
        + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
        + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
    ) / 9.0
    return np.clip((1.0 - weight) * mask + weight * blur, 0.0, 1.0).astype(np.float32)


def _ascii_bitmap(key: str) -> np.ndarray:
    rows = _ASCII_GLYPHS.get(key)
    if not rows:
        return np.zeros((11, 8), dtype=np.float32)
    mat = np.array([[1.0 if ch == "#" else 0.0 for ch in row] for row in rows], dtype=np.float32)
    ys, xs = np.where(mat > 0.25)
    if ys.size >= 2 and xs.size >= 1:
        mat = mat[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
    return mat


def _render_pil_text_tight(text: str, font_path: str, font_size: int = 48) -> np.ndarray | None:
    """Render `text` using PIL ImageFont and return tightly cropped float32 mask in [0, 1]."""
    try:
        from PIL import Image, ImageDraw, ImageFont

        font = ImageFont.truetype(font_path, size=font_size)
        canvas = Image.new("L", (font_size * max(2, len(text) + 1), font_size * 2), 0)
        draw = ImageDraw.Draw(canvas)
        draw.text((font_size // 3, font_size // 3), text, fill=255, font=font)
        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        ys, xs = np.where(arr >= 0.20)
        if ys.size < 4 or xs.size < 2:
            return None
        return arr[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
    except Exception:
        return None


def _condense_horizontal(mask: np.ndarray, factor: float = 0.80) -> np.ndarray:
    """Condense glyph horizontally (PokerStars card ranks are slightly condensed)."""
    h, w = mask.shape
    new_w = max(2, int(round(w * factor)))
    if new_w == w:
        return mask
    return _resize_bilinear(mask, h, new_w)


def _strip_one_bottom_serif(raw: np.ndarray) -> np.ndarray:
    """Strip bottom horizontal crossbar from rendered '1' so it matches sans-serif poker UI."""
    h, w = raw.shape
    if h < 8 or w < 4:
        return raw
    mid = raw[int(h * 0.35):int(h * 0.78), :]
    mid_cols = np.where((mid >= 0.40).any(axis=0))[0]
    bot = raw[int(h * 0.80):, :]
    bot_cols = np.where((bot >= 0.40).any(axis=0))[0]
    if mid_cols.size >= 2 and bot_cols.size > mid_cols.size * 1.30:
        out = raw.copy()
        left_s, right_s = int(mid_cols[0]), int(mid_cols[-1]) + 1
        out[int(h * 0.78):, :left_s] = 0.0
        out[int(h * 0.78):, right_s:] = 0.0
        ys, xs = np.where(out >= 0.20)
        if ys.size >= 2 and xs.size >= 2:
            return out[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
    return raw


def render_rank_glyph(
    rank: str,
    font_path: str | None = None,
    out_shape: tuple[int, int] = RANK_SHAPE,
    condense_x: float = 0.80,
) -> np.ndarray:
    """Render a canonical starter card-rank glyph mask in `[0, 1]`.

    Renders `'T'` as compact tightly-kerned `'10'`, applies subtle horizontal
    condensation (`~0.80`) and anti-alias blending to match PokerStars card fonts.
    Falls back cleanly to embedded ASCII bitmaps when PIL/TTF fonts are unavailable.
    """
    r = rank.upper()
    if r not in RANKS:
        raise ValueError(f"Unsupported rank: {rank!r}")

    fp = font_path if font_path is not None else find_starter_font()
    raw: np.ndarray | None = None
    if fp:
        if r == "T":
            # Render '1' and '0' tightly kerned like PokerStars "10".
            m1 = _render_pil_text_tight("1", fp, font_size=48)
            m0 = _render_pil_text_tight("0", fp, font_size=48)
            if m1 is not None and m0 is not None:
                m1 = _strip_one_bottom_serif(m1)
                h = max(m1.shape[0], m0.shape[0])
                m1r = _resize_bilinear(m1, h, max(3, int(round(m1.shape[1] * 0.72))))
                m0r = _resize_bilinear(m0, h, max(4, int(round(m0.shape[1] * 0.78))))
                gap = np.zeros((h, 2), dtype=np.float32)
                raw = np.concatenate([m1r, gap, m0r], axis=1)
        else:
            raw = _render_pil_text_tight(r, fp, font_size=48)
            if r == "Q" and raw is not None:
                # Cap excessive Q descender below the baseline (Liberation/Arial)
                # so the oval aligns vertically with condensed card-deck Q glyphs.
                ref_o = _render_pil_text_tight("O", fp, font_size=48)
                if ref_o is not None and raw.shape[0] > int(round(ref_o.shape[0] * 1.10)):
                    raw = raw[:int(round(ref_o.shape[0] * 1.06)), :]
            if raw is not None and condense_x != 1.0:
                raw = _condense_horizontal(raw, condense_x)

    if raw is None:
        raw = _ascii_bitmap(r)

    resized = _resize_bilinear(raw, out_shape[0], out_shape[1])
    return _soft_aa_blend(resized, weight=0.14)


def render_digit_glyph(
    char: str,
    font_path: str | None = None,
    out_shape: tuple[int, int] = DIGIT_SHAPE,
) -> np.ndarray:
    """Render a canonical starter UI digit/unit glyph ('0'-'9', ',', '.', 'B', 'K', 'M').

    Uses the exact same aspect-preserving horizontal zero-padding
    (`normalize_digit_glyph`) as `DigitTemplateBank` and `_segment_bright_glyphs`.
    """
    if char not in DIGIT_CHARS:
        raise ValueError(f"Unsupported digit char: {char!r}")

    fp = font_path if font_path is not None else find_starter_font()
    raw: np.ndarray | None = None
    if fp:
        raw = _render_pil_text_tight(char, fp, font_size=44)
        if char == "1" and raw is not None:
            raw = _strip_one_bottom_serif(raw)
    if raw is None:
        raw = _ascii_bitmap(char)

    padded = normalize_digit_glyph(raw, out_shape)
    return _soft_aa_blend(padded, weight=0.12)


def render_suit_glyph(
    suit: str,
    out_shape: tuple[int, int] = SUIT_SHAPE,
) -> np.ndarray:
    """Generate a crisp pure-NumPy procedural geometric suit mask for 2-color decks."""
    s = suit.lower()
    if s not in SUITS:
        raise ValueError(f"Unsupported suit: {suit!r}")

    # Render at 4x supersampling on a 64x64 grid, then crop tight & downsample.
    n = 64
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    x = (xx - (n - 1) / 2.0) / (n / 2.0)  # [-1, 1]
    y = (yy - (n - 1) / 2.0) / (n / 2.0)  # [-1, 1], -1=top, +1=bottom
    mask = np.zeros((n, n), dtype=np.float32)

    if s == "d":
        # Classic slightly concave-sided diamond rhombus
        mask = ((np.abs(x) / 0.78 + np.abs(y) / 0.92) <= 1.0).astype(np.float32)
    elif s == "h":
        # Two upper circular lobes + smooth lower triangle point
        lobe_l = ((x + 0.36) ** 2 + (y + 0.28) ** 2) <= 0.40 ** 2
        lobe_r = ((x - 0.36) ** 2 + (y + 0.28) ** 2) <= 0.40 ** 2
        lower = (y >= -0.22) & (y <= 0.90) & (np.abs(x) <= (0.90 - y) * 0.72)
        mask = (lobe_l | lobe_r | lower).astype(np.float32)
    elif s == "s":
        # Inverted heart (upper point + twin lower lobes) + flared stem
        upper = (y >= -0.92) & (y <= 0.16) & (np.abs(x) <= (y + 0.92) * 0.72)
        lobe_l = ((x + 0.35) ** 2 + (y - 0.18) ** 2) <= 0.38 ** 2
        lobe_r = ((x - 0.35) ** 2 + (y - 0.18) ** 2) <= 0.38 ** 2
        stem = (y >= 0.20) & (y <= 0.92) & (np.abs(x) <= 0.14 + max(0.0, 1.0) * np.maximum(0.0, y - 0.45) * 0.45)
        mask = (upper | lobe_l | lobe_r | stem).astype(np.float32)
    elif s == "c":
        # Three clover circles (top, left, right) + center fill + stem
        c_top = (x ** 2 + (y + 0.40) ** 2) <= 0.36 ** 2
        c_left = ((x + 0.42) ** 2 + (y - 0.10) ** 2) <= 0.35 ** 2
        c_right = ((x - 0.42) ** 2 + (y - 0.10) ** 2) <= 0.35 ** 2
        center = (x ** 2 + (y + 0.02) ** 2) <= 0.24 ** 2
        stem = (y >= 0.18) & (y <= 0.92) & (np.abs(x) <= 0.13 + np.maximum(0.0, y - 0.48) * 0.45)
        mask = (c_top | c_left | c_right | center | stem).astype(np.float32)

    ys, xs = np.where(mask > 0.5)
    if ys.size >= 4 and xs.size >= 4:
        mask = mask[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
    resized = _resize_bilinear(mask, out_shape[0], out_shape[1])
    return _soft_aa_blend(resized, weight=0.10)


def build_starter_card_bank(font_path: str | None = None) -> TemplateBank:
    """Build a complete 13-rank + 4-suit starter TemplateBank (`source='starter'`, `count=0`)."""
    fp = font_path if font_path is not None else find_starter_font()
    bank = TemplateBank()
    for r in RANKS:
        bank.set_rank_template(r, render_rank_glyph(r, font_path=fp), source="starter", count=0)
    for s in SUITS:
        bank.set_suit_template(s, render_suit_glyph(s), source="starter", count=0)
    return bank


def build_starter_digit_bank(font_path: str | None = None) -> DigitTemplateBank:
    """Build a complete starter DigitTemplateBank covering `'0'-'9', ',', '.', 'B', 'K', 'M'`."""
    fp = font_path if font_path is not None else find_starter_font()
    bank = DigitTemplateBank()
    for ch in DIGIT_CHARS:
        bank.set_template(ch, render_digit_glyph(ch, font_path=fp), source="starter", count=0)
    return bank


def load_or_build_card_bank(
    path: Path = DEFAULT_TEMPLATE_PATH,
    font_path: str | None = None,
) -> TemplateBank:
    """Load saved card templates from `path`, filling any missing ranks/suits from starters."""
    bank = TemplateBank.load(path)
    if bank is None:
        return build_starter_card_bank(font_path=font_path)

    fp: str | None = None
    missing_ranks = [r for r in RANKS if r not in bank.rank_templates]
    if missing_ranks:
        fp = font_path if font_path is not None else find_starter_font()
        for r in missing_ranks:
            bank.set_rank_template(r, render_rank_glyph(r, font_path=fp), source="starter", count=0)

    for s in SUITS:
        if s not in bank.suit_templates:
            bank.set_suit_template(s, render_suit_glyph(s), source="starter", count=0)
    return bank


def load_or_build_digit_bank(
    path: Path = DEFAULT_DIGIT_TEMPLATE_PATH,
    font_path: str | None = None,
) -> DigitTemplateBank:
    """Load saved digit templates from `path`, filling any missing glyphs from starters."""
    bank = DigitTemplateBank.load(path)
    if bank is None:
        return build_starter_digit_bank(font_path=font_path)

    missing = [ch for ch in DIGIT_CHARS if ch not in bank.templates]
    if missing:
        fp = font_path if font_path is not None else find_starter_font()
        for ch in missing:
            bank.set_template(ch, render_digit_glyph(ch, font_path=fp), source="starter", count=0)
    return bank
