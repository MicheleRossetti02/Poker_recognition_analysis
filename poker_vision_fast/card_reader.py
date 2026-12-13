"""Deterministic sub-millisecond card reader (Rank NCC + 4-color / 2-color Suit).

Zero PyTorch / YOLO overhead: runs in pure NumPy in ~0.3–1.0 ms for all 7
table slots (2 hero + 5 board) and enforces a strict margin confidence gate so
uncertain/animated frames are never misread as wrong cards.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
SUITS = ("s", "h", "d", "c")
RANK_SHAPE = (22, 16)  # (H, W) canonical normalized glyph mask
SUIT_SHAPE = (16, 16)  # (H, W) canonical suit icon mask
DEFAULT_RANK_SUB = (0.01, 0.03, 0.39, 0.50)
DEFAULT_SUIT_SUB = (0.01, 0.49, 0.38, 0.46)
MAX_SAMPLE_COUNT = 25
DEFAULT_TEMPLATE_PATH = Path.home() / ".poker_fast_templates.npz"


@dataclass(frozen=True)
class CardRead:
    """Result of reading one card slot."""

    card: str | None          # e.g. "As", "Tc", or None if empty/uncertain
    present: bool             # True if a white card face is detected in slot
    valid: bool               # True if confidence + margin pass strict gate
    rank: str | None = None
    suit: str | None = None
    rank_score: float = 0.0   # NCC similarity in [-1, 1]
    rank_margin: float = 0.0  # best_score - second_best_score
    suit_conf: float = 0.0    # suit classification confidence in [0, 1]
    confidence: float = 0.0   # combined conservative confidence in [0, 1]
    reason: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "card": self.card,
            "present": self.present,
            "valid": self.valid,
            "rank": self.rank,
            "suit": self.suit,
            "rank_score": round(self.rank_score, 4),
            "rank_margin": round(self.rank_margin, 4),
            "suit_conf": round(self.suit_conf, 4),
            "confidence": round(self.confidence, 4),
            "reason": self.reason,
        }


def _to_rgb(img: np.ndarray, bgr: bool = False) -> np.ndarray:
    if img.ndim == 2:
        return np.stack([img, img, img], axis=-1)
    if img.shape[2] == 4:
        img = img[:, :, :3]
    if bgr:
        return img[:, :, ::-1]
    return img


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return (
        0.299 * rgb[:, :, 0].astype(np.float32)
        + 0.587 * rgb[:, :, 1].astype(np.float32)
        + 0.114 * rgb[:, :, 2].astype(np.float32)
    )


def _resize_bilinear(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Pure-NumPy bilinear resize for small 2D float32 arrays (~0.02 ms)."""
    in_h, in_w = arr.shape
    if in_h == out_h and in_w == out_w:
        return arr.astype(np.float32, copy=False)
    if in_h <= 1 or in_w <= 1:
        return np.full((out_h, out_w), float(arr.mean()) if arr.size else 0.0, dtype=np.float32)

    ys = np.linspace(0.0, in_h - 1.0, out_h, dtype=np.float32)
    xs = np.linspace(0.0, in_w - 1.0, out_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]

    top = arr[y0[:, None], x0[None, :]] * (1.0 - wx) + arr[y0[:, None], x1[None, :]] * wx
    bot = arr[y1[:, None], x0[None, :]] * (1.0 - wx) + arr[y1[:, None], x1[None, :]] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def _subcrop(img: np.ndarray, rel: tuple[float, float, float, float]) -> np.ndarray:
    h, w = img.shape[:2]
    rx, ry, rw, rh = rel
    x1 = max(0, min(w - 1, int(round(rx * w))))
    y1 = max(0, min(h - 1, int(round(ry * h))))
    x2 = max(x1 + 1, min(w, int(round((rx + rw) * w))))
    y2 = max(y1 + 1, min(h, int(round((ry + rh) * h))))
    return img[y1:y2, x1:x2]


def _normalize_vector(mat: np.ndarray) -> np.ndarray:
    v = mat.astype(np.float32).ravel()
    v = v - float(v.mean())
    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        return np.zeros_like(v)
    return v / norm


def trim_card_slot_to_face(
    slot_rgb: np.ndarray,
    max_trim_frac: float = 0.32,
    white_thresh: int = 195,
    edge_white_frac: float = 0.35,
) -> np.ndarray:
    """Snap a card slot crop inward onto the white card paper (<0.04 ms/card).

    Scans inward up to `max_trim_frac` (default 32%) on all 4 sides, stripping
    dark felt margins, card shadows, and bottom nameplate borders so relative
    `rank_sub` and `suit_sub` coordinates stay locked to the actual card face.
    """
    if slot_rgb.ndim < 2 or slot_rgb.size == 0:
        return slot_rgb
    h, w = slot_rgb.shape[:2]
    if h < 14 or w < 14:
        return slot_rgb

    max_y = max(1, int(round(h * max_trim_frac)))
    max_x = max(1, int(round(w * max_trim_frac)))
    bot_right_frac = min(edge_white_frac, 0.12)

    if slot_rgb.ndim == 3:
        white = (
            (slot_rgb[:, :, 0] >= white_thresh)
            & (slot_rgb[:, :, 1] >= white_thresh)
            & (slot_rgb[:, :, 2] >= white_thresh)
        )
    else:
        white = slot_rgb >= white_thresh

    row_cnt = white.sum(axis=1)
    col_cnt = white.sum(axis=0)

    top_thr = edge_white_frac * w
    top = 0
    while top < max_y and row_cnt[top] < top_thr:
        top += 1

    bot_thr = bot_right_frac * w
    bot = h
    while (h - bot) < max_y and row_cnt[bot - 1] < bot_thr:
        bot -= 1

    left_thr = edge_white_frac * h
    left = 0
    while left < max_x and col_cnt[left] < left_thr:
        left += 1

    right_thr = bot_right_frac * h
    right = w
    while (w - right) < max_x and col_cnt[right - 1] < right_thr:
        right -= 1

    if (bot - top) < 12 or (right - left) < 12:
        return slot_rgb
    if top == 0 and bot == h and left == 0 and right == w:
        return slot_rgb
    return slot_rgb[top:bot, left:right]


def card_index_region(face_rgb: np.ndarray, height_to_width: float = 0.88) -> np.ndarray:
    """Anchor vertical corner-index coordinates to card width (Hero vs Board invariant).

    Hero cards are clipped at the bottom by the player nameplate (`h ~ 0.85 * w`)
    while Board cards are full-height (`h ~ 1.40 * w`), yet the top-left rank+suit
    corner always occupies the same physical fraction of card width `w`. Capping
    the vertical reference slice to `min(h, round(w * height_to_width))` guarantees
    identical `rank_sub` and `suit_sub` framing on both Hero and Board cards.
    """
    if face_rgb.ndim < 2 or face_rgb.size == 0:
        return face_rgb
    h, w = face_rgb.shape[:2]
    h_eff = min(h, max(16, int(round(w * height_to_width))))
    return face_rgb[:h_eff, :]


def _connected_components_8(binary: np.ndarray) -> list[tuple[int, int, int, int, int, list[tuple[int, int]]]]:
    """Pure-NumPy/Python 8-connected components on tiny glyph crops (~0.03 ms).

    Returns a list of `(area, x1, y1, x2, y2, pixels)` tuples where `x2`, `y2`
    are exclusive bounds.
    """
    h, w = binary.shape
    ys, xs = np.where(binary)
    if ys.size == 0:
        return []

    visited = np.zeros((h, w), dtype=np.bool_)
    comps: list[tuple[int, int, int, int, int, list[tuple[int, int]]]] = []
    # Use Python bool grid for ultra-fast scalar lookup on tiny ~20x25 crops.
    grid = binary.tolist()
    vis = visited.tolist()

    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if vis[sy][sx]:
            continue
        vis[sy][sx] = True
        queue = [(sy, sx)]
        pixels: list[tuple[int, int]] = []
        min_x = max_x = sx
        min_y = max_y = sy
        q_idx = 0
        while q_idx < len(queue):
            cy, cx = queue[q_idx]
            q_idx += 1
            pixels.append((cy, cx))
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            y_lo = cy - 1 if cy > 0 else 0
            y_hi = cy + 1 if cy + 1 < h else h - 1
            x_lo = cx - 1 if cx > 0 else 0
            x_hi = cx + 1 if cx + 1 < w else w - 1
            for ny in range(y_lo, y_hi + 1):
                row_g = grid[ny]
                row_v = vis[ny]
                for nx in range(x_lo, x_hi + 1):
                    if row_g[nx] and not row_v[nx]:
                        row_v[nx] = True
                        queue.append((ny, nx))
        comps.append((len(pixels), min_x, min_y, max_x + 1, max_y + 1, pixels))
    return comps


def extract_glyph_mask(
    rgb_crop: np.ndarray,
    out_shape: tuple[int, int] = RANK_SHAPE,
) -> tuple[np.ndarray | None, float]:
    """Extract tight, normalized ink glyph mask (1=ink, 0=white background).

    Filters out border-connected dark components (`x1 == 0`, `y1 == 0`, or
    `x2 == w`) so rounded card corners, dark felt borders, and adjacent pip /
    face-card artwork never bleed into the glyph. Keeps the largest clean
    interior component plus any same-row horizontal partner (for PokerStars
    `"10"`).

    Returns `(mask_2d, ink_ratio)`. Returns `(None, 0.0)` if no clean glyph is found.
    """
    if rgb_crop.size == 0 or rgb_crop.shape[0] < 4 or rgb_crop.shape[1] < 4:
        return None, 0.0
    h, w = rgb_crop.shape[:2]
    # Color-invariant ink channel: min(R, G, B) stays ~255 on white card paper
    # while dropping near 0 on black spades, red hearts, green clubs, AND blue diamonds.
    if rgb_crop.ndim == 3 and rgb_crop.shape[2] >= 3:
        val = rgb_crop[:, :, :3].min(axis=2).astype(np.float32)
    else:
        val = rgb_crop.astype(np.float32)
    bg = float(np.percentile(val, 90))
    if bg < 145.0:
        return None, 0.0

    # Soft ink strength in [0, 1] relative to local white card paper.
    ink = np.clip((bg - val) / max(bg - 45.0, 40.0), 0.0, 1.0)
    binary = ink >= 0.30
    if int(binary.sum()) < 4:
        return None, 0.0

    comps = _connected_components_8(binary)
    if not comps:
        return None, 0.0

    # 1. Strictly interior components (not touching left, top, or right edges).
    strict_interior = [
        c for c in comps
        if c[0] >= 4 and c[1] > 0 and c[2] > 0 and c[3] < w
    ]

    # 2. Valid left-grazing glyph fallback: tight rank_sub (0.06) can graze x1==0
    #    on wide/bold PokerStars ranks (e.g. Q, 6) while still clearly having white
    #    margin above (y1 > 0) and not touching the right border (x2 < w). Thin
    #    card-edge lines (width <= 3) and rounded corners (y1 == 0) are still rejected.
    left_grazing = [
        c for c in comps
        if c[0] >= 8 and c[1] == 0 and c[2] > 0 and c[3] < w and (c[3] - c[1]) >= 4
    ]

    if strict_interior:
        best_strict = max(strict_interior, key=lambda c: c[0])
        if left_grazing:
            best_left = max(left_grazing, key=lambda c: c[0])
            # Only prefer a left-grazing glyph if the interior component is tiny noise
            # (e.g. a stray speck) compared to the full glyph.
            if best_strict[0] < max(10, int(0.35 * best_left[0])):
                candidates = strict_interior + left_grazing
            else:
                candidates = strict_interior
        else:
            candidates = strict_interior
    elif left_grazing:
        candidates = left_grazing
    else:
        return None, 0.0

    candidates.sort(key=lambda c: c[0], reverse=True)
    primary = candidates[0]
    kept = [primary]

    # Check for a same-row horizontal partner (PokerStars "10": "1" + "0").
    p_area, px1, py1, px2, py2, _ = primary
    p_h = py2 - py1
    p_w = px2 - px1
    for cand in candidates[1:]:
        c_area, cx1, cy1, cx2, cy2, _ = cand
        c_h = cy2 - cy1
        c_w = cx2 - cx1
        if c_area < max(5, int(0.22 * p_area)):
            continue
        # Must sit on the same horizontal row with strong vertical overlap.
        overlap_y = min(py2, cy2) - max(py1, cy1)
        min_h = max(1, min(p_h, c_h))
        max_h = max(p_h, c_h)
        if overlap_y / min_h < 0.55 or (min_h / max_h) < 0.55:
            continue
        # Must be horizontally adjacent (small gap, non-overlapping or slightly touching).
        gap_x = max(cx1 - px2, px1 - cx2)
        max_gap = max(4, int(round(0.50 * max(p_w, c_w))))
        if gap_x <= max_gap and cx2 < w:
            kept.append(cand)
            break

    # Build clean pixel mask containing only the kept component(s) so stray
    # border/pip pixels inside the bounding box are completely excluded.
    y1 = min(c[2] for c in kept)
    y2 = max(c[4] for c in kept)
    x1 = min(c[1] for c in kept)
    x2 = max(c[3] for c in kept)
    if (y2 - y1) < 3 or (x2 - x1) < 2:
        return None, 0.0

    keep_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.bool_)
    for _, _, _, _, _, pixels in kept:
        for py, px in pixels:
            keep_mask[py - y1, px - x1] = True

    # Dilate keep_mask by 1px inside the tight bbox so soft anti-aliased edges
    # around the stroke are preserved while unrelated distant blobs stay zeroed.
    dilated = keep_mask.copy()
    if dilated.shape[0] > 1:
        dilated[1:, :] |= keep_mask[:-1, :]
        dilated[:-1, :] |= keep_mask[1:, :]
    if dilated.shape[1] > 1:
        dilated[:, 1:] |= keep_mask[:, :-1]
        dilated[:, :-1] |= keep_mask[:, 1:]

    tight = np.where(dilated, ink[y1:y2, x1:x2], 0.0)
    mask = _resize_bilinear(tight, out_shape[0], out_shape[1])
    ink_ratio = float(keep_mask.sum()) / float(max(1, h * w))
    return mask, ink_ratio


def classify_suit_4color(suit_rgb: np.ndarray) -> tuple[str | None, float]:
    """Classify card suit from ink RGB color under a 4-color deck.

    PokerStars 4-color convention:
      - Spades   (s): Black / dark charcoal
      - Hearts   (h): Red
      - Diamonds (d): Blue
      - Clubs    (c): Green
    """
    if suit_rgb.size == 0:
        return None, 0.0
    rgb = suit_rgb.astype(np.float32)
    lum = _luminance(suit_rgb)
    bg = float(np.percentile(lum, 92))
    # Select ink pixels (clearly darker than card white paper).
    ink_mask = lum < min(bg - 35.0, 195.0)
    if int(ink_mask.sum()) < 4:
        return None, 0.0

    r = rgb[:, :, 0][ink_mask]
    g = rgb[:, :, 1][ink_mask]
    b = rgb[:, :, 2][ink_mask]

    # Use upper-chroma pixels if colored so anti-aliased gray edges don't dilute hue.
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    colored = chroma >= 38.0
    colored_frac = float(colored.mean())

    if colored_frac >= 0.30:
        rc = float(np.median(r[colored]))
        gc = float(np.median(g[colored]))
        bc = float(np.median(b[colored]))
        scores = {
            "h": rc - max(gc, bc),
            "d": bc - max(rc, gc),
            "c": gc - max(rc, bc),
        }
        best_suit, best_val = max(scores.items(), key=lambda kv: kv[1])
        if best_val >= 25.0:
            conf = min(0.999, 0.88 + min(best_val, 120.0) / 1000.0)
            return best_suit, round(conf, 4)
        return None, 0.0

    # Low chroma across all ink pixels -> black ink -> spades.
    med_lum = float(np.median(lum[ink_mask]))
    med_chroma = float(np.median(chroma))
    if med_lum < 145.0 and med_chroma < 32.0:
        conf = min(0.995, 0.90 + (32.0 - med_chroma) / 350.0)
        return "s", round(conf, 4)
    return None, 0.0


def classify_suit_color_family(suit_rgb: np.ndarray) -> tuple[str | None, float]:
    """Classify 2-color deck suit into 'red' (h/d) or 'black' (s/c)."""
    if suit_rgb.size == 0:
        return None, 0.0
    rgb = suit_rgb.astype(np.float32)
    lum = _luminance(suit_rgb)
    bg = float(np.percentile(lum, 92))
    ink_mask = lum < min(bg - 35.0, 195.0)
    if int(ink_mask.sum()) < 4:
        return None, 0.0
    r = rgb[:, :, 0][ink_mask]
    g = rgb[:, :, 1][ink_mask]
    b = rgb[:, :, 2][ink_mask]
    redness = float(np.median(r - np.maximum(g, b)))
    if redness >= 30.0:
        return "red", min(0.995, 0.88 + min(redness, 120.0) / 1000.0)
    if redness <= 15.0 and float(np.median(lum[ink_mask])) < 145.0:
        return "black", 0.95
    return None, 0.0


class TemplateBank:
    """Stores normalized rank & suit glyph templates with provenance tracking."""

    def __init__(
        self,
        rank_templates: Mapping[str, np.ndarray] | None = None,
        suit_templates: Mapping[str, np.ndarray] | None = None,
        rank_sources: Mapping[str, str] | None = None,
        rank_counts: Mapping[str, int] | None = None,
    ):
        self.rank_templates: dict[str, np.ndarray] = {}
        self.suit_templates: dict[str, np.ndarray] = {}
        self._rank_sources: dict[str, str] = {}
        self._rank_counts: dict[str, int] = {}
        self._suit_sources: dict[str, str] = {}
        self._suit_counts: dict[str, int] = {}
        self._rank_keys: list[str] = []
        self._rank_vectors: dict[str, np.ndarray] = {}
        self._rank_matrix: np.ndarray = np.zeros((0, RANK_SHAPE[0] * RANK_SHAPE[1]), dtype=np.float32)
        self._suit_vectors: dict[str, np.ndarray] = {}

        if rank_templates:
            for k, v in rank_templates.items():
                rk = k.upper()
                src = (rank_sources or {}).get(rk, "calibrated")
                cnt = (rank_counts or {}).get(rk, 0 if src == "starter" else 1)
                self.set_rank_template(rk, v, source=src, count=cnt)
        if suit_templates:
            for k, v in suit_templates.items():
                self.set_suit_template(k, v)

    def _rebuild_rank_matrix(self) -> None:
        self._rank_keys = [r for r in RANKS if r in self.rank_templates]
        self._rank_vectors = {}
        if not self._rank_keys:
            self._rank_matrix = np.zeros((0, RANK_SHAPE[0] * RANK_SHAPE[1]), dtype=np.float32)
            return
        rows = []
        for r in self._rank_keys:
            vec = _normalize_vector(self.rank_templates[r])
            self._rank_vectors[r] = vec
            rows.append(vec)
        self._rank_matrix = np.stack(rows, axis=0)

    def rank_source(self, rank: str) -> str:
        """Return template provenance ('starter', 'pretrained', 'calibrated', or '')."""
        return self._rank_sources.get(rank.upper(), "")

    def rank_count(self, rank: str) -> int:
        """Return number of real samples averaged into this rank template (0 for starter/pretrained)."""
        return int(self._rank_counts.get(rank.upper(), 0))

    @property
    def calibrated_rank_count(self) -> int:
        """Number of ranks calibrated from real local client pixels."""
        return sum(
            1
            for r in RANKS
            if r in self.rank_templates
            and self._rank_sources.get(r) == "calibrated"
            and self._rank_counts.get(r, 0) > 0
        )

    @property
    def pretrained_rank_count(self) -> int:
        """Number of ranks loaded from bundled real-deck pretrained profiles."""
        return sum(
            1
            for r in RANKS
            if r in self.rank_templates and self._rank_sources.get(r) == "pretrained"
        )

    @property
    def starter_rank_count(self) -> int:
        """Number of ranks currently using synthetic starter templates."""
        return sum(
            1
            for r in RANKS
            if r in self.rank_templates and self._rank_sources.get(r) == "starter"
        )

    def set_rank_template(
        self,
        rank: str,
        mask: np.ndarray,
        source: str = "calibrated",
        count: int | None = None,
    ) -> None:
        r = rank.upper()
        if r not in RANKS:
            raise ValueError(f"Invalid rank: {rank}")
        if source in ("starter", "pretrained"):
            src = source
        else:
            src = "calibrated"
        if count is None:
            cnt = 0 if src in ("starter", "pretrained") else 1
        elif src in ("starter", "pretrained"):
            cnt = 0
        else:
            cnt = max(1, min(MAX_SAMPLE_COUNT, int(count)))

        resized = _resize_bilinear(mask.astype(np.float32), RANK_SHAPE[0], RANK_SHAPE[1])
        self.rank_templates[r] = resized
        self._rank_sources[r] = src
        self._rank_counts[r] = cnt
        self._rebuild_rank_matrix()

    def add_rank_mask(self, rank: str, mask: np.ndarray) -> bool:
        """Update rank template from an already-extracted normalized glyph mask.

        If the current template is a starter or pretrained baseline (`count == 0`),
        replaces it cleanly (`source='calibrated'`, `count=1`) with the exact local
        client pixels instead of blending them together.
        """
        r = rank.upper()
        if r not in RANKS:
            return False
        resized = _resize_bilinear(mask.astype(np.float32), RANK_SHAPE[0], RANK_SHAPE[1])
        if float(np.linalg.norm(resized)) < 1e-6:
            return False

        n = self._rank_counts.get(r, 0)
        src = self._rank_sources.get(r, "")
        if src in ("starter", "pretrained") or n <= 0 or r not in self.rank_templates:
            self.rank_templates[r] = resized
            self._rank_sources[r] = "calibrated"
            self._rank_counts[r] = 1
        else:
            eff_n = min(n, MAX_SAMPLE_COUNT - 1)
            self.rank_templates[r] = (self.rank_templates[r] * eff_n + resized) / (eff_n + 1)
            self._rank_sources[r] = "calibrated"
            self._rank_counts[r] = min(MAX_SAMPLE_COUNT, n + 1)
        self._rebuild_rank_matrix()
        return True

    def add_rank_sample(self, rank: str, rank_rgb_crop: np.ndarray) -> bool:
        """Extract glyph from a real PokerStars crop and update/replace template."""
        mask, _ = extract_glyph_mask(rank_rgb_crop, RANK_SHAPE)
        if mask is None:
            return False
        return self.add_rank_mask(rank, mask)

    def set_suit_template(
        self,
        suit: str,
        mask: np.ndarray,
        source: str = "calibrated",
        count: int | None = None,
    ) -> None:
        s = suit.lower()
        if s not in SUITS:
            raise ValueError(f"Invalid suit: {suit}")
        src = source if source in ("starter", "pretrained") else "calibrated"
        cnt = 0 if src in ("starter", "pretrained") else max(1, min(MAX_SAMPLE_COUNT, int(count or 1)))
        resized = _resize_bilinear(mask.astype(np.float32), SUIT_SHAPE[0], SUIT_SHAPE[1])
        self.suit_templates[s] = resized
        self._suit_sources[s] = src
        self._suit_counts[s] = cnt
        self._suit_vectors[s] = _normalize_vector(resized)

    def add_suit_mask(self, suit: str, mask: np.ndarray) -> bool:
        s = suit.lower()
        if s not in SUITS:
            return False
        resized = _resize_bilinear(mask.astype(np.float32), SUIT_SHAPE[0], SUIT_SHAPE[1])
        if float(np.linalg.norm(resized)) < 1e-6:
            return False
        n = self._suit_counts.get(s, 0)
        src = self._suit_sources.get(s, "")
        if src in ("starter", "pretrained") or n <= 0 or s not in self.suit_templates:
            self.suit_templates[s] = resized
            self._suit_sources[s] = "calibrated"
            self._suit_counts[s] = 1
        else:
            eff_n = min(n, MAX_SAMPLE_COUNT - 1)
            self.suit_templates[s] = (self.suit_templates[s] * eff_n + resized) / (eff_n + 1)
            self._suit_sources[s] = "calibrated"
            self._suit_counts[s] = min(MAX_SAMPLE_COUNT, n + 1)
        self._suit_vectors[s] = _normalize_vector(self.suit_templates[s])
        return True

    def add_suit_sample(self, suit: str, suit_rgb_crop: np.ndarray) -> bool:
        mask, _ = extract_glyph_mask(suit_rgb_crop, SUIT_SHAPE)
        if mask is None:
            return False
        return self.add_suit_mask(suit, mask)

    def match_rank_score(self, rank: str, mask: np.ndarray) -> float:
        """Compute direct NCC similarity of `mask` against a single stored rank."""
        tvec = self._rank_vectors.get(rank.upper())
        if tvec is None:
            return 0.0
        vec = _normalize_vector(mask)
        if not np.any(vec):
            return 0.0
        return float(np.dot(tvec, vec))

    def match_rank(self, mask: np.ndarray) -> tuple[str | None, float, float]:
        """Match a normalized rank mask against all templates in one dot product."""
        if self._rank_matrix.shape[0] == 0:
            return None, 0.0, 0.0
        vec = _normalize_vector(mask)
        if not np.any(vec):
            return None, 0.0, 0.0
        scores = self._rank_matrix @ vec
        order = np.argsort(scores)[::-1]
        best_idx = int(order[0])
        best_score = float(scores[best_idx])
        second_score = float(scores[int(order[1])]) if len(order) > 1 else -1.0
        return self._rank_keys[best_idx], best_score, best_score - second_score

    def match_suit(
        self,
        mask: np.ndarray,
        candidates: tuple[str, ...] = SUITS,
    ) -> tuple[str | None, float, float]:
        vec = _normalize_vector(mask)
        if not np.any(vec):
            return None, 0.0, 0.0
        scored = []
        for s in candidates:
            tvec = self._suit_vectors.get(s)
            if tvec is not None:
                scored.append((float(np.dot(tvec, vec)), s))
        if not scored:
            return None, 0.0, 0.0
        scored.sort(reverse=True)
        best_score, best_suit = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else -1.0
        return best_suit, best_score, best_score - second_score

    def save(self, path: Path = DEFAULT_TEMPLATE_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {}
        for r, m in self.rank_templates.items():
            payload[f"rank_{r}"] = m.astype(np.float32)
            payload[f"src_rank_{r}"] = np.array(self._rank_sources.get(r, "calibrated"))
            payload[f"cnt_rank_{r}"] = np.int32(self._rank_counts.get(r, 1))
        for s, m in self.suit_templates.items():
            payload[f"suit_{s}"] = m.astype(np.float32)
            payload[f"src_suit_{s}"] = np.array(self._suit_sources.get(s, "calibrated"))
            payload[f"cnt_suit_{s}"] = np.int32(self._suit_counts.get(s, 1))
        np.savez_compressed(str(path), **payload)
        return path

    @classmethod
    def load(cls, path: Path = DEFAULT_TEMPLATE_PATH) -> "TemplateBank | None":
        path = Path(path)
        if not path.exists():
            return None
        try:
            with np.load(str(path), allow_pickle=False) as data:
                ranks: dict[str, np.ndarray] = {}
                suits: dict[str, np.ndarray] = {}
                rank_sources: dict[str, str] = {}
                rank_counts: dict[str, int] = {}
                suit_sources: dict[str, str] = {}
                suit_counts: dict[str, int] = {}
                for key in data.files:
                    if key.startswith("rank_"):
                        ranks[key[5:]] = np.array(data[key], dtype=np.float32)
                    elif key.startswith("src_rank_"):
                        rank_sources[key[9:]] = str(data[key].item())
                    elif key.startswith("cnt_rank_"):
                        rank_counts[key[9:]] = int(data[key].item())
                    elif key.startswith("suit_"):
                        suits[key[5:]] = np.array(data[key], dtype=np.float32)
                    elif key.startswith("src_suit_"):
                        suit_sources[key[9:]] = str(data[key].item())
                    elif key.startswith("cnt_suit_"):
                        suit_counts[key[9:]] = int(data[key].item())
            bank = cls(
                rank_templates=ranks,
                rank_sources=rank_sources,
                rank_counts=rank_counts,
            )
            for s, mat in suits.items():
                src = suit_sources.get(s, "calibrated")
                cnt = suit_counts.get(s, 0 if src == "starter" else 1)
                bank.set_suit_template(s, mat, source=src, count=cnt)
            return bank
        except Exception:
            return None


class DeterministicCardReader:
    """Reads hero/board card slots with strict presence + NCC + margin gating."""

    def __init__(
        self,
        bank: TemplateBank,
        four_color_deck: bool = True,
        min_white_ratio: float = 0.28,
        min_rank_score: float = 0.78,
        min_rank_margin: float = 0.06,
        min_suit_conf: float = 0.75,
        rank_sub: tuple[float, float, float, float] = DEFAULT_RANK_SUB,
        suit_sub: tuple[float, float, float, float] = DEFAULT_SUIT_SUB,
    ):
        self.bank = bank
        self.four_color_deck = bool(four_color_deck)
        self.min_white_ratio = float(min_white_ratio)
        self.min_rank_score = float(min_rank_score)
        self.min_rank_margin = float(min_rank_margin)
        self.min_suit_conf = float(min_suit_conf)
        self.rank_sub = rank_sub
        self.suit_sub = suit_sub

    def is_card_present(self, card_rgb: np.ndarray) -> bool:
        if card_rgb.size == 0 or card_rgb.shape[0] < 10 or card_rgb.shape[1] < 10:
            return False
        white = (
            (card_rgb[:, :, 0] >= 200)
            & (card_rgb[:, :, 1] >= 200)
            & (card_rgb[:, :, 2] >= 200)
        )
        return float(white.mean()) >= self.min_white_ratio

    def extract_clean_card_features(
        self,
        slot_img: np.ndarray,
        bgr: bool = False,
    ) -> dict[str, object]:
        """Extract trimmed face, quality metrics, glyph mask, and suit info for calibration."""
        rgb = _to_rgb(slot_img, bgr=bgr)
        if rgb.size == 0 or rgb.shape[0] < 10 or rgb.shape[1] < 10:
            return {
                "present": False,
                "white_ratio": 0.0,
                "bg_lum": 0.0,
                "face": rgb,
                "rank_mask": None,
                "rank_ink_ratio": 0.0,
                "suit_mask": None,
                "suit": None,
                "suit_conf": 0.0,
            }

        white_slot = (
            (rgb[:, :, 0] >= 200)
            & (rgb[:, :, 1] >= 200)
            & (rgb[:, :, 2] >= 200)
        )
        slot_white_ratio = float(white_slot.mean())
        if slot_white_ratio < self.min_white_ratio:
            return {
                "present": False,
                "white_ratio": slot_white_ratio,
                "bg_lum": float(np.percentile(_luminance(rgb), 90)),
                "face": rgb,
                "rank_mask": None,
                "rank_ink_ratio": 0.0,
                "suit_mask": None,
                "suit": None,
                "suit_conf": 0.0,
            }

        face = trim_card_slot_to_face(rgb)
        index_box = card_index_region(face)
        white_face = (
            (face[:, :, 0] >= 200)
            & (face[:, :, 1] >= 200)
            & (face[:, :, 2] >= 200)
        )
        face_white_ratio = float(white_face.mean())
        rank_crop = _subcrop(index_box, self.rank_sub)
        suit_crop = _subcrop(index_box, self.suit_sub)
        bg_lum = float(np.percentile(_luminance(rank_crop), 90)) if rank_crop.size else 0.0
        rank_mask, rank_ink_ratio = extract_glyph_mask(rank_crop, RANK_SHAPE)
        suit_mask, _ = extract_glyph_mask(suit_crop, SUIT_SHAPE)

        if self.four_color_deck:
            suit, suit_conf = classify_suit_4color(suit_crop)
        else:
            family, fam_conf = classify_suit_color_family(suit_crop)
            if family is None:
                suit, suit_conf = None, 0.0
            else:
                candidates = ("h", "d") if family == "red" else ("s", "c")
                if suit_mask is not None and all(c in self.bank.suit_templates for c in candidates):
                    suit, s_score, s_margin = self.bank.match_suit(suit_mask, candidates)
                    suit_conf = min(fam_conf, max(0.0, s_score)) if s_margin >= 0.05 else 0.0
                else:
                    suit, suit_conf = None, 0.0

        return {
            "present": True,
            "white_ratio": max(slot_white_ratio, face_white_ratio),
            "bg_lum": bg_lum,
            "face": face,
            "rank_crop": rank_crop,
            "suit_crop": suit_crop,
            "rank_mask": rank_mask,
            "rank_ink_ratio": rank_ink_ratio,
            "suit_mask": suit_mask,
            "suit": suit,
            "suit_conf": suit_conf,
        }

    def read_slot(self, slot_img: np.ndarray, bgr: bool = False) -> CardRead:
        rgb = _to_rgb(slot_img, bgr=bgr)
        if not self.is_card_present(rgb):
            return CardRead(None, present=False, valid=False, reason="empty_slot")

        face = trim_card_slot_to_face(rgb)
        index_box = card_index_region(face)
        rank_crop = _subcrop(index_box, self.rank_sub)
        suit_crop = _subcrop(index_box, self.suit_sub)

        rank_mask, _ = extract_glyph_mask(rank_crop, RANK_SHAPE)
        if rank_mask is None:
            return CardRead(None, present=True, valid=False, reason="no_rank_ink")

        rank, rank_score, rank_margin = self.bank.match_rank(rank_mask)
        if rank is None:
            return CardRead(None, present=True, valid=False, reason="no_rank_templates")

        # Suit classification
        if self.four_color_deck:
            suit, suit_conf = classify_suit_4color(suit_crop)
        else:
            family, fam_conf = classify_suit_color_family(suit_crop)
            if family is None:
                suit, suit_conf = None, 0.0
            else:
                candidates = ("h", "d") if family == "red" else ("s", "c")
                suit_mask, _ = extract_glyph_mask(suit_crop, SUIT_SHAPE)
                if suit_mask is not None and all(c in self.bank.suit_templates for c in candidates):
                    suit, s_score, s_margin = self.bank.match_suit(suit_mask, candidates)
                    suit_conf = min(fam_conf, max(0.0, s_score)) if s_margin >= 0.05 else 0.0
                else:
                    suit, suit_conf = None, 0.0

        if suit is None:
            return CardRead(
                None,
                present=True,
                valid=False,
                rank=rank,
                rank_score=rank_score,
                rank_margin=rank_margin,
                suit_conf=suit_conf,
                reason="suit_uncertain",
            )

        valid = (
            rank_score >= self.min_rank_score
            and rank_margin >= self.min_rank_margin
            and suit_conf >= self.min_suit_conf
        )
        # Conservative combined confidence penalising thin margins.
        margin_factor = min(1.0, max(0.0, rank_margin / 0.14))
        combined = max(0.0, min(0.999, min(rank_score, suit_conf) * (0.85 + 0.15 * margin_factor)))
        # Cap starter-template confidence at 0.89 so the state machine uses 2-frame
        # confirmation until real client pixels replace the starter template.
        if self.bank.rank_source(rank) == "starter":
            combined = min(combined, 0.89)

        card = f"{rank}{suit}" if valid else None
        reason = "ok" if valid else "low_confidence"
        return CardRead(
            card=card,
            present=True,
            valid=valid,
            rank=rank,
            suit=suit,
            rank_score=rank_score,
            rank_margin=rank_margin,
            suit_conf=suit_conf,
            confidence=combined,
            reason=reason,
        )

    def calibrate_card(self, card_name: str, slot_img: np.ndarray, bgr: bool = False) -> bool:
        """Capture exact rank & suit glyph templates from a labeled slot crop."""
        text = str(card_name).strip()
        if len(text) != 2:
            return False
        rank, suit = text[0].upper(), text[1].lower()
        if rank not in RANKS or suit not in SUITS:
            return False
        rgb = _to_rgb(slot_img, bgr=bgr)
        face = trim_card_slot_to_face(rgb)
        index_box = card_index_region(face)
        rank_ok = self.bank.add_rank_sample(rank, _subcrop(index_box, self.rank_sub))
        self.bank.add_suit_sample(suit, _subcrop(index_box, self.suit_sub))
        return rank_ok
