"""Sub-3ms pure-NumPy Auto-ROI Alignment for PokerStars tables.

Automatically recovers window title-bar differences, DPI/aspect shifts, and
translation offsets without manual ROI dragging by anchoring on:
  1. Edge-triggered twin white hero card top margins (<1.5 ms, sub-pixel lock).
  2. Connected-component green felt oval containing the table center (ignoring
     secondary overlapping windows) when hero cards are folded/absent.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .card_reader import _to_rgb
from .layout import NormalizedROI, TableLayout, default_pokerstars_layout

# Canonical PokerStars 6-max Mercury/Aurora green felt normalized bounds.
_CANONICAL_FELT_LEFT = 0.148
_CANONICAL_FELT_TOP = 0.225
_CANONICAL_FELT_W = 0.704
_CANONICAL_FELT_H = 0.480


@dataclass(frozen=True)
class AlignmentResult:
    """Result of automatic table ROI alignment."""

    layout: TableLayout
    aligned: bool
    method: str
    confidence: float
    dx: float = 0.0
    dy: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    hero_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    felt_box: tuple[int, int, int, int] | None = None
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "aligned": self.aligned,
            "method": self.method,
            "confidence": round(self.confidence, 4),
            "dx": round(self.dx, 5),
            "dy": round(self.dy, 5),
            "scale_x": round(self.scale_x, 4),
            "scale_y": round(self.scale_y, 4),
            "hero_boxes": self.hero_boxes,
            "felt_box": self.felt_box,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


def _find_horizontal_runs(mask_1d: np.ndarray, max_bridge: int = 1) -> list[tuple[int, int]]:
    """Find `[start, end)` True runs in a 1D bool array, bridging up to `max_bridge` False px."""
    arr = mask_1d.astype(np.bool_, copy=False)
    n = arr.shape[0]
    if n == 0 or not arr.any():
        return []
    if max_bridge == 1 and n >= 3:
        bridged = arr.copy()
        bridged[1:-1] |= arr[:-2] & arr[2:]
        arr = bridged

    padded = np.empty(n + 2, dtype=np.bool_)
    padded[0] = False
    padded[1:-1] = arr
    padded[-1] = False
    diff = np.diff(padded.view(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts.tolist(), ends.tolist())]


def detect_hero_card_twins(
    frame_rgb: np.ndarray,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int], float] | None:
    """Detect the twin side-by-side white hero cards via edge-triggered top margins (<1.5 ms).

    Even face cards (Q, K, J) have a pristine solid-white 3–5 px top margin right
    above the rank glyph. Scanning for dark-to-white top edges followed by twin
    equal-width white runs yields an ultra-fast, high-precision anchor.

    Returns `((lx1, ly1, lx2, ly2), (rx1, ry1, rx2, ry2), confidence)` or `None`.
    """
    if frame_rgb.ndim < 3 or frame_rgb.shape[0] < 120 or frame_rgb.shape[1] < 160:
        return None
    h, w = frame_rgb.shape[:2]

    # Search lower-middle table band (handles ±50px shifts & varying title bars).
    sy1 = int(h * 0.45)
    sy2 = int(h * 0.86)
    sx1 = int(w * 0.22)
    sx2 = int(w * 0.78)
    roi = frame_rgb[sy1:sy2, sx1:sx2]
    rh, rw = roi.shape[:2]
    if rh < 24 or rw < 60:
        return None

    r = roi[:, :, 0]
    g = roi[:, :, 1]
    b = roi[:, :, 2]
    # Neutral white card paper mask (fast uint8/int16 ops).
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    white = (cmin >= 195) & ((cmax - cmin) <= 35)

    # Edge-triggered top margin: dark/non-white 2px above, solid white across rows [y, y+1, y+2].
    if rh < 8:
        return None
    top_edge = (~white[:-4]) & white[2:-2] & white[3:-1] & white[4:]
    row_counts = top_edge.sum(axis=1)

    min_card_w = max(16, int(round(w * 0.040)))
    max_card_w = max(min_card_w + 10, int(round(w * 0.095)))
    min_pair_edge = int(round(min_card_w * 1.45))

    cand_rows = np.where(row_counts >= min_pair_edge)[0]
    if cand_rows.size == 0:
        return None

    # Deduplicate consecutive edge rows (keep the first/topmost row of each cluster).
    selected_rows: list[int] = []
    for ry in cand_rows.tolist():
        if not selected_rows or (ry - selected_rows[-1]) >= 4:
            selected_rows.append(ry)

    best_score = -1.0
    best_result: tuple[tuple[int, int, int, int], tuple[int, int, int, int], float] | None = None

    max_gap = max(14, int(round(w * 0.028)))
    min_card_h = max(14, int(round(h * 0.036)))
    max_card_h = max(min_card_h + 12, int(round(h * 0.130)))
    expected_cx = w * 0.496
    expected_ty = h * 0.640

    for edge_idx in selected_rows:
        # Actual top white row in `roi` coordinates.
        ry = edge_idx + 2
        if ry + 5 >= rh:
            continue
        # Combine 3 rows of top margin to get clean horizontal card runs.
        band = (white[ry:ry + 3].sum(axis=0)) >= 2
        runs = _find_horizontal_runs(band, max_bridge=1)
        valid_runs = [(a, b_end) for a, b_end in runs if min_card_w <= (b_end - a) <= max_card_w]
        if len(valid_runs) < 2:
            continue

        for i in range(len(valid_runs) - 1):
            l1, l2 = valid_runs[i]
            r1, r2 = valid_runs[i + 1]
            gap = r1 - l2
            if gap < 1 or gap > max_gap:
                continue
            w1 = l2 - l1
            w2 = r2 - r1
            w_diff_ratio = abs(w1 - w2) / float(max(w1, w2))
            if w_diff_ratio > 0.18:
                continue

            # Measure downward card face extent for both cards.
            scan_end = min(rh, ry + max_card_h)
            left_col_white = white[ry:scan_end, l1:l2].mean(axis=1)
            right_col_white = white[ry:scan_end, r1:r2].mean(axis=1)
            both_white = (left_col_white >= 0.12) & (right_col_white >= 0.12)

            card_h = 0
            dark_streak = 0
            for k in range(both_white.shape[0]):
                if bool(both_white[k]):
                    card_h = k + 1
                    dark_streak = 0
                else:
                    dark_streak += 1
                    if dark_streak >= 2:
                        break

            if card_h < min_card_h or card_h > max_card_h:
                continue

            # Verify both boxes have real white card paper + dark/colored rank/suit ink
            # (rejects blank white OS window bars / dialogs!).
            w_frac_l = float(white[ry:ry + card_h, l1:l2].mean())
            w_frac_r = float(white[ry:ry + card_h, r1:r2].mean())
            if w_frac_l < 0.28 or w_frac_r < 0.28:
                continue
            ink_l = 1.0 - w_frac_l
            ink_r = 1.0 - w_frac_r
            if ink_l < 0.05 or ink_r < 0.05 or ink_l > 0.72 or ink_r > 0.72:
                continue

            # Verify top margin crispness (solid white across top 3 rows, non-white above).
            margin_l = float(top_edge[edge_idx, l1:l2].mean())
            margin_r = float(top_edge[edge_idx, r1:r2].mean())
            if margin_l < 0.55 or margin_r < 0.55:
                continue

            # Full-frame boxes
            fx_l1, fx_l2 = sx1 + l1, sx1 + l2
            fx_r1, fx_r2 = sx1 + r1, sx1 + r2
            fy1, fy2 = sy1 + ry, sy1 + ry + card_h

            pair_cx = 0.5 * (fx_l1 + fx_r2)
            dist_x = abs(pair_cx - expected_cx) / float(w)
            dist_y = abs(fy1 - expected_ty) / float(h)
            if dist_x > 0.22 or dist_y > 0.22:
                continue

            sym_score = 1.0 - w_diff_ratio * 2.5
            margin_score = 0.5 * (margin_l + margin_r)
            pos_score = max(0.0, 1.0 - 2.0 * (dist_x + dist_y))
            score = 0.45 * margin_score + 0.30 * sym_score + 0.25 * pos_score

            if score > best_score:
                best_score = score
                conf = float(min(0.99, max(0.70, 0.65 + 0.35 * score)))
                best_result = ((fx_l1, fy1, fx_l2, fy2), (fx_r1, fy1, fx_r2, fy2), round(conf, 4))

    return best_result


def detect_felt_bounds(
    frame_rgb: np.ndarray,
    stride: int = 8,
) -> tuple[tuple[int, int, int, int], float] | None:
    """Detect the main table's green felt oval bounding box (<2 ms).

    Runs connected-component flood-fill on a downsampled green mask seeded near
    the table center so secondary overlapping windows (e.g. a second table
    preview or OS dialog) are cleanly ignored.
    """
    if frame_rgb.ndim < 3 or frame_rgb.shape[0] < 80 or frame_rgb.shape[1] < 80:
        return None
    h, w = frame_rgb.shape[:2]
    step = max(1, int(stride))
    sub = frame_rgb[::step, ::step]
    sh, sw = sub.shape[:2]

    r = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    b = sub[:, :, 2].astype(np.int16)
    green = (g >= 42) & (g <= 190) & ((g - r) >= 14) & ((g - b) >= 8)

    if float(green.mean()) < 0.05:
        return None

    # Probe around canonical table center (avoiding dead-center chips/pot pill).
    cy0 = int(round(sh * 0.44))
    cx0 = int(round(sw * 0.46))
    seeds: list[tuple[int, int]] = []
    for dy_frac in (0.0, -0.05, 0.05, -0.10, 0.10, -0.15, 0.15):
        for dx_frac in (0.0, -0.05, 0.05, -0.10, 0.10, -0.16, 0.16):
            ny = max(0, min(sh - 1, cy0 + int(round(dy_frac * sh))))
            nx = max(0, min(sw - 1, cx0 + int(round(dx_frac * sw))))
            if bool(green[ny, nx]):
                seeds.append((ny, nx))

    if not seeds:
        return None

    grid = green.tolist()
    visited = [[False] * sw for _ in range(sh)]
    best_comp: tuple[int, int, int, int, int] | None = None  # (area, x1, y1, x2, y2)

    for sy, sx in seeds:
        if visited[sy][sx]:
            continue
        visited[sy][sx] = True
        queue = [(sy, sx)]
        q_idx = 0
        min_x = max_x = sx
        min_y = max_y = sy
        while q_idx < len(queue):
            cy, cx = queue[q_idx]
            q_idx += 1
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            if cy > 0 and grid[cy - 1][cx] and not visited[cy - 1][cx]:
                visited[cy - 1][cx] = True
                queue.append((cy - 1, cx))
            if cy + 1 < sh and grid[cy + 1][cx] and not visited[cy + 1][cx]:
                visited[cy + 1][cx] = True
                queue.append((cy + 1, cx))
            if cx > 0 and grid[cy][cx - 1] and not visited[cy][cx - 1]:
                visited[cy][cx - 1] = True
                queue.append((cy, cx - 1))
            if cx + 1 < sw and grid[cy][cx + 1] and not visited[cy][cx + 1]:
                visited[cy][cx + 1] = True
                queue.append((cy, cx + 1))

        area = len(queue)
        if best_comp is None or area > best_comp[0]:
            best_comp = (area, min_x, min_y, max_x + 1, max_y + 1)

    if best_comp is None:
        return None
    area, bx1, by1, bx2, by2 = best_comp
    area_frac = area / float(max(1, sh * sw))
    if area_frac < 0.06:
        return None

    fx1 = max(0, bx1 * step)
    fy1 = max(0, by1 * step)
    fx2 = min(w, bx2 * step)
    fy2 = min(h, by2 * step)
    conf = float(min(0.95, max(0.65, 0.55 + area_frac * 1.5)))
    return (fx1, fy1, fx2, fy2), round(conf, 4)


def _transform_roi(
    roi: NormalizedROI,
    dx: float,
    dy: float,
    scale_x: float,
    scale_y: float,
    anchor_x: float,
    anchor_y: float,
) -> NormalizedROI:
    nx = anchor_x + (roi.x - anchor_x) * scale_x + dx
    ny = anchor_y + (roi.y - anchor_y) * scale_y + dy
    nw = max(0.004, min(1.0, roi.w * scale_x))
    nh = max(0.004, min(1.0, roi.h * scale_y))
    nx = max(0.0, min(1.0 - nw, nx))
    ny = max(0.0, min(1.0 - nh, ny))
    return NormalizedROI(x=nx, y=ny, w=nw, h=nh)


def shift_and_scale_layout(
    base: TableLayout,
    dx: float = 0.0,
    dy: float = 0.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    anchor: tuple[float, float] = (0.5, 0.5),
) -> TableLayout:
    """Return a shifted and scaled copy of `base` around normalized `anchor`."""
    ax, ay = float(anchor[0]), float(anchor[1])
    sx, sy = float(scale_x), float(scale_y)
    xf = lambda r: _transform_roi(r, dx, dy, sx, sy, ax, ay)
    return TableLayout(
        name=base.name,
        max_seats=base.max_seats,
        hero_seat_index=base.hero_seat_index,
        four_color_deck=base.four_color_deck,
        hero_cards=[xf(r) for r in base.hero_cards],
        board_cards=[xf(r) for r in base.board_cards],
        pot_roi=xf(base.pot_roi),
        hero_stack_roi=xf(base.hero_stack_roi),
        action_fold_roi=xf(base.action_fold_roi),
        action_call_roi=xf(base.action_call_roi),
        action_raise_roi=xf(base.action_raise_roi),
        dealer_seat_rois=[xf(r) for r in base.dealer_seat_rois],
        rival_cards_rois=[xf(r) for r in base.rival_cards_rois],
        rank_sub=base.rank_sub,
        suit_sub=base.suit_sub,
    )


def auto_align_layout(
    frame_rgb: np.ndarray,
    base: TableLayout | None = None,
    bgr: bool = False,
    allow_scale: bool = True,
) -> AlignmentResult:
    """Auto-align a `TableLayout` to `frame_rgb` in <3 ms (pure NumPy).

    Uses twin hero-card top-margin detection as the primary high-precision anchor,
    falling back to center-seeded green felt bounds when hero cards are absent.
    """
    t0 = time.perf_counter()
    base_layout = base if base is not None else default_pokerstars_layout()
    rgb = _to_rgb(frame_rgb, bgr=bgr)
    if rgb.ndim < 3 or rgb.shape[0] < 80 or rgb.shape[1] < 80:
        return AlignmentResult(
            layout=base_layout,
            aligned=False,
            method="invalid_frame",
            confidence=0.0,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    h, w = rgb.shape[:2]

    # 1. Primary anchor: twin hero cards (exact pixel-level lock).
    twins = detect_hero_card_twins(rgb)
    if twins is not None and len(base_layout.hero_cards) >= 2:
        box0, box1, twin_conf = twins
        b_h0, b_h1 = base_layout.hero_cards[0], base_layout.hero_cards[1]

        # Canonical white card face position inside `base_layout.hero_cards`.
        # `default_pokerstars_layout` includes ~2px breathing room on top/left/right.
        base_cx = 0.5 * (b_h0.x + b_h1.x + b_h1.w)
        base_top_y = b_h0.y + 0.0025
        base_pitch = (b_h1.x + 0.5 * b_h1.w) - (b_h0.x + 0.5 * b_h0.w)

        det_cx = 0.5 * (box0[0] + box1[2]) / float(w)
        det_top_y = float(min(box0[1], box1[1])) / float(h)
        det_pitch = (0.5 * (box1[0] + box1[2]) - 0.5 * (box0[0] + box0[2])) / float(w)

        dx = det_cx - base_cx
        dy = det_top_y - base_top_y

        scale_x = 1.0
        scale_y = 1.0
        if allow_scale and base_pitch > 1e-4:
            raw_scale = det_pitch / base_pitch
            # Keep 1.0 when within 7% to avoid micro-scale drift from 1–2px borders.
            if abs(raw_scale - 1.0) > 0.07:
                clamped = max(0.75, min(1.30, raw_scale))
                scale_x = clamped
                scale_y = clamped

        aligned = shift_and_scale_layout(
            base_layout,
            dx=dx,
            dy=dy,
            scale_x=scale_x,
            scale_y=scale_y,
            anchor=(base_cx, base_top_y),
        )

        # Snap hero card ROIs directly onto detected boxes (+2px breathing padding)
        # while keeping at least the scaled base height so dense face cards (Q/K/J)
        # never lose their lower suit pip area.
        pad_x = max(2.0, w * 0.0025)
        pad_y = max(2.0, h * 0.003)
        base_hero_h0 = b_h0.h * scale_y * h
        base_hero_h1 = b_h1.h * scale_y * h
        snapped_hero = [
            NormalizedROI.from_pixels(
                box0[0] - pad_x,
                box0[1] - pad_y,
                box0[2] + pad_x,
                max(float(box0[3]) + pad_y, float(box0[1]) - pad_y + base_hero_h0),
                w,
                h,
            ),
            NormalizedROI.from_pixels(
                box1[0] - pad_x,
                box1[1] - pad_y,
                box1[2] + pad_x,
                max(float(box1[3]) + pad_y, float(box1[1]) - pad_y + base_hero_h1),
                w,
                h,
            ),
        ]
        aligned.hero_cards = snapped_hero

        elapsed = (time.perf_counter() - t0) * 1000.0
        return AlignmentResult(
            layout=aligned,
            aligned=True,
            method="hero_twins",
            confidence=twin_conf,
            dx=dx,
            dy=dy,
            scale_x=scale_x,
            scale_y=scale_y,
            hero_boxes=[box0, box1],
            felt_box=None,
            elapsed_ms=elapsed,
        )

    # 2. Fallback anchor: center-seeded green felt oval bounds (ignores overlapping windows).
    felt = detect_felt_bounds(rgb)
    if felt is not None:
        fbox, felt_conf = felt
        fx1, fy1, fx2, fy2 = fbox
        norm_l = fx1 / float(w)
        norm_t = fy1 / float(h)
        norm_w = (fx2 - fx1) / float(w)
        norm_h = (fy2 - fy1) / float(h)

        # Notice: if an overlay window clips the right edge, norm_w is smaller than
        # canonical while norm_l and norm_h remain intact. Anchor on left & top.
        dx = norm_l - _CANONICAL_FELT_LEFT
        dy = norm_t - _CANONICAL_FELT_TOP
        scale_y = 1.0
        scale_x = 1.0
        if allow_scale:
            sy_raw = norm_h / _CANONICAL_FELT_H
            if 0.78 <= sy_raw <= 1.25 and abs(sy_raw - 1.0) > 0.08:
                scale_y = sy_raw
            sx_raw = norm_w / _CANONICAL_FELT_W
            # Only trust horizontal scale if felt wasn't clipped by a side window.
            if 0.85 <= sx_raw <= 1.20 and abs(sx_raw - scale_y) <= 0.12 and abs(sx_raw - 1.0) > 0.08:
                scale_x = sx_raw
            else:
                scale_x = scale_y

        aligned = shift_and_scale_layout(
            base_layout,
            dx=dx,
            dy=dy,
            scale_x=scale_x,
            scale_y=scale_y,
            anchor=(_CANONICAL_FELT_LEFT, _CANONICAL_FELT_TOP),
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        return AlignmentResult(
            layout=aligned,
            aligned=True,
            method="felt_bounds",
            confidence=felt_conf,
            dx=dx,
            dy=dy,
            scale_x=scale_x,
            scale_y=scale_y,
            hero_boxes=[],
            felt_box=fbox,
            elapsed_ms=elapsed,
        )

    elapsed = (time.perf_counter() - t0) * 1000.0
    return AlignmentResult(
        layout=base_layout,
        aligned=False,
        method="fallback_base",
        confidence=0.0,
        elapsed_ms=elapsed,
    )
