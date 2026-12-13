"""Zero-EasyOCR fast numeric, action-button, dealer-puck, and rival-card readers.

Replaces blocking EasyOCR calls (150-500ms) with:
  1. Pure-NumPy connected-component digit template matching (<1ms) when
     calibrated on the client's crisp UI font (or starter font templates).
  2. Native macOS Apple Vision (VNRecognizeTextRequest via PyObjC, ~10ms) as
     an automatic fallback when digit templates are not yet calibrated.
  3. Direct action-button turn detection & `Chiama X BB` parsing for exact
     `to_call_bb` without fragile opponent stack-delta inference.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

import numpy as np

from .card_reader import _luminance, _normalize_vector, _resize_bilinear, _to_rgb
from .layout import NormalizedROI

DIGIT_CHARS = ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ",", ".", "B", "K", "M")
DIGIT_NON_PUNCT_CHARS = ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "B", "K", "M")
DIGIT_SHAPE = (18, 12)  # (H, W) canonical glyph size
MAX_DIGIT_SAMPLE_COUNT = 25
DEFAULT_DIGIT_TEMPLATE_PATH = Path.home() / ".poker_fast_digits.npz"

_NUM_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(K|M|BB)?", re.IGNORECASE)


def parse_bb_amount(text: str | None) -> float | None:
    """Parse Italian/English poker amounts such as 'Piatto: 2,2 BB', 'Chiama 1 BB', '56,1 BB'."""
    if not text:
        return None
    cleaned = str(text).replace("\u00a0", " ").strip()
    if not cleaned:
        return None
    lower = cleaned.lower()
    if "check" in lower or "cip" in lower:
        return 0.0

    # Prefer numbers explicitly followed by BB when multiple numbers exist.
    bb_matches = re.findall(r"(\d+(?:[.,]\d+)?)\s*bb", lower)
    if bb_matches:
        raw = bb_matches[-1].replace(",", ".")
        try:
            return round(float(raw), 2)
        except ValueError:
            pass

    # Otherwise parse the last numeric token (handles "Chiama 2,5", "56,1", "1.25K").
    matches = list(_NUM_RE.finditer(cleaned))
    if not matches:
        return None
    m = matches[-1]
    token = m.group(1)
    suffix = (m.group(2) or "").upper()
    # Handle European thousands separator like "1.250" vs decimal "2,2" or "2.2".
    if "," in token and "." in token:
        token = token.replace(".", "").replace(",", ".")
    elif "," in token:
        token = token.replace(",", ".")
    elif re.fullmatch(r"\d+\.\d{3}", token) and suffix != "BB":
        token = token.replace(".", "")

    try:
        val = float(token)
    except ValueError:
        return None
    if suffix == "K":
        val *= 1_000.0
    elif suffix == "M":
        val *= 1_000_000.0
    return round(val, 2)


def normalize_digit_glyph(
    arr: np.ndarray,
    out_shape: tuple[int, int] = DIGIT_SHAPE,
) -> np.ndarray:
    """Resize a tightly cropped glyph to `out_shape` preserving narrow aspect ratios.

    Narrow characters like `'1'` are scaled proportionally by height and
    horizontally zero-padded inside `DIGIT_SHAPE = (18, 12)` instead of being
    stretched horizontally into a solid white rectangle. Applied identically in
    `DigitTemplateBank.set_template` and `_segment_bright_glyphs`.
    """
    out_h, out_w = out_shape
    a = arr.astype(np.float32, copy=False)
    if a.ndim != 2 or a.size == 0:
        return np.zeros((out_h, out_w), dtype=np.float32)

    gh, gw = a.shape
    if gh == out_h and gw == out_w:
        return a.copy()

    scaled_w = int(round(gw * (out_h / max(float(gh), 1.0))))
    if 0 < scaled_w < out_w:
        target_w = max(2, min(out_w, scaled_w))
        resized = _resize_bilinear(a, out_h, target_w)
        canvas = np.zeros((out_h, out_w), dtype=np.float32)
        pad_left = (out_w - target_w) // 2
        canvas[:, pad_left:pad_left + target_w] = resized
        return canvas

    return _resize_bilinear(a, out_h, out_w)


def _segment_bright_glyphs(
    rgb: np.ndarray,
    bright_on_dark: bool = True,
) -> list[tuple[np.ndarray, dict[str, float]]]:
    """Segment character masks and geometric bbox metrics left-to-right from a UI ROI.

    Returns a list of `(mask, bbox_metrics)` tuples where `bbox_metrics` contains:
      - `x1`, `x2`, `y1`, `y2`, `w`, `h`
      - `h_ratio`, `w_ratio`, `y_bottom_ratio`, `gap_before`, `median_char_w`
    """
    if rgb.size == 0 or rgb.shape[0] < 6 or rgb.shape[1] < 6:
        return []
    lum = _luminance(rgb)
    if bright_on_dark:
        hi = float(np.percentile(lum, 96))
        lo = float(np.percentile(lum, 30))
        if hi - lo < 40.0:
            return []
        thresh = lo + (hi - lo) * 0.55
        mask = lum >= thresh
        strength = np.clip((lum - lo) / max(hi - lo, 1.0), 0.0, 1.0)
    else:
        hi = float(np.percentile(lum, 90))
        lo = float(np.percentile(lum, 10))
        if hi - lo < 40.0:
            return []
        thresh = hi - (hi - lo) * 0.55
        mask = lum <= thresh
        strength = np.clip((hi - lum) / max(hi - lo, 1.0), 0.0, 1.0)

    col_any = mask.any(axis=0)
    if not col_any.any():
        return []

    raw_boxes: list[tuple[int, int, int, int]] = []
    in_run = False
    start = 0
    w = mask.shape[1]
    for x in range(w + 1):
        active = bool(col_any[x]) if x < w else False
        if active and not in_run:
            start = x
            in_run = True
        elif not active and in_run:
            end = x
            in_run = False
            sub_mask = mask[:, start:end]
            ys = np.where(sub_mask.any(axis=1))[0]
            comp_w = end - start
            if ys.size >= 2 and (comp_w >= 2 or int(sub_mask.sum()) >= 3):
                y1, y2 = int(ys[0]), int(ys[-1]) + 1
                raw_boxes.append((start, end, y1, y2))

    if not raw_boxes:
        return []

    heights = [float(b[3] - b[2]) for b in raw_boxes]
    max_h = max(heights)
    # Tall/full-height characters establish the text line baseline & median width.
    tall_boxes = [b for b in raw_boxes if (b[3] - b[2]) >= max_h * 0.65]
    if not tall_boxes:
        tall_boxes = raw_boxes

    line_h = float(np.median([b[3] - b[2] for b in tall_boxes]))
    line_top = float(np.median([b[2] for b in tall_boxes]))
    median_char_w = float(np.median([b[1] - b[0] for b in tall_boxes]))
    line_h = max(line_h, 1.0)
    median_char_w = max(median_char_w, 1.0)

    glyphs: list[tuple[np.ndarray, dict[str, float]]] = []
    prev_x2: int | None = None
    for x1, x2, y1, y2 in raw_boxes:
        comp_w = float(x2 - x1)
        comp_h = float(y2 - y1)
        gap_before = float(x1 - prev_x2) if prev_x2 is not None else 0.0
        prev_x2 = x2

        metrics: dict[str, float] = {
            "x1": float(x1),
            "x2": float(x2),
            "y1": float(y1),
            "y2": float(y2),
            "w": comp_w,
            "h": comp_h,
            "h_ratio": comp_h / line_h,
            "w_ratio": comp_w / median_char_w,
            "y_bottom_ratio": (float(y2) - line_top) / line_h,
            "gap_before": gap_before,
            "median_char_w": median_char_w,
            "line_h": line_h,
            "line_top": line_top,
        }
        glyph_mask = normalize_digit_glyph(strength[y1:y2, x1:x2], DIGIT_SHAPE)
        glyphs.append((glyph_mask, metrics))

    return glyphs


class DigitTemplateBank:
    """Fast pure-NumPy NCC matcher for numeric & unit characters ('0'-'9', ',', '.', 'B', 'K', 'M')."""

    def __init__(
        self,
        templates: Mapping[str, np.ndarray] | None = None,
        sources: Mapping[str, str] | None = None,
        counts: Mapping[str, int] | None = None,
    ):
        self.templates: dict[str, np.ndarray] = {}
        self._sources: dict[str, str] = {}
        self._counts: dict[str, int] = {}
        self._keys: list[str] = []
        self._vectors: dict[str, np.ndarray] = {}
        self._matrix = np.zeros((0, DIGIT_SHAPE[0] * DIGIT_SHAPE[1]), dtype=np.float32)
        self._non_punct_keys: list[str] = []
        self._non_punct_matrix = np.zeros((0, DIGIT_SHAPE[0] * DIGIT_SHAPE[1]), dtype=np.float32)
        if templates:
            for ch, mat in templates.items():
                src = (sources or {}).get(ch, "calibrated")
                cnt = (counts or {}).get(ch, 0 if src == "starter" else 1)
                self.set_template(ch, mat, source=src, count=cnt)

    def _rebuild(self) -> None:
        self._keys = [c for c in DIGIT_CHARS if c in self.templates]
        self._vectors = {}
        if not self._keys:
            self._matrix = np.zeros((0, DIGIT_SHAPE[0] * DIGIT_SHAPE[1]), dtype=np.float32)
            self._non_punct_keys = []
            self._non_punct_matrix = np.zeros((0, DIGIT_SHAPE[0] * DIGIT_SHAPE[1]), dtype=np.float32)
            return
        rows = []
        for c in self._keys:
            vec = _normalize_vector(self.templates[c])
            self._vectors[c] = vec
            rows.append(vec)
        self._matrix = np.stack(rows, axis=0)

        self._non_punct_keys = [c for c in DIGIT_NON_PUNCT_CHARS if c in self.templates]
        if self._non_punct_keys:
            self._non_punct_matrix = np.stack(
                [self._vectors[c] for c in self._non_punct_keys], axis=0
            )
        else:
            self._non_punct_matrix = np.zeros(
                (0, DIGIT_SHAPE[0] * DIGIT_SHAPE[1]), dtype=np.float32
            )

    def char_source(self, char: str) -> str:
        return self._sources.get(char, "")

    def char_count(self, char: str) -> int:
        return int(self._counts.get(char, 0))

    def set_template(
        self,
        char: str,
        mask: np.ndarray,
        source: str = "calibrated",
        count: int | None = None,
    ) -> None:
        if char not in DIGIT_CHARS:
            raise ValueError(f"Unsupported digit char: {char!r}")
        arr = mask.astype(np.float32)
        ys, xs = np.where(arr > 0.25)
        if ys.size >= 2 and xs.size >= 1:
            arr = arr[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
        src = "starter" if source == "starter" else "calibrated"
        if count is None:
            cnt = 0 if src == "starter" else 1
        elif src == "starter":
            cnt = 0
        else:
            cnt = max(1, min(MAX_DIGIT_SAMPLE_COUNT, int(count)))

        self.templates[char] = normalize_digit_glyph(arr, DIGIT_SHAPE)
        self._sources[char] = src
        self._counts[char] = cnt
        self._rebuild()

    def add_sample(self, char: str, mask: np.ndarray) -> bool:
        """Update/replace a digit template from a real segmented glyph mask."""
        if char not in DIGIT_CHARS:
            return False
        norm = normalize_digit_glyph(mask.astype(np.float32), DIGIT_SHAPE)
        if float(np.linalg.norm(norm)) < 1e-6:
            return False
        n = self._counts.get(char, 0)
        src = self._sources.get(char, "")
        if src == "starter" or n <= 0 or char not in self.templates:
            self.templates[char] = norm
            self._sources[char] = "calibrated"
            self._counts[char] = 1
        else:
            eff_n = min(n, MAX_DIGIT_SAMPLE_COUNT - 1)
            self.templates[char] = (self.templates[char] * eff_n + norm) / (eff_n + 1)
            self._sources[char] = "calibrated"
            self._counts[char] = min(MAX_DIGIT_SAMPLE_COUNT, n + 1)
        self._rebuild()
        return True

    def match_char_score(self, char: str, mask: np.ndarray) -> float:
        tvec = self._vectors.get(char)
        if tvec is None:
            return 0.0
        vec = _normalize_vector(mask)
        if not np.any(vec):
            return 0.0
        return float(np.dot(tvec, vec))

    @property
    def ready(self) -> bool:
        return all(d in self.templates for d in "0123456789")

    @staticmethod
    def is_baseline_punctuation(metrics: Mapping[str, float]) -> bool:
        """Geometrically detect baseline comma/period without NCC distortion."""
        return (
            metrics.get("h_ratio", 1.0) <= 0.45
            and metrics.get("w_ratio", 1.0) <= 0.42
            and metrics.get("y_bottom_ratio", 0.0) >= 0.70
        )

    def read_text(
        self,
        rgb: np.ndarray,
        bright_on_dark: bool = True,
        min_score: float = 0.72,
    ) -> tuple[str, float]:
        if not self.ready:
            return "", 0.0
        glyphs = _segment_bright_glyphs(rgb, bright_on_dark=bright_on_dark)
        if not glyphs:
            return "", 0.0

        chars: list[str] = []
        scores: list[float] = []
        prev_emitted_x2: float | None = None
        skipped_since_last = False

        for g, metrics in glyphs:
            median_w = max(metrics.get("median_char_w", 6.0), 1.0)
            gap_before = metrics.get("gap_before", 0.0)
            if prev_emitted_x2 is not None:
                effective_gap = max(gap_before, metrics.get("x1", 0.0) - prev_emitted_x2)
            else:
                effective_gap = 0.0

            # 1. Geometric classification for baseline decimal punctuation (',' / '.').
            if self.is_baseline_punctuation(metrics):
                if chars and chars[-1] not in (" ", ",", "."):
                    if effective_gap > 0.90 * median_w:
                        chars.append(" ")
                    ch = "." if metrics.get("h_ratio", 0.3) <= 0.25 else ","
                    chars.append(ch)
                    scores.append(0.92)
                    prev_emitted_x2 = metrics.get("x2", prev_emitted_x2)
                    skipped_since_last = False
                continue

            # 2. Match full-height glyph against non-punctuation templates ('0'-'9', 'B', 'K', 'M').
            vec = _normalize_vector(g)
            if not np.any(vec) or self._non_punct_matrix.shape[0] == 0:
                skipped_since_last = True
                continue
            sims = self._non_punct_matrix @ vec
            idx = int(np.argmax(sims))
            best = float(sims[idx])
            if best >= min_score:
                matched_char = self._non_punct_keys[idx]
                if chars and chars[-1] != " ":
                    prev_ch = chars[-1]
                    class_change = (prev_ch.isdigit() and matched_char.isalpha()) or (
                        prev_ch.isalpha() and matched_char.isdigit()
                    )
                    if class_change or skipped_since_last:
                        space_mult = 0.42
                    else:
                        # Adjacent digits (or comma + narrow '1') require a wider gap
                        # before splitting into separate words.
                        space_mult = 1.15
                    if effective_gap > space_mult * median_w:
                        chars.append(" ")
                chars.append(matched_char)
                scores.append(best)
                prev_emitted_x2 = metrics.get("x2", prev_emitted_x2)
                skipped_since_last = False
            else:
                skipped_since_last = True

        if not chars or not scores:
            return "", 0.0
        return "".join(chars).strip(), float(min(scores))

    def save(self, path: Path = DEFAULT_DIGIT_TEMPLATE_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {}
        for k, v in self.templates.items():
            code = ord(k)
            payload[f"ch_{code}"] = v.astype(np.float32)
            payload[f"src_ch_{code}"] = np.array(self._sources.get(k, "calibrated"))
            payload[f"cnt_ch_{code}"] = np.int32(self._counts.get(k, 1))
        np.savez_compressed(str(path), **payload)
        return path

    @classmethod
    def load(cls, path: Path = DEFAULT_DIGIT_TEMPLATE_PATH) -> "DigitTemplateBank | None":
        path = Path(path)
        if not path.exists():
            return None
        try:
            with np.load(str(path), allow_pickle=False) as data:
                templates: dict[str, np.ndarray] = {}
                sources: dict[str, str] = {}
                counts: dict[str, int] = {}
                for key in data.files:
                    if key.startswith("ch_"):
                        ch = chr(int(key[3:]))
                        if ch in DIGIT_CHARS:
                            templates[ch] = np.array(data[key], dtype=np.float32)
                    elif key.startswith("src_ch_"):
                        ch = chr(int(key[7:]))
                        sources[ch] = str(data[key].item())
                    elif key.startswith("cnt_ch_"):
                        ch = chr(int(key[7:]))
                        counts[ch] = int(data[key].item())
            return cls(templates=templates, sources=sources, counts=counts)
        except Exception:
            return None


def _try_apple_vision_ocr(rgb: np.ndarray) -> str | None:
    """Optional macOS native Vision framework OCR (~8-15ms, no EasyOCR)."""
    try:
        import Quartz
        import Vision
        from PIL import Image
        import io

        buf = io.BytesIO()
        Image.fromarray(rgb.astype(np.uint8)).save(buf, format="PNG")
        ns_data = Quartz.NSData.dataWithBytes_length_(buf.getvalue(), len(buf.getvalue()))
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(ns_data, None)
        results_text: list[str] = []

        def _done(request, error):
            if error is not None:
                return
            for obs in request.results() or []:
                cands = obs.topCandidates_(1)
                if cands:
                    results_text.append(str(cands[0].string()))

        req = Vision.VNRecognizeTextRequest.alloc().initWithCompletionHandler_(_done)
        req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelFast)
        req.setUsesLanguageCorrection_(False)
        handler.performRequests_error_([req], None)
        return " ".join(results_text).strip() if results_text else None
    except Exception:
        return None


class FastNumericReader:
    """Reads BB values from UI ROIs via DigitTemplateBank or pluggable OCR."""

    def __init__(
        self,
        digit_bank: DigitTemplateBank | None = None,
        ocr_fn: Callable[[np.ndarray], str | None] | None = None,
        use_apple_vision: bool = True,
    ):
        self.digit_bank = digit_bank or DigitTemplateBank()
        self.ocr_fn = ocr_fn
        self.use_apple_vision = use_apple_vision

    def read_text_and_value(
        self,
        img: np.ndarray,
        bgr: bool = False,
        bright_on_dark: bool = True,
    ) -> tuple[str, float | None, float]:
        rgb = _to_rgb(img, bgr=bgr)
        # Tier 1: Sub-millisecond calibrated digit template matcher.
        if self.digit_bank.ready:
            text, conf = self.digit_bank.read_text(rgb, bright_on_dark=bright_on_dark)
            val = parse_bb_amount(text)
            if val is not None:
                return text, val, conf

        # Tier 2: Custom OCR function (or test mock).
        if self.ocr_fn is not None:
            text = self.ocr_fn(rgb) or ""
            val = parse_bb_amount(text)
            return text, val, (0.92 if val is not None else 0.0)

        # Tier 3: Native macOS Apple Vision (fast, zero EasyOCR).
        if self.use_apple_vision:
            text = _try_apple_vision_ocr(rgb) or ""
            val = parse_bb_amount(text)
            return text, val, (0.90 if val is not None else 0.0)

        return "", None, 0.0


@dataclass(frozen=True)
class ActionButtonsState:
    hero_turn: bool
    has_fold: bool = False
    has_call_or_check: bool = False
    has_raise: bool = False
    is_check: bool = False
    to_call_bb: float | None = None
    call_text: str = ""
    confidence: float = 0.0


class ActionButtonReader:
    """Detects Hero's turn and extracts exact `to_call_bb` from PokerStars buttons."""

    def __init__(self, numeric_reader: FastNumericReader | None = None):
        self.numeric_reader = numeric_reader or FastNumericReader()

    @staticmethod
    def _is_button_visible(rgb: np.ndarray) -> tuple[bool, float]:
        """PokerStars active action buttons are saturated crimson/red, orange, or
        emerald-green filled buttons (never dark charcoal or blue desktop chrome)."""
        if rgb.size == 0 or rgb.shape[0] < 8 or rgb.shape[1] < 12:
            return False, 0.0
        arr = rgb.astype(np.float32)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        # PokerStars Mercury/Aurora crimson/red/orange buttons or emerald check/call buttons.
        red_orange = (r >= 105.0) & ((r - b) >= 48.0) & ((r - g) >= 28.0)
        emerald = (g >= 105.0) & ((g - r) >= 32.0) & ((g - b) >= 24.0)
        active_px = red_orange | emerald
        frac = float(active_px.mean())
        return frac >= 0.22, min(0.99, frac * 2.2)

    def read(
        self,
        frame: np.ndarray,
        fold_roi: NormalizedROI,
        call_roi: NormalizedROI,
        raise_roi: NormalizedROI,
        bgr: bool = False,
    ) -> ActionButtonsState:
        fold_rgb = _to_rgb(fold_roi.crop(frame), bgr=bgr)
        call_rgb = _to_rgb(call_roi.crop(frame), bgr=bgr)
        raise_rgb = _to_rgb(raise_roi.crop(frame), bgr=bgr)

        has_fold, fold_conf = self._is_button_visible(fold_rgb)
        has_call, call_conf = self._is_button_visible(call_rgb)
        has_raise, raise_conf = self._is_button_visible(raise_rgb)

        hero_turn = has_call or (has_fold and has_raise)
        if not hero_turn:
            return ActionButtonsState(hero_turn=False, confidence=0.95)

        call_text = ""
        to_call: float | None = None
        is_check = False
        read_conf = max(fold_conf, call_conf, raise_conf)

        if has_call:
            call_text, val, num_conf = self.numeric_reader.read_text_and_value(
                call_rgb, bgr=False, bright_on_dark=True
            )
            lower = call_text.lower()
            if "check" in lower:
                is_check = True
                to_call = 0.0
                read_conf = max(read_conf, 0.95)
            elif val is not None:
                to_call = val
                is_check = val == 0.0
                read_conf = min(read_conf, num_conf) if num_conf > 0 else read_conf

        return ActionButtonsState(
            hero_turn=True,
            has_fold=has_fold,
            has_call_or_check=has_call,
            has_raise=has_raise,
            is_check=is_check,
            to_call_bb=to_call,
            call_text=call_text,
            confidence=round(float(read_conf), 3),
        )


class DealerButtonReader:
    """Finds the PokerStars dealer puck (bright white disk with centered red spade)."""

    def detect_seat(
        self,
        frame: np.ndarray,
        dealer_rois: list[NormalizedROI],
        bgr: bool = False,
    ) -> tuple[int | None, float]:
        if not dealer_rois:
            return None, 0.0
        best_seat: int | None = None
        best_score = 0.0
        second_score = 0.0

        for idx, roi in enumerate(dealer_rois):
            rgb = _to_rgb(roi.crop(frame), bgr=bgr)
            if rgb.size == 0:
                continue
            r = rgb[:, :, 0].astype(np.float32)
            g = rgb[:, :, 1].astype(np.float32)
            b = rgb[:, :, 2].astype(np.float32)
            neutral = (np.abs(r - g) < 28.0) & (np.abs(r - b) < 28.0)
            white = (r >= 175.0) & (g >= 175.0) & (b >= 175.0) & neutral
            red = (r - np.maximum(g, b) >= 40.0) & (r >= 120.0)
            w_frac = float(white.mean())
            r_frac = float(red.mean())

            score = 0.0
            # PokerStars puck: white disk (4%-45%) clearly larger than its centered red spade (1%-12%).
            if 0.04 <= w_frac <= 0.45 and 0.008 <= r_frac <= 0.14 and w_frac >= r_frac * 1.15:
                wy, wx = np.where(white)
                ry, rx = np.where(red)
                h, w = rgb.shape[:2]
                diag = max(1.0, float(np.hypot(h, w)))
                center_dist = float(np.hypot(wy.mean() - ry.mean(), wx.mean() - rx.mean())) / diag
                if center_dist <= 0.22:
                    align_bonus = max(0.0, 1.0 - center_dist * 3.5)
                    score = min(0.7, w_frac * 4.5) + min(0.5, r_frac * 7.5) + 0.35 * align_bonus

            if score > best_score:
                second_score = best_score
                best_score = score
                best_seat = idx
            elif score > second_score:
                second_score = score

        if best_seat is None or best_score < 0.35 or (best_score - second_score) < 0.12:
            return None, 0.0
        conf = min(0.99, 0.72 + (best_score - second_score) * 0.30)
        return best_seat, round(conf, 3)


def count_active_rivals(
    frame: np.ndarray,
    rival_rois: list[NormalizedROI],
    hero_seat_index: int = 0,
    bgr: bool = False,
) -> list[int]:
    """Return seat indices of opponents visibly holding face-down cards."""
    active: list[int] = []
    for idx, roi in enumerate(rival_rois):
        if idx == hero_seat_index:
            continue
        rgb = _to_rgb(roi.crop(frame), bgr=bgr)
        if rgb.size == 0:
            continue
        arr = rgb.astype(np.float32)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        # PokerStars card backs have crisp white border + colored (red/blue) interior.
        white_border = (r >= 195) & (g >= 195) & (b >= 195)
        card_back = ((r - np.maximum(g, b)) >= 25) | ((b - np.maximum(r, g)) >= 25)
        if float(white_border.mean()) >= 0.03 and float(card_back.mean()) >= 0.08:
            active.append(idx)
    return active
