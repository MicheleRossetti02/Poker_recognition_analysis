"""Zero-label live self-calibration from PokerStars Hand History completions.

Runs passively alongside the fast deterministic vision pipeline:
  1. `observe_frame()` snapshots crisp, quality-gated hero/board/stack crops
     into a 6-hand in-memory ring buffer, detecting hand transitions visually
     (empty <-> present or hero glyph NCC < 0.85) without requiring already-
     calibrated rank templates.
  2. `on_completed_hand()` matches newly finished HH records against buffered
     crops under strict safety guards (no Run-It-Twice, ordered suit lock on
     both hero cards + every visible board card, unique buffer match, mature
     template outlier rejection >= 0.72 NCC) and cleanly replaces synthetic
     starter templates with exact client pixels before atomic disk save.
"""

from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Protocol, Sequence

import numpy as np

from .card_reader import (
    CardRead,
    DeterministicCardReader,
    RANK_SHAPE,
    RANKS,
    SUITS,
    TemplateBank,
    _normalize_vector,
    _to_rgb,
)
from .digit_reader import DigitTemplateBank, _segment_bright_glyphs
from .layout import TableLayout


class CompletedHandLike(Protocol):
    """Duck-typed interface for completed hand records (decoupled from hh_watcher)."""

    hand_id: str
    hero_cards: tuple[str, ...]
    board_cards: tuple[str, ...]
    pot_bb: float
    hero_name: str | None


@dataclass
class CapturedSlotCrop:
    """Quality-gated visual snapshot of one card slot."""

    slot_type: str  # "hero" | "board"
    slot_index: int
    rank_mask: np.ndarray
    suit: str
    suit_conf: float
    suit_mask: np.ndarray | None
    white_ratio: float
    bg_lum: float
    ink_ratio: float
    quality: float
    timestamp: float


@dataclass
class HandCaptureBuffer:
    """In-RAM visual snapshots collected during one observed hand."""

    started_at: float
    last_seen_at: float
    hero_crops: dict[int, CapturedSlotCrop] = field(default_factory=dict)
    board_crops: dict[int, CapturedSlotCrop] = field(default_factory=dict)
    hero_stack_crop: np.ndarray | None = None
    pot_crop: np.ndarray | None = None
    matched_hand_id: str | None = None

    @property
    def hero_suits(self) -> tuple[str, str] | None:
        c0 = self.hero_crops.get(0)
        c1 = self.hero_crops.get(1)
        if c0 is None or c1 is None:
            return None
        return (c0.suit, c1.suit)


@dataclass
class AutoCalibStats:
    """Live telemetry counters for zero-label self-calibration."""

    hands_observed: int = 0
    hands_matched: int = 0
    hands_skipped: int = 0
    rank_samples_added: int = 0
    ranks_upgraded_from_starter: int = 0
    digit_samples_added: int = 0
    saves: int = 0
    last_skip_reason: str = ""
    calibrated_ranks: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "hands_observed": self.hands_observed,
            "hands_matched": self.hands_matched,
            "hands_skipped": self.hands_skipped,
            "rank_samples_added": self.rank_samples_added,
            "ranks_upgraded_from_starter": self.ranks_upgraded_from_starter,
            "digit_samples_added": self.digit_samples_added,
            "saves": self.saves,
            "last_skip_reason": self.last_skip_reason,
            "calibrated_ranks": self.calibrated_ranks,
        }


def _mask_ncc(a: np.ndarray, b: np.ndarray) -> float:
    va = _normalize_vector(a)
    vb = _normalize_vector(b)
    if not np.any(va) or not np.any(vb):
        return 0.0
    return float(np.dot(va, vb))


def _is_valid_card_str(card: str) -> bool:
    if not isinstance(card, str) or len(card) != 2:
        return False
    return card[0].upper() in RANKS and card[1].lower() in SUITS


def _atomic_save_bank(bank: TemplateBank | DigitTemplateBank, path: Path) -> None:
    """Write `.npz` to a sibling temp file and atomically `os.replace()` into `path`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Suffix MUST end in .npz because np.savez_compressed appends .npz otherwise.
    tmp = target.with_name(f".{target.stem}.tmp.{os.getpid()}.npz")
    try:
        bank.save(tmp)
        os.replace(str(tmp), str(target))
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


class LiveAutoCalibrator:
    """Zero-label self-calibrator pairing visual slot crops with completed HH records."""

    def __init__(
        self,
        card_bank: TemplateBank,
        digit_bank: DigitTemplateBank | None = None,
        card_bank_path: Path | None = None,
        digit_bank_path: Path | None = None,
        four_color_deck: bool = True,
        max_ring_size: int = 6,
        min_white_ratio: float = 0.30,
        min_bg_lum: float = 190.0,
        min_suit_conf: float = 0.85,
        transition_ncc: float = 0.85,
        min_mature_ncc: float = 0.72,
        mature_count: int = 3,
    ):
        self.card_bank = card_bank
        self.digit_bank = digit_bank
        self.card_bank_path = Path(card_bank_path) if card_bank_path is not None else None
        self.digit_bank_path = Path(digit_bank_path) if digit_bank_path is not None else None
        self.four_color_deck = bool(four_color_deck)
        self.min_white_ratio = float(min_white_ratio)
        self.min_bg_lum = float(min_bg_lum)
        self.min_suit_conf = float(min_suit_conf)
        self.transition_ncc = float(transition_ncc)
        self.min_mature_ncc = float(min_mature_ncc)
        self.mature_count = int(mature_count)

        self._active_buffer: HandCaptureBuffer | None = None
        self._ring: deque[HandCaptureBuffer] = deque(maxlen=max(1, int(max_ring_size)))
        self._processed_hand_ids: deque[str] = deque(maxlen=64)
        self.stats = AutoCalibStats(calibrated_ranks=card_bank.calibrated_rank_count)

    def _capture_slot(
        self,
        reader: DeterministicCardReader,
        slot_img: np.ndarray,
        slot_type: str,
        slot_index: int,
        now: float,
    ) -> tuple[bool, CapturedSlotCrop | None]:
        """Extract and quality-gate one slot crop. Returns `(present, crop_or_None)`."""
        feats = reader.extract_clean_card_features(slot_img, bgr=False)
        present = bool(feats["present"])
        if not present:
            return False, None

        white_ratio = float(feats["white_ratio"])
        bg_lum = float(feats["bg_lum"])
        rank_mask = feats["rank_mask"]
        ink_ratio = float(feats["rank_ink_ratio"])
        suit = feats["suit"]
        suit_conf = float(feats["suit_conf"])
        suit_mask = feats["suit_mask"]

        if (
            white_ratio < self.min_white_ratio
            or bg_lum < self.min_bg_lum
            or rank_mask is None
            or not (0.04 <= ink_ratio <= 0.72)
            or suit is None
            or suit_conf < self.min_suit_conf
        ):
            return True, None

        quality = (
            0.35 * min(1.0, white_ratio / 0.65)
            + 0.30 * min(1.0, (bg_lum - 180.0) / 75.0)
            + 0.35 * suit_conf
        )
        return True, CapturedSlotCrop(
            slot_type=slot_type,
            slot_index=slot_index,
            rank_mask=rank_mask.astype(np.float32, copy=True),
            suit=str(suit),
            suit_conf=suit_conf,
            suit_mask=suit_mask.astype(np.float32, copy=True) if suit_mask is not None else None,
            white_ratio=white_ratio,
            bg_lum=bg_lum,
            ink_ratio=ink_ratio,
            quality=quality,
            timestamp=now,
        )

    def _archive_active(self) -> None:
        if self._active_buffer is not None and len(self._active_buffer.hero_crops) == 2:
            self._ring.append(self._active_buffer)
        self._active_buffer = None

    def _is_new_hand_visually(
        self,
        buf: HandCaptureBuffer,
        new_hero: dict[int, CapturedSlotCrop],
    ) -> bool:
        if 0 not in new_hero or 1 not in new_hero:
            return False
        if 0 not in buf.hero_crops or 1 not in buf.hero_crops:
            return False
        for idx in (0, 1):
            old_c = buf.hero_crops[idx]
            new_c = new_hero[idx]
            if old_c.suit != new_c.suit:
                return True
            if _mask_ncc(old_c.rank_mask, new_c.rank_mask) < self.transition_ncc:
                return True
        return False

    def observe_frame(
        self,
        frame_rgb: np.ndarray,
        layout: TableLayout,
        hero_reads: Sequence[CardRead] | None = None,
        board_reads: Sequence[CardRead] | None = None,
        now: float | None = None,
        bgr: bool = False,
    ) -> None:
        """Inspect one frame, detect visual hand transitions, and snapshot crisp crops."""
        del hero_reads, board_reads  # Visual capture is independent of current rank predictions.
        ts = float(now) if now is not None else time.monotonic()
        rgb = _to_rgb(frame_rgb, bgr=bgr)
        if rgb.ndim < 3 or rgb.size == 0 or len(layout.hero_cards) < 2:
            return

        reader = DeterministicCardReader(
            self.card_bank,
            four_color_deck=self.four_color_deck,
            rank_sub=layout.rank_sub,
            suit_sub=layout.suit_sub,
        )

        # 1. Inspect hero slots
        hero_present = [False, False]
        new_hero_crops: dict[int, CapturedSlotCrop] = {}
        for idx in (0, 1):
            slot_img = layout.hero_cards[idx].crop(rgb)
            present, crop = self._capture_slot(reader, slot_img, "hero", idx, ts)
            hero_present[idx] = present
            if crop is not None:
                new_hero_crops[idx] = crop

        # Hero cards disappeared -> archive finished hand visual buffer.
        if not hero_present[0] and not hero_present[1]:
            if self._active_buffer is not None:
                self._archive_active()
            return

        # Detect empty -> present OR visually distinct new hero cards.
        if self._active_buffer is None:
            if len(new_hero_crops) == 2:
                self._active_buffer = HandCaptureBuffer(started_at=ts, last_seen_at=ts)
                self.stats.hands_observed += 1
            else:
                return
        elif len(new_hero_crops) == 2 and self._is_new_hand_visually(self._active_buffer, new_hero_crops):
            self._archive_active()
            self._active_buffer = HandCaptureBuffer(started_at=ts, last_seen_at=ts)
            self.stats.hands_observed += 1

        buf = self._active_buffer
        buf.last_seen_at = ts

        for idx, crop in new_hero_crops.items():
            prev = buf.hero_crops.get(idx)
            if prev is None or crop.quality > prev.quality:
                buf.hero_crops[idx] = crop

        # 2. Inspect board slots (0..4)
        for idx, roi in enumerate(layout.board_cards[:5]):
            slot_img = roi.crop(rgb)
            present, crop = self._capture_slot(reader, slot_img, "board", idx, ts)
            if present and crop is not None:
                prev = buf.board_crops.get(idx)
                if prev is None or crop.quality > prev.quality:
                    buf.board_crops[idx] = crop

        # 3. Snapshot hero stack ROI once per hand (initial starting stack matches HH `stacks_bb`)
        if buf.hero_stack_crop is None and layout.hero_stack_roi is not None:
            stack_crop = layout.hero_stack_roi.crop(rgb)
            if stack_crop.size > 0 and stack_crop.shape[0] >= 8 and stack_crop.shape[1] >= 12:
                buf.hero_stack_crop = stack_crop.copy()

        if buf.pot_crop is None and layout.pot_roi is not None:
            pot_crop = layout.pot_roi.crop(rgb)
            if pot_crop.size > 0 and pot_crop.shape[0] >= 8 and pot_crop.shape[1] >= 12:
                buf.pot_crop = pot_crop.copy()

    def _buffer_matches_hand(
        self,
        buf: HandCaptureBuffer,
        hero_cards: tuple[str, str],
        board_cards: tuple[str, ...],
    ) -> bool:
        """Ordered suit lock across both hero cards and every visible board slot."""
        if buf.matched_hand_id is not None:
            return False
        hero_suits = buf.hero_suits
        if hero_suits is None:
            return False
        expected_hero_suits = (hero_cards[0][1].lower(), hero_cards[1][1].lower())
        if hero_suits != expected_hero_suits:
            return False

        for idx, b_crop in buf.board_crops.items():
            if idx < 0 or idx >= len(board_cards):
                return False
            if b_crop.suit != board_cards[idx][1].lower():
                return False
        return True

    def _calibrate_digits_from_stack(
        self,
        stack_crop: np.ndarray,
        stack_bb: float,
    ) -> int:
        """Self-calibrate DigitTemplateBank from hero_stack_roi when digit count matches."""
        if self.digit_bank is None or stack_bb < 0.0:
            return 0
        glyphs = _segment_bright_glyphs(stack_crop, bright_on_dark=True)
        if not glyphs:
            return 0

        # Separate non-punctuation glyphs and track inter-word space before "BB".
        non_punct: list[tuple[np.ndarray, dict[str, float]]] = []
        for g, met in glyphs:
            if not DigitTemplateBank.is_baseline_punctuation(met):
                non_punct.append((g, met))
        if not non_punct:
            return 0

        # Detect trailing "BB" suffix (two final glyphs preceded by a word gap).
        digit_glyphs = non_punct
        bb_glyphs: list[np.ndarray] = []
        if len(non_punct) >= 3:
            b1_met = non_punct[-2][1]
            prev_x2 = non_punct[-3][1]["x2"]
            gap_to_bb = b1_met["x1"] - prev_x2
            median_w = max(b1_met.get("median_char_w", 6.0), 1.0)
            if gap_to_bb > 0.42 * median_w:
                digit_glyphs = non_punct[:-2]
                bb_glyphs = [non_punct[-2][0], non_punct[-1][0]]

        # Candidate canonical PokerStars digit strings for `stack_bb`:
        # e.g. 56.1 -> "561", 18.0 -> "18" (or "180" if formatted with 1 decimal).
        candidates: list[str] = []
        rounded_1 = round(float(stack_bb), 1)
        if abs(rounded_1 - round(rounded_1)) < 1e-6:
            candidates.append(str(int(round(rounded_1))))
            candidates.append(f"{rounded_1:.1f}".replace(".", ""))
        else:
            candidates.append(f"{rounded_1:.1f}".replace(".", ""))
        rounded_2 = round(float(stack_bb), 2)
        s2 = f"{rounded_2:.2f}".replace(".", "")
        if s2 not in candidates:
            candidates.append(s2)

        matched_digits: str | None = None
        for cand in candidates:
            if len(cand) == len(digit_glyphs) and cand.isdigit():
                matched_digits = cand
                break
        if matched_digits is None:
            return 0

        added = 0
        for ch, (g_mask, _) in zip(matched_digits, digit_glyphs):
            if (
                self.digit_bank.char_source(ch) == "calibrated"
                and self.digit_bank.char_count(ch) >= self.mature_count
            ):
                if self.digit_bank.match_char_score(ch, g_mask) < self.min_mature_ncc:
                    continue
            if self.digit_bank.add_sample(ch, g_mask):
                added += 1

        for g_mask in bb_glyphs:
            if (
                self.digit_bank.char_source("B") == "calibrated"
                and self.digit_bank.char_count("B") >= self.mature_count
            ):
                if self.digit_bank.match_char_score("B", g_mask) < self.min_mature_ncc:
                    continue
            if self.digit_bank.add_sample("B", g_mask):
                added += 1

        return added

    def on_completed_hand(self, hand: CompletedHandLike | object, now: float | None = None) -> int:
        """Match a completed HH hand to buffered visual crops and update templates.

        Returns the total number of rank + digit samples accepted.
        """
        del now
        # Guard 1: Skip Run-It-Twice hands (board crops can show two runouts).
        if bool(getattr(hand, "is_run_it_twice", False)):
            self.stats.hands_skipped += 1
            self.stats.last_skip_reason = "run_it_twice"
            return 0

        hand_id = str(getattr(hand, "hand_id", "") or "").strip()
        if hand_id and hand_id in self._processed_hand_ids:
            self.stats.hands_skipped += 1
            self.stats.last_skip_reason = "duplicate_hand_id"
            return 0

        raw_hero = tuple(getattr(hand, "hero_cards", ()) or ())
        if len(raw_hero) != 2 or not all(_is_valid_card_str(c) for c in raw_hero):
            self.stats.hands_skipped += 1
            self.stats.last_skip_reason = "invalid_hero_cards"
            return 0
        hero_cards = (raw_hero[0][0].upper() + raw_hero[0][1].lower(), raw_hero[1][0].upper() + raw_hero[1][1].lower())
        if hero_cards[0] == hero_cards[1]:
            self.stats.hands_skipped += 1
            self.stats.last_skip_reason = "duplicate_hero_cards"
            return 0

        raw_board = tuple(getattr(hand, "board_cards", ()) or ())
        board_cards = tuple(
            c[0].upper() + c[1].lower() for c in raw_board if _is_valid_card_str(c)
        )

        # Collect candidate buffers: archived ring + active buffer.
        candidates: list[HandCaptureBuffer] = list(self._ring)
        if self._active_buffer is not None:
            candidates.append(self._active_buffer)

        matches = [b for b in candidates if self._buffer_matches_hand(b, hero_cards, board_cards)]
        if len(matches) == 0:
            self.stats.hands_skipped += 1
            self.stats.last_skip_reason = "no_matching_buffer"
            return 0

        # Guard 3: Unique match guard — reject ambiguous suit matches!
        if len(matches) > 1:
            self.stats.hands_skipped += 1
            self.stats.last_skip_reason = "ambiguous_buffer"
            return 0

        buf = matches[0]
        buf.matched_hand_id = hand_id or f"matched_{self.stats.hands_matched + 1}"
        if hand_id:
            self._processed_hand_ids.append(hand_id)

        # Pair crops with ground-truth cards (2 hero + visible board slots).
        paired: list[tuple[str, CapturedSlotCrop]] = [
            (hero_cards[0], buf.hero_crops[0]),
            (hero_cards[1], buf.hero_crops[1]),
        ]
        for idx, b_crop in sorted(buf.board_crops.items()):
            if 0 <= idx < len(board_cards):
                paired.append((board_cards[idx], b_crop))

        card_added = 0
        for card_str, crop in paired:
            rank = card_str[0]
            suit = card_str[1]
            was_starter = self.card_bank.rank_source(rank) == "starter"

            # Guard 4: Mature-template outlier rejection (NCC >= 0.72 when count >= 3).
            if (
                self.card_bank.rank_source(rank) == "calibrated"
                and self.card_bank.rank_count(rank) >= self.mature_count
            ):
                ncc = self.card_bank.match_rank_score(rank, crop.rank_mask)
                if ncc < self.min_mature_ncc:
                    continue

            # Guard 5: Clean starter replacement (handled inside add_rank_mask).
            if self.card_bank.add_rank_mask(rank, crop.rank_mask):
                card_added += 1
                self.stats.rank_samples_added += 1
                if was_starter:
                    self.stats.ranks_upgraded_from_starter += 1
            if crop.suit_mask is not None:
                self.card_bank.add_suit_mask(suit, crop.suit_mask)

        # Optional DigitTemplateBank self-calibration from hero_stack_roi.
        digit_added = 0
        if self.digit_bank is not None and buf.hero_stack_crop is not None:
            stacks_bb = getattr(hand, "stacks_bb", None)
            hero_name = getattr(hand, "hero_name", None)
            if isinstance(stacks_bb, Mapping) and hero_name and hero_name in stacks_bb:
                try:
                    stack_val = float(stacks_bb[hero_name])
                    digit_added = self._calibrate_digits_from_stack(buf.hero_stack_crop, stack_val)
                    self.stats.digit_samples_added += digit_added
                except (TypeError, ValueError):
                    pass

        self.stats.hands_matched += 1
        self.stats.calibrated_ranks = self.card_bank.calibrated_rank_count

        # Guard 6: Atomic save to disk whenever templates improve.
        if card_added > 0 and self.card_bank_path is not None:
            _atomic_save_bank(self.card_bank, self.card_bank_path)
            self.stats.saves += 1
        if digit_added > 0 and self.digit_bank is not None and self.digit_bank_path is not None:
            _atomic_save_bank(self.digit_bank, self.digit_bank_path)
            self.stats.saves += 1

        return card_added + digit_added
