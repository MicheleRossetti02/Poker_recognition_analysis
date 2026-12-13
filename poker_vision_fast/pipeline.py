"""End-to-end zero-latency deterministic vision pipeline (Piano B)."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from poker.engine import VillainProfile

from .auto_align import AlignmentResult, auto_align_layout
from .auto_calibrate import LiveAutoCalibrator
from .card_reader import (
    DEFAULT_TEMPLATE_PATH,
    CardRead,
    DeterministicCardReader,
    TemplateBank,
    _to_rgb,
)
from .deck_profiles import DeckProfileRegistry
from .digit_reader import (
    DEFAULT_DIGIT_TEMPLATE_PATH,
    ActionButtonReader,
    ActionButtonsState,
    DealerButtonReader,
    FastNumericReader,
    count_active_rivals,
)
from .dirty_gate import DirtyRectGate
from .hh_watcher import PokerStarsHHWatcher
from .layout import TableLayout, default_pokerstars_layout
from .starter_templates import load_or_build_card_bank, load_or_build_digit_bank
from .state_machine import LiveAdvice, LiveTableStateMachine, TableFrameObservation


@dataclass
class LatencyStats:
    samples: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    skip_rate: float


class FastLivePipeline:
    """Processes live RGB/BGR frames end-to-end in ~1-15 ms (0.2 ms when idle)."""

    def __init__(
        self,
        layout: TableLayout | None = None,
        template_bank: TemplateBank | None = None,
        card_reader: DeterministicCardReader | None = None,
        numeric_reader: FastNumericReader | None = None,
        state_machine: LiveTableStateMachine | None = None,
        hh_watcher: PokerStarsHHWatcher | None = None,
        dirty_threshold: float = 3.2,
        auto_align: bool = True,
        auto_calibrate: bool = True,
        template_path: Path = DEFAULT_TEMPLATE_PATH,
        digit_template_path: Path = DEFAULT_DIGIT_TEMPLATE_PATH,
        use_starter_templates: bool = True,
        auto_deck_select: bool = True,
    ):
        self._base_layout = layout or default_pokerstars_layout()
        self.layout = self._base_layout
        self.template_path = Path(template_path)
        self.digit_template_path = Path(digit_template_path)
        self.use_starter_templates = bool(use_starter_templates)

        if template_bank is not None:
            self.bank = template_bank
        elif card_reader is not None:
            self.bank = card_reader.bank
        elif self.use_starter_templates:
            self.bank = load_or_build_card_bank(self.template_path)
        else:
            self.bank = TemplateBank()

        self.card_reader = card_reader or DeterministicCardReader(
            self.bank,
            four_color_deck=self.layout.four_color_deck,
            rank_sub=self.layout.rank_sub,
            suit_sub=self.layout.suit_sub,
        )

        # Day-0 automatic pretrained PokerStars deck selector (<0.5 ms, runs once
        # when completely uncalibrated and >=2 live cards become visible).
        self.auto_deck_select_enabled = bool(
            auto_deck_select and self.use_starter_templates and self.bank.calibrated_rank_count == 0
        )
        self._deck_registry: DeckProfileRegistry | None = None
        self._deck_selected: bool = not self.auto_deck_select_enabled
        self.active_deck_profile: str = (
            "local" if self.bank.calibrated_rank_count > 0 else "starter"
        )

        if numeric_reader is not None:
            self.numeric_reader = numeric_reader
        else:
            digit_bank = (
                load_or_build_digit_bank(self.digit_template_path)
                if self.use_starter_templates
                else None
            )
            self.numeric_reader = FastNumericReader(digit_bank=digit_bank)

        self.button_reader = ActionButtonReader(self.numeric_reader)
        self.dealer_reader = DealerButtonReader()
        self.dirty_gate = DirtyRectGate(threshold=dirty_threshold)
        self.state_machine = state_machine or LiveTableStateMachine()
        self.hh_watcher = hh_watcher

        # Auto-alignment state (runs once per resolution + optional 5s NO_HAND retry).
        self.auto_align_enabled = bool(auto_align)
        self._aligned_frame_shape: tuple[int, int] | None = None
        self._last_no_hand_since: float | None = None
        self._last_realign_attempt: float = 0.0
        self.last_alignment: AlignmentResult | None = None

        # Zero-label live self-calibrator (paired with HH watcher completions).
        self.auto_calibrate_enabled = bool(auto_calibrate)
        self.auto_calibrator: LiveAutoCalibrator | None = (
            LiveAutoCalibrator(
                card_bank=self.bank,
                digit_bank=self.numeric_reader.digit_bank,
                card_bank_path=self.template_path,
                digit_bank_path=self.digit_template_path,
                four_color_deck=self.layout.four_color_deck,
            )
            if self.auto_calibrate_enabled
            else None
        )

        # Cached VillainProfile refreshed only on HH poll updates (0.00ms per frame).
        self._last_hh_hands_parsed: int = (
            hh_watcher.hands_parsed if hh_watcher is not None else 0
        )
        self._cached_villain_profile: VillainProfile | None = (
            hh_watcher.table_profile(exclude_hero=True)
            if (hh_watcher is not None and hh_watcher.hands_parsed > 0)
            else None
        )

        # Last ROI readings cached across unchanged frames.
        self._last_hero_reads: list[CardRead] = []
        self._last_board_reads: list[CardRead] = []
        self._last_buttons = ActionButtonsState(hero_turn=False)
        self._last_pot: tuple[float | None, float] = (None, 0.0)
        self._last_stack: float | None = None
        self._last_dealer: tuple[int | None, float] = (None, 0.0)
        self._last_rivals: list[int] = []
        self._last_advice: LiveAdvice | None = None
        self._last_hh_poll: float = 0.0

        self._latencies_ms: deque[float] = deque(maxlen=500)
        self._total_frames: int = 0
        self._skipped_frames: int = 0

    def _maybe_select_pretrained_deck(self, frame_rgb: np.ndarray) -> None:
        """Auto-pick the best matching bundled/user PokerStars deck once cards appear."""
        if self._deck_selected or not self.auto_deck_select_enabled:
            return
        crops: list[np.ndarray] = []
        for roi in (*self.layout.hero_cards, *self.layout.board_cards):
            crop = roi.crop(frame_rgb)
            if self.card_reader.is_card_present(crop):
                crops.append(crop)
        if len(crops) < 2:
            return
        if self._deck_registry is None:
            self._deck_registry = DeckProfileRegistry()
            self._deck_registry.load_all(include_starter=True, include_pretrained=True)
        name, best_bank, score = self._deck_registry.select_best_profile(
            crops, rank_sub=self.layout.rank_sub, min_score=0.76
        )
        self._deck_selected = True
        if name != "starter" and score >= 0.76:
            # Copy pretrained masks into `self.bank` so any shared references stay valid.
            for r, mat in best_bank.rank_templates.items():
                self.bank.set_rank_template(
                    r, mat, source=best_bank.rank_source(r), count=best_bank.rank_count(r)
                )
            for s, mat in best_bank.suit_templates.items():
                self.bank.set_suit_template(s, mat, source="pretrained", count=0)
            self.active_deck_profile = name

    def reset(self) -> None:
        self.dirty_gate.reset()
        self._last_advice = None
        self._aligned_frame_shape = None
        self._last_no_hand_since = None

    def realign_on_frame(self, frame: np.ndarray, bgr: bool = False) -> AlignmentResult:
        """Run automatic ROI alignment on `frame` and update `self.layout` if locked."""
        frame_rgb = _to_rgb(frame, bgr=bgr)
        res = auto_align_layout(frame_rgb, base=self._base_layout, bgr=False)
        self.last_alignment = res
        if frame_rgb.ndim >= 2:
            self._aligned_frame_shape = (int(frame_rgb.shape[0]), int(frame_rgb.shape[1]))
        self._last_realign_attempt = time.perf_counter()
        if res.aligned:
            self.layout = res.layout
            self.card_reader.rank_sub = self.layout.rank_sub
            self.card_reader.suit_sub = self.layout.suit_sub
            self.dirty_gate.reset()
        return res

    def calibration_status(self) -> dict[str, object]:
        """Return live template calibration & auto-alignment telemetry."""
        hands_matched = (
            self.auto_calibrator.stats.hands_matched
            if self.auto_calibrator is not None
            else 0
        )
        alignment_method = (
            self.last_alignment.method
            if self.last_alignment is not None
            else ("disabled" if not self.auto_align_enabled else "pending")
        )
        return {
            "calibrated_ranks": self.bank.calibrated_rank_count,
            "starter_ranks": self.bank.starter_rank_count,
            "hands_matched": hands_matched,
            "alignment_method": alignment_method,
            "deck_profile": self.active_deck_profile,
        }

    def process_frame(self, frame: np.ndarray, bgr: bool = False, force: bool = False) -> LiveAdvice:
        t0 = time.perf_counter()
        self._total_frames += 1

        # Poll local PokerStars Hand History every ~2 seconds (<0.2 ms).
        if self.hh_watcher is not None and (t0 - self._last_hh_poll) >= 2.0:
            prev_hands = self.hh_watcher.hands_parsed
            self.hh_watcher.poll()
            self._last_hh_poll = t0
            if (
                self.hh_watcher.hands_parsed > prev_hands
                or self.hh_watcher.hands_parsed > self._last_hh_hands_parsed
            ):
                self._last_hh_hands_parsed = self.hh_watcher.hands_parsed
                new_hands = self.hh_watcher.drain_completed_hands()
                if self.auto_calibrator is not None:
                    for completed in new_hands:
                        self.auto_calibrator.on_completed_hand(completed)
                self._cached_villain_profile = self.hh_watcher.table_profile(exclude_hero=True)
            elif self._cached_villain_profile is None and self.hh_watcher.hands_parsed > 0:
                self._cached_villain_profile = self.hh_watcher.table_profile(exclude_hero=True)

        # Auto-align once on first frame, on window resize, or every >=5s during persistent NO_HAND.
        if self.auto_align_enabled and frame.ndim >= 2:
            cur_shape = (int(frame.shape[0]), int(frame.shape[1]))
            need_initial = self._aligned_frame_shape != cur_shape
            need_no_hand_retry = (
                self._last_advice is not None
                and self._last_advice.status == "NO_HAND"
                and self._last_no_hand_since is not None
                and (t0 - self._last_no_hand_since) >= 5.0
                and (t0 - self._last_realign_attempt) >= 5.0
            )
            if need_initial or need_no_hand_retry:
                self.realign_on_frame(frame, bgr=bgr)
                if need_no_hand_retry:
                    self._last_no_hand_since = t0

        dirty = self.dirty_gate.inspect(frame, self.layout)
        if not force and not dirty.any_changed and self._last_advice is not None:
            self._skipped_frames += 1
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self._latencies_ms.append(dt_ms)
            self._last_advice.latency_ms = round(dt_ms, 2)
            return self._last_advice

        if not self._deck_selected and (force or dirty.hero or dirty.board):
            self._maybe_select_pretrained_deck(_to_rgb(frame, bgr=bgr))

        if force or dirty.hero:
            self._last_hero_reads = [
                self.card_reader.read_slot(roi.crop(frame), bgr=bgr)
                for roi in self.layout.hero_cards
            ]

        if force or dirty.board:
            self._last_board_reads = [
                self.card_reader.read_slot(roi.crop(frame), bgr=bgr)
                for roi in self.layout.board_cards
            ]

        if self.auto_calibrator is not None and (dirty.hero or dirty.board):
            frame_rgb = _to_rgb(frame, bgr=bgr)
            self.auto_calibrator.observe_frame(
                frame_rgb,
                self.layout,
                self._last_hero_reads,
                self._last_board_reads,
            )

        if force or dirty.buttons:
            self._last_buttons = self.button_reader.read(
                frame,
                self.layout.action_fold_roi,
                self.layout.action_call_roi,
                self.layout.action_raise_roi,
                bgr=bgr,
            )

        if force or dirty.pot:
            _, pot_val, pot_conf = self.numeric_reader.read_text_and_value(
                self.layout.pot_roi.crop(frame), bgr=bgr, bright_on_dark=True
            )
            if pot_val is not None:
                self._last_pot = (pot_val, pot_conf)

        if force or dirty.stack:
            _, stack_val, _ = self.numeric_reader.read_text_and_value(
                self.layout.hero_stack_roi.crop(frame), bgr=bgr, bright_on_dark=True
            )
            if stack_val is not None and stack_val > 0.0:
                self._last_stack = stack_val

        if force or dirty.dealer or dirty.hero:
            self._last_dealer = self.dealer_reader.detect_seat(
                frame, self.layout.dealer_seat_rois, bgr=bgr
            )
            self._last_rivals = count_active_rivals(
                frame,
                self.layout.rival_cards_rois,
                hero_seat_index=self.layout.hero_seat_index,
                bgr=bgr,
            )

        obs = TableFrameObservation(
            hero_reads=self._last_hero_reads,
            board_reads=self._last_board_reads,
            buttons=self._last_buttons,
            pot_bb=self._last_pot[0],
            pot_conf=self._last_pot[1],
            hero_stack_bb=self._last_stack,
            dealer_seat=self._last_dealer[0],
            dealer_conf=self._last_dealer[1],
            active_rival_seats=self._last_rivals,
            hero_seat_index=self.layout.hero_seat_index,
            max_seats=self.layout.max_seats,
            villain_profile=self._cached_villain_profile,
        )
        advice = self.state_machine.update(obs)

        if advice.status == "NO_HAND":
            if self._last_no_hand_since is None:
                self._last_no_hand_since = t0
        else:
            self._last_no_hand_since = None

        dt_ms = (time.perf_counter() - t0) * 1000.0
        advice.latency_ms = round(dt_ms, 2)
        self._latencies_ms.append(dt_ms)
        self._last_advice = advice
        return advice

    def latency_stats(self) -> LatencyStats:
        if not self._latencies_ms:
            return LatencyStats(0, 0.0, 0.0, 0.0, 0.0, 0.0)
        ordered = sorted(self._latencies_ms)

        def pct(p: float) -> float:
            idx = max(0, min(len(ordered) - 1, int(round((p / 100.0) * (len(ordered) - 1)))))
            return round(ordered[idx], 2)

        return LatencyStats(
            samples=len(ordered),
            p50_ms=pct(50),
            p95_ms=pct(95),
            p99_ms=pct(99),
            mean_ms=round(sum(ordered) / len(ordered), 2),
            skip_rate=round(self._skipped_frames / max(1, self._total_frames), 3),
        )
