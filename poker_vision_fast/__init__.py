"""Zero-latency deterministic poker vision package (Piano B).

Designed specifically for digital poker clients (PokerStars IT/EN) where card
glyphs, suit colors, action buttons, pot labels and dealer buttons are rendered
deterministically:
  - Normalized 0..1 table coordinates (Retina 2x / window-resize invariant)
  - Dirty-rect pixel gate (<0.3ms skip on unchanged frames)
  - Deterministic card reader (4-color/2-color suit + vectorized NCC rank)
  - Direct pot & action-button reader (exact to_call + turn detection, no EasyOCR)
  - Live PokerStars Hand History file watcher (100% accurate opponent VPIP/PFR)
  - Strict confidence gate + coherent state machine + sub-5ms cached engine
"""

from .layout import NormalizedROI, TableLayout, default_pokerstars_layout
from .dirty_gate import DirtyRectGate
from .card_reader import CardRead, DeterministicCardReader, TemplateBank, trim_card_slot_to_face
from .digit_reader import (
    ActionButtonReader,
    ActionButtonsState,
    DealerButtonReader,
    FastNumericReader,
    parse_bb_amount,
)
from .starter_templates import (
    build_starter_card_bank,
    build_starter_digit_bank,
    load_or_build_card_bank,
    load_or_build_digit_bank,
)
from .auto_align import (
    AlignmentResult,
    auto_align_layout,
    detect_felt_bounds,
    detect_hero_card_twins,
    shift_and_scale_layout,
)
from .auto_calibrate import AutoCalibStats, LiveAutoCalibrator
from .hh_watcher import (
    CompletedHand,
    OpponentStats,
    PokerStarsHHWatcher,
    parse_completed_hand,
    parse_hand_history_block,
)
from .state_machine import LiveAdvice, LiveTableStateMachine, TableFrameObservation
from .capture import (
    FrameCapture,
    MultiFrameCapture,
    MultiReplayCapture,
    MultiWindowCapture,
    NativeWindowCapture,
    ReplayFrameCapture,
    WindowInfo,
    is_poker_table_window,
)
from .deck_profiles import (
    DEFAULT_DECKS_DIR,
    DeckProfileRegistry,
    MergeReport,
    merge_template_banks,
)
from .multi_table import MultiTableLiveManager, MultiTableSnapshot, TableSession
from .pipeline import FastLivePipeline, LatencyStats

__all__ = [
    "NormalizedROI",
    "TableLayout",
    "default_pokerstars_layout",
    "DirtyRectGate",
    "CardRead",
    "DeterministicCardReader",
    "TemplateBank",
    "trim_card_slot_to_face",
    "FastNumericReader",
    "ActionButtonReader",
    "ActionButtonsState",
    "DealerButtonReader",
    "parse_bb_amount",
    "build_starter_card_bank",
    "build_starter_digit_bank",
    "load_or_build_card_bank",
    "load_or_build_digit_bank",
    "AlignmentResult",
    "auto_align_layout",
    "detect_hero_card_twins",
    "detect_felt_bounds",
    "shift_and_scale_layout",
    "AutoCalibStats",
    "LiveAutoCalibrator",
    "CompletedHand",
    "OpponentStats",
    "PokerStarsHHWatcher",
    "parse_completed_hand",
    "parse_hand_history_block",
    "TableFrameObservation",
    "LiveAdvice",
    "LiveTableStateMachine",
    "FastLivePipeline",
    "LatencyStats",
    "WindowInfo",
    "FrameCapture",
    "MultiFrameCapture",
    "ReplayFrameCapture",
    "MultiReplayCapture",
    "NativeWindowCapture",
    "MultiWindowCapture",
    "is_poker_table_window",
    "DEFAULT_DECKS_DIR",
    "DeckProfileRegistry",
    "MergeReport",
    "merge_template_banks",
    "TableSession",
    "MultiTableSnapshot",
    "MultiTableLiveManager",
]
