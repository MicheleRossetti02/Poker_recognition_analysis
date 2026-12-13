"""Resolution- and Retina-independent normalized table layouts (0.0..1.0)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np

DEFAULT_LAYOUT_PATH = Path.home() / ".poker_fast_layout.json"


@dataclass(frozen=True)
class NormalizedROI:
    """Rectangle in normalized [0.0, 1.0] table-relative coordinates."""

    x: float
    y: float
    w: float
    h: float

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        """Convert normalized ROI to clamped integer (x1, y1, x2, y2) pixels."""
        x1 = max(0, min(width - 1, int(round(self.x * width))))
        y1 = max(0, min(height - 1, int(round(self.y * height))))
        x2 = max(x1 + 1, min(width, int(round((self.x + self.w) * width))))
        y2 = max(y1 + 1, min(height, int(round((self.y + self.h) * height))))
        return x1, y1, x2, y2

    def crop(self, frame: np.ndarray) -> np.ndarray:
        """Zero-copy NumPy view of this ROI from an (H, W, C) or (H, W) frame."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self.to_pixels(w, h)
        return frame[y1:y2, x1:x2]

    def sub_roi(self, rx: float, ry: float, rw: float, rh: float) -> "NormalizedROI":
        """Return a child ROI defined relative to this ROI."""
        return NormalizedROI(
            x=self.x + self.w * rx,
            y=self.y + self.h * ry,
            w=self.w * rw,
            h=self.h * rh,
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "x": round(float(self.x), 5),
            "y": round(float(self.y), 5),
            "w": round(float(self.w), 5),
            "h": round(float(self.h), 5),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "NormalizedROI":
        return cls(
            x=float(data["x"]),
            y=float(data["y"]),
            w=float(data.get("w", data.get("width", 0.0))),
            h=float(data.get("h", data.get("height", 0.0))),
        )

    @classmethod
    def from_pixels(
        cls,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        frame_w: float,
        frame_h: float,
    ) -> "NormalizedROI":
        fw = max(1.0, float(frame_w))
        fh = max(1.0, float(frame_h))
        left = min(x1, x2)
        top = min(y1, y2)
        return cls(
            x=max(0.0, min(1.0, left / fw)),
            y=max(0.0, min(1.0, top / fh)),
            w=max(0.001, min(1.0, abs(x2 - x1) / fw)),
            h=max(0.001, min(1.0, abs(y2 - y1) / fh)),
        )


@dataclass
class TableLayout:
    """Complete normalized ROI map for a digital poker table."""

    name: str
    max_seats: int
    hero_seat_index: int
    four_color_deck: bool
    hero_cards: list[NormalizedROI]
    board_cards: list[NormalizedROI]
    pot_roi: NormalizedROI
    hero_stack_roi: NormalizedROI
    action_fold_roi: NormalizedROI
    action_call_roi: NormalizedROI
    action_raise_roi: NormalizedROI
    dealer_seat_rois: list[NormalizedROI] = field(default_factory=list)
    rival_cards_rois: list[NormalizedROI] = field(default_factory=list)
    # Relative sub-crops inside the width-anchored top-left card index region.
    rank_sub: tuple[float, float, float, float] = (0.01, 0.03, 0.39, 0.50)
    suit_sub: tuple[float, float, float, float] = (0.01, 0.49, 0.38, 0.46)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "max_seats": self.max_seats,
            "hero_seat_index": self.hero_seat_index,
            "four_color_deck": self.four_color_deck,
            "hero_cards": [r.to_dict() for r in self.hero_cards],
            "board_cards": [r.to_dict() for r in self.board_cards],
            "pot_roi": self.pot_roi.to_dict(),
            "hero_stack_roi": self.hero_stack_roi.to_dict(),
            "action_fold_roi": self.action_fold_roi.to_dict(),
            "action_call_roi": self.action_call_roi.to_dict(),
            "action_raise_roi": self.action_raise_roi.to_dict(),
            "dealer_seat_rois": [r.to_dict() for r in self.dealer_seat_rois],
            "rival_cards_rois": [r.to_dict() for r in self.rival_cards_rois],
            "rank_sub": list(self.rank_sub),
            "suit_sub": list(self.suit_sub),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "TableLayout":
        return cls(
            name=str(data.get("name", "custom")),
            max_seats=int(data.get("max_seats", 6)),
            hero_seat_index=int(data.get("hero_seat_index", 0)),
            four_color_deck=bool(data.get("four_color_deck", True)),
            hero_cards=[NormalizedROI.from_dict(r) for r in data["hero_cards"]],
            board_cards=[NormalizedROI.from_dict(r) for r in data["board_cards"]],
            pot_roi=NormalizedROI.from_dict(data["pot_roi"]),
            hero_stack_roi=NormalizedROI.from_dict(data["hero_stack_roi"]),
            action_fold_roi=NormalizedROI.from_dict(data["action_fold_roi"]),
            action_call_roi=NormalizedROI.from_dict(data["action_call_roi"]),
            action_raise_roi=NormalizedROI.from_dict(data["action_raise_roi"]),
            dealer_seat_rois=[
                NormalizedROI.from_dict(r) for r in data.get("dealer_seat_rois", [])
            ],
            rival_cards_rois=[
                NormalizedROI.from_dict(r) for r in data.get("rival_cards_rois", [])
            ],
            rank_sub=tuple(float(v) for v in data.get("rank_sub", (0.01, 0.03, 0.39, 0.50))),
            suit_sub=tuple(float(v) for v in data.get("suit_sub", (0.01, 0.49, 0.38, 0.46))),
        )

    def save(self, path: Path = DEFAULT_LAYOUT_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path = DEFAULT_LAYOUT_PATH) -> "TableLayout | None":
        path = Path(path)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return cls.from_dict(data)
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            return None
        return None


def default_pokerstars_layout(four_color_deck: bool = True) -> TableLayout:
    """Default normalized layout for PokerStars IT 6-max Mercury/Aurora theme.

    Calibrated empirically against `calibration_test.png` and real PokerStars
    Mercury/Carbon 6-max tables. Fine-tune once with `live_fast.py --calibrate-image`
    if your PokerStars theme/window chrome differs slightly.
    """
    return TableLayout(
        name="pokerstars_it_6max",
        max_seats=6,
        hero_seat_index=0,  # Bottom-center seat (clockwise order: 0=Hero..5=Bottom-Right)
        four_color_deck=four_color_deck,
        # Hero cards: top half visible above hero nameplate (x ~0.43..0.56, y ~0.64..0.71)
        hero_cards=[
            NormalizedROI(0.432, 0.638, 0.062, 0.072),
            NormalizedROI(0.498, 0.638, 0.062, 0.072),
        ],
        # Board cards: 5 evenly spaced slots in center band with generous top margin
        # so trim_card_slot_to_face snaps cleanly onto the white card paper edge
        # while staying strictly disjoint from pot_roi above.
        board_cards=[
            NormalizedROI(0.326, 0.358, 0.064, 0.135),
            NormalizedROI(0.3932, 0.358, 0.064, 0.135),
            NormalizedROI(0.4604, 0.358, 0.064, 0.135),
            NormalizedROI(0.5276, 0.358, 0.064, 0.135),
            NormalizedROI(0.5948, 0.358, 0.064, 0.135),
        ],
        # "Piatto: X,X BB" centered above the board (strictly above board_cards y=0.358)
        pot_roi=NormalizedROI(0.410, 0.312, 0.180, 0.042),
        # Hero stack ("56,1 BB") below hero nickname
        hero_stack_roi=NormalizedROI(0.445, 0.742, 0.145, 0.048),
        # Bottom-right action buttons (Fold | Check/Chiama X BB | Punta/Rilancia)
        action_fold_roi=NormalizedROI(0.495, 0.885, 0.155, 0.095),
        action_call_roi=NormalizedROI(0.658, 0.885, 0.160, 0.095),
        action_raise_roi=NormalizedROI(0.825, 0.885, 0.160, 0.095),
        # Dealer button search zones per seat (clockwise from 0=Hero bottom-center):
        # 0: Hero (bottom), 1: Bottom-Left, 2: Top-Left, 3: Top-Center, 4: Top-Right, 5: Bottom-Right
        dealer_seat_rois=[
            NormalizedROI(0.365, 0.600, 0.075, 0.085),  # Seat 0 (Hero)
            NormalizedROI(0.220, 0.510, 0.085, 0.090),  # Seat 1 (Bottom-Left)
            NormalizedROI(0.220, 0.270, 0.085, 0.090),  # Seat 2 (Top-Left)
            NormalizedROI(0.440, 0.215, 0.095, 0.075),  # Seat 3 (Top-Center)
            NormalizedROI(0.680, 0.270, 0.085, 0.090),  # Seat 4 (Top-Right)
            NormalizedROI(0.680, 0.510, 0.085, 0.090),  # Seat 5 (Bottom-Right)
        ],
        # Rival hole card back zones (same seat order 0..5, seat 0 unused for rivals)
        rival_cards_rois=[
            NormalizedROI(0.432, 0.638, 0.128, 0.072),  # Seat 0 (Hero)
            NormalizedROI(0.130, 0.560, 0.145, 0.060),  # Seat 1 (Bottom-Left)
            NormalizedROI(0.050, 0.340, 0.145, 0.060),  # Seat 2 (Top-Left)
            NormalizedROI(0.400, 0.120, 0.145, 0.060),  # Seat 3 (Top-Center)
            NormalizedROI(0.760, 0.340, 0.145, 0.060),  # Seat 4 (Top-Right)
            NormalizedROI(0.715, 0.560, 0.145, 0.060),  # Seat 5 (Bottom-Right)
        ],
    )
