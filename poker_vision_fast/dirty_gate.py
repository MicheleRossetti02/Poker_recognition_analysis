"""Sub-millisecond dirty-rect gate to skip unchanged regions (<0.3 ms)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .layout import NormalizedROI, TableLayout


@dataclass(frozen=True)
class DirtyRegions:
    hero: bool = True
    board: bool = True
    pot: bool = True
    buttons: bool = True
    stack: bool = True
    dealer: bool = True

    @property
    def any_changed(self) -> bool:
        return (
            self.hero
            or self.board
            or self.pot
            or self.buttons
            or self.stack
            or self.dealer
        )


def _signature(frame: np.ndarray, rois: list[NormalizedROI], stride: int = 3) -> np.ndarray:
    """Extract a tiny uint8 vector summarizing the given ROIs."""
    parts = []
    for roi in rois:
        crop = roi.crop(frame)
        if crop.size == 0:
            continue
        sub = crop[::stride, ::stride]
        parts.append(sub.ravel())
    if not parts:
        return np.empty(0, dtype=np.uint8)
    return np.concatenate(parts)


class DirtyRectGate:
    """Detects which logical table regions changed since the last frame.

    Uses mean absolute pixel difference (L1 / SAD) on strided ROI samples so
    idle frames cost ~0.2 ms total instead of running full recognition.
    """

    def __init__(self, threshold: float = 3.2, stride: int = 3):
        self.threshold = float(threshold)
        self.stride = max(1, int(stride))
        self._prev: dict[str, np.ndarray] = {}

    def reset(self) -> None:
        self._prev.clear()

    def _region_changed(self, key: str, sig: np.ndarray) -> bool:
        prev = self._prev.get(key)
        if prev is None or prev.shape != sig.shape:
            self._prev[key] = sig.copy()
            return True
        if sig.size == 0:
            return False
        diff = np.abs(sig.astype(np.int16) - prev.astype(np.int16)).mean()
        if diff >= self.threshold:
            self._prev[key] = sig.copy()
            return True
        return False

    def inspect(self, frame: np.ndarray, layout: TableLayout) -> DirtyRegions:
        return DirtyRegions(
            hero=self._region_changed(
                "hero", _signature(frame, layout.hero_cards, self.stride)
            ),
            board=self._region_changed(
                "board", _signature(frame, layout.board_cards, self.stride)
            ),
            pot=self._region_changed(
                "pot", _signature(frame, [layout.pot_roi], self.stride)
            ),
            buttons=self._region_changed(
                "buttons",
                _signature(
                    frame,
                    [layout.action_fold_roi, layout.action_call_roi, layout.action_raise_roi],
                    self.stride,
                ),
            ),
            stack=self._region_changed(
                "stack", _signature(frame, [layout.hero_stack_roi], self.stride)
            ),
            dealer=self._region_changed(
                "dealer",
                _signature(frame, layout.dealer_seat_rois, max(2, self.stride)),
            )
            if layout.dealer_seat_rois
            else False,
        )
