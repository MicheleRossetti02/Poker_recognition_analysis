"""Zero-disk, Retina-aware single & multi-table frame capture backends (macOS + Windows)."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence

import numpy as np


@dataclass(frozen=True)
class WindowInfo:
    """Metadata and logical screen bounds of one visible poker table window."""

    window_id: int
    title: str
    owner: str
    x: int
    y: int
    width: int
    height: int
    source: str = "unknown"

    @property
    def bounds(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}


class FrameCapture(Protocol):
    """Protocol returning an RGB uint8 (H, W, 3) numpy frame or None."""

    def grab_rgb(self) -> np.ndarray | None: ...


class MultiFrameCapture(Protocol):
    """Protocol enumerating and grabbing frames from multiple open poker tables."""

    def list_tables(self) -> list[WindowInfo]: ...

    def grab_table_rgb(self, window: WindowInfo) -> np.ndarray | None: ...


class ReplayFrameCapture:
    """Offline single-table capture backend for deterministic benchmarks and tests."""

    def __init__(self, frames: Sequence[np.ndarray | str | Path], loop: bool = True):
        self._frames: list[np.ndarray] = []
        for item in frames:
            if isinstance(item, np.ndarray):
                self._frames.append(item)
            else:
                from PIL import Image

                im = Image.open(str(item)).convert("RGB")
                self._frames.append(np.asarray(im, dtype=np.uint8))
        self.loop = loop
        self._idx = 0

    def grab_rgb(self) -> np.ndarray | None:
        if not self._frames:
            return None
        if self._idx >= len(self._frames):
            if not self.loop:
                return None
            self._idx = 0
        frame = self._frames[self._idx]
        self._idx += 1
        return frame


class MultiReplayCapture:
    """Offline multi-table capture simulator for N simultaneous tournament tables."""

    def __init__(
        self,
        tables: Sequence[tuple[WindowInfo, Sequence[np.ndarray | str | Path]]],
        loop: bool = True,
    ):
        self._windows: list[WindowInfo] = []
        self._replays: dict[int, ReplayFrameCapture] = {}
        for win, frames in tables:
            self._windows.append(win)
            self._replays[win.window_id] = ReplayFrameCapture(frames, loop=loop)

    def list_tables(self) -> list[WindowInfo]:
        return list(self._windows)

    def grab_table_rgb(self, window: WindowInfo) -> np.ndarray | None:
        rep = self._replays.get(window.window_id)
        return rep.grab_rgb() if rep is not None else None


class NativeWindowCapture:
    """macOS Quartz / MSS RAM-only capture for a single table (no disk PNG I/O)."""

    def __init__(
        self,
        region: dict[str, int] | None = None,
        preferred_owners: list[str] | None = None,
    ):
        self.region = region
        self._sct = None
        self._win_cap = None
        if region is None:
            try:
                from window_capture import WindowCapture

                self._win_cap = WindowCapture(
                    refresh_interval=1.5,
                    allow_fullscreen_fallback=False,
                    preferred_owners=preferred_owners or ["PokerStars"],
                )
            except Exception:
                self._win_cap = None

    def _ensure_mss(self):
        if self._sct is None:
            import mss

            self._sct = mss.mss()
        return self._sct

    def get_bounds(self) -> dict[str, int] | None:
        if self.region is not None:
            return dict(self.region)
        if self._win_cap is not None:
            return self._win_cap.get_current_bounds()
        return None

    def grab_rgb(self) -> np.ndarray | None:
        if self._win_cap is not None and self._win_cap.is_window_id_capture_available():
            bgra = self._win_cap.capture_window_bgra()
            if bgra is not None and bgra.ndim == 3 and bgra.shape[2] >= 3:
                return bgra[:, :, 2::-1].copy()

        bounds = self.get_bounds()
        if not bounds:
            return None
        try:
            sct = self._ensure_mss()
            roi = {
                "left": int(bounds["x"]),
                "top": int(bounds["y"]),
                "width": int(bounds["width"]),
                "height": int(bounds["height"]),
            }
            raw = np.asarray(sct.grab(roi), dtype=np.uint8)
            if raw.ndim == 3 and raw.shape[2] >= 3:
                return raw[:, :, 2::-1].copy()
        except Exception:
            return None
        return None


_EXCLUDED_OWNERS = ("safari", "chrome", "firefox", "edge", "opera", "brave", "arc")
_EXCLUDED_TITLES = (
    "lobby",
    "registrazione",
    "registration",
    "cashier",
    "cassa",
    "account",
    "impostazioni",
    "settings",
    "bonus",
    "deposit",
    "withdraw",
    "poker coach",
    "seleziona",
)
_POKER_KEYWORDS = (
    "pokerstars",
    "no limit hold",
    "nlhe",
    "plo",
    "torneo",
    "tournament",
    "tavolo",
    "table",
    "power path",
    "spin & go",
    "zoom",
    "ggpoker",
    "888poker",
    "winamax",
)


def is_poker_table_window(title: str, owner: str, width: int, height: int) -> bool:
    """Filter out lobbies, cashiers, browsers, overlays, and tiny popups."""
    if width < 320 or height < 240:
        return False
    t_low = (title or "").lower()
    o_low = (owner or "").lower()
    if any(ex in o_low for ex in _EXCLUDED_OWNERS):
        return False
    if any(ex in t_low for ex in _EXCLUDED_TITLES):
        # Allow a table whose tournament name contains e.g. "table" unless it's clearly lobby/overlay.
        if "poker coach" in t_low or "lobby" in t_low or "cassa" in t_low or "cashier" in t_low:
            return False
        if not any(tok in t_low for tok in ("nlhe", "hold'em", "tavolo", "table", "blinds", "buys")):
            return False
    combined = f"{t_low} {o_low}"
    return any(kw in combined for kw in _POKER_KEYWORDS)


class MultiWindowCapture:
    """Simultaneously discovers and captures ALL open PokerStars tables (macOS + Windows).

    - On macOS: lists all Quartz windows & grabs each table directly by window_id
      via `CGWindowListCreateImage` (immune to overlapping windows and our HUD overlays!).
    - On Windows: enumerates all visible top-level windows via `ctypes.windll.user32`
      and grabs each table's client bounds via `mss` in RAM (~2ms).
    - Optional `manual_regions`: list of `{"x","y","width","height","title"}` dicts
      for fixed tiled multi-table grids on any OS.
    """

    def __init__(
        self,
        refresh_interval: float = 1.0,
        max_tables: int = 12,
        manual_regions: Sequence[Mapping[str, object]] | None = None,
    ):
        self.refresh_interval = float(refresh_interval)
        self.max_tables = max(1, int(max_tables))
        self.manual_regions = list(manual_regions or [])
        self._last_scan: float = 0.0
        self._cached_windows: list[WindowInfo] = []
        self._sct = None
        self._quartz = None
        self._quartz_window_img_ok = False
        try:
            import Quartz

            self._quartz = Quartz
            self._quartz_window_img_ok = all(
                hasattr(Quartz, attr)
                for attr in (
                    "CGWindowListCreateImage",
                    "kCGWindowListOptionIncludingWindow",
                    "kCGWindowImageBoundsIgnoreFraming",
                    "CGRectNull",
                    "CGImageGetWidth",
                    "CGImageGetHeight",
                    "CGImageGetBytesPerRow",
                    "CGImageGetDataProvider",
                    "CGDataProviderCopyData",
                )
            )
        except Exception:
            self._quartz = None

    def _ensure_mss(self):
        if self._sct is None:
            import mss

            self._sct = mss.mss()
        return self._sct

    def _list_macos_quartz(self) -> list[WindowInfo]:
        if self._quartz is None:
            return []
        q = self._quartz
        raw_list = (
            q.CGWindowListCopyWindowInfo(q.kCGWindowListOptionOnScreenOnly, q.kCGNullWindowID)
            or []
        )
        out: list[WindowInfo] = []
        for win in raw_list:
            if int(win.get("kCGWindowLayer", 0)) != 0:
                continue
            b = win.get("kCGWindowBounds", {})
            w = int(b.get("Width", 0))
            h = int(b.get("Height", 0))
            title = str(win.get("kCGWindowName", "") or "")
            owner = str(win.get("kCGWindowOwnerName", "") or "")
            if not is_poker_table_window(title, owner, w, h):
                continue
            out.append(
                WindowInfo(
                    window_id=int(win.get("kCGWindowNumber", 0)),
                    title=title,
                    owner=owner,
                    x=int(b.get("X", 0)),
                    y=int(b.get("Y", 0)),
                    width=w,
                    height=h,
                    source="quartz",
                )
            )
        return out[: self.max_tables]

    def _list_windows_win32(self) -> list[WindowInfo]:
        if sys.platform != "win32":
            return []
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            out: list[WindowInfo] = []

            @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            def enum_cb(hwnd, _lparam):
                if not user32.IsWindowVisible(hwnd):
                    return True
                length = user32.GetWindowTextLengthW(hwnd)
                if length <= 0:
                    return True
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                title = buf.value
                rect = wintypes.RECT()
                if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                    return True
                w = int(rect.right - rect.left)
                h = int(rect.bottom - rect.top)
                if is_poker_table_window(title, "", w, h):
                    out.append(
                        WindowInfo(
                            window_id=int(hwnd),
                            title=title,
                            owner="PokerStars",
                            x=int(rect.left),
                            y=int(rect.top),
                            width=w,
                            height=h,
                            source="win32",
                        )
                    )
                return True

            user32.EnumWindows(enum_cb, 0)
            return out[: self.max_tables]
        except Exception:
            return []

    def list_tables(self, force: bool = False) -> list[WindowInfo]:
        if self.manual_regions:
            return [
                WindowInfo(
                    window_id=idx + 1,
                    title=str(r.get("title", f"Table {idx + 1}")),
                    owner="manual",
                    x=int(r["x"]),
                    y=int(r["y"]),
                    width=int(r["width"]),
                    height=int(r["height"]),
                    source="manual",
                )
                for idx, r in enumerate(self.manual_regions[: self.max_tables])
            ]

        now = time.monotonic()
        if not force and (now - self._last_scan) < self.refresh_interval:
            return list(self._cached_windows)
        self._last_scan = now

        if self._quartz is not None:
            self._cached_windows = self._list_macos_quartz()
        elif sys.platform == "win32":
            self._cached_windows = self._list_windows_win32()
        else:
            self._cached_windows = []
        return list(self._cached_windows)

    def _grab_quartz_window_rgb(self, window_id: int) -> np.ndarray | None:
        if not self._quartz_window_img_ok or self._quartz is None:
            return None
        q = self._quartz
        try:
            cg_image = q.CGWindowListCreateImage(
                q.CGRectNull,
                q.kCGWindowListOptionIncludingWindow,
                int(window_id),
                q.kCGWindowImageBoundsIgnoreFraming,
            )
            if cg_image is None:
                return None
            w = int(q.CGImageGetWidth(cg_image))
            h = int(q.CGImageGetHeight(cg_image))
            if w <= 0 or h <= 0:
                return None
            bpr = int(q.CGImageGetBytesPerRow(cg_image))
            provider = q.CGImageGetDataProvider(cg_image)
            raw = q.CGDataProviderCopyData(provider) if provider is not None else None
            if raw is None:
                return None
            buf = np.frombuffer(raw, dtype=np.uint8)
            expected = bpr * h
            if buf.size < expected or w * 4 > bpr:
                return None
            bgra = buf[:expected].reshape((h, bpr))[:, : w * 4].reshape((h, w, 4))
            return bgra[:, :, 2::-1].copy()
        except Exception:
            return None

    def grab_table_rgb(self, window: WindowInfo) -> np.ndarray | None:
        if window.source == "quartz":
            rgb = self._grab_quartz_window_rgb(window.window_id)
            if rgb is not None:
                return rgb
        try:
            sct = self._ensure_mss()
            roi = {
                "left": int(window.x),
                "top": int(window.y),
                "width": int(window.width),
                "height": int(window.height),
            }
            raw = np.asarray(sct.grab(roi), dtype=np.uint8)
            if raw.ndim == 3 and raw.shape[2] >= 3:
                return raw[:, :, 2::-1].copy()
        except Exception:
            return None
        return None
