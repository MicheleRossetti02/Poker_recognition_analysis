#!/usr/bin/env python3
"""Minimalist click-through multi-table HUD overlay for simultaneous tournaments.

Design goal for multi-tabling (2..12 open PokerStars tables):
  - NO complex dashboard or heavy window.
  - One tiny click-through mini-pill anchored directly onto EACH open table.
  - Bright, high-contrast 1-glance action badge ONLY when it is Hero's turn on
    that specific table (`READY`); subtle dim preview or hidden otherwise.
  - One thin floating control strip (`~34px` tall) showing table count,
    auto-calibration progress (`X/13`), p95 latency, and 3 tiny toggles
    (`Solo Turno`, `Allinea`, `Pausa`).

Run:
  venv/bin/python multi_overlay_hud.py
  venv/bin/python multi_overlay_hud.py --only-on-turn --anchor hero_top
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from poker_vision_fast.capture import MultiWindowCapture, WindowInfo
from poker_vision_fast.card_reader import DEFAULT_TEMPLATE_PATH
from poker_vision_fast.deck_profiles import DEFAULT_DECKS_DIR
from poker_vision_fast.digit_reader import DEFAULT_DIGIT_TEMPLATE_PATH
from poker_vision_fast.hh_watcher import PokerStarsHHWatcher
from poker_vision_fast.layout import DEFAULT_LAYOUT_PATH, TableLayout, default_pokerstars_layout
from poker_vision_fast.multi_table import MultiTableLiveManager, MultiTableSnapshot
from poker_vision_fast.state_machine import LiveAdvice


@dataclass(frozen=True)
class PillRenderSpec:
    """Pure-Python view-model for one table's minimalist overlay pill."""

    visible: bool
    primary_text: str
    secondary_text: str
    accent_hex: str
    bg_hex: str
    opacity: float


def format_pill_content(advice: LiveAdvice | None, only_on_turn: bool = False) -> PillRenderSpec:
    """Convert LiveAdvice into an ultra-minimal, zero-clutter pill spec."""
    if advice is None or advice.status in ("NO_HAND", "LOW_CONFIDENCE"):
        return PillRenderSpec(
            visible=False,
            primary_text="",
            secondary_text="",
            accent_hex="#64748b",
            bg_hex="#0f141b",
            opacity=0.0,
        )

    if only_on_turn and not advice.hero_turn:
        return PillRenderSpec(
            visible=False,
            primary_text="",
            secondary_text="",
            accent_hex="#64748b",
            bg_hex="#0f141b",
            opacity=0.0,
        )

    # Color-coded by action for instant peripheral recognition across 4-8 tables.
    if advice.action == "raise":
        accent = "#22c55e"  # Green
    elif advice.action == "call":
        accent = "#f59e0b"  # Amber
    elif advice.action == "fold":
        accent = "#ef4444"  # Red
    else:
        accent = "#38bdf8"  # Sky blue (CHECK)

    conf_pct = int(round((advice.overall_confidence or advice.vision_confidence) * 100))
    hero_str = " ".join(advice.hero_cards)

    if advice.hero_turn:
        # High-contrast active turn badge
        primary = f"{advice.label}  · {conf_pct}%"
        parts: list[str] = []
        if advice.equity:
            parts.append(f"eq {advice.equity:.0%}")
        if advice.draws:
            parts.append(f"{advice.draws[0]} ({advice.outs})")
        elif advice.made_hand and advice.street != "preflop":
            parts.append(advice.made_hand)
        else:
            parts.append(f"{advice.position} · {hero_str}")
        if advice.villain_tag:
            parts.append(f"vs {advice.villain_tag.split()[0]}")
        secondary = " · ".join(parts)
        return PillRenderSpec(
            visible=True,
            primary_text=primary,
            secondary_text=secondary,
            accent_hex=accent,
            bg_hex="#0d131a",
            opacity=0.93,
        )

    # Subtle preview pill while waiting for Hero's turn
    primary = f"{advice.position} {hero_str} → {advice.label}"
    secondary = f"pot {advice.pot_bb:.1f}bb · vis {advice.vision_confidence:.0%}"
    return PillRenderSpec(
        visible=True,
        primary_text=primary,
        secondary_text=secondary,
        accent_hex=accent,
        bg_hex="#0d131a",
        opacity=0.68,
    )


def compute_pill_geometry(
    window: WindowInfo,
    anchor: str = "top_left",
    pill_width: int = 232,
    pill_height: int = 48,
) -> tuple[int, int, int, int]:
    """Return logical screen (x, y, w, h) anchored cleanly inside a table window."""
    w = min(pill_width, max(160, int(window.width * 0.42)))
    h = pill_height
    if anchor == "hero_top":
        x = window.x + max(8, (window.width - w) // 2)
        y = window.y + max(34, int(window.height * 0.54))
    elif anchor == "top_right":
        x = window.x + max(8, window.width - w - 12)
        y = window.y + 34
    else:  # "top_left" (default: clear of cards, dealer, pot, and action buttons)
        x = window.x + 12
        y = window.y + 34
    return int(x), int(y), int(w), int(h)


def run_multi_overlay(
    fps: float = 20.0,
    only_on_turn: bool = False,
    anchor: str = "top_left",
    four_color: bool = True,
    hh_dir: str | None = None,
    layout_path: Path = DEFAULT_LAYOUT_PATH,
    template_path: Path = DEFAULT_TEMPLATE_PATH,
    digit_path: Path = DEFAULT_DIGIT_TEMPLATE_PATH,
    decks_dir: Path = DEFAULT_DECKS_DIR,
    max_tables: int = 12,
) -> None:
    from PyQt6.QtCore import Qt, QTimer
    from PyQt6.QtWidgets import QApplication, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

    base_layout = TableLayout.load(layout_path) or default_pokerstars_layout(four_color_deck=four_color)
    hh = PokerStarsHHWatcher([hh_dir] if hh_dir else None)
    capture = MultiWindowCapture(refresh_interval=1.0, max_tables=max_tables)
    manager = MultiTableLiveManager(
        capture=capture,
        base_layout=base_layout,
        template_path=template_path,
        digit_template_path=digit_path,
        decks_dir=decks_dir,
        hh_watcher=hh,
        auto_align=True,
        auto_calibrate=True,
    )
    manager.prime_hh_watcher()

    app = QApplication(sys.argv)
    app.setApplicationName("Poker Coach Multi-Table HUD")

    class TableOverlayPill(QWidget):
        """Tiny click-through pill anchored onto a single poker table window."""

        def __init__(self):
            super().__init__()
            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.Tool
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

            self.lbl_main = QLabel("")
            self.lbl_sub = QLabel("")
            box = QVBoxLayout(self)
            box.setContentsMargins(9, 4, 9, 4)
            box.setSpacing(1)
            box.addWidget(self.lbl_main)
            box.addWidget(self.lbl_sub)

        def apply_spec(self, spec: PillRenderSpec, geom: tuple[int, int, int, int]) -> None:
            if not spec.visible:
                if self.isVisible():
                    self.hide()
                return
            x, y, w, h = geom
            self.setGeometry(x, y, w, h)
            self.setWindowOpacity(spec.opacity)
            self.setStyleSheet(
                f"QWidget {{ background:{spec.bg_hex}; border:2px solid {spec.accent_hex}; border-radius:7px; }}"
            )
            self.lbl_main.setStyleSheet(
                f"color:{spec.accent_hex}; font-size:13px; font-weight:900; border:0; background:transparent;"
            )
            self.lbl_sub.setStyleSheet(
                "color:#cbd5e1; font-size:10px; font-weight:600; border:0; background:transparent;"
            )
            self.lbl_main.setText(spec.primary_text)
            self.lbl_sub.setText(spec.secondary_text)
            if not self.isVisible():
                self.show()

    # Tiny floating control strip (non-intrusive, 34px tall)
    strip = QWidget()
    strip.setWindowTitle("Poker Coach Multi-Table")
    strip.setWindowFlags(
        Qt.WindowType.FramelessWindowHint
        | Qt.WindowType.WindowStaysOnTopHint
        | Qt.WindowType.Tool
    )
    strip.setWindowOpacity(0.90)
    strip.setStyleSheet(
        "QWidget { background:#11161d; color:#e2e8f0; border:1px solid #334155; border-radius:6px; font-size:11px; }"
        "QPushButton { background:#1e293b; color:#f8fafc; border:1px solid #475569; border-radius:4px; padding:3px 8px; font-weight:700; }"
        "QPushButton:hover { background:#334155; }"
    )

    state = {"only_on_turn": bool(only_on_turn), "paused": False}
    status_lbl = QLabel("Tavoli: 0 | Calib: 0/13 | p95: -- ms")
    status_lbl.setStyleSheet("border:0; padding:0 6px; font-weight:700;")

    btn_turn = QPushButton("Solo Turno ON" if only_on_turn else "Solo Turno OFF")
    btn_align = QPushButton("Allinea")
    btn_pause = QPushButton("Pausa")
    btn_quit = QPushButton("✕")

    def toggle_turn():
        state["only_on_turn"] = not state["only_on_turn"]
        btn_turn.setText("Solo Turno ON" if state["only_on_turn"] else "Solo Turno OFF")

    def toggle_pause():
        state["paused"] = not state["paused"]
        btn_pause.setText("Riprendi" if state["paused"] else "Pausa")

    btn_turn.clicked.connect(toggle_turn)
    btn_align.clicked.connect(lambda: manager.realign_all())
    btn_pause.clicked.connect(toggle_pause)
    btn_quit.clicked.connect(app.quit)

    row = QHBoxLayout(strip)
    row.setContentsMargins(6, 4, 6, 4)
    row.setSpacing(6)
    row.addWidget(status_lbl)
    row.addWidget(btn_turn)
    row.addWidget(btn_align)
    row.addWidget(btn_pause)
    row.addWidget(btn_quit)
    strip.move(20, 28)
    strip.show()

    pills: dict[int, TableOverlayPill] = {}

    def tick():
        if state["paused"]:
            return
        snap: MultiTableSnapshot = manager.step()
        active_ids = set(snap.sessions.keys())

        # Remove pills for closed tournament tables
        for wid in [k for k in pills if k not in active_ids]:
            pills[wid].close()
            pills.pop(wid, None)

        for wid, session in snap.sessions.items():
            pill = pills.get(wid)
            if pill is None:
                pill = TableOverlayPill()
                pills[wid] = pill
            spec = format_pill_content(session.last_advice, only_on_turn=state["only_on_turn"])
            geom = compute_pill_geometry(session.window, anchor=anchor)
            pill.apply_spec(spec, geom)

        status_lbl.setText(
            f"Tavoli: {len(snap.sessions)} (turno {len(snap.turn_window_ids)}) | "
            f"Calib: {snap.calibrated_ranks}/{snap.total_ranks} | "
            f"p95: {snap.p95_ms:.1f}ms | HH: {snap.hands_parsed}h"
        )

    timer = QTimer(strip)
    timer.timeout.connect(tick)
    timer.start(max(20, int(1000.0 / max(1.0, float(fps)))))
    sys.exit(app.exec())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Minimalist per-table multi-overlay PokerStars HUD.")
    parser.add_argument("--fps", type=float, default=20.0, help="Refresh frequency (Hz)")
    parser.add_argument("--only-on-turn", action="store_true", help="Show pill ONLY when it is Hero's turn")
    parser.add_argument(
        "--anchor",
        choices=("top_left", "top_right", "hero_top"),
        default="top_left",
        help="Where each pill anchors on its table window",
    )
    parser.add_argument("--two-color", dest="four_color", action="store_false", default=True)
    parser.add_argument("--hh-dir", default=None, help="PokerStars HandHistory directory")
    parser.add_argument("--max-tables", type=int, default=12, help="Max simultaneous tables")
    args = parser.parse_args(argv)
    run_multi_overlay(
        fps=args.fps,
        only_on_turn=args.only_on_turn,
        anchor=args.anchor,
        four_color=args.four_color,
        hh_dir=args.hh_dir,
        max_tables=args.max_tables,
    )


if __name__ == "__main__":
    main()
