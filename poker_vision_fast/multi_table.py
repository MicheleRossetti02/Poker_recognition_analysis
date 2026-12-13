"""Multi-table zero-latency orchestrator for simultaneous PokerStars tournaments.

Manages N open poker tables simultaneously with:
  - One shared `TemplateBank` + `DigitTemplateBank` + `PokerStarsHHWatcher`
    (zero duplicate memory or disk polling).
  - Independent per-table `FastLivePipeline` (`DirtyRectGate` + `auto_align` +
    `LiveTableStateMachine` + per-table `VillainProfile`).
  - Exact multi-table Hand History routing by `tournament_id` / `table_name` so
    live auto-calibration across 4-12 simultaneous tables has zero cross-table
    contamination.
  - Sub-20ms tick latency even with 6-8 tiled tournament tables active.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from poker.engine import VillainProfile

from .capture import MultiFrameCapture, WindowInfo
from .card_reader import DEFAULT_TEMPLATE_PATH, TemplateBank
from .deck_profiles import DEFAULT_DECKS_DIR, DeckProfileRegistry
from .digit_reader import DEFAULT_DIGIT_TEMPLATE_PATH, DigitTemplateBank, FastNumericReader
from .hh_watcher import CompletedHand, PokerStarsHHWatcher
from .layout import TableLayout, default_pokerstars_layout
from .pipeline import FastLivePipeline
from .starter_templates import load_or_build_card_bank, load_or_build_digit_bank
from .state_machine import LiveAdvice


@dataclass
class TableSession:
    """State and pipeline owned by one open poker table window."""

    window: WindowInfo
    pipeline: FastLivePipeline
    last_advice: LiveAdvice | None = None
    last_frame_ts: float = 0.0
    active_deck_profile: str = "default"
    table_players: tuple[str, ...] = ()
    villain_profile: VillainProfile | None = None
    hands_calibrated: int = 0


@dataclass(frozen=True)
class MultiTableSnapshot:
    """One tick result consumed by the minimalist multi-table overlay HUD."""

    sessions: dict[int, TableSession]
    turn_window_ids: list[int]
    tick_ms: float
    p50_ms: float
    p95_ms: float
    calibrated_ranks: int
    total_ranks: int
    hands_parsed: int


class MultiTableLiveManager:
    """Coordinates live vision, calibration, and advice across N open poker tables."""

    def __init__(
        self,
        capture: MultiFrameCapture,
        base_layout: TableLayout | None = None,
        template_bank: TemplateBank | None = None,
        digit_bank: DigitTemplateBank | None = None,
        template_path: Path = DEFAULT_TEMPLATE_PATH,
        digit_template_path: Path = DEFAULT_DIGIT_TEMPLATE_PATH,
        decks_dir: Path = DEFAULT_DECKS_DIR,
        hh_watcher: PokerStarsHHWatcher | None = None,
        auto_align: bool = True,
        auto_calibrate: bool = True,
        use_apple_vision: bool = True,
        hh_poll_interval: float = 2.0,
    ):
        self.capture = capture
        self.base_layout = base_layout or default_pokerstars_layout(four_color_deck=True)
        self.template_path = Path(template_path)
        self.digit_template_path = Path(digit_template_path)
        self.auto_align = bool(auto_align)
        self.auto_calibrate = bool(auto_calibrate)
        self.hh_poll_interval = float(hh_poll_interval)

        self.deck_registry = DeckProfileRegistry(decks_dir)
        self.deck_registry.load_all(include_starter=True)

        self.card_bank = template_bank or load_or_build_card_bank(self.template_path)
        self.digit_bank = digit_bank or load_or_build_digit_bank(self.digit_template_path)
        self.numeric_reader = FastNumericReader(
            digit_bank=self.digit_bank,
            use_apple_vision=use_apple_vision,
        )
        self.hh_watcher = hh_watcher
        self._last_hh_poll: float = 0.0

        self.sessions: dict[int, TableSession] = {}
        self._tick_latencies_ms: deque[float] = deque(maxlen=400)

    def prime_hh_watcher(self) -> int:
        """Load historical opponent stats without feeding old hands to live calibrators."""
        if self.hh_watcher is None:
            return 0
        added = self.hh_watcher.poll()
        self.hh_watcher.drain_completed_hands()
        self._last_hh_poll = time.perf_counter()
        return added

    def _create_session(self, win: WindowInfo) -> TableSession:
        # Clone layout so each table aligns independently to its own chrome/size.
        table_layout = TableLayout.from_dict(self.base_layout.to_dict())
        pipe = FastLivePipeline(
            layout=table_layout,
            template_bank=self.card_bank,
            numeric_reader=self.numeric_reader,
            hh_watcher=None,  # Managed centrally to avoid duplicate polling & cross-table routing
            auto_align=self.auto_align,
            auto_calibrate=self.auto_calibrate,
            template_path=self.template_path,
            digit_template_path=self.digit_template_path,
            use_starter_templates=False,  # Shared bank already loaded
        )
        return TableSession(window=win, pipeline=pipe)

    def _sync_windows(self) -> list[WindowInfo]:
        windows = self.capture.list_tables()
        seen_ids: set[int] = set()
        for win in windows:
            seen_ids.add(win.window_id)
            if win.window_id not in self.sessions:
                self.sessions[win.window_id] = self._create_session(win)
            else:
                self.sessions[win.window_id].window = win
        # Drop closed tables cleanly
        for stale_id in [wid for wid in self.sessions if wid not in seen_ids]:
            self.sessions.pop(stale_id, None)
        return windows

    def _match_hand_to_session(self, hand: CompletedHand) -> TableSession | None:
        """Route a CompletedHand to its exact TableSession with zero cross-table bleed."""
        if not self.sessions:
            return None
        if len(self.sessions) == 1:
            return next(iter(self.sessions.values()))

        # 1. Exact tournament ID match in window title
        tid = (hand.tournament_id or "").strip()
        if tid:
            tid_matches = [
                s for s in self.sessions.values() if tid in (s.window.title or "")
            ]
            if len(tid_matches) == 1:
                return tid_matches[0]

        # 2. Exact table name match in window title
        tname = (hand.table_name or "").strip().lower()
        if tname:
            tname_matches = [
                s for s in self.sessions.values() if tname in (s.window.title or "").lower()
            ]
            if len(tname_matches) == 1:
                return tname_matches[0]
            # Also match base table token before seat/number suffix (e.g. "Klumpkea II")
            base_token = tname.split()[0] if len(tname.split()[0]) >= 5 else ""
            if base_token:
                base_matches = [
                    s for s in self.sessions.values() if base_token in (s.window.title or "").lower()
                ]
                if len(base_matches) == 1:
                    return base_matches[0]

        # 3. Safe fallback: only route if unambiguously 1 session holds a matching hero-suit buffer
        if len(hand.hero_cards) == 2:
            want_suits = [c[1].lower() for c in hand.hero_cards]
            candidates = []
            for s in self.sessions.values():
                cal = s.pipeline.auto_calibrator
                if cal is None:
                    continue
                bufs = list(cal._ring) + ([cal._active] if cal._active is not None else [])
                for buf in bufs:
                    if len(buf.hero_slots) >= 2 and buf.hero_slots[0] and buf.hero_slots[1]:
                        got = [buf.hero_slots[0].suit_hint, buf.hero_slots[1].suit_hint]
                        if got == want_suits:
                            candidates.append(s)
                            break
            if len(candidates) == 1:
                return candidates[0]
        return None

    def _poll_and_route_hh(self, now_perf: float) -> None:
        if self.hh_watcher is None:
            return
        if (now_perf - self._last_hh_poll) < self.hh_poll_interval:
            return
        self._last_hh_poll = now_perf
        self.hh_watcher.poll()
        new_hands = self.hh_watcher.drain_completed_hands()
        if not new_hands:
            return

        for hand in new_hands:
            target = self._match_hand_to_session(hand)
            if target is None:
                continue
            target.table_players = tuple(hand.players)
            target.villain_profile = self.hh_watcher.table_profile(
                exclude_hero=True,
                active_names=hand.players,
            )
            target.pipeline._cached_villain_profile = target.villain_profile
            if target.pipeline.auto_calibrator is not None:
                learned = target.pipeline.auto_calibrator.on_completed_hand(hand)
                if learned > 0:
                    target.hands_calibrated += 1

    def realign_all(self) -> dict[int, str]:
        """Force immediate ROI auto-alignment across all open tables."""
        results: dict[int, str] = {}
        for wid, session in self.sessions.items():
            frame = self.capture.grab_table_rgb(session.window)
            if frame is not None:
                res = session.pipeline.realign_on_frame(frame, bgr=False)
                results[wid] = res.method
        return results

    def step(self, force: bool = False) -> MultiTableSnapshot:
        """Run one multi-table vision + decision tick across all open tables."""
        t0 = time.perf_counter()
        windows = self._sync_windows()
        self._poll_and_route_hh(t0)

        turn_ids: list[int] = []
        # Priority order: tables currently on Hero's turn first, then rest.
        ordered = sorted(
            windows,
            key=lambda w: (
                0
                if (
                    self.sessions[w.window_id].last_advice is not None
                    and self.sessions[w.window_id].last_advice.hero_turn
                )
                else 1
            ),
        )

        for win in ordered:
            session = self.sessions[win.window_id]
            frame = self.capture.grab_table_rgb(win)
            if frame is None:
                continue
            # Auto-select best named deck profile on first valid hand if multiple profiles exist
            if (
                session.active_deck_profile == "default"
                and len(self.deck_registry.profiles) > 1
                and self.card_bank.calibrated_rank_count == 0
            ):
                crops = [r.crop(frame) for r in session.pipeline.layout.hero_cards]
                pname, pbank, pscore = self.deck_registry.select_best_profile(
                    crops, rank_sub=session.pipeline.layout.rank_sub
                )
                if pname != "starter" and pscore >= 0.80:
                    for r, mat in pbank.rank_templates.items():
                        if self.card_bank.rank_source(r) != "calibrated":
                            self.card_bank.set_rank_template(
                                r, mat, source=pbank.rank_source(r), count=pbank.rank_count(r)
                            )
                    for s, mat in pbank.suit_templates.items():
                        self.card_bank.set_suit_template(s, mat, source="pretrained", count=0)
                    session.active_deck_profile = pname

            advice = session.pipeline.process_frame(frame, bgr=False, force=force)
            session.last_advice = advice
            session.last_frame_ts = time.perf_counter()
            if advice.hero_turn:
                turn_ids.append(win.window_id)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._tick_latencies_ms.append(dt_ms)
        ordered_lat = sorted(self._tick_latencies_ms)
        p50 = ordered_lat[len(ordered_lat) // 2]
        p95 = ordered_lat[max(0, min(len(ordered_lat) - 1, int(round(0.95 * (len(ordered_lat) - 1)))))]

        return MultiTableSnapshot(
            sessions=dict(self.sessions),
            turn_window_ids=turn_ids,
            tick_ms=round(dt_ms, 2),
            p50_ms=round(p50, 2),
            p95_ms=round(p95, 2),
            calibrated_ranks=self.card_bank.calibrated_rank_count,
            total_ranks=13,
            hands_parsed=self.hh_watcher.hands_parsed if self.hh_watcher else 0,
        )
