#!/usr/bin/env python3
"""Zero-latency deterministic PokerStars live coach (Piano B).

Modes:
  1. Live HUD (default — works at second 0 with Starter Templates + Auto-Align + Live Auto-Calib):
       python3 live_fast.py
       python3 live_fast.py --region 0,0,960,640 --four-color
  2. Headless live terminal mode (no PyQt6 required):
       python3 live_fast.py --headless
  3. Zero-label bulk import from a folder of raw screenshots:
       python3 live_fast.py --import-folder ~/Desktop/screen_poker
       python3 live_fast.py --remap "3=Q,7=K"
  4. Manual one-shot template calibration & ROI visual check from a screenshot:
       python3 live_fast.py --calibrate-image calibration_test.png --hero "Qs 6h" --save-debug debug_rois.png
  5. Offline Day-0 latency & accuracy benchmark:
       python3 live_fast.py --benchmark calibration_test.png --frames 100
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from poker_vision_fast.capture import NativeWindowCapture, ReplayFrameCapture
from poker_vision_fast.card_reader import (
    DEFAULT_TEMPLATE_PATH,
    DeterministicCardReader,
)
from poker_vision_fast.digit_reader import (
    DEFAULT_DIGIT_TEMPLATE_PATH,
    FastNumericReader,
)
from poker_vision_fast.hh_watcher import PokerStarsHHWatcher
from poker_vision_fast.layout import (
    DEFAULT_LAYOUT_PATH,
    TableLayout,
    default_pokerstars_layout,
)
from poker_vision_fast.pipeline import FastLivePipeline
from poker_vision_fast.starter_templates import (
    load_or_build_card_bank,
    load_or_build_digit_bank,
)


def load_or_create_layout(path: Path, four_color: bool | None = None) -> TableLayout:
    layout = TableLayout.load(path)
    if layout is None:
        layout = default_pokerstars_layout(
            four_color_deck=True if four_color is None else four_color
        )
    elif four_color is not None:
        layout.four_color_deck = bool(four_color)
    return layout


def prime_hh_watcher(hh: PokerStarsHHWatcher) -> int:
    """Load historical HH stats into memory and clear pending queue for live calibration.

    Historical hands immediately populate opponent VPIP/PFR/AF stats without
    falsely triggering `LiveAutoCalibrator` on old hands played before startup.
    """
    loaded = hh.poll()
    hh.drain_completed_hands()
    return loaded


def save_roi_debug_image(frame_rgb: np.ndarray, layout: TableLayout, out_path: Path) -> bool:
    """Render all normalized ROIs onto a screenshot so alignment is verifiable in 2s."""
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return False

    img = Image.fromarray(frame_rgb.astype(np.uint8))
    draw = ImageDraw.Draw(img)
    h, w = frame_rgb.shape[:2]

    def box(roi, color, label):
        x1, y1, x2, y2 = roi.to_pixels(w, h)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        draw.text((x1 + 2, max(0, y1 - 12)), label, fill=color)

    for i, r in enumerate(layout.hero_cards):
        box(r, (80, 235, 110), f"H{i+1}")
    for i, r in enumerate(layout.board_cards):
        box(r, (80, 180, 255), f"B{i+1}")
    box(layout.pot_roi, (255, 215, 70), "POT")
    box(layout.hero_stack_roi, (255, 165, 70), "STACK")
    box(layout.action_fold_roi, (255, 90, 90), "FOLD")
    box(layout.action_call_roi, (255, 215, 70), "CALL")
    box(layout.action_raise_roi, (80, 235, 110), "RAISE")
    for i, r in enumerate(layout.dealer_seat_rois):
        box(r, (230, 120, 255), f"D{i}")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path))
    return True


def calibrate_from_image(
    image_path: Path,
    layout: TableLayout,
    template_path: Path,
    hero_cards: list[str],
    board_cards: list[str],
    debug_out: Path | None = None,
) -> int:
    from PIL import Image

    frame = np.asarray(Image.open(str(image_path)).convert("RGB"), dtype=np.uint8)
    bank = load_or_build_card_bank(template_path)
    reader = DeterministicCardReader(
        bank,
        four_color_deck=layout.four_color_deck,
        rank_sub=layout.rank_sub,
        suit_sub=layout.suit_sub,
    )

    added = 0
    for idx, card in enumerate(hero_cards[: len(layout.hero_cards)]):
        if reader.calibrate_card(card, layout.hero_cards[idx].crop(frame), bgr=False):
            added += 1
            print(f"  Calibrated hero[{idx}] = {card}")
    for idx, card in enumerate(board_cards[: len(layout.board_cards)]):
        if reader.calibrate_card(card, layout.board_cards[idx].crop(frame), bgr=False):
            added += 1
            print(f"  Calibrated board[{idx}] = {card}")

    saved = bank.save(template_path)
    print(
        f"Saved {bank.calibrated_rank_count}/13 calibrated ranks "
        f"(+{bank.starter_rank_count} starter) + {len(bank.suit_templates)} suits -> {saved}"
    )
    if debug_out is not None:
        if save_roi_debug_image(frame, layout, debug_out):
            print(f"Saved ROI alignment debug image -> {debug_out}")
    return added


def run_import_folder(args) -> int:
    """Delegate `--import-folder` / `--remap` cleanly to `tools/auto_calibrate_folder.py`."""
    from tools.auto_calibrate_folder import main as import_folder_main

    argv: list[str] = []
    if args.import_folder:
        argv.append(str(args.import_folder))
    argv.extend(["--out", str(args.templates)])
    if args.layout and Path(args.layout).exists():
        argv.extend(["--layout", str(args.layout)])
    if args.hh_dir:
        argv.extend(["--hh-dir", str(args.hh_dir)])
    if args.no_auto_align:
        argv.append("--no-auto-align")
    if args.remap:
        argv.extend(["--remap", str(args.remap)])
    return int(import_folder_main(argv))


def run_benchmark(
    image_path: Path,
    layout: TableLayout,
    template_path: Path,
    frames: int = 120,
    auto_align: bool = True,
) -> None:
    cap = ReplayFrameCapture([image_path], loop=True)
    bank = load_or_build_card_bank(template_path)
    digits = load_or_build_digit_bank(DEFAULT_DIGIT_TEMPLATE_PATH)
    pipe = FastLivePipeline(
        layout=layout,
        template_bank=bank,
        numeric_reader=FastNumericReader(digit_bank=digits, use_apple_vision=False),
        auto_align=auto_align,
        auto_calibrate=False,
        template_path=template_path,
    )

    last_advice = None
    for idx in range(frames):
        frame = cap.grab_rgb()
        if frame is None:
            break
        # Force full read on frame 0, frame 1 (starter 2-frame lock), and every 10th frame.
        last_advice = pipe.process_frame(
            frame, bgr=False, force=(idx == 0 or idx == 1 or idx % 10 == 0)
        )

    stats = pipe.latency_stats()
    cal = pipe.calibration_status()
    print(f"Benchmark ({stats.samples} frames on {image_path.name}):")
    print(
        f"  p50={stats.p50_ms:.2f}ms | p95={stats.p95_ms:.2f}ms | "
        f"p99={stats.p99_ms:.2f}ms | mean={stats.mean_ms:.2f}ms | "
        f"dirty_skip={stats.skip_rate:.0%}"
    )
    print(
        f"  calib={cal['calibrated_ranks']}/13 (starter={cal['starter_ranks']}) | "
        f"align={cal['alignment_method']}"
    )
    if last_advice is not None:
        hero_str = " ".join(last_advice.hero_cards) or "--"
        board_str = " ".join(last_advice.board_cards) or "-"
        print(
            f"  hero={hero_str} | board={board_str} | pos={last_advice.position} | "
            f"pot={last_advice.pot_bb:.1f}bb | stack={last_advice.hero_stack_bb:.1f}bb | "
            f"tier={last_advice.confidence_tier} (vis={last_advice.vision_confidence:.0%}, "
            f"overall={last_advice.overall_confidence:.0%})"
        )
        l1, l2 = last_advice.hud_lines()
        print(f"  HUD line 1: {l1}")
        print(f"  HUD line 2: {l2}")


def _parse_region(text: str | None) -> dict[str, int] | None:
    if not text:
        return None
    parts = [int(p.strip()) for p in text.split(",")]
    if len(parts) != 4:
        raise ValueError("--region must be x,y,width,height")
    return {"x": parts[0], "y": parts[1], "width": parts[2], "height": parts[3]}


def _build_pipeline(args) -> FastLivePipeline:
    layout = load_or_create_layout(Path(args.layout), four_color=args.four_color)
    template_path = Path(args.templates)
    bank = load_or_build_card_bank(template_path)
    digits = load_or_build_digit_bank(DEFAULT_DIGIT_TEMPLATE_PATH)
    hh = PokerStarsHHWatcher([args.hh_dir] if args.hh_dir else None)
    prime_hh_watcher(hh)
    return FastLivePipeline(
        layout=layout,
        template_bank=bank,
        numeric_reader=FastNumericReader(digit_bank=digits, use_apple_vision=True),
        hh_watcher=hh,
        auto_align=not args.no_auto_align,
        auto_calibrate=not args.no_auto_calibrate,
        template_path=template_path,
        digit_template_path=DEFAULT_DIGIT_TEMPLATE_PATH,
    )


def run_headless(args) -> None:
    pipe = _build_pipeline(args)
    capture = NativeWindowCapture(region=_parse_region(args.region))
    interval = 1.0 / max(1.0, float(args.fps))
    last_print = ""
    cal = pipe.calibration_status()
    hh_loaded = pipe.hh_watcher.hands_parsed if pipe.hh_watcher else 0
    print(
        f"Fast Live (headless) started at {args.fps:.0f} Hz | "
        f"Calib {cal['calibrated_ranks']}/13 (+{cal['starter_ranks']} starter) | "
        f"HH loaded {hh_loaded}h | Auto-Align={'ON' if not args.no_auto_align else 'OFF'} | "
        f"Auto-Calib={'ON' if not args.no_auto_calibrate else 'OFF'}. Press Ctrl+C to stop."
    )
    try:
        while True:
            t0 = time.perf_counter()
            frame = capture.grab_rgb()
            if frame is not None:
                advice = pipe.process_frame(frame, bgr=False)
                l1, l2 = advice.hud_lines()
                tier_tag = f"[{advice.confidence_tier}]"
                villain_part = f" | {advice.villain_tag}" if advice.villain_tag else ""
                msg = f"{l1} {tier_tag}{villain_part} || {l2}"
                if msg != last_print:
                    print(f"[{advice.latency_ms:5.2f}ms] {l1} {tier_tag}{villain_part}\n          {l2}")
                    last_print = msg
            elapsed = time.perf_counter() - t0
            if elapsed < interval:
                time.sleep(interval - elapsed)
    except KeyboardInterrupt:
        stats = pipe.latency_stats()
        cal = pipe.calibration_status()
        print(
            f"\nStopped. Latency p50={stats.p50_ms:.2f}ms "
            f"p95={stats.p95_ms:.2f}ms p99={stats.p99_ms:.2f}ms | "
            f"Calib {cal['calibrated_ranks']}/13 (HH matched {cal['hands_matched']})"
        )


def _tier_badge_style(tier: str) -> tuple[str, str]:
    """Return `(fg_color, bg_color)` hex pair for a confidence_tier badge."""
    t = (tier or "LOW").upper()
    if t == "VERY_HIGH":
        return "#072612", "#5ad17a"
    if t == "HIGH":
        return "#062133", "#7cc4ff"
    if t == "MEDIUM":
        return "#2a1d00", "#ffcf5a"
    return "#e8eaed", "#4b5563"


def run_hud(args) -> None:
    from PyQt6.QtCore import Qt, QTimer
    from PyQt6.QtWidgets import (
        QApplication,
        QHBoxLayout,
        QLabel,
        QPushButton,
        QVBoxLayout,
        QWidget,
    )

    pipe = _build_pipeline(args)
    capture = NativeWindowCapture(region=_parse_region(args.region))
    last_frame_holder: dict[str, np.ndarray | None] = {"frame": None}

    app = QApplication(sys.argv)
    app.setApplicationName("Poker Coach Fast Live")

    win = QWidget()
    win.setWindowTitle("Poker Coach Fast Live")
    win.setWindowFlags(
        Qt.WindowType.FramelessWindowHint
        | Qt.WindowType.WindowStaysOnTopHint
        | Qt.WindowType.Tool
    )
    win.setWindowOpacity(0.93)
    win.setStyleSheet(
        "QWidget { background:#10141a; color:#eef2f6; border:1px solid #2e3844; border-radius:8px; }"
    )

    line1 = QLabel("In attesa del tavolo PokerStars...")
    line1.setStyleSheet("font-size:15px; font-weight:800; color:#5ad17a; border:0; padding:4px 6px;")

    tier_badge = QLabel("LOW")
    tier_badge.setStyleSheet(
        "font-size:10px; font-weight:800; color:#e8eaed; background:#4b5563; "
        "border:0; border-radius:4px; padding:2px 6px;"
    )

    top_row = QHBoxLayout()
    top_row.setContentsMargins(2, 0, 2, 0)
    top_row.addWidget(line1, stretch=1)
    top_row.addWidget(tier_badge)

    line2 = QLabel("Zero-latency engine pronto (Starter + Auto-Align + Auto-Calib)")
    line2.setStyleSheet("font-size:12px; color:#c8d0da; border:0; padding:0 8px 4px 8px;")

    villain_lbl = QLabel("")
    villain_lbl.setStyleSheet("font-size:11px; font-weight:700; color:#ffcf5a; border:0; padding:0 8px 3px 8px;")
    villain_lbl.setVisible(False)

    perf = QLabel("lat -- ms | p95 -- ms | skip --% | HH 0h | Calib 0/13")
    perf.setStyleSheet("font-size:10px; color:#7e8a98; border:0; padding:0 6px 2px 6px;")

    align_btn = QPushButton("Auto-Align")
    align_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    align_btn.setStyleSheet(
        "QPushButton { font-size:10px; font-weight:700; color:#d8e2ee; background:#1f2937; "
        "border:1px solid #374151; border-radius:4px; padding:2px 7px; }"
        "QPushButton:hover { background:#2b394d; border-color:#5ad17a; }"
    )

    def on_manual_align():
        frame = last_frame_holder["frame"]
        if frame is None:
            frame = capture.grab_rgb()
        if frame is None:
            perf.setText("Auto-Align: nessun frame disponibile")
            return
        res = pipe.realign_on_frame(frame, bgr=False)
        status = f"{res.method} ({res.confidence:.0%})" if res.aligned else "fallback_base"
        perf.setText(f"Auto-Align: {status} ({res.elapsed_ms:.1f}ms)")

    align_btn.clicked.connect(on_manual_align)

    bottom_row = QHBoxLayout()
    bottom_row.setContentsMargins(2, 0, 2, 0)
    bottom_row.addWidget(perf, stretch=1)
    bottom_row.addWidget(align_btn)

    layout = QVBoxLayout(win)
    layout.setContentsMargins(6, 6, 6, 6)
    layout.setSpacing(2)
    layout.addLayout(top_row)
    layout.addWidget(line2)
    layout.addWidget(villain_lbl)
    layout.addLayout(bottom_row)
    win.resize(520, 104)
    win.move(40, 40)
    win.show()

    def tick():
        frame = capture.grab_rgb()
        if frame is None:
            line1.setText("In attesa finestra PokerStars...")
            return
        last_frame_holder["frame"] = frame
        advice = pipe.process_frame(frame, bgr=False)
        t1, t2 = advice.hud_lines()

        if advice.status == "READY":
            if advice.action == "raise":
                color = "#5ad17a"
            elif advice.action == "fold":
                color = "#ff6b6b"
            elif advice.action == "call":
                color = "#ffcf5a"
            else:
                color = "#7cc4ff"
        elif advice.status == "PREVIEW":
            color = "#7cc4ff"
        elif advice.status == "LOW_CONFIDENCE":
            color = "#f59e0b"
        else:
            color = "#9aa3ad"

        line1.setStyleSheet(f"font-size:15px; font-weight:800; color:{color}; border:0; padding:4px 6px;")
        line1.setText(t1)
        line2.setText(t2)

        fg, bg = _tier_badge_style(advice.confidence_tier)
        tier_badge.setText(advice.confidence_tier)
        tier_badge.setStyleSheet(
            f"font-size:10px; font-weight:800; color:{fg}; background:{bg}; "
            "border:0; border-radius:4px; padding:2px 6px;"
        )

        if advice.villain_tag:
            villain_lbl.setText(f"Villain: {advice.villain_tag}")
            villain_lbl.setVisible(True)
        else:
            villain_lbl.setVisible(False)

        st = pipe.latency_stats()
        cal = pipe.calibration_status()
        hh_count = pipe.hh_watcher.hands_parsed if pipe.hh_watcher else 0
        perf.setText(
            f"lat {advice.latency_ms:.1f}ms | p95 {st.p95_ms:.1f}ms | "
            f"skip {st.skip_rate:.0%} | HH {hh_count}h | Calib {cal['calibrated_ranks']}/13"
        )

    timer = QTimer(win)
    timer.timeout.connect(tick)
    timer.start(max(16, int(1000.0 / max(1.0, float(args.fps)))))
    sys.exit(app.exec())


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-latency deterministic PokerStars coach (Piano B).")
    parser.add_argument("--layout", default=str(DEFAULT_LAYOUT_PATH), help="Normalized ROI JSON path")
    parser.add_argument("--templates", default=str(DEFAULT_TEMPLATE_PATH), help="Card template .npz path")
    parser.add_argument("--region", default=None, help="Manual screen region x,y,width,height")
    parser.add_argument("--hh-dir", default=None, help="PokerStars HandHistory directory")
    parser.add_argument("--fps", type=float, default=25.0, help="Capture frequency (Hz)")
    parser.add_argument("--four-color", dest="four_color", action="store_true", default=None, help="Enable 4-color deck mode")
    parser.add_argument("--two-color", dest="four_color", action="store_false", help="Enable 2-color deck mode")
    parser.add_argument("--no-auto-align", action="store_true", help="Disable automatic ROI alignment on startup/resize")
    parser.add_argument("--no-auto-calibrate", action="store_true", help="Disable live zero-label HH auto-calibration")
    parser.add_argument("--import-folder", default=None, help="Bulk auto-calibrate card templates from a folder of raw screenshots")
    parser.add_argument("--train-media", default=None, help="Auto-train templates from a local video (.mp4/.mkv/.gif), folder, or YouTube/Twitch URL")
    parser.add_argument("--import-gx", action="store_true", help="Auto-import official local PokerStars GX deck assets")
    parser.add_argument("--remap", default="", help="Instant fixup mapping for --import-folder cache, e.g. '3=Q,7=K'")
    parser.add_argument("--multi", action="store_true", help="Launch minimalist per-table multi-overlay HUD for simultaneous tournaments")
    parser.add_argument("--only-on-turn", action="store_true", help="With --multi, show overlay pill ONLY when it is Hero's turn")
    parser.add_argument("--anchor", choices=("top_left", "top_right", "hero_top"), default="top_left", help="With --multi, pill anchor on each table")
    parser.add_argument("--headless", action="store_true", help="Run without PyQt6 HUD")
    parser.add_argument("--calibrate-image", default=None, help="Extract rank/suit templates from a screenshot")
    parser.add_argument("--hero", default="", help="Hero cards for --calibrate-image, e.g. 'Qs 6h'")
    parser.add_argument("--board", default="", help="Board cards for --calibrate-image, e.g. 'Ah Kd 7c'")
    parser.add_argument("--save-debug", default=None, help="Save ROI overlay PNG during calibration")
    parser.add_argument("--benchmark", default=None, help="Run offline latency benchmark on an image")
    parser.add_argument("--frames", type=int, default=120, help="Number of frames for --benchmark")
    args = parser.parse_args()

    if args.import_gx:
        from tools.import_pokerstars_deck import main as import_gx_main

        raise SystemExit(import_gx_main([]))

    if args.train_media:
        from tools.auto_train_from_media import main as train_media_main

        media_argv: list[str] = []
        src = str(args.train_media).strip()
        if src.startswith(("http://", "https://")):
            media_argv.extend(["--url", src])
        else:
            media_argv.append(src)
        media_argv.extend(["--out", str(args.templates), "--set-default"])
        if args.four_color is False:
            media_argv.append("--two-color")
        if args.hh_dir:
            media_argv.extend(["--hh-dir", str(args.hh_dir)])
        if args.no_auto_align:
            media_argv.append("--no-auto-align")
        raise SystemExit(train_media_main(media_argv))

    if args.import_folder or args.remap:
        raise SystemExit(run_import_folder(args))

    if args.multi:
        from multi_overlay_hud import run_multi_overlay

        run_multi_overlay(
            fps=min(25.0, float(args.fps)),
            only_on_turn=bool(args.only_on_turn),
            anchor=args.anchor,
            four_color=True if args.four_color is None else bool(args.four_color),
            hh_dir=args.hh_dir,
            layout_path=Path(args.layout),
            template_path=Path(args.templates),
        )
        return

    if args.calibrate_image:
        layout = load_or_create_layout(Path(args.layout), four_color=args.four_color)
        calibrate_from_image(
            Path(args.calibrate_image),
            layout,
            Path(args.templates),
            hero_cards=args.hero.replace(",", " ").split(),
            board_cards=args.board.replace(",", " ").split(),
            debug_out=Path(args.save_debug) if args.save_debug else None,
        )
        return

    if args.benchmark:
        layout = load_or_create_layout(Path(args.layout), four_color=args.four_color)
        run_benchmark(
            Path(args.benchmark),
            layout,
            Path(args.templates),
            frames=args.frames,
            auto_align=not args.no_auto_align,
        )
        return

    if args.headless:
        run_headless(args)
    else:
        run_hud(args)


if __name__ == "__main__":
    main()
