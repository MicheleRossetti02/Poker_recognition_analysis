#!/usr/bin/env python3
"""Import official PokerStars local deck graphics directly into TemplateBank .npz profiles.

PokerStars stores its local card deck artwork inside the client installation:
  - macOS:   /Applications/PokerStars*.app/Contents/Resources/GX/
             ~/Library/Application Support/PokerStars*/
  - Windows: C:/Program Files (x86)/PokerStars*/Gx/
             %LOCALAPPDATA%/PokerStars*/

Supports both:
  1. Per-card image files named like `As.png`, `10c.bmp`, `Qh.png`, `card_As.png`
  2. Standard 13x4 (or 4x13) sprite-sheet deck images (rows=suits, cols=ranks 2..A or A..K)

Usage:
  python3 tools/import_pokerstars_deck.py                  # Auto-discover PokerStars GX dirs
  python3 tools/import_pokerstars_deck.py /path/to/deck_dir --name pokerstars_simple
  python3 tools/import_pokerstars_deck.py /path/to/deck_sheet.png --sheet --name pokerstars_mercury
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poker_vision_fast.card_reader import (
    DEFAULT_TEMPLATE_PATH,
    RANKS,
    SUITS,
    DeterministicCardReader,
    TemplateBank,
)
from poker_vision_fast.deck_profiles import DEFAULT_DECKS_DIR, DeckProfileRegistry

_CARD_FILE_RE = re.compile(
    r"(?:^|[_\-\s])(10|[2-9TJQKA])([shdc])(?:[_\-\s.]|$)",
    re.IGNORECASE,
)
_SUIT_ORDER_DEFAULT = ("c", "d", "h", "s")
_RANK_ORDER_2_TO_A = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
_RANK_ORDER_A_TO_K = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K")


def discover_pokerstars_gx_dirs() -> list[Path]:
    """Return existing PokerStars client graphics directories on macOS / Windows."""
    candidates: list[Path] = []
    home = Path.home()

    # macOS standard install paths
    apps = Path("/Applications")
    if apps.exists():
        for app in sorted(apps.glob("PokerStars*.app")):
            candidates.append(app / "Contents" / "Resources" / "GX")
            candidates.append(app / "Contents" / "Resources" / "Gx")
            candidates.append(app / "Contents" / "Resources" / "gx")
    app_sup = home / "Library" / "Application Support"
    if app_sup.exists():
        for ps_dir in sorted(app_sup.glob("PokerStars*")):
            candidates.append(ps_dir / "GX")
            candidates.append(ps_dir / "Gx")
            candidates.append(ps_dir / "ImgCache")

    # Windows standard install paths
    for base in (
        Path("C:/Program Files (x86)"),
        Path("C:/Program Files"),
        Path(os.getenv("LOCALAPPDATA", "")),
    ):
        if str(base) and base.exists():
            for ps_dir in sorted(base.glob("PokerStars*")):
                candidates.append(ps_dir / "Gx")
                candidates.append(ps_dir / "GX")

    seen: list[Path] = []
    for p in candidates:
        if p.exists() and p.is_dir() and p not in seen:
            seen.append(p)
    return seen


def _parse_card_from_filename(path: Path) -> str | None:
    m = _CARD_FILE_RE.search(path.stem)
    if not m:
        return None
    r_raw, s_raw = m.group(1).upper(), m.group(2).lower()
    rank = "T" if r_raw == "10" else r_raw
    if rank not in RANKS or s_raw not in SUITS:
        return None
    return f"{rank}{s_raw}"


def import_deck_from_card_images(
    directory: Path,
    rank_sub: tuple[float, float, float, float] = (0.04, 0.04, 0.40, 0.42),
    suit_sub: tuple[float, float, float, float] = (0.04, 0.44, 0.40, 0.36),
) -> tuple[TemplateBank, int]:
    """Scan a directory of individual card images (As.png, 10c.bmp, ...) -> TemplateBank."""
    from PIL import Image

    bank = TemplateBank()
    reader = DeterministicCardReader(bank, rank_sub=rank_sub, suit_sub=suit_sub)
    imported = 0
    exts = {".png", ".bmp", ".jpg", ".jpeg", ".webp"}

    for path in sorted(Path(directory).rglob("*")):
        if not path.is_file() or path.suffix.lower() not in exts:
            continue
        card = _parse_card_from_filename(path)
        if not card:
            continue
        try:
            rgb = np.asarray(Image.open(str(path)).convert("RGB"), dtype=np.uint8)
        except Exception:
            continue
        if reader.calibrate_card(card, rgb, bgr=False):
            imported += 1
    return bank, imported


def import_deck_from_sprite_sheet(
    sheet_path: Path,
    ace_first: bool = False,
    suits: tuple[str, str, str, str] = _SUIT_ORDER_DEFAULT,
    rank_sub: tuple[float, float, float, float] = (0.04, 0.04, 0.40, 0.42),
    suit_sub: tuple[float, float, float, float] = (0.04, 0.44, 0.40, 0.36),
) -> tuple[TemplateBank, int]:
    """Slice a standard 13-column x 4-row card deck sprite sheet into TemplateBank."""
    from PIL import Image

    img = np.asarray(Image.open(str(sheet_path)).convert("RGB"), dtype=np.uint8)
    h, w = img.shape[:2]
    # Support both 13x4 (landscape) and 4x13 (portrait) sprite sheets automatically.
    if w >= h:
        rows, cols = 4, 13
        transposed = False
    else:
        rows, cols = 13, 4
        transposed = True

    cell_h = h / float(rows)
    cell_w = w / float(cols)
    ranks = _RANK_ORDER_A_TO_K if ace_first else _RANK_ORDER_2_TO_A

    bank = TemplateBank()
    reader = DeterministicCardReader(bank, rank_sub=rank_sub, suit_sub=suit_sub)
    imported = 0

    for s_idx, suit in enumerate(suits):
        for r_idx, rank in enumerate(ranks):
            row = r_idx if transposed else s_idx
            col = s_idx if transposed else r_idx
            y1 = int(round(row * cell_h))
            y2 = int(round((row + 1) * cell_h))
            x1 = int(round(col * cell_w))
            x2 = int(round((col + 1) * cell_w))
            cell = img[y1:y2, x1:x2]
            if cell.size > 0 and reader.calibrate_card(f"{rank}{suit}", cell, bgr=False):
                imported += 1
    return bank, imported


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import PokerStars local deck assets into TemplateBank .npz")
    parser.add_argument("source", nargs="?", default=None, help="Deck folder or sprite sheet image (omit to auto-discover)")
    parser.add_argument("--name", default="pokerstars_local", help="Profile name in ~/.poker_fast_decks/")
    parser.add_argument("--sheet", action="store_true", help="Treat source as a 13x4 (or 4x13) card sprite sheet")
    parser.add_argument("--ace-first", action="store_true", help="Sprite sheet rank order A..K instead of 2..A")
    parser.add_argument("--decks-dir", default=str(DEFAULT_DECKS_DIR), help="Deck profiles directory")
    parser.add_argument("--set-default", action="store_true", help="Also write to ~/.poker_fast_templates.npz")
    args = parser.parse_args(argv)

    registry = DeckProfileRegistry(Path(args.decks_dir))

    if args.source:
        src = Path(args.source).expanduser()
        if not src.exists():
            print(f"Errore: percorso non trovato: {src}")
            return 1
        if args.sheet or src.is_file():
            bank, count = import_deck_from_sprite_sheet(src, ace_first=args.ace_first)
        else:
            bank, count = import_deck_from_card_images(src)
        if bank.calibrated_rank_count == 0:
            print(f"Nessuna carta riconosciuta in {src} (immagini elaborate: {count}).")
            return 1
        out = registry.save_profile(args.name, bank)
        print(
            f"Importate {count} carte -> {bank.calibrated_rank_count}/13 rank + "
            f"{len(bank.suit_templates)}/4 semi salvati in {out}"
        )
        if args.set_default:
            bank.save(DEFAULT_TEMPLATE_PATH)
            print(f"Impostato anche come default: {DEFAULT_TEMPLATE_PATH}")
        return 0

    gx_dirs = discover_pokerstars_gx_dirs()
    if not gx_dirs:
        print("Nessuna cartella PokerStars GX trovata automaticamente su questa macchina.")
        print("Passa il percorso manualmente: python3 tools/import_pokerstars_deck.py /percorso/cartella_mazzo")
        return 1

    total_saved = 0
    for gx in gx_dirs:
        print(f"Scansione PokerStars GX: {gx}")
        # Check deck subfolders individually so each deck style gets its own profile!
        deck_root = next((p for p in (gx / "deck", gx / "chips&deck" / "deck", gx) if p.exists()), gx)
        subdirs = [d for d in sorted(deck_root.iterdir()) if d.is_dir()] or [deck_root]
        for sub in subdirs:
            bank, count = import_deck_from_card_images(sub)
            if bank.calibrated_rank_count >= 4:
                prof_name = f"pokerstars_{sub.name}"
                out = registry.save_profile(prof_name, bank)
                print(f"  [OK] {prof_name}: {bank.calibrated_rank_count}/13 rank ({count} carte) -> {out}")
                total_saved += 1
    if total_saved == 0:
        print("Nessun mazzo a file singoli trovato in GX. Se il tema usa sprite-sheet PNG/BMP, passa --sheet <file>.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
