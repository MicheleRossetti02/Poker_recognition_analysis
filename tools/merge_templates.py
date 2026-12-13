#!/usr/bin/env python3
"""Merge two or more calibrated `.npz` TemplateBanks across machines safely.

Example (merging your friend's calibrated bank with yours):
  python3 tools/merge_templates.py friend_templates.npz ~/.poker_fast_templates.npz -o ~/.poker_fast_templates.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poker_vision_fast.card_reader import DEFAULT_TEMPLATE_PATH, TemplateBank
from poker_vision_fast.deck_profiles import merge_template_banks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge calibrated card TemplateBanks safely across machines.")
    parser.add_argument("inputs", nargs="+", help="Two or more .npz TemplateBank files to merge")
    parser.add_argument("-o", "--output", default=str(DEFAULT_TEMPLATE_PATH), help="Output merged .npz path")
    parser.add_argument(
        "--min-ncc",
        type=float,
        default=0.78,
        help="Minimum NCC consistency required to average two calibrated ranks (default 0.78)",
    )
    args = parser.parse_args(argv)

    loaded: list[tuple[Path, TemplateBank]] = []
    for raw in args.inputs:
        p = Path(raw).expanduser()
        bank = TemplateBank.load(p)
        if bank is None:
            print(f"Errore: impossibile caricare {p}")
            return 1
        loaded.append((p, bank))

    current = loaded[0][1]
    for path, nxt in loaded[1:]:
        current, report = merge_template_banks(current, nxt, min_consistency_ncc=args.min_ncc)
        print(
            f"Merged {path.name}: merged={report.ranks_merged}, added={report.ranks_added}, "
            f"conflicts={report.ranks_conflict_skipped or 'none'}, "
            f"total_calibrated={report.total_calibrated_ranks}/13"
        )
        if report.ranks_conflict_skipped:
            print(
                "  Nota: alcuni rank avevano font incompatibili (mazzi diversi). "
                "Per mazzi diversi salvali come profili separati in ~/.poker_fast_decks/!"
            )

    out = current.save(Path(args.output).expanduser())
    print(f"Salvato bank unito ({current.calibrated_rank_count}/13 rank calibrati) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
