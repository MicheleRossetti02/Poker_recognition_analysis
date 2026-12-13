"""Multi-deck template profile registry, auto-deck selector, and cross-machine merger.

Allows:
  - Keeping separate named card-deck profiles (e.g. pokerstars_classic,
    pokerstars_simple, pokerstars_4color) in `~/.poker_fast_decks/`.
  - Auto-selecting the best matching deck profile in <0.5 ms from live crops.
  - Safely merging `.npz` template banks collected on different machines
    (e.g. friend's PC + your Mac) using weighted sample counts and NCC
    consistency checks so incompatible fonts are never corrupted together.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from .card_reader import (
    DEFAULT_RANK_SUB,
    RANKS,
    SUITS,
    TemplateBank,
    _normalize_vector,
    _subcrop,
    _to_rgb,
    card_index_region,
    extract_glyph_mask,
    trim_card_slot_to_face,
)
from .starter_templates import build_starter_card_bank

DEFAULT_DECKS_DIR = Path.home() / ".poker_fast_decks"
PRETRAINED_DECKS_DIR = Path(__file__).resolve().parent / "pretrained"


@dataclass(frozen=True)
class MergeReport:
    ranks_merged: int
    ranks_added: int
    ranks_conflict_skipped: list[str]
    suits_merged: int
    suits_added: int
    total_calibrated_ranks: int


def merge_template_banks(
    bank_a: TemplateBank,
    bank_b: TemplateBank,
    min_consistency_ncc: float = 0.78,
    max_weight: int = 40,
) -> tuple[TemplateBank, MergeReport]:
    """Merge two TemplateBanks collected on separate machines safely.

    Rules:
      - Calibrated templates ALWAYS beat starter templates.
      - Two calibrated templates for the same rank are weighted-averaged only if
        their NCC similarity >= `min_consistency_ncc` (protects against merging
        two incompatible deck fonts into a blurry average; if incompatible, keeps
        the higher-sample template and logs the conflict in `MergeReport`).
    """
    merged = TemplateBank()
    ranks_merged = 0
    ranks_added = 0
    conflicts: list[str] = []

    for r in RANKS:
        has_a = r in bank_a.rank_templates
        has_b = r in bank_b.rank_templates
        if not has_a and not has_b:
            continue
        src_a = bank_a.rank_source(r) if has_a else ""
        src_b = bank_b.rank_source(r) if has_b else ""
        cnt_a = bank_a.rank_count(r) if has_a else 0
        cnt_b = bank_b.rank_count(r) if has_b else 0

        if has_a and not has_b:
            merged.set_rank_template(r, bank_a.rank_templates[r], source=src_a, count=cnt_a)
            ranks_added += 1
            continue
        if has_b and not has_a:
            merged.set_rank_template(r, bank_b.rank_templates[r], source=src_b, count=cnt_b)
            ranks_added += 1
            continue

        # Both present
        if src_a == "calibrated" and src_b != "calibrated":
            merged.set_rank_template(r, bank_a.rank_templates[r], source="calibrated", count=max(1, cnt_a))
            ranks_added += 1
            continue
        if src_b == "calibrated" and src_a != "calibrated":
            merged.set_rank_template(r, bank_b.rank_templates[r], source="calibrated", count=max(1, cnt_b))
            ranks_added += 1
            continue
        if src_a != "calibrated" and src_b != "calibrated":
            merged.set_rank_template(r, bank_a.rank_templates[r], source="starter", count=0)
            continue

        # Both calibrated: verify font compatibility before averaging!
        ma = bank_a.rank_templates[r].astype(np.float32)
        mb = bank_b.rank_templates[r].astype(np.float32)
        va = _normalize_vector(ma)
        vb = _normalize_vector(mb)
        ncc = float(np.dot(va, vb)) if (np.any(va) and np.any(vb)) else 0.0
        wa = max(1, min(max_weight, cnt_a))
        wb = max(1, min(max_weight, cnt_b))

        if ncc >= min_consistency_ncc:
            avg = (ma * wa + mb * wb) / float(wa + wb)
            merged.set_rank_template(
                r, avg, source="calibrated", count=min(max_weight, wa + wb)
            )
            ranks_merged += 1
        else:
            conflicts.append(r)
            # Keep whichever has more real samples (tie -> bank_a)
            if wb > wa:
                merged.set_rank_template(r, mb, source="calibrated", count=wb)
            else:
                merged.set_rank_template(r, ma, source="calibrated", count=wa)

    suits_merged = 0
    suits_added = 0
    for s in SUITS:
        has_a = s in bank_a.suit_templates
        has_b = s in bank_b.suit_templates
        if has_a and not has_b:
            merged.set_suit_template(s, bank_a.suit_templates[s])
            suits_added += 1
        elif has_b and not has_a:
            merged.set_suit_template(s, bank_b.suit_templates[s])
            suits_added += 1
        elif has_a and has_b:
            ma = bank_a.suit_templates[s].astype(np.float32)
            mb = bank_b.suit_templates[s].astype(np.float32)
            va = _normalize_vector(ma)
            vb = _normalize_vector(mb)
            if float(np.dot(va, vb)) >= min_consistency_ncc:
                merged.set_suit_template(s, 0.5 * (ma + mb))
                suits_merged += 1
            else:
                merged.set_suit_template(s, ma)

    report = MergeReport(
        ranks_merged=ranks_merged,
        ranks_added=ranks_added,
        ranks_conflict_skipped=conflicts,
        suits_merged=suits_merged,
        suits_added=suits_added,
        total_calibrated_ranks=merged.calibrated_rank_count,
    )
    return merged, report


class DeckProfileRegistry:
    """Manages multiple named deck TemplateBanks and auto-selects the best fit."""

    def __init__(
        self,
        decks_dir: Path = DEFAULT_DECKS_DIR,
        pretrained_dir: Path | None = PRETRAINED_DECKS_DIR,
    ):
        self.decks_dir = Path(decks_dir)
        self.pretrained_dir = Path(pretrained_dir) if pretrained_dir is not None else None
        self.profiles: dict[str, TemplateBank] = {}

    def load_all(
        self,
        include_starter: bool = True,
        include_pretrained: bool = True,
    ) -> dict[str, TemplateBank]:
        self.profiles.clear()
        # 1. Bundled pretrained PokerStars profiles (shipped with the repo)
        if include_pretrained and self.pretrained_dir is not None and self.pretrained_dir.is_dir():
            for path in sorted(self.pretrained_dir.glob("*.npz")):
                bank = TemplateBank.load(path)
                if bank is not None and bank.rank_templates:
                    self.profiles[path.stem] = bank
        # 2. User custom / locally calibrated profiles override bundled names if duplicated
        if self.decks_dir.exists() and self.decks_dir.is_dir():
            for path in sorted(self.decks_dir.glob("*.npz")):
                bank = TemplateBank.load(path)
                if bank is not None and bank.rank_templates:
                    self.profiles[path.stem] = bank
        # 3. Synthetic starter fallback
        if include_starter and "starter" not in self.profiles:
            self.profiles["starter"] = build_starter_card_bank()
        return self.profiles

    def save_profile(self, name: str, bank: TemplateBank) -> Path:
        clean = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name).strip("_")
        if not clean:
            clean = "custom_deck"
        self.decks_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.decks_dir / f"{clean}.npz"
        bank.save(out_path)
        self.profiles[clean] = bank
        return out_path

    def select_best_profile(
        self,
        card_crops_rgb: Sequence[np.ndarray],
        rank_sub: tuple[float, float, float, float] = DEFAULT_RANK_SUB,
        min_score: float = 0.72,
    ) -> tuple[str, TemplateBank, float]:
        """Score all loaded deck profiles against live card crops (<0.5 ms)."""
        if not self.profiles:
            self.load_all(include_starter=True)

        masks: list[np.ndarray] = []
        for crop in card_crops_rgb:
            if crop is None or crop.size == 0:
                continue
            face = trim_card_slot_to_face(_to_rgb(crop, bgr=False))
            index_box = card_index_region(face)
            mask, _ = extract_glyph_mask(_subcrop(index_box, rank_sub))
            if mask is not None:
                masks.append(mask)

        if not masks:
            # Prefer highest calibrated profile if no live crops yet
            best_name = max(
                self.profiles.keys(),
                key=lambda k: (self.profiles[k].calibrated_rank_count, k != "starter"),
            )
            return best_name, self.profiles[best_name], 0.0

        best_name = ""
        best_score = -1.0
        for name, bank in self.profiles.items():
            scores = []
            for m in masks:
                _, sc, margin = bank.match_rank(m)
                # Reward both high NCC similarity and clean margin over runner-up
                scores.append(sc + 0.20 * max(0.0, margin))
            avg = float(sum(scores) / len(scores))
            # Tie-break priority: locally calibrated > bundled pretrained > generic starter
            if bank.calibrated_rank_count > 0:
                avg += 0.04
            elif bank.pretrained_rank_count > 0:
                avg += 0.02
            if avg > best_score:
                best_score = avg
                best_name = name

        if not best_name or best_score < min_score:
            fallback = "starter" if "starter" in self.profiles else next(iter(self.profiles))
            return fallback, self.profiles[fallback], max(0.0, round(best_score, 4))
        return best_name, self.profiles[best_name], round(min(1.0, best_score), 4)
