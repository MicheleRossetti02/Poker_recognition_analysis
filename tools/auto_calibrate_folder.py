#!/usr/bin/env python3
"""Zero-label bulk card template auto-calibrator from raw poker screenshots.

Scans a folder of unlabeled PokerStars screenshots, aligns ROIs automatically,
clusters rank glyphs by NCC + aspect ratio, assigns all 13 ranks globally via
pure-NumPy Kuhn-Munkres (Hungarian) optimal 1-to-1 matching across 3 labeling
tiers (optional --hh-dir, optional --yolo teacher, and always-available Starter
Template Consensus), writes a calibrated `TemplateBank` `.npz`, and renders a
visual calibration sheet + sidecar cache for instant `--remap "3=Q,7=K"` fixups.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

# Ensure repository root is importable when executed directly as a script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from poker_vision_fast.auto_align import auto_align_layout
from poker_vision_fast.card_reader import (
    DEFAULT_TEMPLATE_PATH,
    DeterministicCardReader,
    RANK_SHAPE,
    RANKS,
    SUITS,
    TemplateBank,
    _luminance,
    _normalize_vector,
    _subcrop,
    classify_suit_4color,
    extract_glyph_mask,
    trim_card_slot_to_face,
)
from poker_vision_fast.layout import TableLayout, default_pokerstars_layout
from poker_vision_fast.starter_templates import build_starter_card_bank

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
DEFAULT_CACHE_PATH = Path.home() / ".poker_fast_cluster_cache.npz"
DEFAULT_SHEET_PATH = Path("calibration_sheet.png")

_DEALT_RE = re.compile(r"(?:Distribuite a|Dealt to)\s+[^\[]+\[([2-9TJQKA][shdc])\s+([2-9TJQKA][shdc])\]", re.IGNORECASE)
_BOARD_RE = re.compile(r"\*\*\*\s*(?:FLOP|TURN|RIVER)\s*\*\*\*.*?\[([^\]]+)\]", re.IGNORECASE)
_CARD_TOK_RE = re.compile(r"\b([2-9TJQKA][shdc])\b", re.IGNORECASE)


@dataclass
class ExtractedRankCrop:
    """One quality-gated card rank glyph extracted from a screenshot."""

    mask: np.ndarray            # (22, 16) float32 normalized glyph
    raw_crop: np.ndarray        # RGB trimmed card slot or rank crop thumbnail
    source_file: str
    slot_name: str              # e.g. "hero_0", "board_2"
    suit: str | None
    suit_conf: float
    aspect: float               # raw glyph width / height ratio
    quality: float
    suit_mask: np.ndarray | None = None


@dataclass
class RankCluster:
    """Visual cluster of identical-rank card glyphs across screenshots."""

    cluster_id: int
    centroid: np.ndarray
    aspect: float
    samples: list[ExtractedRankCrop] = field(default_factory=list)
    assigned_rank: str | None = None
    confidence: float = 0.0
    source: str = "starter"
    count: int = 0

    def __post_init__(self) -> None:
        if self.count == 0 and self.samples:
            self.count = len(self.samples)


def _load_rgb_image(path: Path) -> np.ndarray | None:
    try:
        from PIL import Image

        with Image.open(str(path)) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except Exception:
        return None


def _glyph_aspect_ratio(rank_crop: np.ndarray) -> float:
    if rank_crop.size == 0:
        return 0.72
    lum = _luminance(rank_crop)
    bg = float(np.percentile(lum, 90))
    if bg < 145.0:
        return 0.72
    ink = np.clip((bg - lum) / max(bg - 60.0, 40.0), 0.0, 1.0) >= 0.32
    ys, xs = np.where(ink)
    if ys.size < 4:
        return 0.72
    gh = max(1, int(ys.max()) - int(ys.min()) + 1)
    gw = max(1, int(xs.max()) - int(xs.min()) + 1)
    return float(gw) / float(gh)


def scan_folder_crops(
    folder: Path | str,
    layout: TableLayout | None = None,
    auto_align: bool = True,
    max_images: int = 0,
    four_color_deck: bool = True,
    min_white_ratio: float = 0.28,
    min_bg_lum: float = 185.0,
) -> list[ExtractedRankCrop]:
    """Scan a folder of raw screenshots and extract clean hero/board rank crops."""
    root = Path(folder)
    if not root.exists():
        return []

    base_layout = layout if layout is not None else default_pokerstars_layout(four_color_deck=four_color_deck)
    img_paths = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if max_images > 0:
        img_paths = img_paths[:max_images]

    crops: list[ExtractedRankCrop] = []
    empty_bank = TemplateBank()

    for img_path in img_paths:
        frame = _load_rgb_image(img_path)
        if frame is None or frame.ndim != 3:
            continue

        cur_layout = base_layout
        if auto_align:
            aln = auto_align_layout(frame, base=base_layout)
            if aln.aligned:
                cur_layout = aln.layout

        reader = DeterministicCardReader(
            empty_bank,
            four_color_deck=four_color_deck,
            min_white_ratio=min_white_ratio,
            rank_sub=cur_layout.rank_sub,
            suit_sub=cur_layout.suit_sub,
        )

        slot_specs: list[tuple[str, object]] = [
            (f"hero_{i}", roi) for i, roi in enumerate(cur_layout.hero_cards)
        ] + [
            (f"board_{i}", roi) for i, roi in enumerate(cur_layout.board_cards)
        ]

        for slot_name, roi in slot_specs:
            slot_img = roi.crop(frame)
            feats = reader.extract_clean_card_features(slot_img, bgr=False)
            if not feats["present"]:
                continue
            rank_mask = feats["rank_mask"]
            if rank_mask is None:
                continue
            white_ratio = float(feats["white_ratio"])
            bg_lum = float(feats["bg_lum"])
            ink_ratio = float(feats["rank_ink_ratio"])
            if white_ratio < min_white_ratio or bg_lum < min_bg_lum or not (0.04 <= ink_ratio <= 0.72):
                continue

            face = feats["face"]
            rank_crop = feats["rank_crop"]
            aspect = _glyph_aspect_ratio(rank_crop)
            suit = feats["suit"]
            suit_conf = float(feats["suit_conf"])
            suit_mask = feats["suit_mask"]
            quality = 0.40 * min(1.0, white_ratio / 0.65) + 0.30 * min(1.0, (bg_lum - 175.0) / 80.0) + 0.30 * suit_conf

            crops.append(
                ExtractedRankCrop(
                    mask=rank_mask.astype(np.float32, copy=True),
                    raw_crop=face.copy(),
                    source_file=str(img_path),
                    slot_name=slot_name,
                    suit=str(suit) if suit is not None else None,
                    suit_conf=suit_conf,
                    aspect=aspect,
                    quality=quality,
                    suit_mask=suit_mask.astype(np.float32, copy=True) if suit_mask is not None else None,
                )
            )

    return crops


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    va = _normalize_vector(a)
    vb = _normalize_vector(b)
    if not np.any(va) or not np.any(vb):
        return 0.0
    return float(np.dot(va, vb))


def cluster_rank_crops(
    crops: Sequence[ExtractedRankCrop],
    ncc_threshold: float = 0.91,
    max_clusters: int = 16,
    aspect_tol: float = 0.28,
    min_cluster_size: int = 2,
) -> list[RankCluster]:
    """Greedy NCC clustering with aspect-ratio guard, second-pass merge, and singleton pruning."""
    if not crops:
        return []

    # Sort highest quality first so cluster centroids initialize on crisp glyphs.
    ordered = sorted(crops, key=lambda c: c.quality, reverse=True)
    raw_clusters: list[dict[str, object]] = []

    # Pass 1: Greedy NCC + aspect-ratio clustering.
    for crop in ordered:
        vec = _normalize_vector(crop.mask)
        if not np.any(vec):
            continue

        best_idx = -1
        best_sim = -1.0
        for idx, cl in enumerate(raw_clusters):
            c_asp = float(cl["aspect"])
            asp_diff = abs(crop.aspect - c_asp) / max(crop.aspect, c_asp, 1e-3)
            if asp_diff > aspect_tol:
                continue
            sim = float(np.dot(cl["vec"], vec))
            if sim >= ncc_threshold and sim > best_sim:
                best_sim = sim
                best_idx = idx

        if best_idx >= 0:
            cl = raw_clusters[best_idx]
            samples: list[ExtractedRankCrop] = cl["samples"]  # type: ignore[assignment]
            n = len(samples)
            new_centroid = (cl["centroid"] * n + crop.mask) / float(n + 1)  # type: ignore[operator]
            samples.append(crop)
            cl["centroid"] = new_centroid
            cl["vec"] = _normalize_vector(new_centroid)
            cl["aspect"] = (float(cl["aspect"]) * n + crop.aspect) / float(n + 1)
        else:
            raw_clusters.append(
                {
                    "centroid": crop.mask.astype(np.float32, copy=True),
                    "vec": vec,
                    "aspect": crop.aspect,
                    "samples": [crop],
                }
            )

    # Pass 2: Merge clusters whose updated centroids converged within `ncc_threshold`.
    raw_clusters.sort(key=lambda c: len(c["samples"]), reverse=True)  # type: ignore[arg-type]
    merged: list[dict[str, object]] = []
    for cl in raw_clusters:
        placed = False
        for target in merged:
            t_asp = float(target["aspect"])
            c_asp = float(cl["aspect"])
            if abs(c_asp - t_asp) / max(c_asp, t_asp, 1e-3) > aspect_tol:
                continue
            sim = float(np.dot(target["vec"], cl["vec"]))
            if sim >= ncc_threshold:
                t_samples: list[ExtractedRankCrop] = target["samples"]  # type: ignore[assignment]
                c_samples: list[ExtractedRankCrop] = cl["samples"]  # type: ignore[assignment]
                n_t, n_c = len(t_samples), len(c_samples)
                new_cent = (target["centroid"] * n_t + cl["centroid"] * n_c) / float(n_t + n_c)  # type: ignore[operator]
                t_samples.extend(c_samples)
                target["centroid"] = new_cent
                target["vec"] = _normalize_vector(new_cent)
                target["aspect"] = (t_asp * n_t + c_asp * n_c) / float(n_t + n_c)
                placed = True
                break
        if not placed:
            merged.append(cl)

    # Pass 3: Singleton pruning (only when multi-sample clusters exist).
    multi = [cl for cl in merged if len(cl["samples"]) >= min_cluster_size]  # type: ignore[arg-type]
    kept = multi if len(multi) >= 1 else merged
    kept.sort(key=lambda c: len(c["samples"]), reverse=True)  # type: ignore[arg-type]
    kept = kept[:max(1, int(max_clusters))]

    result: list[RankCluster] = []
    for cid, cl in enumerate(kept):
        samples = cl["samples"]  # type: ignore[assignment]
        result.append(
            RankCluster(
                cluster_id=cid,
                centroid=cl["centroid"].astype(np.float32, copy=True),  # type: ignore[union-attr]
                aspect=float(cl["aspect"]),
                samples=samples,
                count=len(samples),
            )
        )
    return result


def kuhn_munkres_maximize(score_matrix: np.ndarray) -> list[tuple[int, int]]:
    """Exact pure-Python/NumPy Kuhn-Munkres (Hungarian) optimal 1-to-1 assignment.

    Maximizes total score over a rectangular `(n_rows, n_cols)` matrix.
    Returns a sorted list of `(row_idx, col_idx)` assignments.
    """
    mat = np.asarray(score_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.size == 0:
        return []
    n_rows, n_cols = mat.shape
    dim = max(n_rows, n_cols)

    # Convert maximization to non-negative minimization on a square (dim x dim) matrix.
    max_val = float(np.max(mat))
    min_val = float(np.min(mat))
    pad_score = min_val - 1.0
    cost = np.full((dim, dim), max_val - pad_score, dtype=np.float64)
    cost[:n_rows, :n_cols] = max_val - mat

    # Classic 1-indexed O(N^3) Hungarian algorithm with potentials u, v.
    u = np.zeros(dim + 1, dtype=np.float64)
    v = np.zeros(dim + 1, dtype=np.float64)
    p = np.zeros(dim + 1, dtype=np.int64)
    way = np.zeros(dim + 1, dtype=np.int64)

    for i in range(1, dim + 1):
        p[0] = i
        j0 = 0
        minv = np.full(dim + 1, np.inf, dtype=np.float64)
        used = np.zeros(dim + 1, dtype=np.bool_)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            row_cost = cost[i0 - 1]
            for j in range(1, dim + 1):
                if not used[j]:
                    cur = row_cost[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(dim + 1):
                if used[j]:
                    u[int(p[j])] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, dim + 1):
        row = int(p[j]) - 1
        col = j - 1
        if 0 <= row < n_rows and 0 <= col < n_cols:
            pairs.append((row, col))
    pairs.sort(key=lambda rc: rc[0])
    return pairs


def _collect_hh_votes(
    clusters: Sequence[RankCluster],
    hh_dir: Path | str,
) -> dict[int, dict[str, float]]:
    """Tier 1 optional teacher: match per-image hero/board suits against HH files."""
    root = Path(hh_dir)
    if not root.exists():
        return {}

    # Parse all HH hands into suit-indexed lookup: (h0_suit, h1_suit) -> list of (hero_cards, board_cards)
    hands_by_suits: dict[tuple[str, str], list[tuple[tuple[str, str], tuple[str, ...]]]] = {}
    for txt_path in sorted(root.rglob("*.txt")):
        try:
            content = txt_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        blocks = re.split(r"(?m)^(?=PokerStars|Mano PokerStars)", content)
        for blk in blocks:
            m = _DEALT_RE.search(blk)
            if not m:
                continue
            h0 = m.group(1)[0].upper() + m.group(1)[1].lower()
            h1 = m.group(2)[0].upper() + m.group(2)[1].lower()
            board: list[str] = []
            for bm in _BOARD_RE.finditer(blk):
                for tok in _CARD_TOK_RE.findall(bm.group(1)):
                    c = tok[0].upper() + tok[1].lower()
                    if c not in board:
                        board.append(c)
            hands_by_suits.setdefault((h0[1], h1[1]), []).append(((h0, h1), tuple(board)))

    if not hands_by_suits:
        return {}

    # Map each screenshot file to its slot->cluster_id & suit.
    by_file: dict[str, dict[str, tuple[int, str | None]]] = {}
    for cl in clusters:
        for s in cl.samples:
            by_file.setdefault(s.source_file, {})[s.slot_name] = (cl.cluster_id, s.suit)

    votes: dict[int, dict[str, float]] = {}
    for slots in by_file.values():
        if "hero_0" not in slots or "hero_1" not in slots:
            continue
        c0_id, s0 = slots["hero_0"]
        c1_id, s1 = slots["hero_1"]
        if not s0 or not s1:
            continue
        cand_hands = hands_by_suits.get((s0, s1), [])
        # Filter by any visible board suits in this screenshot.
        board_slots: list[tuple[int, int, str]] = []
        for idx in range(5):
            key = f"board_{idx}"
            if key in slots and slots[key][1]:
                board_slots.append((idx, slots[key][0], str(slots[key][1])))

        matched = []
        for hero_c, board_c in cand_hands:
            ok = True
            for b_idx, _, b_suit in board_slots:
                if b_idx >= len(board_c) or board_c[b_idx][1] != b_suit:
                    ok = False
                    break
            if ok:
                matched.append((hero_c, board_c))

        # Only vote when uniquely matched (or all matches agree on the same rank!).
        if not matched:
            continue
        if len(matched) == 1:
            hero_c, board_c = matched[0]
            votes.setdefault(c0_id, {})[hero_c[0][0]] = votes.get(c0_id, {}).get(hero_c[0][0], 0.0) + 1.0
            votes.setdefault(c1_id, {})[hero_c[1][0]] = votes.get(c1_id, {}).get(hero_c[1][0], 0.0) + 1.0
            for b_idx, b_cid, _ in board_slots:
                r = board_c[b_idx][0]
                votes.setdefault(b_cid, {})[r] = votes.get(b_cid, {}).get(r, 0.0) + 1.0
    return votes


def _collect_yolo_votes(
    clusters: Sequence[RankCluster],
    yolo_weights: Path | str,
    samples_per_cluster: int = 5,
) -> dict[int, dict[str, float]]:
    """Tier 2 optional offline teacher: run YOLO on crops padded onto 160x160 green felt."""
    w_path = Path(yolo_weights)
    if not w_path.is_file():
        return {}
    try:
        from ultralytics import YOLO

        model = YOLO(str(w_path))
    except Exception:
        return {}

    votes: dict[int, dict[str, float]] = {}
    for cl in clusters:
        c_votes: dict[str, float] = {}
        for sample in cl.samples[:samples_per_cluster]:
            crop = sample.raw_crop
            if crop.ndim != 3 or crop.size == 0:
                continue
            # Pad card crop onto a 160x160 PokerStars green felt canvas.
            canvas = np.full((160, 160, 3), (38, 102, 52), dtype=np.uint8)
            ch, cw = crop.shape[:2]
            if ch > 140 or cw > 140:
                scale = min(140.0 / ch, 140.0 / cw)
                nh = max(12, int(round(ch * scale)))
                nw = max(12, int(round(cw * scale)))
                try:
                    from PIL import Image

                    crop = np.asarray(Image.fromarray(crop).resize((nw, nh)), dtype=np.uint8)
                    ch, cw = nh, nw
                except Exception:
                    crop = crop[:min(ch, 140), :min(cw, 140)]
                    ch, cw = crop.shape[:2]
            y0 = (160 - ch) // 2
            x0 = (160 - cw) // 2
            canvas[y0:y0 + ch, x0:x0 + cw] = crop

            try:
                res = model.predict(canvas, verbose=False, conf=0.35)[0]
                names = res.names
                for box in res.boxes:
                    cls_name = str(names[int(box.cls[0])]).strip()
                    conf = float(box.conf[0])
                    if len(cls_name) == 2 and cls_name[0].upper() in RANKS and cls_name[1].lower() in SUITS:
                        rk = cls_name[0].upper()
                        c_votes[rk] = c_votes.get(rk, 0.0) + conf
                    elif len(cls_name) == 3 and cls_name[:2] == "10" and cls_name[2].lower() in SUITS:
                        c_votes["T"] = c_votes.get("T", 0.0) + conf
            except Exception:
                continue
        if c_votes:
            votes[cl.cluster_id] = c_votes
    return votes


def assign_unique_ranks(
    clusters: list[RankCluster],
    starter_bank: TemplateBank | None = None,
    hh_votes: Mapping[int, Mapping[str, float]] | None = None,
    yolo_votes: Mapping[int, Mapping[str, float]] | None = None,
) -> list[RankCluster]:
    """Globally assign unique ranks to clusters via Kuhn-Munkres 1-to-1 optimization."""
    if not clusters:
        return clusters
    bank = starter_bank if starter_bank is not None else build_starter_card_bank()
    n_cl = len(clusters)
    n_ranks = len(RANKS)
    score_mat = np.zeros((n_cl, n_ranks), dtype=np.float64)
    sources = ["starter"] * n_cl

    for row_i, cl in enumerate(clusters):
        # Tier 3: Starter Template Consensus (always available).
        starter_scores = np.array(
            [bank.match_rank_score(r, cl.centroid) for r in RANKS],
            dtype=np.float64,
        )
        combined = starter_scores.copy()

        # Tier 2: Optional YOLO teacher votes.
        yv = (yolo_votes or {}).get(cl.cluster_id)
        if yv:
            tot = max(1e-6, float(sum(yv.values())))
            for col_j, r in enumerate(RANKS):
                if r in yv:
                    combined[col_j] += 1.25 * (float(yv[r]) / tot)
            sources[row_i] = "yolo"

        # Tier 1: Optional HH ground-truth suit-matched votes (highest authority).
        hv = (hh_votes or {}).get(cl.cluster_id)
        if hv:
            tot = max(1e-6, float(sum(hv.values())))
            for col_j, r in enumerate(RANKS):
                if r in hv:
                    combined[col_j] += 2.50 * (float(hv[r]) / tot)
            sources[row_i] = "hh"

        score_mat[row_i] = combined

    assignments = kuhn_munkres_maximize(score_mat)
    assigned_map = {row: col for row, col in assignments}

    for row_i, cl in enumerate(clusters):
        if row_i in assigned_map:
            col_j = assigned_map[row_i]
            cl.assigned_rank = RANKS[col_j]
            raw_score = float(score_mat[row_i, col_j])
            cl.confidence = round(max(0.0, min(0.999, raw_score if raw_score <= 1.0 else 0.90 + min(0.099, (raw_score - 1.0) * 0.04))), 4)
            cl.source = sources[row_i]
        else:
            cl.assigned_rank = None
            cl.confidence = 0.0
    return clusters


def build_template_bank_from_clusters(
    clusters: Sequence[RankCluster],
    base_bank: TemplateBank | None = None,
) -> TemplateBank:
    """Build a `TemplateBank` from assigned clusters (filling missing ranks from starters)."""
    bank = base_bank if base_bank is not None else build_starter_card_bank()
    for cl in clusters:
        if cl.assigned_rank and cl.assigned_rank in RANKS:
            bank.set_rank_template(
                cl.assigned_rank,
                cl.centroid,
                source="calibrated",
                count=max(1, min(25, cl.count or len(cl.samples) or 1)),
            )
            for s in cl.samples:
                if s.suit and s.suit in SUITS and s.suit_mask is not None and s.suit_conf >= 0.85:
                    bank.add_suit_mask(s.suit, s.suit_mask)
    return bank


def save_cluster_cache(clusters: Sequence[RankCluster], cache_path: Path = DEFAULT_CACHE_PATH) -> Path:
    """Persist cluster centroids + metadata so `--remap` runs instantaneously."""
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {}
    meta: list[dict[str, object]] = []
    for cl in clusters:
        payload[f"centroid_{cl.cluster_id}"] = cl.centroid.astype(np.float32)
        if cl.samples:
            payload[f"thumb_{cl.cluster_id}"] = cl.samples[0].raw_crop.astype(np.uint8)
        meta.append(
            {
                "cluster_id": cl.cluster_id,
                "assigned_rank": cl.assigned_rank,
                "confidence": cl.confidence,
                "source": cl.source,
                "count": cl.count or len(cl.samples),
                "aspect": round(cl.aspect, 4),
            }
        )
    payload["meta_json"] = np.array(json.dumps(meta))
    np.savez_compressed(str(path), **payload)
    return path


def load_cluster_cache(cache_path: Path = DEFAULT_CACHE_PATH) -> list[RankCluster]:
    """Load previously clustered centroids for instant `--remap` fixups."""
    path = Path(cache_path)
    if not path.exists():
        return []
    with np.load(str(path), allow_pickle=False) as data:
        meta = json.loads(str(data["meta_json"].item()))
        clusters: list[RankCluster] = []
        for entry in meta:
            cid = int(entry["cluster_id"])
            cent = np.array(data[f"centroid_{cid}"], dtype=np.float32)
            samples: list[ExtractedRankCrop] = []
            thumb_key = f"thumb_{cid}"
            if thumb_key in data.files:
                samples.append(
                    ExtractedRankCrop(
                        mask=cent,
                        raw_crop=np.array(data[thumb_key], dtype=np.uint8),
                        source_file="cache",
                        slot_name="cache",
                        suit=None,
                        suit_conf=0.0,
                        aspect=float(entry.get("aspect", 0.72)),
                        quality=1.0,
                    )
                )
            clusters.append(
                RankCluster(
                    cluster_id=cid,
                    centroid=cent,
                    aspect=float(entry.get("aspect", 0.72)),
                    samples=samples,
                    assigned_rank=entry.get("assigned_rank"),
                    confidence=float(entry.get("confidence", 0.0)),
                    source=str(entry.get("source", "starter")),
                    count=int(entry.get("count", 1)),
                )
            )
    return clusters


def apply_remap_spec(clusters: list[RankCluster], remap_spec: str) -> list[RankCluster]:
    """Apply user fixups like `'3=Q,7=K'` to cluster rank assignments (swapping collisions)."""
    if not remap_spec or not remap_spec.strip():
        return clusters
    by_id = {cl.cluster_id: cl for cl in clusters}
    for token in remap_spec.split(","):
        tok = token.strip()
        if not tok or "=" not in tok:
            continue
        cid_str, rank_str = tok.split("=", 1)
        cid = int(cid_str.strip())
        new_rank = rank_str.strip().upper()
        if new_rank == "10":
            new_rank = "T"
        if new_rank not in RANKS and new_rank not in ("NONE", "-", ""):
            raise ValueError(f"Invalid remap rank: {rank_str!r}")
        target = by_id.get(cid)
        if target is None:
            raise ValueError(f"Unknown cluster_id in remap: {cid}")

        old_rank = target.assigned_rank
        if new_rank in ("NONE", "-", ""):
            target.assigned_rank = None
            target.source = "remap"
            continue

        # Swap if another cluster currently holds `new_rank`.
        for other in clusters:
            if other.cluster_id != cid and other.assigned_rank == new_rank:
                other.assigned_rank = old_rank
                break
        target.assigned_rank = new_rank
        target.confidence = 1.0
        target.source = "remap"
    return clusters


def render_calibration_sheet(
    clusters: Sequence[RankCluster],
    out_path: Path | str = DEFAULT_SHEET_PATH,
) -> Path:
    """Render a single clean PNG summary sheet showing every cluster ID, rank, centroid, and sample."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    n = max(1, len(clusters))
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    cell_w, cell_h = 220, 120
    header_h = 34
    img_w = cols * cell_w + 16
    img_h = rows * cell_h + header_h + 16

    canvas = np.full((img_h, img_w, 3), 26, dtype=np.uint8)
    try:
        from PIL import Image, ImageDraw

        im = Image.fromarray(canvas)
        draw = ImageDraw.Draw(im)
        draw.text(
            (10, 10),
            f"Auto-Calibration Sheet ({len(clusters)} clusters) - fix with --remap \"ID=RANK\"",
            fill=(235, 240, 245),
        )

        for idx, cl in enumerate(clusters):
            r = idx // cols
            c = idx % cols
            x0 = 8 + c * cell_w
            y0 = header_h + 8 + r * cell_h
            draw.rectangle([x0, y0, x0 + cell_w - 8, y0 + cell_h - 8], fill=(38, 42, 50), outline=(80, 92, 110))

            label = f"#{cl.cluster_id} -> {cl.assigned_rank or '?'}  (n={cl.count or len(cl.samples)})"
            sub = f"{cl.source} conf={cl.confidence:.2f}"
            draw.text((x0 + 8, y0 + 6), label, fill=(130, 245, 165) if cl.assigned_rank else (250, 140, 120))
            draw.text((x0 + 8, y0 + 22), sub, fill=(180, 190, 205))

            # Paste scaled centroid (black ink on white card tile).
            cent_u8 = np.clip((1.0 - cl.centroid) * 255.0, 0, 255).astype(np.uint8)
            cent_im = Image.fromarray(cent_u8).convert("RGB").resize((48, 66), Image.NEAREST)
            im.paste(cent_im, (x0 + 10, y0 + 40))

            # Paste up to 2 sample crops next to the centroid.
            for s_i, sample in enumerate(cl.samples[:2]):
                if sample.raw_crop.ndim == 3 and sample.raw_crop.size > 0:
                    thumb = Image.fromarray(sample.raw_crop).resize((54, 66))
                    im.paste(thumb, (x0 + 66 + s_i * 60, y0 + 40))

        im.save(str(target), format="PNG")
    except Exception:
        # Pure-NumPy fallback: save raw array if PIL is missing in a minimal environment.
        target.write_bytes(canvas.tobytes())
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero-label bulk PokerStars card template calibrator from raw screenshots."
    )
    parser.add_argument("folder", nargs="?", help="Folder containing raw poker table screenshots.")
    parser.add_argument("--out", type=Path, default=DEFAULT_TEMPLATE_PATH, help="Output TemplateBank .npz path.")
    parser.add_argument("--sheet", type=Path, default=DEFAULT_SHEET_PATH, help="Output PNG calibration summary sheet.")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_PATH, help="Sidecar cluster cache .npz path.")
    parser.add_argument("--layout", type=Path, default=None, help="Optional saved TableLayout JSON path.")
    parser.add_argument("--hh-dir", type=Path, default=None, help="Optional PokerStars Hand History folder (Tier 1).")
    parser.add_argument("--yolo", type=Path, default=None, help="Optional YOLO best.pt weights (Tier 2 offline teacher).")
    parser.add_argument("--no-auto-align", action="store_true", help="Disable per-frame auto_align_layout.")
    parser.add_argument("--ncc-threshold", type=float, default=0.91, help="Greedy clustering NCC threshold.")
    parser.add_argument("--max-clusters", type=int, default=16, help="Maximum clusters to retain.")
    parser.add_argument("--max-images", type=int, default=0, help="Limit images scanned (0 = all).")
    parser.add_argument("--remap", type=str, default="", help="Instant fixup mapping, e.g. '3=Q,7=K'.")
    args = parser.parse_args(argv)

    if args.remap and not args.folder:
        clusters = load_cluster_cache(args.cache)
        if not clusters:
            print(f"[ERROR] No cluster cache found at {args.cache}. Run on a screenshot folder first.", file=sys.stderr)
            return 2
        apply_remap_spec(clusters, args.remap)
    else:
        if not args.folder:
            parser.error("Provide a screenshot folder (or use --remap with an existing --cache).")
        layout = TableLayout.load(args.layout) if args.layout else default_pokerstars_layout()
        crops = scan_folder_crops(
            args.folder,
            layout=layout,
            auto_align=not args.no_auto_align,
            max_images=args.max_images,
        )
        if not crops:
            print(f"[WARN] No card crops extracted from {args.folder}.", file=sys.stderr)
            return 1
        clusters = cluster_rank_crops(
            crops,
            ncc_threshold=args.ncc_threshold,
            max_clusters=args.max_clusters,
        )
        hh_votes = _collect_hh_votes(clusters, args.hh_dir) if args.hh_dir else None
        yolo_votes = _collect_yolo_votes(clusters, args.yolo) if args.yolo else None
        assign_unique_ranks(clusters, hh_votes=hh_votes, yolo_votes=yolo_votes)
        if args.remap:
            apply_remap_spec(clusters, args.remap)

    save_cluster_cache(clusters, args.cache)
    bank = build_template_bank_from_clusters(clusters)
    tmp_out = args.out.with_name(f".{args.out.stem}.tmp.{os.getpid()}.npz")
    bank.save(tmp_out)
    os.replace(str(tmp_out), str(args.out))
    sheet_path = render_calibration_sheet(clusters, args.sheet)

    assigned_str = ", ".join(
        f"#{cl.cluster_id}={cl.assigned_rank or '?'}({cl.count})" for cl in clusters
    )
    print(f"[OK] Calibrated {bank.calibrated_rank_count}/13 ranks -> {args.out}")
    print(f"[OK] Clusters: {assigned_str}")
    print(f"[OK] Review sheet: {sheet_path}  (cache: {args.cache})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
