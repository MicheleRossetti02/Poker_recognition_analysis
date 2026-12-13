#!/usr/bin/env python3
"""Autonomous media & live-stream trainer for Piano B deterministic card templates.

Trains and calibrates PokerStars card rank/suit TemplateBank `.npz` profiles
with ZERO manual per-card labeling from any of 4 media sources:
  1. Local gameplay video / OBS recording / GIF (`.mp4`, `.mkv`, `.mov`, `.avi`, `.webm`, `.gif`)
  2. Live stream or VOD URL (YouTube / Twitch via `yt-dlp` + `ffmpeg`, or direct URL)
  3. Folder of mixed screenshots, GIFs, and videos
  4. Public GitHub card-sprite or rank-glyph repository (`owner/repo:subpath`)

Pipeline:
  Media Source -> Sharp Unique Frame Sampler -> Optional Table Crop (`--roi`)
  -> `auto_align_layout` -> Hero + Board Card Extraction -> NCC + Aspect Clustering
  -> Multi-Deck Pretrained Teacher Selection (`pokerstars_simple` / `pokerstars_classic`)
  -> Kuhn-Munkres Global 1-to-1 Rank Assignment -> Save `.npz` Profile + `calibration_sheet.png`

Pure-NumPy safe on import (OpenCV / PIL / yt-dlp / ffmpeg are optional runtime backends).

Examples:
  python3 tools/auto_train_from_media.py gameplay.mp4 --name pokerstars_mtt --set-default
  python3 tools/auto_train_from_media.py --url "https://www.twitch.tv/..." --duration 90 --name twitch_ps
  python3 tools/auto_train_from_media.py --github HarperJonesGPT/PokerGPT:images --name ps_simple_gh
  python3 tools/auto_train_from_media.py ~/Desktop/poker_screens --four-color --name friend_pc
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from poker_vision_fast.auto_align import auto_align_layout
from poker_vision_fast.card_reader import (
    DEFAULT_TEMPLATE_PATH,
    DeterministicCardReader,
    RANK_SHAPE,
    RANKS,
    SUIT_SHAPE,
    SUITS,
    TemplateBank,
    _resize_bilinear,
)
from poker_vision_fast.deck_profiles import DEFAULT_DECKS_DIR, DeckProfileRegistry
from poker_vision_fast.layout import TableLayout, default_pokerstars_layout
from poker_vision_fast.starter_templates import build_starter_card_bank
from tools.auto_calibrate_folder import (
    DEFAULT_CACHE_PATH,
    DEFAULT_SHEET_PATH,
    IMAGE_EXTS,
    ExtractedRankCrop,
    RankCluster,
    _collect_hh_votes,
    _collect_yolo_votes,
    _glyph_aspect_ratio,
    _load_rgb_image,
    assign_unique_ranks,
    build_template_bank_from_clusters,
    cluster_rank_crops,
    render_calibration_sheet,
    save_cluster_cache,
)
from tools.import_pokerstars_deck import import_deck_from_card_images

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".ts"}
GIF_EXTS = {".gif"}

_RANK_STEM_MAP: dict[str, str] = {
    "2": "2", "3": "3", "4": "4", "5": "5", "6": "6", "7": "7", "8": "8", "9": "9",
    "10": "T", "t": "T", "j": "J", "q": "Q", "k": "K", "a": "A",
}
_SUIT_STEM_MAP: dict[str, str] = {
    "s": "s", "spade": "s", "spades": "s", "picche": "s",
    "h": "h", "heart": "h", "hearts": "h", "cuori": "h",
    "d": "d", "diamond": "d", "diamonds": "d", "quadri": "d",
    "c": "c", "club": "c", "clubs": "c", "clover": "c", "fiori": "c",
}


@dataclass(frozen=True)
class MediaTrainingReport:
    """Summary metrics produced by an automated media training run."""

    source: str
    frames_read: int
    unique_frames: int
    crops_extracted: int
    clusters_found: int
    teacher_profile: str
    teacher_score: float
    calibrated_ranks: int
    suits_calibrated: int
    profile_path: Path | None
    sheet_path: Path | None


def _frame_signature(frame_rgb: np.ndarray) -> np.ndarray:
    """Compute a compact 32x32 RGB signature over the central card band for fast dedup."""
    h, w = frame_rgb.shape[:2]
    y1, y2 = int(h * 0.30), max(int(h * 0.30) + 1, int(h * 0.78))
    x1, x2 = int(w * 0.28), max(int(w * 0.28) + 1, int(w * 0.72))
    band = frame_rgb[y1:y2, x1:x2]
    bh, bw = band.shape[:2]
    ys = np.linspace(0, max(0, bh - 1), 32, dtype=np.int32)
    xs = np.linspace(0, max(0, bw - 1), 32, dtype=np.int32)
    return band[ys[:, None], xs[None, :]].astype(np.float32)


def _crop_frame_roi(frame_rgb: np.ndarray, roi: tuple[int, int, int, int] | None) -> np.ndarray:
    if roi is None:
        return frame_rgb
    x, y, rw, rh = roi
    h, w = frame_rgb.shape[:2]
    x1 = max(0, min(w - 1, int(x)))
    y1 = max(0, min(h - 1, int(y)))
    x2 = max(x1 + 1, min(w, x1 + max(1, int(rw))))
    y2 = max(y1 + 1, min(h, y1 + max(1, int(rh))))
    return frame_rgb[y1:y2, x1:x2]


def iter_video_frames(
    video_path: Path,
    interval_sec: float = 1.0,
    max_frames: int = 300,
) -> Iterator[tuple[str, np.ndarray]]:
    """Yield sampled RGB frames from a local video file (`.mp4/.mkv/.mov/...`).

    Prefers OpenCV `cv2.VideoCapture` (fast seek, zero temp disk I/O), and falls
    back cleanly to `ffmpeg` CLI extraction if OpenCV is unavailable.
    """
    path = Path(video_path)
    if not path.is_file():
        return

    # 1. Preferred backend: OpenCV VideoCapture
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(path))
        if cap.isOpened():
            try:
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                if fps <= 0.1 or fps > 240.0:
                    fps = 30.0
                step = max(1, int(round(fps * max(0.05, float(interval_sec)))))
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                yielded = 0
                frame_idx = 0
                while yielded < max_frames:
                    if total > 0 and frame_idx >= total:
                        break
                    if step > 5 and total > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                        ok, bgr = cap.read()
                        cur_idx = frame_idx
                        frame_idx += step
                    else:
                        ok, bgr = cap.read()
                        cur_idx = frame_idx
                        frame_idx += 1
                        if ok and (cur_idx % step != 0):
                            continue
                    if not ok or bgr is None:
                        break
                    rgb = bgr[:, :, ::-1].copy()
                    yield f"{path.name}#f{cur_idx}", rgb
                    yielded += 1
                return
            finally:
                cap.release()
    except Exception:
        pass

    # 2. Fallback backend: ffmpeg CLI
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return
    rate = 1.0 / max(0.1, float(interval_sec))
    with tempfile.TemporaryDirectory(prefix="poker_vid_") as tmp:
        out_pat = str(Path(tmp) / "frame_%05d.png")
        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-vf",
            f"fps={rate:.3f}",
            "-vframes",
            str(max(1, int(max_frames))),
            out_pat,
        ]
        try:
            subprocess.run(cmd, check=True, timeout=180)
        except Exception:
            return
        for idx, p in enumerate(sorted(Path(tmp).glob("frame_*.png"))):
            rgb = _load_rgb_image(p)
            if rgb is not None:
                yield f"{path.name}#f{idx}", rgb


def iter_gif_frames(
    gif_path: Path,
    step: int = 1,
    max_frames: int = 200,
) -> Iterator[tuple[str, np.ndarray]]:
    """Yield sampled RGB frames from an animated GIF via PIL."""
    try:
        from PIL import Image, ImageSequence

        with Image.open(str(gif_path)) as im:
            yielded = 0
            stride = max(1, int(step))
            for idx, frame in enumerate(ImageSequence.Iterator(im)):
                if idx % stride != 0:
                    continue
                if yielded >= max_frames:
                    break
                yield f"{Path(gif_path).name}#g{idx}", np.asarray(frame.convert("RGB"), dtype=np.uint8)
                yielded += 1
    except Exception:
        return


def iter_media_source_frames(
    source: Path,
    interval_sec: float = 1.0,
    max_frames: int = 300,
) -> Iterator[tuple[str, np.ndarray]]:
    """Yield `(label, rgb_frame)` from an image, GIF, video, or directory of mixed media."""
    src = Path(source)
    if src.is_file():
        ext = src.suffix.lower()
        if ext in VIDEO_EXTS:
            yield from iter_video_frames(src, interval_sec=interval_sec, max_frames=max_frames)
        elif ext in GIF_EXTS:
            yield from iter_gif_frames(src, step=max(1, int(round(interval_sec))), max_frames=max_frames)
        elif ext in IMAGE_EXTS:
            rgb = _load_rgb_image(src)
            if rgb is not None:
                yield src.name, rgb
        return

    if not src.is_dir():
        return

    yielded = 0
    for path in sorted(src.rglob("*")):
        if yielded >= max_frames or not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext in IMAGE_EXTS:
            rgb = _load_rgb_image(path)
            if rgb is not None:
                yield str(path), rgb
                yielded += 1
        elif ext in GIF_EXTS:
            for lbl, fr in iter_gif_frames(path, step=2, max_frames=max_frames - yielded):
                yield lbl, fr
                yielded += 1
        elif ext in VIDEO_EXTS:
            for lbl, fr in iter_video_frames(path, interval_sec=interval_sec, max_frames=max_frames - yielded):
                yield lbl, fr
                yielded += 1


def capture_frames_from_stream_url(
    url: str,
    out_dir: Path,
    duration_sec: int = 90,
    interval_sec: float = 1.5,
    max_frames: int = 120,
) -> list[Path]:
    """Download/sample frames from a YouTube, Twitch, or direct media URL.

    Uses `yt-dlp` + `ffmpeg` for streaming platforms (YouTube/Twitch/Kick), or
    direct `urllib` download for static image/video URLs.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lower = url.lower().split("?", 1)[0]

    # Direct static media URL (image, GIF, or mp4)
    if any(lower.endswith(ext) for ext in (IMAGE_EXTS | GIF_EXTS | VIDEO_EXTS)):
        fname = Path(lower).name or "media_download.bin"
        dest = out_dir / fname
        req = urllib.request.Request(url, headers={"User-Agent": "PokerFastVisionTrainer/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            dest.write_bytes(resp.read())
        return [dest]

    # Streaming URL (YouTube / Twitch / Kick / HLS) -> resolve stream via yt-dlp + sample via ffmpeg
    ytdlp = shutil.which("yt-dlp")
    ffmpeg = shutil.which("ffmpeg")
    if not ytdlp or not ffmpeg:
        missing = [name for name, b in (("yt-dlp", ytdlp), ("ffmpeg", ffmpeg)) if not b]
        raise RuntimeError(
            f"Per allenarti da live/YouTube/Twitch servono: {', '.join(missing)}.\n"
            "Installali una volta sola:\n"
            "  macOS:   brew install yt-dlp ffmpeg\n"
            "  Windows: winget install yt-dlp.yt-dlp Gyan.FFmpeg\n"
            "  Linux:   sudo apt-get install ffmpeg && pip install yt-dlp"
        )

    stream_url = subprocess.check_output(
        [ytdlp, "-g", "-f", "best[height<=1080]/best", url],
        text=True,
        timeout=45,
    ).strip().splitlines()[0]

    rate = 1.0 / max(0.2, float(interval_sec))
    out_pat = str(out_dir / "stream_%05d.png")
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        stream_url,
        "-t",
        str(max(5, int(duration_sec))),
        "-vf",
        f"fps={rate:.3f}",
        "-vframes",
        str(max(1, int(max_frames))),
        out_pat,
    ]
    subprocess.run(cmd, check=True, timeout=max(60, int(duration_sec) + 45))
    return sorted(out_dir.glob("stream_*.png"))


def _extract_auto_polarity_glyph(path: Path, out_shape: tuple[int, int]) -> np.ndarray | None:
    """Extract tight normalized glyph mask from a standalone rank/suit PNG (auto light/dark polarity)."""
    try:
        from PIL import Image

        im = Image.open(str(path)).convert("RGBA")
        arr = np.asarray(im, dtype=np.float32)
    except Exception:
        return None
    if arr.size == 0 or arr.shape[0] < 4 or arr.shape[1] < 4:
        return None

    alpha = arr[:, :, 3:4] / 255.0
    rgb = arr[:, :, :3] * alpha + 255.0 * (1.0 - alpha)
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    border = np.concatenate([lum[0, :], lum[-1, :], lum[:, 0], lum[:, -1]])
    bg = float(np.median(border))
    hi = float(np.percentile(lum, 98))
    lo = float(np.percentile(lum, 2))

    # Auto-detect inverted templates (bright glyph on dark/gray background) vs normal dark-on-white.
    if (hi - bg) > (bg - lo) + 12.0:
        ink = np.clip((lum - bg) / max(hi - bg, 25.0), 0.0, 1.0)
    else:
        val = rgb.min(axis=2)
        bg_v = float(np.percentile(val, 92))
        ink = np.clip((bg_v - val) / max(bg_v - 40.0, 40.0), 0.0, 1.0)

    ys, xs = np.where(ink >= 0.28)
    if ys.size < 4 or xs.size < 2:
        return None
    tight = ink[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
    return _resize_bilinear(tight, out_shape[0], out_shape[1])


def import_glyph_folder(directory: Path) -> tuple[TemplateBank, int, int]:
    """Import standalone rank/suit glyph PNGs (`2.png..A.png`, `Spades.png`, `s.png`, ...) with auto-polarity."""
    bank = TemplateBank()
    ranks_imported = 0
    suits_imported = 0
    root = Path(directory)
    if not root.exists():
        return bank, 0, 0

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        stem = path.stem.strip().lower()
        if stem in _RANK_STEM_MAP:
            rk = _RANK_STEM_MAP[stem]
            mask = _extract_auto_polarity_glyph(path, RANK_SHAPE)
            if mask is not None:
                bank.add_rank_mask(rk, mask)
                ranks_imported += 1
        elif stem in _SUIT_STEM_MAP:
            st = _SUIT_STEM_MAP[stem]
            mask = _extract_auto_polarity_glyph(path, SUIT_SHAPE)
            if mask is not None:
                bank.add_suit_mask(st, mask)
                suits_imported += 1
    return bank, ranks_imported, suits_imported


def import_deck_from_github(
    repo_spec: str,
    profile_name: str,
    decks_dir: Path = DEFAULT_DECKS_DIR,
    set_default: bool = False,
) -> tuple[TemplateBank, Path]:
    """Sparse-clone a public GitHub `owner/repo:subpath` card/glyph folder into a TemplateBank `.npz`."""
    if ":" in repo_spec:
        repo, subpath = repo_spec.split(":", 1)
    else:
        repo, subpath = repo_spec, ""
    repo = repo.strip().strip("/")
    subpath = subpath.strip().strip("/")
    if "/" not in repo:
        raise ValueError(f"Specifica GitHub non valida (usa owner/repo:cartella): {repo_spec!r}")

    with tempfile.TemporaryDirectory(prefix="poker_gh_") as tmp:
        clone_dir = Path(tmp) / "repo"
        url = f"https://github.com/{repo}.git"
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", url, str(clone_dir)],
            check=True,
            timeout=90,
        )
        if subpath:
            subprocess.run(["git", "-C", str(clone_dir), "sparse-checkout", "init", "--cone"], check=True)
            subprocess.run(["git", "-C", str(clone_dir), "sparse-checkout", "set", subpath], check=True)
        subprocess.run(["git", "-C", str(clone_dir), "checkout"], check=True, timeout=90)

        target_dir = clone_dir / subpath if subpath else clone_dir
        # 1. Try full-card sprites (`As.png`, `10c.png`, ...)
        bank_cards, card_cnt = import_deck_from_card_images(target_dir)
        # 2. Try standalone rank/suit glyph PNGs (`2.png..A.png`, `Spades.png`, ...)
        bank_glyphs, r_cnt, s_cnt = import_glyph_folder(target_dir)

        bank = bank_cards if bank_cards.calibrated_rank_count >= bank_glyphs.calibrated_rank_count else bank_glyphs
        if bank.calibrated_rank_count == 0:
            raise RuntimeError(
                f"Nessuna carta o glifo riconosciuto in {repo}:{subpath} "
                f"(full_cards={card_cnt}, rank_glyphs={r_cnt}, suit_glyphs={s_cnt})"
            )

    reg = DeckProfileRegistry(decks_dir)
    out = reg.save_profile(profile_name, bank)
    if set_default:
        bank.save(DEFAULT_TEMPLATE_PATH)
    return bank, out


def train_from_frames(
    frames: Iterator[tuple[str, np.ndarray]],
    source_label: str,
    profile_name: str = "pokerstars_media",
    layout: TableLayout | None = None,
    four_color_deck: bool = True,
    auto_align: bool = True,
    table_roi: tuple[int, int, int, int] | None = None,
    dedup_mad_threshold: float = 0.8,
    ncc_threshold: float = 0.90,
    min_cluster_size: int = 2,
    hh_dir: Path | None = None,
    yolo_weights: Path | None = None,
    decks_dir: Path = DEFAULT_DECKS_DIR,
    sheet_path: Path | None = DEFAULT_SHEET_PATH,
    cache_path: Path | None = DEFAULT_CACHE_PATH,
    set_default: bool = False,
    out_template_path: Path = DEFAULT_TEMPLATE_PATH,
) -> tuple[TemplateBank, list[RankCluster], MediaTrainingReport]:
    """Train a calibrated `TemplateBank` automatically from any frame stream (video/GIF/folder/live)."""
    base_layout = layout if layout is not None else default_pokerstars_layout(four_color_deck=four_color_deck)
    empty_bank = TemplateBank()
    crops: list[ExtractedRankCrop] = []
    raw_card_slots: list[np.ndarray] = []

    frames_read = 0
    unique_frames = 0
    last_sig: np.ndarray | None = None

    for label, raw_frame in frames:
        if raw_frame is None or raw_frame.ndim != 3:
            continue
        frames_read += 1
        frame = _crop_frame_roi(raw_frame, table_roi)
        if frame.shape[0] < 120 or frame.shape[1] < 160:
            continue

        sig = _frame_signature(frame)
        if last_sig is not None and float(np.mean(np.abs(sig - last_sig))) < dedup_mad_threshold:
            continue
        last_sig = sig
        unique_frames += 1

        cur_layout = base_layout
        if auto_align:
            aln = auto_align_layout(frame, base=base_layout)
            if aln.aligned:
                cur_layout = aln.layout

        reader = DeterministicCardReader(
            empty_bank,
            four_color_deck=four_color_deck,
            rank_sub=cur_layout.rank_sub,
            suit_sub=cur_layout.suit_sub,
        )

        slot_specs = [
            (f"hero_{i}", roi) for i, roi in enumerate(cur_layout.hero_cards)
        ] + [
            (f"board_{i}", roi) for i, roi in enumerate(cur_layout.board_cards)
        ]

        for slot_name, roi in slot_specs:
            slot_img = roi.crop(frame)
            feats = reader.extract_clean_card_features(slot_img, bgr=False)
            if not feats["present"] or feats["rank_mask"] is None:
                continue
            white_ratio = float(feats["white_ratio"])
            bg_lum = float(feats["bg_lum"])
            ink_ratio = float(feats["rank_ink_ratio"])
            if white_ratio < 0.28 or bg_lum < 180.0 or not (0.04 <= ink_ratio <= 0.72):
                continue

            if len(raw_card_slots) < 40:
                raw_card_slots.append(slot_img.copy())

            face = feats["face"]
            rank_crop = feats["rank_crop"]
            suit = feats["suit"]
            suit_conf = float(feats["suit_conf"])
            suit_mask = feats["suit_mask"]
            quality = (
                0.40 * min(1.0, white_ratio / 0.65)
                + 0.30 * min(1.0, (bg_lum - 170.0) / 85.0)
                + 0.30 * suit_conf
            )
            crops.append(
                ExtractedRankCrop(
                    mask=feats["rank_mask"].astype(np.float32, copy=True),
                    raw_crop=face.copy(),
                    source_file=label,
                    slot_name=slot_name,
                    suit=str(suit) if suit is not None else None,
                    suit_conf=suit_conf,
                    aspect=_glyph_aspect_ratio(rank_crop),
                    quality=quality,
                    suit_mask=suit_mask.astype(np.float32, copy=True) if suit_mask is not None else None,
                )
            )

    if not crops:
        report = MediaTrainingReport(
            source=source_label,
            frames_read=frames_read,
            unique_frames=unique_frames,
            crops_extracted=0,
            clusters_found=0,
            teacher_profile="none",
            teacher_score=0.0,
            calibrated_ranks=0,
            suits_calibrated=0,
            profile_path=None,
            sheet_path=None,
        )
        return build_starter_card_bank(), [], report

    # Select best bundled/local pretrained PokerStars teacher automatically (<0.5 ms)!
    registry = DeckProfileRegistry(decks_dir=decks_dir)
    registry.load_all(include_starter=True, include_pretrained=True)
    teacher_name, teacher_bank, teacher_score = registry.select_best_profile(
        raw_card_slots,
        rank_sub=base_layout.rank_sub,
        min_score=0.65,
    )

    eff_min_size = min_cluster_size if unique_frames >= 5 else 1
    clusters = cluster_rank_crops(
        crops,
        ncc_threshold=ncc_threshold,
        max_clusters=16,
        min_cluster_size=eff_min_size,
    )

    hh_votes = _collect_hh_votes(clusters, hh_dir) if hh_dir else None
    yolo_votes = _collect_yolo_votes(clusters, yolo_weights) if yolo_weights else None
    assign_unique_ranks(
        clusters,
        starter_bank=teacher_bank,
        hh_votes=hh_votes,
        yolo_votes=yolo_votes,
    )

    # Start from the best teacher bank so any unseen ranks keep real PokerStars pretrained masks!
    base_bank = TemplateBank()
    for r, mat in teacher_bank.rank_templates.items():
        base_bank.set_rank_template(r, mat, source=teacher_bank.rank_source(r), count=teacher_bank.rank_count(r))
    for s, mat in teacher_bank.suit_templates.items():
        base_bank.set_suit_template(s, mat, source="pretrained", count=0)

    bank = build_template_bank_from_clusters(clusters, base_bank=base_bank)
    saved_profile = registry.save_profile(profile_name, bank)
    if set_default:
        bank.save(out_template_path)

    saved_sheet: Path | None = None
    if sheet_path is not None:
        saved_sheet = render_calibration_sheet(clusters, sheet_path)
    if cache_path is not None:
        save_cluster_cache(clusters, cache_path)

    report = MediaTrainingReport(
        source=source_label,
        frames_read=frames_read,
        unique_frames=unique_frames,
        crops_extracted=len(crops),
        clusters_found=len(clusters),
        teacher_profile=teacher_name,
        teacher_score=teacher_score,
        calibrated_ranks=bank.calibrated_rank_count,
        suits_calibrated=len(bank.suit_templates),
        profile_path=saved_profile,
        sheet_path=saved_sheet,
    )
    return bank, clusters, report


def _parse_roi_arg(text: str | None) -> tuple[int, int, int, int] | None:
    if not text:
        return None
    parts = [int(p.strip()) for p in text.split(",")]
    if len(parts) != 4:
        raise ValueError("--roi must be x,y,width,height")
    return (parts[0], parts[1], parts[2], parts[3])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero-label PokerStars card template trainer from video, live stream, GIF, folder, or GitHub."
    )
    parser.add_argument("source", nargs="?", default=None, help="Local video (.mp4/.mkv/.mov), GIF, screenshot, or folder")
    parser.add_argument("--url", default=None, help="YouTube, Twitch, or direct media URL to sample frames from")
    parser.add_argument("--github", default=None, help="Public GitHub card repo 'owner/repo:subpath' to import")
    parser.add_argument("--name", default="pokerstars_media", help="Output profile name in ~/.poker_fast_decks/")
    parser.add_argument("--decks-dir", type=Path, default=DEFAULT_DECKS_DIR, help="Deck profiles directory")
    parser.add_argument("--out", type=Path, default=DEFAULT_TEMPLATE_PATH, help="Default template bank path (used with --set-default)")
    parser.add_argument("--set-default", action="store_true", help="Also save trained bank as default ~/.poker_fast_templates.npz")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between sampled video/stream frames")
    parser.add_argument("--duration", type=int, default=90, help="Max seconds to capture from a live stream URL")
    parser.add_argument("--max-frames", type=int, default=300, help="Max frames to process")
    parser.add_argument("--roi", default=None, help="Optional table crop inside video/stream frame: x,y,width,height")
    parser.add_argument("--two-color", action="store_true", help="Use 2-color deck suit classification instead of 4-color")
    parser.add_argument("--layout", type=Path, default=None, help="Optional TableLayout JSON path")
    parser.add_argument("--hh-dir", type=Path, default=None, help="Optional PokerStars HandHistory folder for Tier-1 voting")
    parser.add_argument("--yolo", type=Path, default=None, help="Optional YOLO weights for Tier-2 voting")
    parser.add_argument("--sheet", type=Path, default=DEFAULT_SHEET_PATH, help="Output PNG calibration verification sheet")
    parser.add_argument("--no-auto-align", action="store_true", help="Disable per-frame auto_align_layout")
    args = parser.parse_args(argv)

    if args.github:
        try:
            bank, out = import_deck_from_github(
                args.github,
                profile_name=args.name,
                decks_dir=args.decks_dir,
                set_default=args.set_default,
            )
            print(
                f"[OK] Importato da GitHub ({args.github}) -> "
                f"{bank.calibrated_rank_count}/13 rank + {len(bank.suit_templates)}/4 semi -> {out}"
            )
            return 0
        except Exception as exc:
            print(f"[ERROR] Import GitHub fallito: {exc}", file=sys.stderr)
            return 1

    layout = TableLayout.load(args.layout) if args.layout else default_pokerstars_layout(four_color_deck=not args.two_color)
    roi = _parse_roi_arg(args.roi)

    if args.url:
        with tempfile.TemporaryDirectory(prefix="poker_stream_") as tmp:
            try:
                files = capture_frames_from_stream_url(
                    args.url,
                    Path(tmp),
                    duration_sec=args.duration,
                    interval_sec=args.interval,
                    max_frames=args.max_frames,
                )
            except Exception as exc:
                print(f"[ERROR] Cattura da URL fallita:\n{exc}", file=sys.stderr)
                return 1
            frames = iter_media_source_frames(Path(tmp), interval_sec=args.interval, max_frames=args.max_frames)
            _, _, report = train_from_frames(
                frames,
                source_label=args.url,
                profile_name=args.name,
                layout=layout,
                four_color_deck=not args.two_color,
                auto_align=not args.no_auto_align,
                table_roi=roi,
                hh_dir=args.hh_dir,
                yolo_weights=args.yolo,
                decks_dir=args.decks_dir,
                sheet_path=args.sheet,
                set_default=args.set_default,
                out_template_path=args.out,
            )
    elif args.source:
        src = Path(args.source).expanduser()
        if not src.exists():
            print(f"[ERROR] Sorgente non trovata: {src}", file=sys.stderr)
            return 1
        frames = iter_media_source_frames(src, interval_sec=args.interval, max_frames=args.max_frames)
        _, _, report = train_from_frames(
            frames,
            source_label=str(src),
            profile_name=args.name,
            layout=layout,
            four_color_deck=not args.two_color,
            auto_align=not args.no_auto_align,
            table_roi=roi,
            hh_dir=args.hh_dir,
            yolo_weights=args.yolo,
            decks_dir=args.decks_dir,
            sheet_path=args.sheet,
            set_default=args.set_default,
            out_template_path=args.out,
        )
    else:
        parser.error("Specifica una sorgente (video/GIF/cartella), --url <stream>, oppure --github owner/repo:path.")
        return 2

    print(
        f"Training completato da {report.source}:\n"
        f"  Frame letti: {report.frames_read} | Unici: {report.unique_frames} | Carte estratte: {report.crops_extracted}\n"
        f"  Cluster trovati: {report.clusters_found} | Teacher auto-scelto: {report.teacher_profile} ({report.teacher_score:.2f})\n"
        f"  Template calibrati: {report.calibrated_ranks}/13 rank + {report.suits_calibrated}/4 semi\n"
        f"  Profilo salvato: {report.profile_path}\n"
        f"  Foglio verifica: {report.sheet_path}"
    )
    return 0 if report.crops_extracted > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
