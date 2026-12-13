"""Incremental local PokerStars Hand History watcher (0 OCR, 100% accuracy).

PokerStars writes completed hands to local `.txt` files immediately after each
hand ends. Reading those files incrementally by byte offset costs <0.2 ms and
gives 100%-accurate opponent VPIP, PFR, 3-Bet, Aggression Factor, and structured
`CompletedHand` ground-truth objects (hero cards, board, stacks, dealer, pot)
without ever running OCR on nicknames.
"""

from __future__ import annotations

import os
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from poker.engine import VillainProfile

_WIN_LOCAL = Path(os.getenv("LOCALAPPDATA", "")) if os.getenv("LOCALAPPDATA") else None

DEFAULT_HH_DIRS = tuple(
    p
    for p in (
        Path.home() / "Library" / "Application Support" / "PokerStarsIT" / "HandHistory",
        Path.home() / "Library" / "Application Support" / "PokerStars" / "HandHistory",
        Path.home() / "Library" / "Application Support" / "PokerStarsEU" / "HandHistory",
        (_WIN_LOCAL / "PokerStars.IT" / "HandHistory") if _WIN_LOCAL else None,
        (_WIN_LOCAL / "PokerStars" / "HandHistory") if _WIN_LOCAL else None,
        (_WIN_LOCAL / "PokerStars.EU" / "HandHistory") if _WIN_LOCAL else None,
    )
    if p is not None
)

_HAND_SPLIT_RE = re.compile(
    r"(?=(?:PokerStars|Mano PokerStars)\s+(?:Hand|Zoom Hand|Mano|Torneo|#))",
    re.IGNORECASE,
)
_HAND_ID_RE = re.compile(r"#(\d+)")
_TOURNAMENT_ID_RE = re.compile(r"(?:Torneo|Tournament)\s+#(\d+)", re.IGNORECASE)
_TABLE_NAME_RE = re.compile(r"^(?:Tavolo|Table)\s+'([^']+)'", re.IGNORECASE | re.MULTILINE)
_BLINDS_RE = re.compile(
    r"\([^)]*?[$€£]?\s*[\d.,]+\s*/\s*[$€£]?\s*([\d.,]+)(?:\s*[A-Z]{2,4})?[^)]*\)"
)
_TIMESTAMP_RE = re.compile(
    r"(\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2}(?:\s+[A-Z]{2,5})?)"
)
_DEALER_RE = re.compile(
    r"(?:Seat\s+#?(\d+)\s+is\s+the\s+button|bottone\s+(?:è|e'?)\s+al\s+posto\s+#?(\d+))",
    re.IGNORECASE,
)
_SEAT_LINE_RE = re.compile(
    r"^(?:Seat|Posto)\s+(\d+):\s+(.+?)\s+\(([^)]+)\)",
    re.MULTILINE,
)
_STACK_AMT_RE = re.compile(
    r"[$€£]?\s*([\d.,]+)\s+(?:in\s+(?:chips|fiches))",
    re.IGNORECASE,
)
_DEALT_TO_RE = re.compile(
    r"^(?:Dealt to|Distribuite a)\s+(.+?)\s+\[([^\]]+)\]",
    re.IGNORECASE | re.MULTILINE,
)
_TOTAL_POT_RE = re.compile(
    r"(?:Total pot|Piatto totale)\s+[$€£]?\s*([\d.,]+)",
    re.IGNORECASE,
)
_BOARD_FALLBACK_RE = re.compile(
    r"^(?!.*\b(?:SECOND|SECONDO)\b).*?\bBoard\s+\[([^\]]+)\]",
    re.IGNORECASE | re.MULTILINE,
)
_ACTION_RE = re.compile(
    r"^([^:\n]+?):\s+(folds|checks|calls|bets|raises|folda|fa check|chiama|punta|rilancia)\b",
    re.IGNORECASE | re.MULTILINE,
)
_SECTION_RE = re.compile(r"^\*\*\*\s+([^*]+?)\s+\*\*\*(.*)$", re.MULTILINE)
_BRACKET_RE = re.compile(r"\[([^\]]+)\]")

_VALID_RANKS = set("23456789TJQKA")
_VALID_SUITS = set("shdc")


def _normalize_card_token(tok: str) -> str | None:
    s = tok.strip()
    if not s:
        return None
    if len(s) == 3 and s[:2] == "10":
        rank, suit = "T", s[2].lower()
    elif len(s) == 2:
        rank, suit = s[0].upper(), s[1].lower()
    else:
        return None
    if rank in _VALID_RANKS and suit in _VALID_SUITS:
        return f"{rank}{suit}"
    return None


def _parse_cards_str(raw: str) -> list[str]:
    out: list[str] = []
    for tok in raw.replace(",", " ").split():
        card = _normalize_card_token(tok)
        if card and card not in out:
            out.append(card)
    return out


def _parse_amount(raw: str | None) -> float | None:
    if not raw:
        return None
    tok = raw.strip().lstrip("$€£").strip()
    if not tok:
        return None
    if "," in tok and "." in tok:
        if tok.rfind(",") < tok.rfind("."):
            tok = tok.replace(",", "")
        else:
            tok = tok.replace(".", "").replace(",", ".")
    elif "," in tok:
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+", tok):
            tok = tok.replace(",", "")
        else:
            tok = tok.replace(",", ".")
    try:
        return float(tok)
    except ValueError:
        return None


def _classify_archetype(
    vpip: float,
    pfr: float,
    af: float,
    hands: int,
    min_hands: int = 8,
) -> str:
    if hands < min_hands:
        return "SAMPLE"
    if vpip <= 16.0:
        return "NIT"
    if vpip <= 28.0 and pfr >= 14.0:
        return "TAG"
    if vpip > 36.0 and af < 1.2:
        return "STATION"
    # Check MANIAC before LAG so high-VPIP high-AF maniacs are not shadowed by LAG.
    if vpip > 45.0 and af >= 2.5:
        return "MANIAC"
    if vpip > 32.0 and pfr >= 22.0:
        return "LAG"
    return "REG"


@dataclass
class CompletedHand:
    """Structured ground-truth record parsed from one PokerStars IT/EN hand block."""

    hand_id: str
    timestamp: str
    hero_name: str
    hero_cards: list[str]
    board_cards: list[str]
    pot_bb: float
    players: list[str]
    big_blind: float
    is_tournament: bool
    dealer_seat_hh: int | None
    seat_players: dict[int, str] = field(default_factory=dict)
    stacks_bb: dict[str, float] = field(default_factory=dict)
    is_run_it_twice: bool = False
    table_name: str = ""
    tournament_id: str = ""


@dataclass
class OpponentStats:
    name: str
    hands: int = 0
    vpip_hands: int = 0
    pfr_hands: int = 0
    three_bet_hands: int = 0
    postflop_bets_raises: int = 0
    postflop_calls: int = 0

    @property
    def vpip(self) -> float:
        return (self.vpip_hands / self.hands * 100.0) if self.hands else 0.0

    @property
    def pfr(self) -> float:
        return (self.pfr_hands / self.hands * 100.0) if self.hands else 0.0

    @property
    def three_bet(self) -> float:
        return (self.three_bet_hands / self.hands * 100.0) if self.hands else 0.0

    @property
    def aggression_factor(self) -> float:
        if self.postflop_calls == 0:
            return float(self.postflop_bets_raises) if self.postflop_bets_raises else 1.0
        return self.postflop_bets_raises / self.postflop_calls

    @property
    def archetype(self) -> str:
        return _classify_archetype(self.vpip, self.pfr, self.aggression_factor, self.hands, min_hands=8)

    def summary(self) -> str:
        return (
            f"{self.name} [{self.archetype}] "
            f"VPIP {self.vpip:.0f}% / PFR {self.pfr:.0f}% / AF {self.aggression_factor:.1f} ({self.hands}h)"
        )


def _classify_verb(verb: str) -> str:
    v = verb.strip().lower()
    if v in ("folds", "folda"):
        return "fold"
    if v in ("checks", "fa check"):
        return "check"
    if v in ("calls", "chiama"):
        return "call"
    if v in ("bets", "punta"):
        return "bet"
    if v in ("raises", "rilancia"):
        return "raise"
    return "other"


def parse_hand_history_block(block: str) -> dict[str, object] | None:
    """Parse one PokerStars IT/EN hand history text block into structured stats + CompletedHand."""
    text = (block or "").strip()
    if not text:
        return None

    # Parse header line metadata (hand_id, tournament flag, big_blind, timestamp).
    first_line = text.splitlines()[0] if text else ""
    hid_m = _HAND_ID_RE.search(first_line)
    hand_id = hid_m.group(1) if hid_m else ""
    is_tournament = ("TORNEO" in first_line.upper()) or ("TOURNAMENT" in first_line.upper())
    ts_m = _TIMESTAMP_RE.search(first_line)
    timestamp = ts_m.group(1).strip() if ts_m else ""

    big_blind = 1.0
    blinds_m = _BLINDS_RE.search(first_line)
    if blinds_m:
        bb_val = _parse_amount(blinds_m.group(1))
        if bb_val is not None and bb_val > 0.0:
            big_blind = bb_val

    dealer_seat_hh: int | None = None
    dealer_m = _DEALER_RE.search(text)
    if dealer_m:
        raw_seat = dealer_m.group(1) or dealer_m.group(2)
        if raw_seat:
            dealer_seat_hh = int(raw_seat)

    # Parse seats and starting stacks (avoid duplicating summary Seat lines by stopping at first section).
    first_sec = _SECTION_RE.search(text)
    header_zone = text[:first_sec.start()] if first_sec else text
    seat_players: dict[int, str] = {}
    players: list[str] = []
    stacks_bb: dict[str, float] = {}
    for m in _SEAT_LINE_RE.finditer(header_zone):
        seat_num = int(m.group(1))
        name = m.group(2).strip()
        meta = m.group(3)
        if seat_num not in seat_players:
            seat_players[seat_num] = name
            players.append(name)
        st_m = _STACK_AMT_RE.search(meta)
        if st_m:
            amt = _parse_amount(st_m.group(1))
            if amt is not None:
                stacks_bb[name] = round(amt / big_blind, 2)

    if len(players) < 2:
        return None

    # Hero name and hole cards
    hero_name = ""
    hero_cards: list[str] = []
    dealt_m = _DEALT_TO_RE.search(text)
    if dealt_m:
        hero_name = dealt_m.group(1).strip()
        hero_cards = _parse_cards_str(dealt_m.group(2))

    # Sections: preflop, postflop, board cards (ignoring Run-It-Twice SECOND/SECONDO boards)
    sections = list(_SECTION_RE.finditer(text))
    preflop_text = ""
    postflop_parts: list[str] = []
    board_cards: list[str] = []
    is_run_it_twice = False
    for idx, match in enumerate(sections):
        title = match.group(1).strip().upper()
        header_rest = match.group(2) or ""
        start = match.end()
        end = sections[idx + 1].start() if idx + 1 < len(sections) else len(text)
        body = text[start:end]

        if "SECOND" in title or "SECONDO" in title:
            is_run_it_twice = True
            continue
        if "HOLE CARDS" in title or "CARTE COPERTE" in title:
            preflop_text = body
        elif any(k in title for k in ("FLOP", "TURN", "RIVER")):
            postflop_parts.append(body)
            for bm in _BRACKET_RE.finditer(header_rest):
                for card in _parse_cards_str(bm.group(1)):
                    if card not in board_cards and len(board_cards) < 5:
                        board_cards.append(card)

    if not board_cards:
        fb_m = _BOARD_FALLBACK_RE.search(text)
        if fb_m:
            board_cards = _parse_cards_str(fb_m.group(1))[:5]

    # Total pot in BB
    pot_bb = 0.0
    pot_m = _TOTAL_POT_RE.search(text)
    if pot_m:
        pot_val = _parse_amount(pot_m.group(1))
        if pot_val is not None and pot_val >= 0.0:
            pot_bb = round(pot_val / big_blind, 2)

    vpip_set: set[str] = set()
    pfr_set: set[str] = set()
    three_bet_set: set[str] = set()
    preflop_raises = 0

    for m in _ACTION_RE.finditer(preflop_text):
        player = m.group(1).strip()
        act = _classify_verb(m.group(2))
        if act == "call":
            vpip_set.add(player)
        elif act in ("bet", "raise"):
            vpip_set.add(player)
            pfr_set.add(player)
            if preflop_raises >= 1:
                three_bet_set.add(player)
            preflop_raises += 1

    post_aggr: dict[str, int] = {}
    post_calls: dict[str, int] = {}
    for body in postflop_parts:
        for m in _ACTION_RE.finditer(body):
            player = m.group(1).strip()
            act = _classify_verb(m.group(2))
            if act in ("bet", "raise"):
                post_aggr[player] = post_aggr.get(player, 0) + 1
            elif act == "call":
                post_calls[player] = post_calls.get(player, 0) + 1

    if not is_run_it_twice and re.search(
        r"\b(?:SECOND|SECONDO)\s+(?:FLOP|TURN|RIVER|BOARD|SHOW\s*DOWN)\b",
        text,
        re.IGNORECASE,
    ):
        is_run_it_twice = True

    tid_m = _TOURNAMENT_ID_RE.search(first_line)
    tournament_id = tid_m.group(1) if tid_m else ""
    tname_m = _TABLE_NAME_RE.search(header_zone)
    table_name = tname_m.group(1).strip() if tname_m else ""

    hand = CompletedHand(
        hand_id=hand_id,
        timestamp=timestamp,
        hero_name=hero_name,
        hero_cards=hero_cards,
        board_cards=board_cards,
        pot_bb=pot_bb,
        players=players,
        big_blind=big_blind,
        is_tournament=is_tournament,
        dealer_seat_hh=dealer_seat_hh,
        seat_players=seat_players,
        stacks_bb=stacks_bb,
        is_run_it_twice=is_run_it_twice,
        table_name=table_name,
        tournament_id=tournament_id,
    )

    return {
        "players": players,
        "vpip": vpip_set,
        "pfr": pfr_set,
        "three_bet": three_bet_set,
        "postflop_aggr": post_aggr,
        "postflop_calls": post_calls,
        "hand": hand,
    }


def parse_completed_hand(block: str) -> CompletedHand | None:
    """Parse one PokerStars IT/EN hand history block directly into a CompletedHand."""
    parsed = parse_hand_history_block(block)
    if parsed is None:
        return None
    return parsed["hand"]  # type: ignore[return-value]


class PokerStarsHHWatcher:
    """Watches local PokerStars Hand History `.txt` files incrementally."""

    def __init__(self, directories: Iterable[str | Path] | None = None):
        self.directories = [Path(d) for d in (directories or DEFAULT_HH_DIRS)]
        self._offsets: dict[Path, int] = {}
        self._remainders: dict[Path, str] = {}
        self.stats: dict[str, OpponentStats] = {}
        self.hands_parsed: int = 0
        self.hero_name: str | None = None
        self.completed_hands: deque[CompletedHand] = deque(maxlen=200)
        self._pending_hands: deque[CompletedHand] = deque(maxlen=200)
        self._seen_hand_ids: set[str] = set()
        self._callbacks: list[Callable[[CompletedHand], None]] = []

    def on_hand_completed(self, cb: Callable[[CompletedHand], None]) -> None:
        """Register a callback invoked whenever a new CompletedHand is parsed."""
        self._callbacks.append(cb)

    def drain_completed_hands(self) -> list[CompletedHand]:
        """Return and clear newly parsed hands accumulated since the last drain."""
        out = list(self._pending_hands)
        self._pending_hands.clear()
        return out

    def latest_hand(self) -> CompletedHand | None:
        """Return the most recently parsed CompletedHand, or None."""
        return self.completed_hands[-1] if self.completed_hands else None

    def _apply_hand(self, parsed: dict[str, object]) -> bool:
        hand: CompletedHand = parsed["hand"]  # type: ignore[assignment]
        if hand.hand_id:
            if hand.hand_id in self._seen_hand_ids:
                return False
            self._seen_hand_ids.add(hand.hand_id)

        self.hands_parsed += 1
        if hand.hero_name:
            self.hero_name = hand.hero_name

        players: list[str] = parsed["players"]  # type: ignore[assignment]
        vpip_set: set[str] = parsed["vpip"]  # type: ignore[assignment]
        pfr_set: set[str] = parsed["pfr"]  # type: ignore[assignment]
        three_bet_set: set[str] = parsed["three_bet"]  # type: ignore[assignment]
        post_aggr: dict[str, int] = parsed["postflop_aggr"]  # type: ignore[assignment]
        post_calls: dict[str, int] = parsed["postflop_calls"]  # type: ignore[assignment]

        for name in players:
            st = self.stats.get(name)
            if st is None:
                st = OpponentStats(name=name)
                self.stats[name] = st
            st.hands += 1
            if name in vpip_set:
                st.vpip_hands += 1
            if name in pfr_set:
                st.pfr_hands += 1
            if name in three_bet_set:
                st.three_bet_hands += 1
            st.postflop_bets_raises += post_aggr.get(name, 0)
            st.postflop_calls += post_calls.get(name, 0)

        self.completed_hands.append(hand)
        self._pending_hands.append(hand)
        for cb in self._callbacks:
            try:
                cb(hand)
            except Exception:
                pass
        return True

    def ingest_text(self, text: str) -> int:
        """Parse one or more hand history blocks directly from text."""
        added = 0
        for raw_block in _HAND_SPLIT_RE.split(text):
            parsed = parse_hand_history_block(raw_block)
            if parsed is not None and self._apply_hand(parsed):
                added += 1
        return added

    def poll(self) -> int:
        """Read only newly appended bytes from `.txt` hand history files."""
        added = 0
        for directory in self.directories:
            if not directory.exists() or not directory.is_dir():
                continue
            for path in directory.rglob("*.txt"):
                try:
                    size = path.stat().st_size
                except OSError:
                    continue
                prev_offset = self._offsets.get(path, 0)
                if size < prev_offset:
                    prev_offset = 0
                if size == prev_offset:
                    continue
                try:
                    with path.open("r", encoding="utf-8", errors="ignore") as fh:
                        fh.seek(prev_offset)
                        chunk = fh.read()
                        self._offsets[path] = fh.tell()
                except OSError:
                    continue
                buf = self._remainders.get(path, "") + chunk
                parts = _HAND_SPLIT_RE.split(buf)
                # Keep trailing partial block only if it doesn't contain a summary marker.
                if len(parts) > 1:
                    complete = parts[:-1]
                    tail = parts[-1]
                else:
                    complete = []
                    tail = parts[0] if parts else ""
                if "*** SUMMARY ***" in tail.upper() or "*** RIASSUNTO ***" in tail.upper():
                    complete.append(tail)
                    self._remainders[path] = ""
                else:
                    self._remainders[path] = tail
                for block in complete:
                    parsed = parse_hand_history_block(block)
                    if parsed is not None and self._apply_hand(parsed):
                        added += 1
        return added

    def top_profiles(self, limit: int = 6) -> list[OpponentStats]:
        return sorted(self.stats.values(), key=lambda s: s.hands, reverse=True)[:limit]

    def table_profile(
        self,
        exclude_hero: bool = True,
        active_names: Iterable[str] | None = None,
        min_hands: int = 8,
    ) -> VillainProfile:
        """Aggregate opponent stats into a single VillainProfile for live exploitation."""
        allowed = set(active_names) if active_names is not None else None
        eligible: list[OpponentStats] = []
        for name, st in self.stats.items():
            if exclude_hero and self.hero_name and name == self.hero_name:
                continue
            if allowed is not None and name not in allowed:
                continue
            if st.hands >= min_hands:
                eligible.append(st)

        if not eligible:
            return VillainProfile()

        total_hands = sum(st.hands for st in eligible)
        vpip = sum(st.vpip_hands for st in eligible) / total_hands * 100.0
        pfr = sum(st.pfr_hands for st in eligible) / total_hands * 100.0
        total_aggr = sum(st.postflop_bets_raises for st in eligible)
        total_calls = sum(st.postflop_calls for st in eligible)
        if total_calls == 0:
            af = float(total_aggr) if total_aggr > 0 else 1.0
        else:
            af = total_aggr / total_calls

        arch = _classify_archetype(vpip, pfr, af, total_hands, min_hands=min_hands)
        return VillainProfile(
            archetype=arch,
            vpip=round(vpip, 1),
            pfr=round(pfr, 1),
            af=round(af, 2),
            sample_hands=total_hands,
        )
