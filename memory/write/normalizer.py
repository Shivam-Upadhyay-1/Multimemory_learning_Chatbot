"""W5 — time resolution against the turn timestamp, fact_key canonicalisation."""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Optional

import numpy as np

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_UNITS = {"minute": timedelta(minutes=1), "hour": timedelta(hours=1), "day": timedelta(days=1),
          "week": timedelta(weeks=1), "month": timedelta(days=30), "year": timedelta(days=365)}
_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
        "few": 3, "couple of": 2, "several": 3}


def resolve_time(phrase: Optional[str], ref: datetime) -> Optional[str]:
    """Relative → absolute ISO date(time). Returns None when unresolvable (never guesses)."""
    if not phrase:
        return None
    p = phrase.strip().lower()
    try:
        return datetime.fromisoformat(phrase.strip().replace("Z", "+00:00")).isoformat(timespec="seconds")
    except ValueError:
        pass
    day = lambda d: d.date().isoformat()  # noqa: E731
    if p in ("now", "just now", "right now", "today", "earlier today", "this morning", "this afternoon",
             "this evening", "tonight", "earlier"):
        return day(ref)
    if p in ("yesterday", "last night", "yesterday evening", "yesterday morning"):
        return day(ref - timedelta(days=1))
    if p in ("day before yesterday", "the day before yesterday"):
        return day(ref - timedelta(days=2))
    if p in ("tomorrow",):
        return day(ref + timedelta(days=1))
    if m := re.fullmatch(r"last (week|month|year)", p):
        return day(ref - _UNITS[m.group(1)])
    if m := re.fullmatch(r"(\d+|an?|one|two|three|four|five|six|seven|few|couple of|several)\s+"
                         r"(minute|hour|day|week|month|year)s?\s+ago", p):
        n = int(m.group(1)) if m.group(1).isdigit() else _NUM[m.group(1)]
        t = ref - n * _UNITS[m.group(2)]
        return t.isoformat(timespec="seconds") if m.group(2) in ("minute", "hour") else day(t)
    if m := re.fullmatch(r"(?:last |on |this past )?(" + "|".join(_WEEKDAYS) + r")", p):
        delta = (ref.weekday() - _WEEKDAYS.index(m.group(1))) % 7 or 7
        return day(ref - timedelta(days=delta))
    return None


_SPELLING = {"favourite": "favorite", "colour": "color", "colours": "colors", "flavour": "flavor",
             "organisation": "organization", "programme": "program", "centre": "center", "fav": "favorite",
             "fave": "favorite", "fav_": "favorite_"}
_DROP_PREFIX = ("user_", "users_", "the_user_", "my_")


def basic_key(raw: str) -> str:
    k = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")
    k = "_".join(_SPELLING.get(part, part) for part in k.split("_"))
    for pre in _DROP_PREFIX:
        if k.startswith(pre) and len(k) > len(pre) + 2 and k[len(pre):] not in ("name",):
            k = k[len(pre):]
    return k or "misc"


class KeyCanonicalizer:
    """basic_key() + registry match + embedding match to an existing key (handles near-synonyms)."""

    def __init__(self, embedder, band: float):
        self.embedder, self.band = embedder, band
        self._cache: dict[str, np.ndarray] = {}

    def _vec(self, key: str) -> np.ndarray:
        if key not in self._cache:
            self._cache[key] = self.embedder.embed_query(key.replace("_", " "))
        return self._cache[key]

    def canonical(self, raw: str, existing: list[str]) -> str:
        k = basic_key(raw)
        if k in existing or not existing:
            return k
        normalized = {basic_key(e): e for e in existing}
        if k in normalized:
            return normalized[k]
        q = self._vec(k)
        best, best_s = None, -1.0
        for e in existing:
            s = float(self._vec(e) @ q)
            if s > best_s:
                best, best_s = e, s
        return best if best is not None and best_s >= self.band else k
