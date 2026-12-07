"""Small text helpers for working memory: tokens, keywords, entities, vector (de)serialisation."""
from __future__ import annotations

import re
from collections import Counter
from typing import Optional

import numpy as np

_STOP = set("""a an the and or but if then else so of to in on at by for with from into about as is are was were be
been being am do does did done have has had having i me my mine we our us you your yours he she it its they them their
this that these those there here what which who whom whose when where why how can could would should will shall may
might must not no yes ok okay please thanks thank hi hello hey just also very really more most some any all each
every other than too only own same such let lets let's want need like get got make made know think tell say said
again back continue continuing resume discuss discussed discussion talk talked talking earlier previous old last time
our chat conversation thing things something anything stuff one two use using used im i'm i've you're it's that's
can't don't didn't isn't wasn't won't""".split())

_WORD = re.compile(r"[a-z][a-z0-9+#]{2,}")
_ENTITY = re.compile(r"\b([A-Z][a-zA-Z0-9+#]*[a-zA-Z0-9+#]|[a-z]+[A-Z][a-zA-Z]+|[A-Za-z]+\d+[A-Za-z0-9]*)\b")
_ENT_STOP = {"i", "i'm", "i've", "ok", "okay", "can", "could", "let", "lets", "please", "what", "how", "why", "the"}


def tokens(text: str) -> int:
    return len(text or "") // 4 + 1


def keywords(text: str) -> list[str]:
    return [w for w in _WORD.findall((text or "").lower()) if w not in _STOP]


def entities(text: str) -> list[str]:
    out = []
    for m in _ENTITY.finditer(text or ""):
        e = m.group(1).lower()
        if e not in _ENT_STOP and e not in _STOP:
            out.append(e)
    return list(dict.fromkeys(out))


def merge_counts(old: dict[str, int], new: list[str], cap: int = 40) -> dict[str, int]:
    c = Counter(old)
    c.update(new)
    return dict(c.most_common(cap))


def overlap(query: list[str], have: dict[str, int] | list[str]) -> float:
    q = set(query)
    if not q:
        return 0.0
    return len(q & set(have)) / len(q)


def to_blob(v: Optional[np.ndarray]) -> Optional[bytes]:
    return None if v is None else np.asarray(v, dtype=np.float32).tobytes()


def from_blob(b: Optional[bytes]) -> Optional[np.ndarray]:
    return None if b is None else np.frombuffer(b, dtype=np.float32)


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def cos(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    return float(np.dot(unit(a), unit(b)))
