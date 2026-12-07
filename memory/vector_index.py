"""VectorIndex protocol (TRD §IV.9) with a Qdrant adapter and an in-memory fake.

Design note vs TRD §IV.3: instead of one point with named vectors `content`/`cue`, each memory has
several points (kind = content | cue | trigger | instruction) sharing `memory_id` in the payload.
Reason: a memory has up to 3 cues and a named vector holds only one; separate points keep every cue
searchable. Retrievers group hits by memory_id, so the behaviour is the same.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

import numpy as np

COLLECTIONS = {"episodic": "mem_episodic", "semantic": "mem_semantic", "procedural": "mem_procedural"}
_NS = uuid.UUID("6f1c2a7e-9b1d-4c55-8f0e-1d2c3b4a5f60")


def point_id(memory_id: str, kind: str, i: int = 0) -> str:
    return str(uuid.uuid5(_NS, f"{memory_id}:{kind}:{i}"))


@dataclass
class Point:
    id: str
    vector: Optional[list[float]]
    payload: dict[str, Any]


@dataclass
class Hit:
    id: str
    score: float
    payload: dict[str, Any]


@dataclass
class Filters:
    must: dict[str, Any] = field(default_factory=dict)          # field == value, or value in list
    ranges: dict[str, tuple[Optional[str], Optional[str]]] = field(default_factory=dict)  # gte, lte


class VectorIndex(Protocol):
    def ensure(self, collection: str, dim: int) -> None: ...
    def upsert(self, collection: str, points: list[Point]) -> None: ...
    def search(self, collection: str, vector: list[float], limit: int, filters: Filters) -> list[Hit]: ...
    def get(self, collection: str, ids: list[str], with_vectors: bool = False) -> list[Point]: ...
    def delete(self, collection: str, ids: list[str]) -> None: ...
    def delete_memory(self, collection: str, memory_id: str) -> None: ...
    def count(self, collection: str, filters: Optional[Filters] = None) -> int: ...
    def drop(self, collection: str) -> None: ...


def _match(payload: dict[str, Any], f: Optional[Filters]) -> bool:
    if not f:
        return True
    for k, v in f.must.items():
        pv = payload.get(k)
        if isinstance(v, (list, tuple, set)):
            if pv not in v:
                return False
        elif pv != v:
            return False
    for k, (lo, hi) in f.ranges.items():
        pv = payload.get(k)
        if pv is None or (lo is not None and pv < lo) or (hi is not None and pv > hi):
            return False
    return True


class FakeIndex:
    """In-memory implementation; same contract tests as Qdrant."""

    def __init__(self) -> None:
        self.cols: dict[str, dict[str, tuple[np.ndarray, dict[str, Any]]]] = {}

    def ensure(self, collection: str, dim: int) -> None:
        self.cols.setdefault(collection, {})

    def upsert(self, collection: str, points: list[Point]) -> None:
        col = self.cols.setdefault(collection, {})
        for p in points:
            col[p.id] = (np.asarray(p.vector, dtype=np.float32), dict(p.payload))

    def search(self, collection: str, vector: list[float], limit: int, filters: Filters) -> list[Hit]:
        col = self.cols.get(collection, {})
        q = np.asarray(vector, dtype=np.float32)
        hits = [Hit(pid, float(v @ q), pl) for pid, (v, pl) in col.items() if _match(pl, filters)]
        return sorted(hits, key=lambda h: -h.score)[:limit]

    def get(self, collection: str, ids: list[str], with_vectors: bool = False) -> list[Point]:
        col = self.cols.get(collection, {})
        return [Point(i, col[i][0].tolist() if with_vectors else None, col[i][1]) for i in ids if i in col]

    def delete(self, collection: str, ids: list[str]) -> None:
        for i in ids:
            self.cols.get(collection, {}).pop(i, None)

    def delete_memory(self, collection: str, memory_id: str) -> None:
        col = self.cols.get(collection, {})
        for pid in [k for k, (_, pl) in col.items() if pl.get("memory_id") == memory_id]:
            col.pop(pid)

    def count(self, collection: str, filters: Optional[Filters] = None) -> int:
        return sum(1 for _, pl in self.cols.get(collection, {}).values() if _match(pl, filters))

    def drop(self, collection: str) -> None:
        self.cols.pop(collection, None)


class QdrantIndex:
    """Embedded Qdrant (local mode). One process per data dir — workers run as threads in-process."""

    def __init__(self, path: str):
        from qdrant_client import QdrantClient

        self.client = QdrantClient(path=path)

    def _flt(self, f: Optional[Filters]):
        from qdrant_client import models as m

        if not f or (not f.must and not f.ranges):
            return None
        conds = []
        for k, v in f.must.items():
            if isinstance(v, (list, tuple, set)):
                conds.append(m.FieldCondition(key=k, match=m.MatchAny(any=list(v))))
            else:
                conds.append(m.FieldCondition(key=k, match=m.MatchValue(value=v)))
        for k, (lo, hi) in f.ranges.items():
            # ISO strings compare lexicographically; Qdrant supports DatetimeRange for RFC3339.
            conds.append(m.FieldCondition(key=k, range=m.DatetimeRange(gte=lo, lte=hi)))
        return m.Filter(must=conds)

    def ensure(self, collection: str, dim: int) -> None:
        from qdrant_client import models as m

        if not self.client.collection_exists(collection):
            self.client.create_collection(collection, vectors_config=m.VectorParams(size=dim, distance=m.Distance.COSINE))

    def upsert(self, collection: str, points: list[Point]) -> None:
        from qdrant_client import models as m

        self.client.upsert(collection, points=[m.PointStruct(id=p.id, vector=p.vector, payload=p.payload)
                                               for p in points], wait=True)

    def search(self, collection: str, vector: list[float], limit: int, filters: Filters) -> list[Hit]:
        res = self.client.query_points(collection, query=list(map(float, vector)), limit=limit,
                                       query_filter=self._flt(filters), with_payload=True)
        return [Hit(str(p.id), float(p.score), p.payload or {}) for p in res.points]

    def get(self, collection: str, ids: list[str], with_vectors: bool = False) -> list[Point]:
        res = self.client.retrieve(collection, ids=ids, with_vectors=with_vectors, with_payload=True)
        return [Point(str(p.id), p.vector if with_vectors else None, p.payload or {}) for p in res]

    def delete(self, collection: str, ids: list[str]) -> None:
        from qdrant_client import models as m

        self.client.delete(collection, points_selector=m.PointIdsList(points=ids), wait=True)

    def delete_memory(self, collection: str, memory_id: str) -> None:
        from qdrant_client import models as m

        self.client.delete(collection, points_selector=m.FilterSelector(filter=m.Filter(must=[
            m.FieldCondition(key="memory_id", match=m.MatchValue(value=memory_id))])), wait=True)

    def count(self, collection: str, filters: Optional[Filters] = None) -> int:
        return self.client.count(collection, count_filter=self._flt(filters), exact=True).count

    def drop(self, collection: str) -> None:
        if self.client.collection_exists(collection):
            self.client.delete_collection(collection)

    def close(self) -> None:
        self.client.close()


def build_index(settings) -> VectorIndex:
    if settings.vector.backend == "fake":
        return FakeIndex()
    path = settings.resolve(settings.paths.qdrant)
    path.mkdir(parents=True, exist_ok=True)
    return QdrantIndex(str(path))
