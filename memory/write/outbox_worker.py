"""W10 — outbox worker: upsert vectors, read them back, mark indexed; failures stay visible (NFR4)."""
from __future__ import annotations

import logging
import threading
from typing import Any

from ..schemas import MemType
from ..store_sqlite import SQLiteStore
from ..vector_index import COLLECTIONS, Point, VectorIndex, point_id

log = logging.getLogger(__name__)


def vector_texts(mem: dict[str, Any]) -> list[tuple[str, int, str]]:
    """(kind, i, text) for every vector a memory gets: embed what will be asked (§IV.5)."""
    d, t = mem.get("details", {}), mem["type"]
    out: list[tuple[str, int, str]] = []
    if t == MemType.PROCEDURAL.value:
        out.append(("trigger", 0, d.get("trigger_text") or mem["content"]))
        out.append(("instruction", 0, d.get("instruction_text") or mem["content"]))
    else:
        text = mem["content"]
        if t == MemType.EPISODIC.value:
            extra = [x for x in (d.get("title"), d.get("outcome")) if x and x.lower() not in text.lower()]
            text = " ".join([text, *extra])
        out.append(("content", 0, text))
    for i, c in enumerate(mem.get("cues", [])[:5]):
        out.append(("cue", i, c))
    return out


def payload_for(mem: dict[str, Any], kind: str, embed_model: str) -> dict[str, Any]:
    d = mem.get("details", {})
    p = {
        "memory_id": mem["id"], "kind": kind, "type": mem["type"], "status": mem["status"],
        "seq_no": mem["seq_no"], "session_id": mem["session_id"], "salience": mem["salience"],
        "confidence": mem["confidence"], "observed_at": mem["observed_at"], "embed_model": embed_model,
    }
    if mem["type"] == "episodic":
        p.update(occurred_at=d.get("occurred_at") or mem["observed_at"], event_seq=d.get("event_seq"))
    elif mem["type"] == "semantic":
        p.update(fact_key=d.get("fact_key"), modality=mem.get("modality"), valid_from=d.get("valid_from"),
                 valid_to=d.get("valid_to"))
    elif mem["type"] == "procedural":
        p.update(scope=d.get("scope"), priority=d.get("priority"), proc_kind=d.get("kind") or "instruction")
    return p


class OutboxWorker:
    def __init__(self, store: SQLiteStore, index: VectorIndex, embedder):
        self.store, self.index, self.embedder = store, index, embedder
        for col in COLLECTIONS.values():
            index.ensure(col, embedder.dim)
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.paused = False            # tests: simulate a stopped worker (FR-W3)
        self._drain_lock = threading.Lock()

    def index_memory(self, mem: dict[str, Any]) -> None:
        col = COLLECTIONS[mem["type"]]
        self.index.delete_memory(col, mem["id"])          # drop stale cue/status points first
        if mem["status"] == "tombstoned":
            return
        specs = vector_texts(mem)
        vecs = self.embedder.embed_docs([s[2] for s in specs])
        pts = [Point(point_id(mem["id"], k, i), v.tolist(), payload_for(mem, k, self.embedder.model_name))
                for (k, i, _), v in zip(specs, vecs)]
        self.index.upsert(col, pts)
        # read-back verification (P5)
        back = self.index.get(col, [pts[0].id])
        if not back or back[0].payload.get("memory_id") != mem["id"] or back[0].payload.get("status") != mem["status"]:
            raise RuntimeError("read-back mismatch")

    def process(self, row) -> bool:
        mid = row["memory_id"]
        try:
            mem = self.store.get_memory(mid)
            if mem is None:
                raise RuntimeError("memory row missing")
            if row["op"] == "delete":
                self.index.delete_memory(COLLECTIONS[mem["type"]], mid)
            else:
                self.index_memory(mem)
            self.store.outbox_done(row["id"], mid, self.embedder.model_name)
            return True
        except Exception as e:  # noqa: BLE001 — every failure is recorded, never swallowed silently
            log.warning("outbox %s for %s failed: %s", row["op"], mid, e)
            self.store.outbox_failed(row["id"], mid, str(e))
            return False

    def drain(self, limit: int = 500, include_failed: bool = False) -> tuple[int, int]:
        if self.paused:
            return 0, 0
        ok = bad = 0
        with self._drain_lock:
            for row in self.store.outbox_pending(limit, include_failed):
                if self.process(row):
                    ok += 1
                else:
                    bad += 1
        return ok, bad

    # --- background mode ----------------------------------------------------------------------
    def wake(self) -> None:
        self._wake.set()

    def start(self, interval_s: float = 2.0) -> None:
        if self._thread and self._thread.is_alive():
            return

        def loop():
            while not self._stop.is_set():
                self._wake.wait(interval_s)
                self._wake.clear()
                try:
                    self.drain()
                except Exception as e:  # noqa: BLE001
                    log.error("outbox loop error: %s", e)

        self._thread = threading.Thread(target=loop, name="outbox-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=5)
