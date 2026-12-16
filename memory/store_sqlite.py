"""SQLite system of record (P1): WAL, one transaction per write, FTS5, outbox, receipts, traces.

The vector index is derived from this store and can always be rebuilt from it (scripts/reindex.py).
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import numpy as np

import logging

from .graph.types import default_strength, map_link
from .graph.types import validate as validate_relationship
from .schemas import MemType, Status, Turn, iso, utcnow

log = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


def content_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()[:32]


def idempotency_key(session_id: str, turn_ids: Iterable[int], mtype: str, text: str) -> str:
    raw = f"{session_id}|{','.join(map(str, sorted(turn_ids)))}|{mtype}|{' '.join(text.lower().split())}"
    return hashlib.sha256(raw.encode()).hexdigest()[:40]


_FTS_TOKEN = re.compile(r"[\w\-]+", re.UNICODE)


def fts_query(text: str) -> Optional[str]:
    toks = [t for t in _FTS_TOKEN.findall(text.lower()) if len(t) > 1]
    if not toks:
        return None
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(toks))


class SQLiteStore:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.migrate()

    # ------------------------------------------------------------------ infra
    def migrate(self) -> None:
        with self._lock:
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations (version TEXT PRIMARY KEY, applied_at TEXT NOT NULL)"
            )
            done = {r[0] for r in self.conn.execute("SELECT version FROM schema_migrations")}
            for f in sorted(MIGRATIONS_DIR.glob("*.sql")):
                if f.stem in done:
                    continue
                self.conn.executescript("BEGIN;" + f.read_text(encoding="utf-8") + ";COMMIT;")
                self.conn.execute("INSERT INTO schema_migrations VALUES (?,?)", (f.stem, iso(utcnow())))

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """BEGIN IMMEDIATE … COMMIT; rolls back on any exception, so a crash leaves no partial memory."""
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield self.conn
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise

    def q(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, args).fetchall()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    @staticmethod
    def _next(conn: sqlite3.Connection, name: str) -> int:
        conn.execute(
            "INSERT INTO counters(name, value) VALUES (?, 1) "
            "ON CONFLICT(name) DO UPDATE SET value = value + 1", (name,))
        return conn.execute("SELECT value FROM counters WHERE name=?", (name,)).fetchone()[0]

    # ------------------------------------------------------------------ turns (W1)
    def add_turn(self, turn: Turn) -> Turn:
        with self.tx() as c:
            turn_no = c.execute(
                "SELECT COALESCE(MAX(turn_no),0)+1 FROM turns WHERE session_id=?", (turn.session_id,)
            ).fetchone()[0]
            seq = self._next(c, "turn_seq")
            cur = c.execute(
                "INSERT INTO turns(session_id, turn_no, seq_no, role, text, ts) VALUES (?,?,?,?,?,?)",
                (turn.session_id, turn_no, seq, turn.role, turn.text, iso(turn.ts)))
        return turn.model_copy(update={"id": cur.lastrowid, "turn_no": turn_no})

    def recent_turns(self, session_id: str, n: int) -> list[Turn]:
        rows = self.q("SELECT * FROM turns WHERE session_id=? ORDER BY turn_no DESC LIMIT ?", (session_id, n))
        return [Turn(id=r["id"], turn_no=r["turn_no"], role=r["role"], text=r["text"],
                     session_id=r["session_id"], ts=r["ts"]) for r in reversed(rows)]

    # ------------------------------------------------------------------ memory writes (W9)
    def insert_memory(self, c: sqlite3.Connection, *, mtype: MemType, content: str, confidence: float,
                      salience: float, modality: Optional[str], observed_at: str, session_id: str,
                      source_turn_ids: list[int], idem_key: str, details: dict[str, Any],
                      cues: list[str], needs_review: bool, sensitive: bool, explicit: bool,
                      prompt_version: str, summary: Optional[str] = None,
                      legacy_id: Optional[str] = None, status: Status = Status.ACTIVE,
                      importance: Optional[float] = None, durability: str = "durable",
                      stability_days: float = 7.0) -> tuple[str, int]:
        """Inside an open transaction: memory row + typed details + cues + FTS + outbox row."""
        mid = str(uuid.uuid4())
        now = iso(utcnow())
        seq = self._next(c, "memory_seq")
        c.execute(
            """INSERT INTO memories(id,type,status,content,summary,confidence,salience,modality,observed_at,
               seq_no,session_id,source_turn_ids,content_hash,idempotency_key,index_state,needs_review,
               sensitive,explicit,legacy_id,prompt_version,created_at,updated_at,
               importance,strength,stability_days,durability,pinned,last_reinforced_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,'pending',?,?,?,?,?,?,?,?,1.0,?,?,?,?)""",
            (mid, mtype.value, status.value, content, summary, confidence, salience, modality, observed_at,
             seq, session_id, json.dumps(source_turn_ids), content_hash(content), idem_key,
             int(needs_review), int(sensitive), int(explicit), legacy_id, prompt_version, now, now,
             salience if importance is None else importance, stability_days, durability, int(explicit), now))
        if mtype == MemType.EPISODIC:
            ev = self._next(c, "event_seq")
            c.execute(
                """INSERT INTO episodic_details(memory_id,title,context,actions,outcome,participants,
                   occurred_at,ended_at,event_seq) VALUES (?,?,?,?,?,?,?,?,?)""",
                (mid, details.get("title"), details.get("context"), details.get("actions"),
                 details.get("outcome"), json.dumps(details.get("participants") or []),
                 details.get("occurred_at"), details.get("ended_at"), ev))
        elif mtype == MemType.SEMANTIC:
            c.execute(
                """INSERT INTO semantic_details(memory_id,fact_key,value,valid_from,valid_to,last_confirmed_at,subject)
                   VALUES (?,?,?,?,?,?,?)""",
                (mid, details["fact_key"], details["value"], details.get("valid_from") or observed_at,
                 None, observed_at, details.get("subject") or "user"))
            c.execute("INSERT OR IGNORE INTO fact_key_registry(key) VALUES (?)", (details["fact_key"],))
        elif mtype == MemType.PROCEDURAL:
            c.execute(
                """INSERT INTO procedural_details(memory_id,trigger_text,instruction_text,scope,priority,version,
                   kind,skill_name,evidence_type,evidence_count,proficiency_estimate,last_practiced)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (mid, details["trigger"], details["instruction"], details.get("scope") or "global",
                 details.get("priority", 0), details.get("version", 1), details.get("kind") or "instruction",
                 details.get("skill_name"), details.get("evidence_type") or
                 ("instruction" if (details.get("kind") or "instruction") == "instruction" else "stated"),
                 1, details.get("proficiency_estimate"), details.get("last_practiced")))
        for cue in cues[:5]:
            c.execute("INSERT INTO cues(memory_id,text) VALUES (?,?)", (mid, cue))
        self._fts_put(c, mid, mtype, content, details, cues)
        c.execute("INSERT INTO outbox(memory_id,op,created_at,updated_at) VALUES (?,?,?,?)",
                  (mid, "upsert", now, now))
        self.log_event(c, mid, "created", "explicit user request" if explicit else "extracted from conversation",
                       {"type": mtype.value, "seq_no": seq, "importance": salience if importance is None else importance,
                        "durability": durability, "turn_ids": source_turn_ids})
        return mid, seq

    @staticmethod
    def _fts_put(c: sqlite3.Connection, mid: str, mtype: MemType, content: str,
                 details: dict[str, Any], cues: list[str]) -> None:
        parts = [content, *cues]
        for k in ("title", "context", "actions", "outcome", "fact_key", "value", "trigger", "instruction"):
            if details.get(k):
                parts.append(str(details[k]).replace("_", " "))
        c.execute("DELETE FROM memories_fts WHERE memory_id=?", (mid,))
        c.execute("INSERT INTO memories_fts(memory_id, body) VALUES (?,?)", (mid, "\n".join(parts)))

    def add_link(self, c: sqlite3.Connection, src: str, dst: str, relation: str) -> None:
        c.execute("INSERT OR IGNORE INTO memory_links VALUES (?,?,?,?)", (src, dst, relation, iso(utcnow())))
        types = {r[0]: r[1] for r in c.execute("SELECT id, type FROM memories WHERE id IN (?,?)", (src, dst))}
        mapped = map_link(relation, types.get(src, ""), types.get(dst, ""), src, dst)
        if mapped:                                   # mirror into the typed relationship graph
            self.add_relationship(c, mapped[0], mapped[1], mapped[2], f"write path: {relation}")

    def add_relationship(self, c: sqlite3.Connection, source: str, target: str, rtype: str, evidence: str,
                         strength: Optional[float] = None) -> Optional[int]:
        """Store a relationship once; seeing it again adds evidence and strengthens it (never duplicates)."""
        if source == target:
            return None
        types = {r[0]: r[1] for r in c.execute("SELECT id, type FROM memories WHERE id IN (?,?)", (source, target))}
        ok, why = validate_relationship(rtype, types.get(source, ""), types.get(target, ""))
        if not ok:
            log.info("relationship rejected: %s", why)
            return None
        now = iso(utcnow())
        row = c.execute("SELECT id, relationship_strength, evidence FROM memory_relationships WHERE "
                        "source_memory_id=? AND target_memory_id=? AND relationship_type=?",
                        (source, target, rtype)).fetchone()
        if row:
            ev = json.loads(row["evidence"] or "[]")
            if evidence not in ev:
                ev = (ev + [evidence])[-10:]
            s = 1 - (1 - row["relationship_strength"]) * 0.7          # more evidence → stronger, approaches 1
            c.execute("UPDATE memory_relationships SET relationship_strength=?, evidence=?, "
                      "evidence_count=evidence_count+1, updated_at=? WHERE id=?", (round(s, 4), json.dumps(ev), now, row["id"]))
            return row["id"]
        cur = c.execute("INSERT INTO memory_relationships(source_memory_id, target_memory_id, relationship_type, "
                        "relationship_strength, evidence, created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
                        (source, target, rtype, strength if strength is not None else default_strength(rtype),
                         json.dumps([evidence]), now, now))
        self.log_event(c, source, "relationship_created", rtype, {"target": target, "evidence": evidence})
        return cur.lastrowid

    def add_entities(self, c: sqlite3.Connection, mid: str, entities: Iterable[str]) -> None:
        c.executemany("INSERT OR IGNORE INTO memory_entities VALUES (?,?)",
                      [(mid, e.lower()) for e in entities if e and len(e) > 1])

    def supersede(self, c: sqlite3.Connection, old_id: str, new_id: str) -> None:
        """Non-destructive (D2): old row kept, marked superseded, valid_to set, linked."""
        now = iso(utcnow())
        c.execute("UPDATE memories SET status='superseded', updated_at=? WHERE id=?", (now, old_id))
        c.execute("UPDATE semantic_details SET valid_to=? WHERE memory_id=? AND valid_to IS NULL", (now, old_id))
        self.add_link(c, new_id, old_id, "supersedes")
        c.execute("INSERT INTO outbox(memory_id,op,created_at,updated_at) VALUES (?,?,?,?)",
                  (old_id, "upsert", now, now))  # refresh payload status in the vector index
        self.log_event(c, old_id, "superseded", "newer value for the same subject", {"by": new_id})

    def reinforce(self, c: sqlite3.Connection, mid: str, evidence: str, turn_id: Optional[int],
                  stability_growth: float = 1.5) -> None:
        """Repetition: new evidence, confidence up, strength restored, decay slowed (stability grows)."""
        now = iso(utcnow())
        c.execute("INSERT INTO memory_evidence(memory_id,source_type,evidence_content,turn_id,created_at) "
                  "VALUES (?,?,?,?,?)", (mid, "reinforcement", evidence, turn_id, now))
        c.execute("UPDATE memories SET confidence=MIN(1.0, confidence+0.1), strength=1.0, "
                  "stability_days=stability_days*?, reinforcement_count=reinforcement_count+1, "
                  "importance=MIN(1.0, importance+0.05), last_reinforced_at=?, updated_at=? WHERE id=?",
                  (stability_growth, now, now, mid))
        c.execute("UPDATE semantic_details SET last_confirmed_at=? WHERE memory_id=?", (now, mid))
        self.log_event(c, mid, "reinforced", "repeated in conversation", {"evidence": evidence[:200], "turn_id": turn_id})

    def add_cues(self, mid: str, cues: list[str], source: str = "template") -> int:
        """Attach retrieval cues to an existing memory and queue it for re-indexing (cue vectors)."""
        if not cues:
            return 0
        now = iso(utcnow())
        with self.tx() as c:
            have = {r[0] for r in c.execute("SELECT text FROM cues WHERE memory_id=?", (mid,))}
            new = [x for x in cues if x and x not in have][: max(0, 5 - len(have))]
            for x in new:
                c.execute("INSERT INTO cues(memory_id,text,source) VALUES (?,?,?)", (mid, x, source))
            if new:
                c.execute("INSERT INTO outbox(memory_id,op,created_at,updated_at) VALUES (?,?,?,?)",
                          (mid, "upsert", now, now))
        return len(new)

    def add_skill_evidence(self, c: sqlite3.Connection, mid: str, evidence_type: Optional[str], ts: str) -> None:
        """User skill seen again: evidence count up; demonstrated use updates last_practiced."""
        c.execute("UPDATE procedural_details SET evidence_count=evidence_count+1, "
                  "last_practiced=CASE WHEN ?='demonstrated' THEN ? ELSE last_practiced END, "
                  "evidence_type=CASE WHEN evidence_type='demonstrated' OR ?='demonstrated' THEN 'demonstrated' "
                  "ELSE evidence_type END WHERE memory_id=?", (evidence_type, ts, evidence_type, mid))

    # ------------------------------------------------------------------ reads
    def idem_exists(self, key: str) -> Optional[str]:
        r = self.q("SELECT id FROM memories WHERE idempotency_key=?", (key,))
        return r[0]["id"] if r else None

    def get_memories(self, ids: list[str]) -> dict[str, dict[str, Any]]:
        if not ids:
            return {}
        ph = ",".join("?" * len(ids))
        out: dict[str, dict[str, Any]] = {}
        for r in self.q(f"SELECT * FROM memories WHERE id IN ({ph})", tuple(ids)):
            out[r["id"]] = dict(r)
        for table in ("episodic_details", "semantic_details", "procedural_details"):
            for r in self.q(f"SELECT * FROM {table} WHERE memory_id IN ({ph})", tuple(ids)):
                d = dict(r)
                if "participants" in d:
                    d["participants"] = json.loads(d["participants"] or "[]")
                out[r["memory_id"]]["details"] = d
        for r in self.q(f"SELECT memory_id, text FROM cues WHERE memory_id IN ({ph})", tuple(ids)):
            out[r["memory_id"]].setdefault("cues", []).append(r["text"])
        for m in out.values():
            m.setdefault("details", {})
            m.setdefault("cues", [])
        return out

    def get_memory(self, mid: str) -> Optional[dict[str, Any]]:
        return self.get_memories([mid]).get(mid)

    def id_by_seq(self, seq: int) -> Optional[str]:
        r = self.q("SELECT id FROM memories WHERE seq_no=?", (seq,))
        return r[0]["id"] if r else None

    def active_facts_by_key(self, fact_key: str, include_history: bool = False) -> list[dict[str, Any]]:
        sql = ("SELECT m.id, m.modality, m.confidence, m.status, s.value, s.valid_from, s.valid_to "
               "FROM memories m JOIN semantic_details s ON s.memory_id=m.id WHERE s.fact_key=?")
        if not include_history:
            sql += " AND m.status='active' AND s.valid_to IS NULL"
        return [dict(r) for r in self.q(sql + " ORDER BY s.valid_from, m.seq_no", (fact_key,))]

    def fact_keys(self) -> list[str]:
        return [r[0] for r in self.q("SELECT key FROM fact_key_registry")]

    def history_for(self, mid: str) -> list[dict[str, Any]]:
        """Older values this fact superseded (newest first), following supersedes links."""
        out, cur, seen = [], mid, set()
        while cur and cur not in seen:
            seen.add(cur)
            r = self.q("SELECT l.dst_id, s.value, s.valid_from, s.valid_to FROM memory_links l "
                       "JOIN semantic_details s ON s.memory_id=l.dst_id "
                       "WHERE l.src_id=? AND l.relation='supersedes'", (cur,))
            if not r:
                break
            out.append(dict(r[0]))
            cur = r[0]["dst_id"]
        return out

    def fts_search(self, text: str, types: list[MemType], statuses: tuple[str, ...] = ("active",),
                   limit: int = 20) -> list[tuple[str, float]]:
        q = fts_query(text)
        if not q:
            return []
        tph = ",".join("?" * len(types))
        sph = ",".join("?" * len(statuses))
        rows = self.q(
            f"""SELECT f.memory_id, bm25(memories_fts) AS score FROM memories_fts f
                JOIN memories m ON m.id = f.memory_id
                WHERE memories_fts MATCH ? AND m.type IN ({tph}) AND m.status IN ({sph})
                ORDER BY score LIMIT ?""",
            (q, *[t.value for t in types], *statuses, limit))
        return [(r[0], -float(r[1])) for r in rows]  # bm25(): lower is better → negate

    def event_neighbours(self, event_seqs: list[int]) -> list[str]:
        if not event_seqs:
            return []
        want = sorted({s + d for s in event_seqs for d in (-1, 1)} - set(event_seqs))
        ph = ",".join("?" * len(want))
        return [r[0] for r in self.q(
            f"SELECT e.memory_id FROM episodic_details e JOIN memories m ON m.id=e.memory_id "
            f"WHERE e.event_seq IN ({ph}) AND m.status='active'", tuple(want))]

    def episodes_in_range(self, start: Optional[str], end: Optional[str], limit: int = 50) -> list[str]:
        sql = ("SELECT m.id FROM memories m JOIN episodic_details e ON e.memory_id=m.id "
               "WHERE m.status='active'")
        args: list[Any] = []
        if start:
            sql += " AND COALESCE(e.occurred_at, m.observed_at) >= ?"
            args.append(start)
        if end:
            sql += " AND COALESCE(e.occurred_at, m.observed_at) <= ?"
            args.append(end)
        return [r[0] for r in self.q(sql + " ORDER BY e.event_seq LIMIT ?", (*args, limit))]

    def global_procedures(self) -> list[str]:
        return [r[0] for r in self.q(
            "SELECT m.id FROM memories m JOIN procedural_details p ON p.memory_id=m.id "
            "WHERE m.status='active' AND (p.scope='global' AND lower(p.trigger_text) IN ('always','any','everything','*'))")]

    def touch(self, ids: list[str], trace_id: Optional[str] = None) -> None:
        """Retrieval is use: access count up, last access stamped (feeds retention), event logged."""
        if ids:
            now = iso(utcnow())
            with self.tx() as c:
                c.executemany("UPDATE memories SET access_count=access_count+1, last_accessed_at=? WHERE id=?",
                              [(now, i) for i in ids])
                for i in ids:
                    self.log_event(c, i, "retrieved", "selected into context", {"trace_id": trace_id})

    # ------------------------------------------------------------------ outbox (W10)
    def outbox_pending(self, limit: int = 100, include_failed: bool = False) -> list[sqlite3.Row]:
        states = ("pending", "failed") if include_failed else ("pending",)
        ph = ",".join("?" * len(states))
        return self.q(f"SELECT * FROM outbox WHERE state IN ({ph}) ORDER BY id LIMIT ?", (*states, limit))

    def outbox_done(self, outbox_id: int, memory_id: str, embed_model: Optional[str]) -> None:
        now = iso(utcnow())
        with self.tx() as c:
            c.execute("UPDATE outbox SET state='done', attempts=attempts+1, updated_at=? WHERE id=?", (now, outbox_id))
            c.execute("UPDATE memories SET index_state='indexed', embed_model=COALESCE(?, embed_model), "
                      "updated_at=? WHERE id=?", (embed_model, now, memory_id))

    def outbox_failed(self, outbox_id: int, memory_id: str, err: str, max_attempts: int = 5) -> None:
        now = iso(utcnow())
        with self.tx() as c:
            c.execute("UPDATE outbox SET attempts=attempts+1, last_error=?, updated_at=?, "
                      "state=CASE WHEN attempts+1>=? THEN 'failed' ELSE 'pending' END WHERE id=?",
                      (err[:500], now, max_attempts, outbox_id))
            c.execute("UPDATE memories SET index_state='failed', updated_at=? WHERE id=? AND index_state!='indexed'",
                      (now, memory_id))

    def index_state(self, mid: str) -> Optional[str]:
        r = self.q("SELECT index_state FROM memories WHERE id=?", (mid,))
        return r[0][0] if r else None

    # ------------------------------------------------------------------ embed cache
    def cache_get(self, hashes: list[str], model: str) -> dict[str, np.ndarray]:
        if not hashes:
            return {}
        ph = ",".join("?" * len(hashes))
        return {r[0]: np.frombuffer(r[1], dtype=np.float32) for r in self.q(
            f"SELECT content_hash, vector FROM embed_cache WHERE model=? AND content_hash IN ({ph})",
            (model, *hashes))}

    def cache_put(self, items: dict[str, np.ndarray], model: str) -> None:
        if items:
            with self.tx() as c:
                c.executemany("INSERT OR REPLACE INTO embed_cache VALUES (?,?,?)",
                              [(h, model, v.astype(np.float32).tobytes()) for h, v in items.items()])

    # ------------------------------------------------------------------ receipts, traces, feedback
    def save_receipt(self, turn_id: Optional[int], items: list[dict]) -> None:
        with self.tx() as c:
            c.execute("INSERT INTO write_receipts(turn_id, items, ts) VALUES (?,?,?)",
                      (turn_id, json.dumps(items, default=str), iso(utcnow())))

    def log_retrieval(self, row: dict[str, Any]) -> None:
        cols = ",".join(row)
        with self.tx() as c:
            c.execute(f"INSERT INTO retrieval_log({cols}) VALUES ({','.join('?' * len(row))})",
                      tuple(json.dumps(v, default=str) if isinstance(v, (dict, list)) else v for v in row.values()))

    def update_retrieval(self, rid: str, **fields: Any) -> None:
        sets = ",".join(f"{k}=?" for k in fields)
        with self.tx() as c:
            c.execute(f"UPDATE retrieval_log SET {sets} WHERE id=?",
                      (*[json.dumps(v) if isinstance(v, (dict, list)) else v for v in fields.values()], rid))

    def add_feedback(self, retrieval_id: Optional[str], memory_id: Optional[str], kind: str,
                     text: Optional[str]) -> None:
        delta = {"up": 0.2, "down": -0.3, "wrong": -0.5}.get(kind, 0.0)
        with self.tx() as c:
            c.execute("INSERT INTO feedback(retrieval_id,memory_id,kind,text,ts) VALUES (?,?,?,?,?)",
                      (retrieval_id, memory_id, kind, text, iso(utcnow())))
            if memory_id and delta:
                c.execute("UPDATE memories SET feedback_score=feedback_score+? WHERE id=?", (delta, memory_id))
            self.log_event(c, memory_id, "feedback", kind, {"retrieval_id": retrieval_id, "text": text})

    # ------------------------------------------------------------------ research event log (B8)
    @staticmethod
    def log_event(c: sqlite3.Connection, memory_id: Optional[str], event_type: str, reason: str = "",
                  meta: Optional[dict[str, Any]] = None) -> None:
        """Inside an open transaction: one row per memory operation (Research Mode reads these)."""
        c.execute("INSERT INTO memory_events(memory_id,event_type,reason,ts,metadata_json) VALUES (?,?,?,?,?)",
                  (memory_id, event_type, reason, iso(utcnow()), json.dumps(meta or {}, default=str)))

    # ------------------------------------------------------------------ LLM token usage (008)
    def add_llm_usage(self, rec: dict[str, Any]) -> None:
        ts = rec.get("ts")
        ts = iso(datetime.fromtimestamp(ts, timezone.utc)) if isinstance(ts, (int, float)) else (ts or iso(utcnow()))
        with self.tx() as c:
            c.execute("INSERT INTO llm_usage(ts,key_label,model,purpose,prompt_tokens,completion_tokens,"
                      "reasoning_tokens,total_tokens,latency_ms,trace_id,wait_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                      (ts, rec.get("key", "?"), rec.get("model", "?"), rec.get("purpose", "answer"),
                       rec.get("prompt_tokens", 0), rec.get("completion_tokens", 0), rec.get("reasoning_tokens", 0),
                       rec.get("total_tokens", 0), rec.get("latency_ms"), rec.get("trace_id"), rec.get("wait_ms", 0)))

    # ------------------------------------------------------------------ per-message timing (009, L6)
    def add_message_timing(self, trace_id: str, session_id: Optional[str], reply_ms: int,
                           stages: dict[str, Any], ts: Optional[str] = None) -> None:
        with self.tx() as c:
            c.execute("INSERT OR REPLACE INTO message_timings(trace_id,ts,session_id,reply_ms,write_ms,stages) "
                      "VALUES (?,?,?,?,NULL,?)", (trace_id, ts or iso(utcnow()), session_id, int(reply_ms),
                                                 json.dumps(stages)))

    def set_write_ms(self, trace_id: str, write_ms: int) -> None:
        with self.tx() as c:
            c.execute("UPDATE message_timings SET write_ms=? WHERE trace_id=?", (int(write_ms), trace_id))

    def timings_summary(self, since: Optional[str] = None, limit: int = 2000) -> dict[str, Any]:
        """Reply / write latency (n, mean, p50, p90 in ms), mean ms per stage, and LLM time + tokens per purpose
        (from llm_usage) over the most recent `limit` messages since `since`."""
        where, args = ("WHERE ts >= ?", (since,)) if since else ("", ())
        rows = self.q(f"SELECT reply_ms, write_ms, stages FROM message_timings {where} ORDER BY ts DESC LIMIT ?",
                      (*args, limit))

        def stat(xs: list[float]) -> dict[str, Any]:
            xs = sorted(xs)
            pct = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None  # noqa: E731
            return {"n": len(xs), "mean": round(sum(xs) / len(xs)) if xs else None, "p50": pct(0.5), "p90": pct(0.9)}

        stages: dict[str, list[float]] = {}
        for r in rows:
            for k, v in json.loads(r["stages"] or "{}").items():
                stages.setdefault(k, []).append(float(v))
        llm = {r[0]: {"calls": r[1], "latency_ms": r[2] or 0, "total_tokens": r[3] or 0, "wait_ms": r[4] or 0}
               for r in self.q(f"SELECT purpose, COUNT(*), SUM(latency_ms), SUM(total_tokens), SUM(wait_ms) "
                               f"FROM llm_usage {where} GROUP BY purpose ORDER BY SUM(latency_ms) DESC", args)}
        return {"reply_ms": stat([r["reply_ms"] for r in rows]),
                "write_ms": stat([r["write_ms"] for r in rows if r["write_ms"] is not None]),
                "stages_ms": {k: round(sum(v) / len(v)) for k, v in stages.items()},
                "llm_by_purpose": llm}

    def llm_usage_summary(self, since: Optional[str] = None) -> dict[str, Any]:
        """Token totals by model, purpose and key (since an ISO time, or all time)."""
        where, args = ("WHERE ts >= ?", (since,)) if since else ("", ())
        cols = ("COUNT(*) AS calls, SUM(prompt_tokens) AS prompt_tokens, SUM(completion_tokens) AS completion_tokens,"
                " SUM(reasoning_tokens) AS reasoning_tokens, SUM(total_tokens) AS total_tokens, SUM(latency_ms) AS latency_ms,"
                " SUM(wait_ms) AS wait_ms")
        out: dict[str, Any] = {}
        for name, col in (("by_model", "model"), ("by_purpose", "purpose"), ("by_key", "key_label")):
            out[name] = {r[0]: {k: (r[k] or 0) for k in r.keys()[1:]}
                         for r in self.q(f"SELECT {col}, {cols} FROM llm_usage {where} GROUP BY {col} "
                                         f"ORDER BY SUM(total_tokens) DESC", args)}
        r = self.q(f"SELECT {cols} FROM llm_usage {where}", args)[0]
        out["total"] = {k: (r[k] or 0) for k in r.keys()}
        return out

    def event(self, memory_id: Optional[str], event_type: str, reason: str = "",
              meta: Optional[dict[str, Any]] = None) -> None:
        with self.tx() as c:
            self.log_event(c, memory_id, event_type, reason, meta)

    def events(self, memory_id: Optional[str] = None, event_type: Optional[str] = None,
               limit: int = 200) -> list[dict[str, Any]]:
        sql, args = "SELECT * FROM memory_events WHERE 1=1", []
        if memory_id:
            sql += " AND memory_id=?"
            args.append(memory_id)
        if event_type:
            sql += " AND event_type=?"
            args.append(event_type)
        rows = self.q(sql + " ORDER BY id DESC LIMIT ?", (*args, limit))
        return [{**dict(r), "metadata": json.loads(r["metadata_json"] or "{}")} for r in rows]

    def set_status(self, mid: str, status: Status, reason: str, event_type: str,
                   meta: Optional[dict[str, Any]] = None) -> None:
        """Archive / restore (never deletes evidence); refreshes the vector payload via the outbox."""
        now = iso(utcnow())
        with self.tx() as c:
            c.execute("UPDATE memories SET status=?, archived_reason=?, updated_at=? WHERE id=?",
                      (status.value, reason if status == Status.ARCHIVED else None, now, mid))
            c.execute("INSERT INTO outbox(memory_id,op,created_at,updated_at) VALUES (?,?,?,?)",
                      (mid, "upsert", now, now))
            self.log_event(c, mid, event_type, reason, meta)

    def set_strengths(self, rows: list[tuple[float, str]]) -> None:
        if rows:
            with self.tx() as c:
                c.executemany("UPDATE memories SET strength=? WHERE id=?", rows)

    # ------------------------------------------------------------------ forget (FR-L3)
    REDACTED = "[forgotten at the user's request]"

    def _purge_traces(self, c: sqlite3.Connection, mid: str) -> dict[str, int]:
        """A deletion request must reach every copy, not only the memory row: the messages that stated it (and the
        reply that echoed it), working-memory vectors / thread links / summaries / notes built from them, retrieval
        traces, event logs, receipts and classifier training examples."""
        m = c.execute("SELECT type, content, source_turn_ids FROM memories WHERE id=?", (mid,)).fetchone()
        if m is None:
            return {}
        sem = c.execute("SELECT value FROM semantic_details WHERE memory_id=?", (mid,)).fetchone()
        needles = [x for x in {m["content"], sem["value"] if sem else None} if x and len(str(x).strip()) >= 3]
        turn_ids = set(json.loads(m["source_turn_ids"] or "[]"))
        for t in list(turn_ids):                     # the assistant reply right after a source message echoes it
            r = c.execute("SELECT n.id FROM turns t JOIN turns n ON n.session_id=t.session_id AND n.turn_no=t.turn_no+1 "
                          "WHERE t.id=? AND n.role='assistant'", (t,)).fetchone()
            if r:
                turn_ids.add(r[0])
        if sem and sem["value"] and len(sem["value"].strip()) >= 3:      # any other message quoting the value
            for (tid,) in c.execute("SELECT id FROM turns WHERE instr(lower(text), lower(?)) > 0", (sem["value"],)):
                turn_ids.add(tid)
        n = {"turns": 0, "checkpoints": 0, "traces": 0}
        if turn_ids:
            ids = sorted(turn_ids)
            ph = ",".join("?" * len(ids))
            n["turns"] = c.execute(f"UPDATE turns SET text=? WHERE id IN ({ph})", (self.REDACTED, *ids)).rowcount
            c.execute(f"DELETE FROM wm_turn_vectors WHERE turn_id IN ({ph})", ids)
            branches = {r[0] for r in c.execute(f"SELECT DISTINCT branch_id FROM wm_turn_branches WHERE turn_id IN ({ph})", ids)}
            conts = {r[0] for r in c.execute(f"SELECT DISTINCT container_id FROM wm_turn_branches WHERE turn_id IN ({ph})", ids)}
            c.execute(f"DELETE FROM wm_turn_branches WHERE turn_id IN ({ph})", ids)
            c.execute(f"DELETE FROM classifier_examples WHERE turn_id IN ({ph})", ids)
            for ck in c.execute("SELECT id, turn_ids FROM wm_checkpoints").fetchall():
                if set(json.loads(ck[1] or "[]")) & turn_ids:
                    c.execute("DELETE FROM wm_checkpoints WHERE id=?", (ck[0],))
                    n["checkpoints"] += 1
            for b in branches:                       # summaries are rebuilt from the redacted transcript by maintain()
                c.execute("UPDATE wm_branches SET summary=NULL, current_task=NULL, goals='[]', decisions='[]' WHERE id=?", (b,))
            for cid in conts:
                if cid is not None:
                    c.execute("UPDATE wm_containers SET summary=NULL WHERE id=?", (cid,))
        for needle in needles:
            like = f"%{needle}%"
            for b in c.execute("SELECT id, notes FROM wm_branches WHERE notes LIKE ?", (like,)).fetchall():
                notes = [x for x in json.loads(b[1] or "[]") if needle.lower() not in x.lower()]
                c.execute("UPDATE wm_branches SET notes=? WHERE id=?", (json.dumps(notes), b[0]))
            n["traces"] += c.execute(
                "UPDATE retrieval_log SET answer=replace(answer, ?, '[forgotten]'), "
                "context_text=replace(context_text, ?, '[forgotten]'), candidates=replace(candidates, ?, '[forgotten]') "
                "WHERE answer LIKE ? OR context_text LIKE ? OR candidates LIKE ?",
                (needle, needle, needle, like, like, like)).rowcount
            c.execute("UPDATE memory_events SET metadata_json=replace(metadata_json, ?, '[forgotten]') "
                      "WHERE metadata_json LIKE ?", (needle, like))
            c.execute("UPDATE write_receipts SET items=replace(items, ?, '[forgotten]') WHERE items LIKE ?", (needle, like))
            c.execute("DELETE FROM classifier_examples WHERE text LIKE ?", (like,))
        return n

    def forget(self, mid: str) -> None:
        now = iso(utcnow())
        with self.tx() as c:
            purged = self._purge_traces(c, mid)
            for t in ("cues", "memory_evidence"):
                c.execute(f"DELETE FROM {t} WHERE memory_id=?", (mid,))
            for t in ("episodic_details", "semantic_details", "procedural_details"):
                c.execute(f"DELETE FROM {t} WHERE memory_id=?", (mid,))
            c.execute("DELETE FROM memories_fts WHERE memory_id=?", (mid,))
            c.execute("DELETE FROM memory_links WHERE src_id=? OR dst_id=?", (mid, mid))
            c.execute("DELETE FROM memory_relationships WHERE source_memory_id=? OR target_memory_id=?", (mid, mid))
            c.execute("DELETE FROM memory_entities WHERE memory_id=?", (mid,))
            c.execute("UPDATE memories SET status='tombstoned', content='[forgotten]', summary=NULL, "
                      "updated_at=? WHERE id=?", (now, mid))
            c.execute("INSERT INTO outbox(memory_id,op,created_at,updated_at) VALUES (?,?,?,?)",
                      (mid, "delete", now, now))
            self.log_event(c, mid, "forgotten", "explicit user request", {"purged": purged})

    # ------------------------------------------------------------------ health (B4)
    def counts(self) -> dict[str, Any]:
        r = lambda sql: self.q(sql)[0][0]  # noqa: E731
        return {
            "memories_by_type_status": {f"{t}/{s}": n for t, s, n in self.q(
                "SELECT type, status, COUNT(*) FROM memories GROUP BY type, status")},
            "index_state": {s: n for s, n in self.q("SELECT index_state, COUNT(*) FROM memories GROUP BY index_state")},
            "outbox_pending": r("SELECT COUNT(*) FROM outbox WHERE state='pending'"),
            "outbox_failed": r("SELECT COUNT(*) FROM outbox WHERE state='failed'"),
            "needs_review": r("SELECT COUNT(*) FROM memories WHERE needs_review=1 AND status='active'"),
            "turns": r("SELECT COUNT(*) FROM turns"),
        }
