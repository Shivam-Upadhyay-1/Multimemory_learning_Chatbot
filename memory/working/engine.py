"""Working Memory (concept doc Module 01).

    Session memory  = the raw `turns` table (never deleted, never rewritten).
    Working memory  = what the AI needs right now, built from:
        • the ACTIVE BRANCH of this session (its recent raw turns + older-part checkpoints + task / goals)
        • the session tail (last 1–2 turns, resolves "that", "it" across a topic switch)
        • recall from the top-3 INACTIVE CONTAINERS when the user refers back to an older discussion
          (summary first; original messages if the summary is not a good enough match)

Per user message (observe_user):
    1. related to the active branch?             → continue it
    2. else hybrid-search older branches          → reactivate the best one if it clears the bar (park the current)
    3. else new branch, placed in: a related open container → else the least-filled open one → else a new one
    4. also associate the message with any other strongly related branch (many-to-many, stored once)
Containers have a token capacity; a full container is frozen and summarised, and stays searchable.
Checkpoints (segment / branch / container) are made in the background (maintain), keep the ids of the original
messages, and fall back to an extractive summary when the LLM is unavailable.
"""
from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

from ..schemas import Turn, iso, utcnow
from .text import (cos, entities, from_blob, keywords, merge_counts, overlap, to_blob, tokens, unit)

log = logging.getLogger(__name__)

# "let's continue our Python OOP discussion", "back to the dataset thing", "what did we say earlier about…"
PAST_REF = re.compile(r"\b(continue|resume|back to|return to|go back|earlier|previous(?:ly)?|last time|the other day|"
                      r"we (?:discussed|talked about|were (?:discussing|talking about)|covered)|you (?:said|told me|explained)|"
                      r"remember (?:when|our|the)|our (?:old|earlier|previous|last))\b", re.I)
# short follow-ups that only make sense inside the current thread
FOLLOW_UP = re.compile(r"^\s*(why|how|and|so|but|then|what about|what if|ok(?:ay)?|got it|more|another|example|explain|"
                       r"elaborate|continue|go on|it|that|this|those|they|which one|can you|could you|show me)\b", re.I)


class TopicRoute(BaseModel):
    """LLM tie-break for an unclear topic switch (only asked when the embedding rules are unsure)."""
    choice: Literal["continue", "resume", "new"] = Field(
        description="continue = same thread as the current one; resume = one of the listed earlier threads; new = new topic")
    thread_id: Optional[int] = Field(None, description="id of the earlier thread when choice=resume")
    reason: str = Field(description="one short sentence")


class CheckpointSummary(BaseModel):
    title: str = Field(description="3-6 word topic title of this conversation thread")
    summary: str = Field(description="2-4 sentences: what was discussed and concluded; keep names, numbers, code terms")
    current_task: Optional[str] = Field(None, description="what the user is currently trying to do, if any")
    goals: list[str] = Field(default_factory=list, description="the user's active goals in this thread")
    decisions: list[str] = Field(default_factory=list, description="decisions or conclusions reached")


@dataclass
class WMDecision:
    action: str                       # continue | reactivate | new | assistant
    branch_id: int
    previous_branch_id: Optional[int] = None
    score: float = 0.0
    reason: str = ""
    also: list[tuple[int, float]] = field(default_factory=list)
    past_reference: bool = False
    candidates: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class WorkingContext:
    turns: list[Turn]                 # chat history to send (active branch + session tail, chronological)
    text: str                         # WORKING MEMORY block for the system prompt ("" when nothing to add)
    branch: Optional[dict[str, Any]] = None
    recalled: list[dict[str, Any]] = field(default_factory=list)
    decision: Optional[WMDecision] = None

    def trace(self) -> dict[str, Any]:
        d = self.decision
        return {
            "branch_id": self.branch and self.branch["id"], "branch_title": self.branch and self.branch["title"],
            "action": d and d.action, "reason": d and d.reason, "score": d and round(d.score, 3),
            "previous_branch_id": d and d.previous_branch_id, "past_reference": d and d.past_reference,
            "also": d and d.also, "recalled": [{k: r[k] for k in ("kind", "container_id", "score")} for r in self.recalled],
            "history_turns": len(self.turns),
        }


class WorkingMemory:
    def __init__(self, store, embedder, llm, settings):
        self.store, self.embedder, self.llm = store, embedder, llm
        self.cfg = settings.working

    # ================================================================== helpers
    def _vec(self, text: str) -> np.ndarray:
        return unit(np.asarray(self.embedder.embed_query(text), dtype=np.float32))

    def _branch(self, bid: Optional[int]) -> Optional[dict[str, Any]]:
        if bid is None:
            return None
        r = self.store.q("SELECT * FROM wm_branches WHERE id=?", (bid,))
        return self._row(r[0]) if r else None

    @staticmethod
    def _row(r) -> dict[str, Any]:
        d = dict(r)
        for k in ("keywords", "entities", "goals", "decisions", "notes"):
            if k in d:
                d[k] = json.loads(d[k] or ("{}" if k == "keywords" else "[]"))
        if isinstance(d.get("keywords"), list):
            d["keywords"] = {w: 1 for w in d["keywords"]}
        d["centroid"] = from_blob(d.get("centroid"))
        return d

    def active_branch(self, session_id: str) -> Optional[dict[str, Any]]:
        r = self.store.q("SELECT * FROM wm_branches WHERE session_id=? AND status='active' ORDER BY updated_at DESC LIMIT 1",
                         (session_id,))
        return self._row(r[0]) if r else None

    def _event(self, event_type: str, reason: str, meta: dict[str, Any]) -> None:
        self.store.event(None, event_type, reason, meta)

    def clear(self) -> dict[str, int]:
        """Wipe short-term (working) memory: threads, containers, checkpoints. Long-term memories and the raw
        conversation log (their evidence) are untouched; a cleared thread can no longer be resumed or recalled."""
        counts = {}
        with self.store.tx() as c:
            for t in ("wm_checkpoints", "wm_turn_branches", "wm_turn_vectors", "wm_branches", "wm_containers"):
                counts[t] = c.execute(f"DELETE FROM {t}").rowcount
        self._event("wm_cleared", "short-term memory cleared by the user", counts)
        return counts

    # ================================================================== containers
    def _open_containers(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.store.q("SELECT * FROM wm_containers WHERE status='open' ORDER BY id")]

    def _new_container(self, c) -> int:
        cur = c.execute("INSERT INTO wm_containers(capacity, created_at) VALUES (?,?)",
                        (self.cfg.container_capacity_tokens, iso(utcnow())))
        self.store.log_event(c, None, "wm_container_created", "no open container had room",
                             {"container_id": cur.lastrowid, "capacity": self.cfg.container_capacity_tokens})
        return cur.lastrowid

    def _place(self, c, v: np.ndarray) -> tuple[int, str]:
        """Step 3–5 of the placement rule: related container → least-filled → new."""
        opens = [dict(r) for r in c.execute("SELECT * FROM wm_containers WHERE status='open' ORDER BY id")]
        room = [o for o in opens if o["token_count"] < o["capacity"]]
        if room:
            best = max(room, key=lambda o: cos(v, from_blob(o["centroid"])))
            sim = cos(v, from_blob(best["centroid"]))
            if sim >= self.cfg.container_related_threshold:
                return best["id"], f"related container (sim {sim:.2f})"
            least = min(room, key=lambda o: o["token_count"])
            return least["id"], "least-filled open container"
        return self._new_container(c), "all containers full → new container"

    def _add_to_container(self, c, cid: int, v: np.ndarray, n_tok: int) -> None:
        row = c.execute("SELECT centroid, token_count FROM wm_containers WHERE id=?", (cid,)).fetchone()
        old = from_blob(row["centroid"])
        w = max(1.0, row["token_count"] / 50)
        cen = unit(v if old is None else old * w + v)
        c.execute("UPDATE wm_containers SET centroid=?, token_count=token_count+? WHERE id=?", (to_blob(cen), n_tok, cid))

    def _freeze_full_containers(self) -> list[int]:
        """Full container → frozen (+ summary in maintain); its active branches move to an open container."""
        frozen = []
        with self.store.tx() as c:
            for r in c.execute("SELECT * FROM wm_containers WHERE status='open' AND token_count>=capacity").fetchall():
                c.execute("UPDATE wm_containers SET status='frozen', frozen_at=? WHERE id=?", (iso(utcnow()), r["id"]))
                self.store.log_event(c, None, "wm_container_frozen", "token capacity reached",
                                     {"container_id": r["id"], "tokens": r["token_count"], "capacity": r["capacity"]})
                frozen.append(r["id"])
                for b in c.execute("SELECT id, centroid FROM wm_branches WHERE container_id=? AND status='active'",
                                   (r["id"],)).fetchall():
                    v = from_blob(b["centroid"])
                    new_cid, _ = self._place(c, v if v is not None else np.zeros(1, dtype=np.float32))
                    c.execute("UPDATE wm_branches SET container_id=? WHERE id=?", (new_cid, b["id"]))
        return frozen

    # ================================================================== branch scoring (hybrid retrieval)
    def _branch_vectors(self, bid: int) -> list[np.ndarray]:
        return [from_blob(r[0]) for r in self.store.q(
            "SELECT vector FROM wm_checkpoints WHERE branch_id=? AND vector IS NOT NULL", (bid,))]

    def score_branch(self, b: dict[str, Any], v: np.ndarray, kws: list[str], ents: list[str],
                     now: datetime) -> tuple[float, dict[str, float]]:
        sem = max([cos(v, b["centroid"])] + [cos(v, x) for x in self._branch_vectors(b["id"])])
        cont = self.store.q("SELECT centroid FROM wm_containers WHERE id=?", (b["container_id"],))
        upd = datetime.fromisoformat(b["updated_at"])
        days = max(0.0, (now - upd).total_seconds() / 86400)
        parts = {
            "semantic": sem,
            "keyword": overlap(kws, b["keywords"]),
            "entity": overlap(ents, b["entities"]) if ents else 0.0,
            "temporal": math.exp(-days / 30),
            "branch": cos(v, from_blob(cont[0][0])) if cont else 0.0,
        }
        w = self.cfg.weights
        return sum(w.get(k, 0) * x for k, x in parts.items()), {k: round(x, 3) for k, x in parts.items()}

    def rank_branches(self, v, kws, ents, exclude: Optional[int] = None, limit: int = 5) -> list[dict[str, Any]]:
        now = utcnow()
        out = []
        for r in self.store.q("SELECT * FROM wm_branches"):
            b = self._row(r)
            if b["id"] == exclude:
                continue
            s, parts = self.score_branch(b, v, kws, ents, now)
            out.append({"branch_id": b["id"], "title": b["title"], "score": round(s, 4), "parts": parts,
                        "container_id": b["container_id"]})
        return sorted(out, key=lambda x: -x["score"])[:limit]

    # ================================================================== observe
    def observe_user(self, turn: Turn) -> WMDecision:
        text, sid = turn.text, turn.session_id
        v = self._vec(text)
        kws, ents = keywords(text), entities(text)
        past = bool(PAST_REF.search(text))
        active = self.active_branch(sid)

        decision: Optional[WMDecision] = None
        sim = 0.0
        ranked = self.rank_branches(v, kws, ents, exclude=active and active["id"])   # other threads
        if active is not None:
            recent = self._recent_branch_vectors(active["id"], 3)
            sim = max([cos(v, active["centroid"])] + [cos(v, x) for x in recent])
            follow = bool(FOLLOW_UP.match(text)) and len(text.split()) <= 12 and not past
            if follow or (sim >= self.cfg.related_threshold and not (past and sim < 0.5)):
                decision = WMDecision("continue", active["id"], score=sim,
                                      reason="short follow-up" if follow and sim < self.cfg.related_threshold
                                      else f"related to active branch (sim {sim:.2f})", past_reference=past,
                                      candidates=ranked)

        if decision is None:
            best = ranked[0] if ranked else None
            bar = self.cfg.reactivate_threshold * (0.85 if past else 1.0)  # an explicit "let's continue …" lowers the bar
            if best and best["score"] >= bar:
                decision = WMDecision("reactivate", best["branch_id"], active and active["id"], best["score"],
                                      f"resumed earlier thread '{best['title']}' (score {best['score']:.2f})",
                                      past_reference=past, candidates=ranked)
            else:
                decision = WMDecision("new", -1, active and active["id"], best["score"] if best else 0.0,
                                      "no related thread" + (f" (best {best['score']:.2f} < {bar:.2f})" if best else ""),
                                      past_reference=past, candidates=ranked)
            # rules are unsure: leaving the current thread without strong evidence → ask the LLM (grey zone only)
            clear_resume = decision.action == "reactivate" and decision.score >= bar + self.cfg.tiebreak_margin
            if active is not None and not clear_resume and self.cfg.llm_tiebreak and self.llm is not None:
                decision = self._tiebreak(turn, active, ranked, decision, sim)

        self._apply(turn, v, kws, ents, decision, active)
        return decision

    def _tiebreak(self, turn: Turn, active: dict[str, Any], ranked: list[dict[str, Any]],
                  rule: WMDecision, sim: float) -> WMDecision:
        recent = self._branch_turns(active["id"])[-4:]
        others = ranked[:3]
        lines = [f"CURRENT THREAD: {active['title']}"]
        if active.get("summary"):
            lines.append(f"  summary: {active['summary']}")
        lines += [f"  {t.role.upper()}: {t.text[:300]}" for t in recent]
        if others:
            lines.append("EARLIER THREADS:")
            for o in others:
                summ = self._branch(o["branch_id"]).get("summary") or ""
                lines.append(f"  id={o['branch_id']}: {o['title']}" + (f" — {summ[:200]}" if summ else ""))
        lines.append(f"NEW USER MESSAGE: {turn.text}")
        msgs = [{"role": "system", "content":
                 "You route a chat message to a conversation thread. Answer 'continue' if the new message follows "
                 "on from the current thread (a follow-up, a detail, a problem or question about the same task, even "
                 "with different words). Answer 'resume' with its id ONLY if it returns to the same specific "
                 "discussion of an earlier thread (same task, project or question) — sharing a broad field such as "
                 "'programming' or 'machine learning' is NOT enough. Answer 'new' if it introduces a different task, "
                 "project or question, even in a related field."},
                {"role": "user", "content": "\n".join(lines)}]
        try:
            out = self.llm.chat_json(msgs, TopicRoute, temperature=0.0, model=getattr(self.llm, "aux_model", None))
        except Exception as e:  # noqa: BLE001 — LLM unavailable → keep the rule decision
            log.info("topic tie-break failed (%s); keeping rule decision", e)
            return rule
        ids = {o["branch_id"]: o for o in others}
        if out.choice == "continue":
            d = WMDecision("continue", active["id"], score=sim, reason=f"LLM tie-break: {out.reason}",
                           past_reference=rule.past_reference, candidates=ranked)
        elif out.choice == "resume" and out.thread_id in ids:
            o = ids[out.thread_id]
            d = WMDecision("reactivate", o["branch_id"], active["id"], o["score"],
                           f"LLM tie-break: resumed '{o['title']}' — {out.reason}",
                           past_reference=rule.past_reference, candidates=ranked)
        else:
            d = WMDecision("new", -1, active["id"], rule.score, f"LLM tie-break: {out.reason}",
                           past_reference=rule.past_reference, candidates=ranked)
        self._event("wm_route_tiebreak", out.reason,
                    {"rule_action": rule.action, "rule_branch": rule.branch_id, "llm_choice": out.choice,
                     "llm_thread": out.thread_id, "final_action": d.action, "sim_active": round(sim, 3),
                     "turn_id": turn.id})
        return d

    def _recent_branch_vectors(self, bid: int, n: int) -> list[np.ndarray]:
        return [from_blob(r[0]) for r in self.store.q(
            "SELECT v.vector FROM wm_turn_branches tb JOIN wm_turn_vectors v ON v.turn_id=tb.turn_id "
            "JOIN turns t ON t.id=tb.turn_id WHERE tb.branch_id=? AND tb.primary_=1 AND t.role='user' "
            "ORDER BY tb.turn_id DESC LIMIT ?", (bid, n))] + [from_blob(r[0]) for r in self.store.q(
            # the assistant's last reply: a follow-up usually answers it ("what accuracy?" → "stuck at 60%")
            "SELECT v.vector FROM wm_turn_branches tb JOIN wm_turn_vectors v ON v.turn_id=tb.turn_id "
            "JOIN turns t ON t.id=tb.turn_id WHERE tb.branch_id=? AND tb.primary_=1 AND t.role='assistant' "
            "ORDER BY tb.turn_id DESC LIMIT 1", (bid,))]

    def _apply(self, turn: Turn, v, kws, ents, d: WMDecision, active: Optional[dict[str, Any]]) -> None:
        now = iso(utcnow())
        n_tok = tokens(turn.text)
        with self.store.tx() as c:
            c.execute("INSERT OR REPLACE INTO wm_turn_vectors VALUES (?,?)", (turn.id, to_blob(v)))
            if d.action == "new":
                cid, why = self._place(c, v)
                title = " ".join(list(dict.fromkeys(ents + kws))[:4]) or turn.text[:40]
                cur = c.execute("INSERT INTO wm_branches(container_id, session_id, title, created_at, updated_at) "
                                "VALUES (?,?,?,?,?)", (cid, turn.session_id, title, now, now))
                d.branch_id = cur.lastrowid
                self.store.log_event(c, None, "wm_branch_created", d.reason,
                                     {"branch_id": d.branch_id, "container_id": cid, "placement": why,
                                      "title": title, "turn_id": turn.id})
            if d.action in ("new", "reactivate") and active is not None:
                c.execute("UPDATE wm_branches SET status='parked', updated_at=? WHERE id=?", (now, active["id"]))
                self.store.log_event(c, None, "wm_branch_parked", "topic switch",
                                     {"branch_id": active["id"], "switched_to": d.branch_id, "turn_id": turn.id})
            if d.action == "reactivate":
                c.execute("UPDATE wm_branches SET status='parked' WHERE session_id=? AND status='active' AND id!=?",
                          (turn.session_id, d.branch_id))
                c.execute("UPDATE wm_branches SET status='active', session_id=?, updated_at=? WHERE id=?",
                          (turn.session_id, now, d.branch_id))
                self.store.log_event(c, None, "wm_branch_reactivated", d.reason,
                                     {"branch_id": d.branch_id, "from_branch": d.previous_branch_id,
                                      "score": d.score, "turn_id": turn.id,
                                      "candidates": d.candidates[:3]})
            self._associate(c, turn.id, d.branch_id, d.score, True, v, kws, ents, n_tok, weight=1.0)
            # many-to-many: the same message also belongs to other strongly related threads
            for cand in (d.candidates or []):
                if cand["branch_id"] != d.branch_id and cand["parts"]["semantic"] >= self.cfg.multi_assoc_threshold:
                    c.execute("INSERT OR IGNORE INTO wm_turn_branches VALUES (?,?,?,?,?)",
                              (turn.id, cand["branch_id"], cand["parts"]["semantic"], 0, cand["container_id"]))
                    d.also.append((cand["branch_id"], cand["parts"]["semantic"]))
        self._freeze_full_containers()

    def _associate(self, c, turn_id, bid, score, primary, v, kws, ents, n_tok, weight: float) -> None:
        b = c.execute("SELECT * FROM wm_branches WHERE id=?", (bid,)).fetchone()
        old = from_blob(b["centroid"])
        n = min(b["n_turns"], 20)
        cen = unit(v * weight if old is None else old * n + v * weight)
        kw = merge_counts(json.loads(b["keywords"] or "{}") if b["keywords"] != "[]" else {}, kws + ents)
        en = list(dict.fromkeys(json.loads(b["entities"] or "[]") + ents))[-30:]
        c.execute("UPDATE wm_branches SET centroid=?, keywords=?, entities=?, n_turns=n_turns+1, "
                  "token_count=token_count+?, last_turn_id=?, updated_at=? WHERE id=?",
                  (to_blob(cen), json.dumps(kw), json.dumps(en), n_tok, turn_id, iso(utcnow()), bid))
        c.execute("INSERT OR REPLACE INTO wm_turn_branches VALUES (?,?,?,?,?)",
                  (turn_id, bid, float(score), int(primary), b["container_id"]))
        self._add_to_container(c, b["container_id"], v * weight, n_tok)

    def observe_assistant(self, turn: Turn) -> Optional[int]:
        """The reply belongs to the branch of the user message it answers (lower weight in the centroid)."""
        active = self.active_branch(turn.session_id)
        if active is None:
            return None
        v = self._vec(turn.text)
        with self.store.tx() as c:
            c.execute("INSERT OR REPLACE INTO wm_turn_vectors VALUES (?,?)", (turn.id, to_blob(v)))
            self._associate(c, turn.id, active["id"], 1.0, True, v, keywords(turn.text), entities(turn.text),
                            tokens(turn.text), weight=0.5)
        self._freeze_full_containers()
        return active["id"]

    # ================================================================== gate hooks
    def relevance(self, session_id: str, vec) -> Optional[float]:
        """Similarity of a candidate memory to the active thread (memory-gate relevance factor)."""
        b = self.active_branch(session_id)
        return None if b is None or b["centroid"] is None else cos(unit(np.asarray(vec, dtype=np.float32)), b["centroid"])

    def add_note(self, session_id: str, text: str, turn_id: Optional[int] = None) -> Optional[int]:
        """Gate decision "keep temporarily in working memory": the note lives with the active thread only."""
        b = self.active_branch(session_id)
        if b is None:
            return None
        notes = (b.get("notes") or [])[-9:] + [text]
        with self.store.tx() as c:
            c.execute("UPDATE wm_branches SET notes=? WHERE id=?", (json.dumps(notes), b["id"]))
            self.store.log_event(c, None, "wm_note_added", "gate: keep in working memory",
                                 {"branch_id": b["id"], "text": text[:200], "turn_id": turn_id})
        return b["id"]

    # ================================================================== context builder
    def _branch_turns(self, bid: int) -> list[Turn]:
        rows = self.store.q("SELECT t.* FROM wm_turn_branches tb JOIN turns t ON t.id=tb.turn_id "
                            "WHERE tb.branch_id=? AND tb.primary_=1 ORDER BY t.id", (bid,))
        return [Turn(id=r["id"], turn_no=r["turn_no"], role=r["role"], text=r["text"],
                     session_id=r["session_id"], ts=r["ts"]) for r in rows]

    def _checkpoints(self, where: str, args: tuple) -> list[dict[str, Any]]:
        rows = self.store.q(f"SELECT * FROM wm_checkpoints WHERE {where} ORDER BY id", args)
        return [{**dict(r), "turn_ids": json.loads(r["turn_ids"]), "vector": from_blob(r["vector"])} for r in rows]

    def build_context(self, session_id: str, query: str, decision: Optional[WMDecision] = None,
                      exclude_turn_id: Optional[int] = None) -> WorkingContext:
        active = self.active_branch(session_id)
        tail = [t for t in self.store.recent_turns(session_id, self.cfg.session_tail_turns + 1)
                if t.id != exclude_turn_id][-self.cfg.session_tail_turns:]
        if active is None:
            return WorkingContext(turns=tail, text="", decision=decision)

        bturns = [t for t in self._branch_turns(active["id"]) if t.id != exclude_turn_id]
        recent = bturns[-self.cfg.recent_turns:]
        seen = {t.id for t in recent}
        history = sorted(recent + [t for t in tail if t.id not in seen], key=lambda t: t.id or 0)
        recent_ids = {t.id for t in recent}

        lines: list[str] = []
        budget = self.cfg.context_tokens
        head = f"Current thread: {active['title']}"
        if decision and decision.action == "reactivate":
            head += "  (resumed from an earlier conversation)"
        elif decision and decision.action == "new" and decision.previous_branch_id:
            head += "  (new topic; the previous thread is parked)"
        lines.append(head)
        if active.get("current_task"):
            lines.append(f"Current task: {active['current_task']}")
        if active.get("goals"):
            lines.append("Active goals: " + "; ".join(active["goals"][:4]))
        if active.get("decisions"):
            lines.append("Decisions so far: " + "; ".join(active["decisions"][:4]))
        if active.get("notes"):
            lines.append("Noted for this conversation only (not saved long-term): " + "; ".join(active["notes"][-5:]))
        # older part of this thread, as checkpoints (the raw turns are not in the window)
        older = [ck for ck in self._checkpoints("branch_id=? AND level='segment'", (active["id"],))
                 if not set(ck["turn_ids"]) <= recent_ids]
        if older:
            lines.append("Earlier in this thread:")
            for ck in older[-3:]:
                lines.append(f"- {ck['summary']}")
        elif active.get("summary") and len(bturns) > len(recent):
            lines.append(f"Earlier in this thread: {active['summary']}")

        recalled: list[dict[str, Any]] = []
        past = (decision.past_reference if decision else bool(PAST_REF.search(query)))
        if past or (decision and decision.action in ("new", "reactivate")):
            recalled = self.recall(query, exclude_branch=active["id"])
            if recalled:
                lines.append("Related earlier discussions (from other threads):")
                for r in recalled:
                    lines.append(f"- [{r['kind']}] {r['text']}")
            elif past and not (decision and decision.action == "reactivate"):
                lines.append("Searched earlier conversations: no matching earlier discussion was found. "
                             "Do not invent one; ask the user to clarify.")

        out, used = [], 0
        for ln in lines:
            t = tokens(ln)
            if used + t > budget:
                break
            out.append(ln)
            used += t
        text = "WORKING MEMORY (current conversation state):\n" + "\n".join(out)
        return WorkingContext(turns=history, text=text, branch=active, recalled=recalled, decision=decision)

    # ================================================================== recall from inactive containers
    def recall(self, query: str, exclude_branch: Optional[int] = None) -> list[dict[str, Any]]:
        """Top-3 containers → summary first; original messages when the summary is not a good enough match."""
        v, kws = self._vec(query), keywords(query)
        conts = []
        for r in self.store.q("SELECT * FROM wm_containers"):
            kw_union: set[str] = set()
            for b in self.store.q("SELECT keywords FROM wm_branches WHERE container_id=?", (r["id"],)):
                kw_union |= set(json.loads(b[0] or "{}"))
            s = 0.7 * cos(v, from_blob(r["centroid"])) + 0.3 * overlap(kws, list(kw_union))
            conts.append((s, dict(r)))
        conts.sort(key=lambda x: -x[0])
        out: list[dict[str, Any]] = []
        for score, cont in conts[: self.cfg.top_containers]:
            cks = [ck for ck in self._checkpoints("container_id=? OR branch_id IN (SELECT id FROM wm_branches WHERE container_id=?)",
                                                  (cont["id"], cont["id"]))
                   if ck["branch_id"] != exclude_branch or ck["branch_id"] is None]
            best = max(cks, key=lambda ck: cos(v, ck["vector"]), default=None)
            if best is not None and cos(v, best["vector"]) >= self.cfg.summary_sufficient_threshold:
                out.append({"kind": "summary", "container_id": cont["id"], "score": round(cos(v, best["vector"]), 3),
                            "text": best["summary"], "turn_ids": best["turn_ids"]})
                continue
            # summary insufficient → original messages of this container
            rows = self.store.q(
                "SELECT t.id, t.role, t.text, v.vector FROM wm_turn_branches tb JOIN turns t ON t.id=tb.turn_id "
                "JOIN wm_turn_vectors v ON v.turn_id=t.id WHERE tb.container_id=? AND tb.primary_=1 "
                "AND tb.branch_id IS NOT ?", (cont["id"], exclude_branch))
            hits = sorted(((cos(v, from_blob(r["vector"])), r) for r in rows if r["role"] == "user"), key=lambda x: -x[0])
            for s, r in hits[: self.cfg.max_original_turns]:
                if s < self.cfg.related_threshold:
                    break
                reply = self.store.q(
                    "SELECT n.text FROM turns t JOIN turns n ON n.session_id=t.session_id AND n.turn_no=t.turn_no+1 "
                    "WHERE t.id=? AND n.role='assistant'", (r["id"],))
                txt = f"User said: \"{r['text'][:240]}\"" + (f" — you replied: \"{reply[0][0][:240]}\"" if reply else "")
                out.append({"kind": "original", "container_id": cont["id"], "score": round(s, 3),
                            "text": txt, "turn_ids": [r["id"]]})
        out.sort(key=lambda x: -x["score"])
        return out[: self.cfg.top_containers * 2]

    # ================================================================== checkpoints (background)
    def _summarise(self, turns_text: str, kind: str) -> tuple[CheckpointSummary, str]:
        msgs = [{"role": "system", "content":
                 f"You write a {kind} checkpoint of a conversation thread for an assistant's working memory. "
                 "Be factual, keep specific names, numbers and technical terms, never add information."},
                {"role": "user", "content": turns_text[-12000:]}]
        try:
            return self.llm.chat_json(msgs, CheckpointSummary, temperature=0.0, model=getattr(self.llm, "aux_model", None)), "llm"
        except Exception as e:  # noqa: BLE001 — extractive fallback keeps the system working offline
            log.info("checkpoint summary via LLM failed (%s); using extractive fallback", e)
            users = [ln[6:] for ln in turns_text.splitlines() if ln.startswith("USER: ")]
            kw = list(dict.fromkeys(keywords(" ".join(users))))[:4]
            summ = " / ".join(u[:120] for u in users[-6:]) or turns_text[:400]
            return CheckpointSummary(title=" ".join(kw) or "conversation", summary=f"The user discussed: {summ}"), "extractive"

    def _save_ckpt(self, level: str, summary: CheckpointSummary, method: str, turn_ids: list[int],
                   branch_id: Optional[int] = None, container_id: Optional[int] = None,
                   session_id: Optional[str] = None) -> int:
        v = self._vec(summary.title + ". " + summary.summary)
        with self.store.tx() as c:
            cur = c.execute("INSERT INTO wm_checkpoints(level, branch_id, container_id, session_id, summary, turn_ids, "
                            "vector, method, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                            (level, branch_id, container_id, session_id, summary.summary, json.dumps(turn_ids),
                             to_blob(v), method, iso(utcnow())))
            self.store.log_event(c, None, "wm_checkpoint_created", f"{level} checkpoint ({method})",
                                 {"checkpoint_id": cur.lastrowid, "level": level, "branch_id": branch_id,
                                  "container_id": container_id, "turns": len(turn_ids)})
            return cur.lastrowid

    def maintain(self, session_id: Optional[str] = None) -> dict[str, int]:
        """Background: segment checkpoints for long active branches, branch checkpoints for parked branches,
        summaries for frozen containers. Safe to call after every reply; does nothing when nothing is due."""
        made = {"segment": 0, "branch": 0, "container": 0}
        q = "SELECT * FROM wm_branches" + (" WHERE session_id=?" if session_id else "")
        for r in self.store.q(q, (session_id,) if session_id else ()):
            b = self._row(r)
            turns = self._branch_turns(b["id"])
            done = set()
            for ck in self._checkpoints("branch_id=? AND level='segment'", (b["id"],)):
                done |= set(ck["turn_ids"])
            pending = [t for t in turns if t.id not in done]
            keep_raw = pending[-self.cfg.recent_turns:] if b["status"] == "active" else []
            to_ckpt = pending[: len(pending) - len(keep_raw)]
            if to_ckpt and sum(tokens(t.text) for t in to_ckpt) >= self.cfg.segment_tokens:
                s, how = self._summarise(self._fmt(to_ckpt), "segment")
                self._save_ckpt("segment", s, how, [t.id for t in to_ckpt], branch_id=b["id"],
                                container_id=b["container_id"], session_id=b["session_id"])
                self._update_branch_state(b["id"], s)
                made["segment"] += 1
            last_branch_ck = self.store.q("SELECT MAX(created_at) FROM wm_checkpoints WHERE branch_id=? AND level='branch'",
                                          (b["id"],))[0][0]
            if b["status"] == "parked" and turns and (last_branch_ck is None or last_branch_ck < b["updated_at"]):
                s, how = self._summarise(self._fmt(turns), "whole-thread")
                self._save_ckpt("branch", s, how, [t.id for t in turns], branch_id=b["id"],
                                container_id=b["container_id"], session_id=b["session_id"])
                self._update_branch_state(b["id"], s)
                made["branch"] += 1
        for r in self.store.q("SELECT * FROM wm_containers WHERE status='frozen' AND summary IS NULL"):
            texts = [x[0] for x in self.store.q(
                "SELECT DISTINCT ck.summary FROM wm_checkpoints ck JOIN wm_turn_branches tb ON tb.branch_id=ck.branch_id "
                "WHERE tb.container_id=?", (r["id"],))]
            rows = self.store.q("SELECT t.role, t.text, t.id FROM wm_turn_branches tb JOIN turns t ON t.id=tb.turn_id "
                                "WHERE tb.container_id=? AND tb.primary_=1 ORDER BY t.id", (r["id"],))
            body = "\n".join(f"SUMMARY: {x}" for x in texts) + "\n" + "\n".join(f"{x[0].upper()}: {x[1]}" for x in rows)
            s, how = self._summarise(body, "container")
            self._save_ckpt("container", s, how, [x[2] for x in rows], container_id=r["id"])
            with self.store.tx() as c:
                c.execute("UPDATE wm_containers SET summary=? WHERE id=?", (s.summary, r["id"]))
            made["container"] += 1
        return made

    @staticmethod
    def _fmt(turns: list[Turn]) -> str:
        return "\n".join(f"{t.role.upper()}: {t.text}" for t in turns)

    def _update_branch_state(self, bid: int, s: CheckpointSummary) -> None:
        with self.store.tx() as c:
            c.execute("UPDATE wm_branches SET title=?, summary=?, current_task=COALESCE(?, current_task), "
                      "goals=?, decisions=? WHERE id=?",
                      (s.title[:80], s.summary, s.current_task, json.dumps(s.goals[:6]), json.dumps(s.decisions[:6]), bid))

    # ================================================================== inspection (Research Mode / UI)
    def snapshot(self, session_id: Optional[str] = None) -> dict[str, Any]:
        bq = "SELECT id, container_id, session_id, status, title, n_turns, token_count, current_task FROM wm_branches"
        return {
            "containers": [dict(r) | {"centroid": None} for r in self.store.q(
                "SELECT id, status, token_count, capacity, summary, created_at, frozen_at FROM wm_containers")],
            "branches": [dict(r) for r in (self.store.q(bq + " WHERE session_id=?", (session_id,)) if session_id
                                           else self.store.q(bq))],
            "checkpoints": self.store.q("SELECT COUNT(*) FROM wm_checkpoints")[0][0],
        }
