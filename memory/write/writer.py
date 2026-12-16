"""Write-path orchestrator (TRD §II.1, W2–W11).

Explicit commands run synchronously so the reply can be truthful (FR-W3); implicit turns are written
after the reply. Only the WriteReceipt produced here — from what the database confirmed — may let the
chat model say something was saved (P5).
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

from ..schemas import (ExtractedRecord, MemType, ReceiptItem, Relation, Turn, WriteReceipt, iso)
from ..store_sqlite import SQLiteStore, idempotency_key
from ..vector_index import VectorIndex
from .conflict_policy import UPDATE_RE, ConflictPolicy, Draft
from .extractor import PROMPT_VERSION, Extractor
from .cues import template_cues
from .memory_gate import MemoryGate
from ..classify import MemoryClassifier
from ..graph.engine import memory_entities
from .normalizer import KeyCanonicalizer, basic_key, resolve_time
from .outbox_worker import OutboxWorker
from .rules_check import Command, cross_check, detect_command, looks_secret, looks_temporary

log = logging.getLogger(__name__)


def _ts(turn: Turn) -> datetime:
    return turn.ts if isinstance(turn.ts, datetime) else datetime.fromisoformat(str(turn.ts))


class Writer:
    def __init__(self, store: SQLiteStore, index: VectorIndex, embedder, llm, settings, worker: OutboxWorker):
        self.store, self.index, self.embedder, self.settings, self.worker = store, index, embedder, settings, worker
        self.extractor = Extractor(llm, settings.llm.extraction_temperature, settings.llm.extraction_model)
        self.policy = ConflictPolicy(store, index, embedder, settings)
        self.keys = KeyCanonicalizer(embedder, settings.write.fact_key_match_band)
        self.gate = MemoryGate(store, index, settings)
        self.on_working_note = None      # set by MemoryService: (session_id, text, turn_id) → keep in the thread
        self.classifier = MemoryClassifier(embedder, settings, store) if settings.classifier.enabled else None
        self._new_examples = 0

    # ------------------------------------------------------------------ Module 02 §5 classification
    def classify(self, turn: Turn) -> Optional[dict]:
        if self.classifier is None:
            return None
        try:
            return self.classifier.return_memory_labels(turn.text)
        except Exception as e:  # noqa: BLE001 — classification is advisory; never block a write
            log.warning("classification failed: %s", e)
            return None

    def _prefilter_skips(self, text: str, cmd: Command, cls: dict) -> bool:
        """Skip the extraction call? Only when the prefilter is on, the message is no explicit command, the classifier
        finds nothing memorable and — with scope "questions" (default) — the message is a question, not a statement.
        Facts are told as statements: the scope keeps a classifier miss from losing one (decision O1)."""
        c = self.settings.classifier
        if not c.prefilter or cmd.explicit or cls["worth_extracting"]:
            return False
        if c.prefilter_scope == "all":
            return True
        from ..read.query_understanding import is_statement
        return not is_statement(text)

    def _learn_from_extraction(self, turn: Turn, cls: Optional[dict], extracted_types: list[str]) -> None:
        """The LLM's output is a silver label for the classifier: it keeps learning from real conversations."""
        if self.classifier is None:
            return
        self.classifier.add_example(turn.text, extracted_types, "extraction", turn.id)
        self.store.event(None, "classified", "multi-label classification vs extraction",
                         {"turn_id": turn.id, "predicted": (cls or {}).get("labels"),
                          "confidence": (cls or {}).get("confidence"), "extracted": sorted(set(extracted_types)),
                          "agree": sorted((cls or {}).get("labels") or []) == sorted(set(extracted_types))})
        self._new_examples += 1
        every = self.settings.classifier.retrain_every
        if every and self._new_examples >= every:
            self._new_examples = 0
            try:
                self.classifier.retrain()
            except Exception as e:  # noqa: BLE001
                log.warning("classifier retrain failed: %s", e)

    # ------------------------------------------------------------------ relationship system (Module 02 §10)
    def _relate(self, c, drafts: list[Draft], decisions, created: dict[int, str], turn: Turn) -> None:
        """Entities for every stored/reinforced memory; FACT_RELATES_TO_FACT for facts stated together;
        SHARES_ENTITY to other memories naming the same (not too generic) thing."""
        g = self.settings.graph
        if not g.enabled:
            return
        ents_of: dict[str, set[str]] = {}
        for i, d in enumerate(drafts):
            mid = created.get(i)
            if mid:
                ents = memory_entities(d.content, d.details)
                ents_of[mid] = ents
                self.store.add_entities(c, mid, ents)
        facts = [(i, created[i]) for i, d in enumerate(drafts) if i in created and d.mtype == MemType.SEMANTIC]
        for a in range(len(facts)):
            for b in range(a + 1, len(facts)):
                if facts[a][1] != facts[b][1]:
                    self.store.add_relationship(c, facts[a][1], facts[b][1], "FACT_RELATES_TO_FACT",
                                                f"stated together (turn {turn.id})")
        same_turn = set(created.values())
        for mid, ents in ents_of.items():
            if not ents:
                continue
            ph = ",".join("?" * len(ents))
            generic = {r[0] for r in c.execute(
                f"SELECT entity FROM memory_entities WHERE entity IN ({ph}) GROUP BY entity HAVING COUNT(*) > ?",
                (*ents, g.max_entity_fanout))}
            usable = sorted(ents - generic)
            if not usable:
                continue
            ph = ",".join("?" * len(usable))
            rows = c.execute(
                f"SELECT e.memory_id, GROUP_CONCAT(e.entity) FROM memory_entities e JOIN memories m ON m.id=e.memory_id "
                f"WHERE e.entity IN ({ph}) AND m.status='active' GROUP BY e.memory_id "
                f"ORDER BY m.seq_no DESC LIMIT ?", (*usable, g.max_entity_links + len(same_turn))).fetchall()
            n = 0
            for other, shared in rows:
                if other in same_turn or n >= g.max_entity_links:
                    continue
                self.store.add_relationship(c, mid, other, "SHARES_ENTITY", f"both mention {shared}")
                n += 1

    # ------------------------------------------------------------------ W5 normalise → Draft
    def _draft(self, r: ExtractedRecord, turn: Turn, explicit: bool, cls: Optional[dict] = None) -> Draft:
        mtype = MemType(r.type)
        disagree, note = cross_check(r, turn.text)
        if cls and not explicit and cls["confidence"].get(r.type, 1.0) < 0.15:
            disagree = True
            note = (note + "; " if note else "") + f"classifier gives {r.type} only {cls['confidence'][r.type]:.2f}"
        conf = r.confidence * (0.8 if disagree else 1.0)
        if explicit:
            conf = max(conf, 0.9)
        ts = _ts(turn)
        details: dict = {}
        vec_text = r.content
        if mtype == MemType.EPISODIC:
            occurred = resolve_time(r.occurred_at, ts)
            if r.occurred_at and not occurred:
                note = (note + "; " if note else "") + f"unresolved time '{r.occurred_at}'"
            details = dict(title=r.title, context=r.context, actions=r.actions, outcome=r.outcome,
                           participants=r.participants, occurred_at=occurred or ts.date().isoformat())
        elif mtype == MemType.SEMANTIC:
            raw_key = r.fact_key or basic_key(" ".join(r.content.split()[:6]))
            details = dict(fact_key=self.keys.canonical(raw_key, self.store.fact_keys()),
                           value=r.value or r.content, valid_from=iso(ts), subject=(r.subject or "user").strip())
        else:
            kind = r.procedural_kind or ("instruction" if explicit or r.evidence_type is None else "skill")
            details = dict(trigger=(r.trigger or "always").strip(), instruction=(r.instruction or r.content).strip(),
                           scope=r.scope or "global", kind=kind)
            if kind == "skill":
                details.update(skill_name=r.skill_name or (r.trigger or "problem solving"),
                               evidence_type=r.evidence_type or "stated",
                               last_practiced=iso(ts) if r.evidence_type == "demonstrated" else None)
            vec_text = details["trigger"]
        salience = 0.8 if explicit else (0.6 if mtype == MemType.EPISODIC and r.outcome else 0.5)
        details["salience"] = salience
        durability = "durable" if explicit else (r.durability or ("temporary" if looks_temporary(turn.text) else "durable"))
        importance = r.importance if r.importance is not None else salience
        if explicit:
            importance = max(importance, 0.8)
        details["importance"] = round(importance, 3)
        details["durability"] = durability
        if not r.cues:                                   # every memory gets question-shaped keys
            r.cues = template_cues(mtype.value, r.content, details)
        return Draft(
            mtype=mtype, content=r.content.strip(), confidence=round(conf, 3),
            vector=self.embedder.embed_query(vec_text),
            idem_key=idempotency_key(turn.session_id, [turn.id or 0], mtype.value, r.content),
            explicit=explicit, sensitive=r.sensitive or looks_secret(r.content),
            needs_review=disagree, review_note=note, cues=r.cues, details=details,
            modality=(r.modality or "asserted") if mtype == MemType.SEMANTIC else None,
            derived_from_index=r.derived_from_index,
            update=mtype == MemType.PROCEDURAL and bool(UPDATE_RE.search(turn.text)),
        )

    # ------------------------------------------------------------------ W3–W11
    def write_turn(self, turn: Turn, context: list[Turn], mode: str = "async",
                   command: Optional[Command] = None) -> WriteReceipt:
        cmd = command or detect_command(turn.text)
        receipt = WriteReceipt(turn_id=turn.id, explicit=cmd.explicit)
        cls = self.classify(turn)
        if cls and self._prefilter_skips(turn.text, cmd, cls):
            self.store.event(None, "extraction_skipped", "classifier: nothing memorable",
                             {"turn_id": turn.id, "confidence": cls["confidence"],
                              "scope": self.settings.classifier.prefilter_scope})
            self.store.save_receipt(turn.id, [])
            return receipt
        try:
            extracted = self.extractor.extract(turn, context, cmd.explicit, cls and cls["confidence"])
        except Exception as e:  # noqa: BLE001 — raw turn is already stored; never drop silently
            log.error("extraction failed for turn %s: %s", turn.id, e)
            receipt.error = f"extraction failed: {e}"
            self.store.save_receipt(turn.id, [{"error": receipt.error}])
            return receipt
        self._learn_from_extraction(turn, cls, [r.type for r in extracted.records])

        drafts = [self._draft(r, turn, cmd.explicit, cls) for r in extracted.records]
        decisions = [self.policy.decide(d) for d in drafts]
        verdicts = [self.gate.decide(d, g, turn.session_id, turn.id) for d, g in zip(drafts, decisions)]
        created: dict[int, str] = {}
        new_ids: list[tuple[int, str, int]] = []      # (draft idx, memory id, seq)
        working_notes: list[str] = []

        def gate_event(c, mid, d, g, v):
            self.store.log_event(c, mid, "gate_decision", v.explanation,
                                 {**v.as_dict(), "type": d.mtype.value, "relation": g.relation.value,
                                  "content": d.content[:200], "turn_id": turn.id, "explicit": d.explicit})

        with self.store.tx() as c:
            for i, (d, g, v) in enumerate(zip(drafts, decisions, verdicts)):
                if not v.writes_long_term:
                    state = "working-only" if v.action == "working" else "skipped"
                    receipt.items.append(ReceiptItem(memory_id=None, type=d.mtype, state=state,
                                                     content=d.content, note=v.explanation, gate=v.as_dict()))
                    gate_event(c, None, d, g, v)
                    if v.action == "working":
                        working_notes.append(d.content)
                    continue
                if g.relation == Relation.REINFORCE and g.target_id:
                    self.store.reinforce(c, g.target_id, d.content, turn.id,
                                         self.settings.retention.stability_growth)
                    if d.details.get("kind") == "skill":       # more evidence of the user's method
                        self.store.add_skill_evidence(c, g.target_id, d.details.get("evidence_type"), iso(_ts(turn)))
                    created[i] = g.target_id
                    seq = c.execute("SELECT seq_no FROM memories WHERE id=?", (g.target_id,)).fetchone()[0]
                    receipt.items.append(ReceiptItem(memory_id=g.target_id, seq_no=seq, type=d.mtype,
                                                     state="reinforced", content=d.content, note=g.reason,
                                                     gate=v.as_dict()))
                    gate_event(c, g.target_id, d, g, v)
                    continue
                if g.relation == Relation.SUPERSEDE and d.mtype == MemType.PROCEDURAL and g.target_id:
                    old_v = c.execute("SELECT version FROM procedural_details WHERE memory_id=?",
                                      (g.target_id,)).fetchone()
                    d.details["version"] = (old_v[0] if old_v else 1) + 1
                mid, seq = self.store.insert_memory(
                    c, mtype=d.mtype, content=d.content, confidence=d.confidence,
                    salience=d.details.pop("salience", 0.5), modality=d.modality, observed_at=iso(_ts(turn)),
                    session_id=turn.session_id, source_turn_ids=[turn.id] if turn.id else [],
                    idem_key=d.idem_key, details=d.details, cues=d.cues,
                    needs_review=d.needs_review or g.needs_review, sensitive=d.sensitive,
                    explicit=d.explicit, prompt_version=PROMPT_VERSION,
                    summary=(d.review_note or None),
                    importance=d.details.pop("importance", None),
                    durability=(dur := d.details.pop("durability", "durable")),
                    stability_days=self.settings.retention.stability_for(d.mtype.value, dur))
                created[i] = mid
                new_ids.append((i, mid, seq))
                if v.action == "consolidate":
                    c.execute("UPDATE memories SET consolidation_candidate=1 WHERE id=?", (mid,))
                gate_event(c, mid, d, g, v)
                note = g.reason if g.relation != Relation.NEW else v.explanation
                if g.relation == Relation.SUPERSEDE:
                    for t in g.targets:
                        self.store.supersede(c, t, mid)
                elif g.relation == Relation.RELATED:
                    for t in g.targets:
                        self.store.add_link(c, mid, t, "related")
                elif g.relation == Relation.CONFLICT:
                    for t in g.targets:
                        self.store.add_link(c, mid, t, "contradicts")
                receipt.items.append(ReceiptItem(memory_id=mid, seq_no=seq, type=d.mtype, state="stored+pending",
                                                 content=d.content, note=note,
                                                 needs_review=d.needs_review or g.needs_review, gate=v.as_dict()))
            for i, d in enumerate(drafts):
                src, dst = created.get(i), created.get(d.derived_from_index) if d.derived_from_index is not None else None
                if src and dst and src != dst:
                    if d.details.get("kind") == "skill" and decisions[i].relation == Relation.REINFORCE:
                        # a known approach used again in this experience
                        self.store.add_relationship(c, src, dst, "SKILL_USED_IN_EXPERIENCE", f"turn {turn.id}")
                        self.store.add_link(c, src, dst, "related")
                    else:
                        self.store.add_link(c, src, dst, "derived_from")   # → EXPERIENCE_SUPPORTS_FACT / _DEMONSTRATES_SKILL
            self._relate(c, drafts, decisions, created, turn)

        if working_notes and self.on_working_note:
            for text in working_notes:
                try:
                    self.on_working_note(turn.session_id, text, turn.id)
                except Exception as e:  # noqa: BLE001
                    log.warning("could not keep note in working memory: %s", e)

        # W10 — index (sync for explicit commands, background otherwise)
        if mode == "sync":
            self.worker.drain()
        else:
            self.worker.wake()
        for item in receipt.items:
            if item.state == "stored+pending" and item.memory_id:
                st = self.store.index_state(item.memory_id)
                item.state = {"indexed": "stored+indexed", "failed": "stored+failed"}.get(st, "stored+pending")
        self.store.save_receipt(turn.id, [i.model_dump(mode="json") for i in receipt.items])
        return receipt
