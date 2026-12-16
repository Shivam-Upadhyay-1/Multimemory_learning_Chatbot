"""MemoryService — the single facade the runtime uses (TRD §IV.9).

    retrieve_context(query, session_id, history, receipt) -> ContextBundle     (read path R2–R10)
    write_turn(turn, mode)                                 -> WriteReceipt      (write path W2–W11)
    apply_feedback(retrieval_id, kind, memory_id, text)                        (F1–F2)
    forget(text)                                           -> WriteReceipt      (FR-L3)
"""
from __future__ import annotations

import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from .attention.heuristic import HeuristicAttention, est_tokens
from .config import Settings, load_settings
from .embedder import build_embedder
import threading

import numpy as np
from datetime import datetime

from .lifecycle import MemoryConsolidationEngine, MemoryRetentionEngine, RetentionReport, SleepReport
from .graph.engine import MemoryRelationshipEngine
from .write.cues import template_cues
from .learning import (FastWeightMemory, LearnedRanker, RepresentationLearner, RetentionLearner,
                       features as rank_features)
from .working import WorkingMemory
from .read.composer import compose
from .read.query_understanding import QueryUnderstanding
from .read.retrievers import EpisodicRetriever, ProceduralRetriever, SemanticRetriever, WorkingRetriever
from .read.router import route
from .schemas import (TYPE_TAG, Candidate, ContextBundle, MemType, QueryPlan, ReceiptItem, Turn,
                      WriteReceipt, iso, utcnow)
from .store_sqlite import SQLiteStore
from .vector_index import COLLECTIONS, Filters, build_index
from .write.outbox_worker import OutboxWorker
from .write.writer import Writer

log = logging.getLogger(__name__)


class MemoryService:
    def __init__(self, settings: Optional[Settings] = None, *, llm=None, embedder=None, index=None,
                 store: Optional[SQLiteStore] = None, start_worker: bool = True):
        self.settings = s = settings or load_settings()
        self.store = store or SQLiteStore(s.resolve(s.paths.db))
        self.embedder = embedder or build_embedder(s, self.store)
        self.index = index or build_index(s)
        if llm is None:
            from .llm import build_llm
            llm = build_llm(s)
        self.llm = llm
        if hasattr(llm, "on_event"):      # key router: rested / rejected keys show up in the research event log
            llm.on_event = self._llm_event
        if hasattr(llm, "on_usage"):      # token usage of every call → llm_usage table (Research view, cost)
            llm.on_usage = self.store.add_llm_usage
        self.worker = OutboxWorker(self.store, self.index, self.embedder)
        self.writer = Writer(self.store, self.index, self.embedder, llm, s, self.worker)
        self.qu = QueryUnderstanding(llm, s.read.tier2_enabled, s.read.tier2_confidence)
        self.retrievers = {
            MemType.SEMANTIC: SemanticRetriever(self.store, self.index, self.embedder, s.write.fact_key_match_band,
                                                  s.read.key_clash_exempt_dense),
            MemType.EPISODIC: EpisodicRetriever(self.store, self.index, self.embedder),
            MemType.PROCEDURAL: ProceduralRetriever(self.store, self.index, self.embedder),
        }
        self.working = WorkingRetriever(self.store, s.read.working_turns)
        self.attention = HeuristicAttention(s)
        self.retention = MemoryRetentionEngine(self.store, s)
        self.wm = WorkingMemory(self.store, self.embedder, llm, s)
        self.writer.gate.relevance_fn = self.wm.relevance          # gate factor: relevance to the active thread
        self.writer.on_working_note = self.wm.add_note             # gate decision "keep in working memory"
        self.graph = MemoryRelationshipEngine(self.store, s)
        try:
            self.backfill_cues()
            self.graph.backfill_entities()
        except Exception as e:  # noqa: BLE001
            log.warning("entity backfill failed: %s", e)
        self.consolidation = MemoryConsolidationEngine(self.store, self.embedder, llm, s, self.retention, self.graph)
        self.ranker = LearnedRanker(self.store, s)
        if s.ranker.enabled:     # replay → slow learning: retrain the ranker during sleep
            self.consolidation.learners["retrieval_ranker"] = self.ranker.train
        self.fw: Optional[FastWeightMemory] = None
        if s.fast_weights.enabled:      # fast learning (TAS §6.2); disabled = the "without fast learning" ablation
            try:
                dim = int(len(self.embedder.embed_query("dimension probe")))
                self.fw = FastWeightMemory(dim, s, self.store)
                self.consolidation.learners["fast_weights"] = self.fw.sleep
                self.writer.gate.familiarity_fn = self._familiarity
            except Exception as e:  # noqa: BLE001
                log.warning("fast weights unavailable: %s", e)
        self.repr = RepresentationLearner(self.store, self.embedder, s, self.fw)
        self.retention_model = RetentionLearner(self.store, s, self.retention)
        self.retention.utility_model = self.retention_model         # used only once it has won on held-out time
        if s.retention_learning.enabled:
            self.consolidation.learners["retention_model"] = self.retention_model.train
        if s.representation.enabled:
            # slow representation learning distils the fast associations, so it must run BEFORE the fast-weight
            # sleep step decays them: rebuild the learner order with fast_weights last.
            ls = self.consolidation.learners
            fw_sleep = ls.pop("fast_weights", None)
            ls["representation"] = self.repr.train
            if fw_sleep is not None:
                ls["fast_weights"] = fw_sleep
        if self.writer.classifier is not None:   # replay fine-tunes the learned components
            self.consolidation.learners["memory_classifier"] = self._retrain_classifier_if_new
        self._bg = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mem-write")  # single writer
        self._sleeping = threading.Lock()
        self._stop = threading.Event()
        self.worker.drain()            # crash recovery: replay pending outbox rows (NFR6)
        if start_worker:
            self.worker.start()
            if s.consolidation.enabled and s.consolidation.auto:
                threading.Thread(target=self._sleep_scheduler, name="mem-sleep", daemon=True).start()

    # ------------------------------------------------------------------ read path
    def plan(self, query: str, force_tier2: bool = False) -> QueryPlan:
        return self.qu.understand(query, force_tier2=force_tier2)

    def _gather(self, plan: QueryPlan, budgets) -> tuple[list[Candidate], bool]:
        cands: list[Candidate] = []
        degraded = False
        for t, b in budgets.items():
            try:
                cands += self.retrievers[t].retrieve(plan, b)
            except Exception as e:  # noqa: BLE001 — vector DB down → FTS-only (graceful degradation)
                log.warning("%s retriever failed (%s); falling back to lexical", t.value, e)
                degraded = True
                r = self.retrievers[t]
                lex = r.lexical(plan, b.k)
                cands += r.hydrate(list(lex), {}, lex, lex, plan=plan)
        return cands, degraded

    def retrieve_context(self, query: str, session_id: str = "default", history: Optional[list[Turn]] = None,
                         receipt: Optional[WriteReceipt] = None, plan: Optional[QueryPlan] = None,
                         trace_id: Optional[str] = None, _tm: Optional[dict] = None) -> ContextBundle:
        """trace_id: id for this retrieval (the chat message's trace; new uuid if None). Stage times in ms are
        returned in `bundle.timings` (query_understanding, embed, gather, signals, attention, compose)."""
        tm = _tm if _tm is not None else {}
        clock = time.perf_counter()

        def lap(stage: str) -> None:
            nonlocal clock
            now = time.perf_counter()
            tm[stage] = round(tm.get(stage, 0) + (now - clock) * 1000, 1)
            clock = now

        plan = plan or self.plan(query)
        lap("query_understanding")
        budgets = route(plan, self.settings)
        fw_trace: dict = {}
        qvec = self.embedder.embed_query(query) if (self.fw is not None or self.repr.active) else None
        if self.fw is not None:
            fw_trace["routing"] = self._fw_route(qvec, budgets)
        lap("embed")
        cands, degraded = self._gather(plan, budgets)
        lap("gather")
        graph_trace: dict = {}
        try:   # relationship + entity signals (Module 02 §8.1 signals 3–4)
            cands, graph_trace = self.graph.augment(plan, cands, {t: self.retrievers[t] for t in budgets},
                                                    {t: b.threshold for t, b in budgets.items()})
        except Exception as e:  # noqa: BLE001 — graph is an enhancement; never break retrieval
            log.warning("graph augmentation failed: %s", e)
        if self.fw is not None:
            fw_trace["boosted"] = self._fw_boost(qvec, cands)
            graph_trace = {**graph_trace, "fast_weights": fw_trace}
        rep = self.repr.adjust(qvec, cands)                     # learned query adapter (slow representation)
        if rep:
            graph_trace = {**graph_trace, "representation": {"version": self.repr.version, "beta": self.repr.beta,
                                                              "adjusted": rep}}
        feats ={c.memory_id: rank_features(c, budgets) for c in cands}     # logged: training data for the ranker
        learned = self.ranker.adjust(feats, cands)
        if learned:
            graph_trace = {**graph_trace, "learned_ranker": {"version": self.ranker.version,
                                                              "alpha": self.ranker.alpha, "adjusted": learned}}
        lap("signals")
        scored = self.attention.rank(plan, cands, budgets)
        selected, not_found = self.attention.select(plan, scored, budgets)
        lap("attention")
        # tier-2 retry: retrieval came back empty for a memory question → let the LLM rewrite the query
        if (not selected or not_found) and plan.tier == 1 and plan.intent not in ("smalltalk", "remember_command") \
                and self.settings.read.tier2_enabled and self.llm is not None:
            plan2 = self.qu.tier2(plan)
            lap("query_understanding")
            if plan2.tier == 2 and (plan2.rewrites or plan2.intent != plan.intent):
                return self.retrieve_context(query, session_id, history, receipt, plan2, trace_id=trace_id, _tm=tm)
        text = compose(plan, selected, not_found, receipt, degraded)
        trace_id = trace_id or str(uuid.uuid4())
        sel_ids = [s.candidate.memory_id for s in selected]
        self.store.touch(sel_ids, trace_id)
        self.store.log_retrieval({
            "id": trace_id, "ts": iso(utcnow()), "session_id": session_id, "query": query,
            "plan": plan.model_dump(mode="json"),
            "router": {**{t.value: b.model_dump() for t, b in budgets.items()}, "graph": graph_trace},
            "candidates": [{"id": s.candidate.memory_id, "tag": f"{TYPE_TAG[s.candidate.type]}:{s.candidate.seq_no}",
                            "type": s.candidate.type.value, "relevance": s.candidate.relevance,
                            "dense": s.candidate.dense, "lexical": s.candidate.lexical,
                            "hits": s.candidate.hit_kinds, "score": s.score, "parts": s.parts,
                            "selected": s.selected, "drop": s.drop_reason,
                            "feat": feats.get(s.candidate.memory_id)} for s in scored],
            "selected": sel_ids,
            "not_found": [n.model_dump(mode="json") for n in not_found],
            "context_text": text,
            "context_tokens": sum(est_tokens(s.candidate) for s in selected),
        })
        lap("compose")
        return ContextBundle(
            text=text, trace_id=trace_id, plan=plan, degraded=degraded, not_found=not_found, timings=dict(tm),
            selected=[{"memory_id": s.candidate.memory_id, "tag": f"{TYPE_TAG[s.candidate.type]}:{s.candidate.seq_no}",
                       "type": s.candidate.type.value, "score": s.score, "content": s.candidate.content}
                      for s in selected])

    # ------------------------------------------------------------------ write path
    def add_turn(self, turn: Turn) -> Turn:
        return self.store.add_turn(turn)

    def write_turn(self, turn: Turn, mode: str = "async", context: Optional[list[Turn]] = None) -> WriteReceipt:
        ctx = context if context is not None else self.working.retrieve(turn.session_id, exclude_turn_id=turn.id)
        return self.writer.write_turn(turn, ctx, mode=mode)

    def write_turn_traced(self, turn: Turn, context: Optional[list[Turn]] = None, mode: str = "async",
                          trace_id: Optional[str] = None) -> WriteReceipt:
        """write_turn with its LLM calls tagged by the message's trace id and its duration stored as the
        message's write latency (message_timings.write_ms)."""
        from .llm import llm_trace
        t0 = time.perf_counter()
        try:
            with llm_trace(self.llm, trace_id):
                return self.write_turn(turn, mode=mode, context=context)
        finally:
            if trace_id:
                try:
                    self.store.set_write_ms(trace_id, round((time.perf_counter() - t0) * 1000))
                except Exception as e:  # noqa: BLE001 — timing must never break a write
                    log.warning("could not store write latency: %s", e)

    def write_turn_background(self, turn: Turn, context: Optional[list[Turn]] = None, trace_id: Optional[str] = None):
        return self._bg.submit(self.write_turn_traced, turn, context, "async", trace_id)

    def maintain_working_memory_background(self, session_id: str, trace_id: Optional[str] = None):
        """Checkpoints / container summaries after the reply, on the single background writer."""
        from .llm import llm_trace

        def _run():
            try:
                with llm_trace(self.llm, trace_id):
                    return self.wm.maintain(session_id)
            except Exception as e:  # noqa: BLE001 — never break the chat for a summary
                log.warning("working-memory maintenance failed: %s", e)
        return self._bg.submit(_run)

    def forget(self, text: str, session_id: str = "default") -> WriteReceipt:
        """Forget the best-matching memory (only if it clears a high bar), across every store, then verify."""
        plan = self.qu.tier1(text)
        plan.target_types = [MemType.SEMANTIC, MemType.EPISODIC, MemType.PROCEDURAL]
        budgets = route(plan.model_copy(update={"intent": "fact_lookup"}), self.settings)
        cands, _ = self._gather(plan, budgets)
        cands.sort(key=lambda c: -c.relevance)
        receipt = WriteReceipt(explicit=True)
        if not cands or cands[0].relevance < 0.5:
            receipt.error = "no stored memory matched closely enough to forget"
            return receipt
        c = cands[0]
        self.store.forget(c.memory_id)
        self.worker.drain()
        left = self.index.count(COLLECTIONS[c.type.value], Filters(must={"memory_id": c.memory_id}))
        fts_left = self.store.q("SELECT COUNT(*) FROM memories_fts WHERE memory_id=?", (c.memory_id,))[0][0]
        state = "forgotten" if left == 0 and fts_left == 0 else "stored+failed"
        receipt.items.append(ReceiptItem(memory_id=c.memory_id, seq_no=c.seq_no, type=c.type, state=state,
                                         content=c.content, note="verified absent from vectors and FTS" if state == "forgotten" else "forget verification failed"))
        return receipt

    # ------------------------------------------------------------------ feedback
    def apply_feedback(self, retrieval_id: Optional[str], kind: str, memory_id: Optional[str] = None,
                       text: Optional[str] = None) -> None:
        self.store.add_feedback(retrieval_id, memory_id, kind, text)
        if kind == "up" and memory_id:          # a confirmed memory is reinforced: slower decay (retention)
            with self.store.tx() as c:
                self.store.reinforce(c, memory_id, "confirmed by the user (feedback)", None,
                                     self.settings.retention.stability_growth)
        if self.fw is not None and memory_id and retrieval_id and kind in ("up", "down", "wrong", "irrelevant"):
            q = self.store.q("SELECT query FROM retrieval_log WHERE id=?", (retrieval_id,))
            if q:
                self.learn_from_use(q[0][0], [memory_id], sign=1.0 if kind == "up" else -1.0,
                                    source=f"feedback:{kind}", strength=self.settings.fast_weights.feedback_strength)

    # ------------------------------------------------------------------ fast learning (TAS §6.2)
    def learn_from_use(self, query: str, memory_ids: list[str], sign: float = 1.0, source: str = "cited",
                       strength: float = 1.0) -> list[float]:
        """Hebbian step: this query ↔ the memories that helped (or, sign<0, misled) the answer."""
        if self.fw is None or not memory_ids:
            return []
        mems = self.store.get_memories(memory_ids)
        ids = [m for m in memory_ids if m in mems]
        if not ids:
            return []
        k = self.embedder.embed_query(query)
        vals = self.embedder.embed_docs([mems[m]["content"] for m in ids])
        return [self.fw.update(k, v, sign=sign, memory_id=m, mtype=mems[m]["type"], source=source, strength=strength)
                for m, v in zip(ids, vals)]

    def _fw_route(self, qvec, budgets) -> dict:
        aff = self.fw.type_affinity(qvec)
        beta, before = self.settings.fast_weights.router_beta, {t.value: b.weight for t, b in budgets.items()}
        live = {t: b for t, b in budgets.items() if b.weight > 0}
        total = sum(b.weight for b in live.values())
        if not live or max(abs(aff.get(t.value, 0.0)) for t in live) < 1e-6:
            return {}
        for t, b in live.items():
            b.weight = max(0.0, b.weight * (1 + beta * max(-1.0, min(1.0, aff.get(t.value, 0.0)))))
        new_total = sum(b.weight for b in live.values()) or 1.0
        for t, b in live.items():
            b.weight = round(b.weight * total / new_total, 4)
            b.tokens = int(b.weight * self.settings.read.token_budget)
        return {"affinity": {k: round(v, 3) for k, v in aff.items()}, "before": before,
                "after": {t.value: b.weight for t, b in budgets.items()}}

    def _fw_boost(self, qvec, cands) -> list:
        c = self.settings.fast_weights
        scores = self.fw.associate(qvec, {x.memory_id: x.vector for x in cands})
        out = []
        for x in cands:
            s = scores.get(x.memory_id, 0.0)
            if s > c.min_assoc:
                bonus = c.alpha * (s - c.min_assoc)
                x.relevance = round(min(1.0, x.relevance + bonus), 4)
                if "fast_weight" not in x.hit_kinds:
                    x.hit_kinds.append("fast_weight")
                out.append({"id": x.memory_id, "association": round(s, 3), "bonus": round(bonus, 3)})
        return out

    def _familiarity(self, turn_id: Optional[int], vec) -> float:
        if turn_id is None:
            return 0.0
        r = self.store.q("SELECT vector FROM wm_turn_vectors WHERE turn_id=?", (turn_id,))
        if r:
            key = np.frombuffer(r[0][0], dtype=np.float32)
        else:
            t = self.store.q("SELECT text FROM turns WHERE id=?", (turn_id,))
            if not t:
                return 0.0
            key = self.embedder.embed_query(t[0][0])
        return self.fw.familiarity(key, vec)

    def backfill_cues(self) -> int:
        """Memories without any cue get template questions (re-indexed by the outbox worker)."""
        ids = [r[0] for r in self.store.q("SELECT id FROM memories WHERE status IN ('active','superseded') "
                                          "AND id NOT IN (SELECT DISTINCT memory_id FROM cues)")]
        n = 0
        for mid, m in self.store.get_memories(ids).items():
            d = dict(m.get("details", {}))
            d.setdefault("trigger", d.get("trigger_text"))
            n += self.store.add_cues(mid, template_cues(m["type"], m["content"], d))
        return n

    # ------------------------------------------------------------------ lifecycle
    def run_retention(self, dry_run: bool = False) -> RetentionReport:
        """Decay / reinforcement / archive pass (later scheduled by the sleep cycle)."""
        rep = self.retention.run(dry_run=dry_run)
        if not dry_run:
            self.worker.drain()        # archived rows → vector payload status refreshed
        return rep

    def sleep(self, now: Optional[datetime] = None) -> Optional[SleepReport]:
        """Offline consolidation cycle ("sleep"). Runs on the single background writer so it never races a write."""
        if not self._sleeping.acquire(blocking=False):
            return None                                   # already sleeping
        try:
            rep = self._bg.submit(self.consolidation.run, now).result()
            self.worker.drain()
            return rep
        finally:
            self._sleeping.release()

    def sleep_due(self, now: Optional[datetime] = None) -> tuple[bool, str]:
        """Idle long enough, not slept recently, and something new to consolidate."""
        c = self.settings.consolidation
        now = now or utcnow()
        last_turn = self.store.q("SELECT MAX(ts) FROM turns")[0][0]
        if last_turn:
            t = datetime.fromisoformat(last_turn)
            t = t if t.tzinfo else t.astimezone()
            if (now - t).total_seconds() < c.idle_minutes * 60:
                return False, "user active"
        last = self.store.q("SELECT MAX(ts) FROM memory_events WHERE event_type='sleep_cycle'")[0][0]
        if last and (now - datetime.fromisoformat(last)).total_seconds() < c.min_interval_hours * 3600:
            return False, "slept recently"
        new = self.store.q("SELECT COUNT(*) FROM memories WHERE created_at > ?", (last or "",))[0][0]
        if new < c.min_new_memories:
            return False, f"only {new} new memories"
        return True, "idle with new memories"

    def _sleep_scheduler(self) -> None:
        while not self._stop.wait(self.settings.consolidation.check_seconds):
            try:
                due, _ = self.sleep_due()
                if due:
                    self.sleep()
            except Exception as e:  # noqa: BLE001 — never let the scheduler die
                log.warning("sleep cycle failed: %s", e)

    def _retrain_classifier_if_new(self) -> dict:
        clf = self.writer.classifier
        n = self.store.q("SELECT COUNT(*) FROM classifier_examples")[0][0]
        seen = (clf.meta.get("examples") or {}) if clf.meta else {}
        if n <= sum(v for k, v in seen.items() if k != "seed"):
            return {"retrained": False, "examples": n}
        return {"retrained": True, **clf.retrain()}

    def llm_usage(self, hours: Optional[float] = 24.0) -> dict:
        """Token usage from the llm_usage table: last `hours` (None = all time), with the budget left per model
        when `llm.token_limits` gives a per-day limit (limit × number of keys, assuming one account per key)."""
        from datetime import timedelta
        since = iso(utcnow() - timedelta(hours=hours)) if hours else None
        out = self.store.llm_usage_summary(since)
        n_keys = len(getattr(self.llm, "pool", []) or [])
        for model, row in out["by_model"].items():
            lim = (self.settings.llm.token_limits.get(model) or {}).get("per_day")
            if lim and n_keys and hours == 24.0:
                cap = lim * n_keys
                row["capacity"] = cap
                row["left"] = max(0, cap - row["total_tokens"])
        out["window_hours"] = hours
        return out

    def _llm_event(self, kind: str, meta: dict) -> None:
        what = ", ".join(meta.get("keys") or [meta.get("key", "?")])
        reason = f"{what}: {meta.get('reason')}" + (f" for {meta['model']}" if meta.get("model") else "")
        self.store.event(None, kind, reason, meta)

    def events(self, memory_id: Optional[str] = None, event_type: Optional[str] = None, limit: int = 200):
        return self.store.events(memory_id, event_type, limit)

    # ------------------------------------------------------------------ health
    def health(self) -> dict:
        h = self.store.counts()
        h["vectors"] = {}
        for t, col in COLLECTIONS.items():
            try:
                h["vectors"][t] = self.index.count(col)
            except Exception as e:  # noqa: BLE001
                h["vectors"][t] = f"error: {e}"
        return h

    def close(self) -> None:
        self._stop.set()
        if self.fw is not None:
            self.fw.save("close")
        self._bg.shutdown(wait=True)
        self.worker.stop()
        self.worker.drain()
        if hasattr(self.index, "close"):
            self.index.close()
        self.store.close()
