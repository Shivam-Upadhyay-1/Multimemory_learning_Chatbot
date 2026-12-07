"""Stage A attention (PRD §III.5): heuristic scoring + MMR / set coverage + calibrated abstention.

score = w1·relevance + w2·type_prior(intent) + w3·recency (episodic only) + w4·salience
        + w5·confidence − w6·max-similarity-to-already-selected

Hard filters run before this (in the retrievers); this step only ranks survivors (P2).
The learned block (Phase 4) will be a residual on top: final = heuristic + α·Δ, α=0 until it wins.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Optional

from ..read.retrievers.base import cosine
from ..read.retrievers.semantic import _head, _same_head
from ..schemas import MEMORY_SEEKING, Candidate, MemType, NotFound, QueryPlan, Scored, TypeBudget


def _age_days(iso_ts: Optional[str]) -> float:
    if not iso_ts:
        return 365.0
    try:
        t = datetime.fromisoformat(iso_ts)
    except ValueError:
        return 365.0
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return max(0.0, (datetime.now(timezone.utc) - t).total_seconds() / 86400)


def est_tokens(c: Candidate) -> int:
    extra = sum(len(str(v)) for k, v in c.details.items() if k in ("title", "context", "outcome", "value"))
    return 12 + (len(c.content) + extra) // 4


class HeuristicAttention:
    version = "heuristic-v1"

    def __init__(self, settings):
        self.w = settings.read.attention

    def score(self, plan: QueryPlan, c: Candidate, budgets: dict[MemType, TypeBudget]) -> Scored:
        w = self.w
        prior = budgets.get(c.type, TypeBudget()).weight
        recency = math.exp(-_age_days(c.details.get("occurred_at") or c.observed_at) / 30) if c.type == MemType.EPISODIC else 0.0
        parts = {
            "relevance": w.relevance * c.relevance,
            "type_prior": w.type_prior * prior,
            "recency": w.recency * recency,
            "salience": w.salience * c.salience,
            "confidence": w.confidence * c.confidence,
        }
        return Scored(candidate=c, score=round(sum(parts.values()), 4), parts={k: round(v, 4) for k, v in parts.items()})

    def rank(self, plan: QueryPlan, cands: list[Candidate], budgets: dict[MemType, TypeBudget]) -> list[Scored]:
        seen: dict[str, Candidate] = {}
        for c in cands:   # one entry per memory (content and cue hits already grouped; guard anyway)
            if c.memory_id not in seen or c.relevance > seen[c.memory_id].relevance:
                seen[c.memory_id] = c
        return sorted((self.score(plan, c, budgets) for c in seen.values()), key=lambda s: -s.score)

    def select(self, plan: QueryPlan, scored: list[Scored], budgets: dict[MemType, TypeBudget]
               ) -> tuple[list[Scored], list[NotFound]]:
        w = self.w
        selected: list[Scored] = []
        used_tokens = {t: 0 for t in budgets}
        used_k = {t: 0 for t in budgets}
        enumeration = plan.expects_multiple
        # Focus: a single-subject question with a strong hit ("what is my favourite colour?") gets only the
        # memories that are about that subject — weak, unrelated facts are noise the answer must not lean on.
        focused = not enumeration and not plan.subqueries and len(plan.fact_key_hints) <= 1
        top = max((s.candidate.relevance for s in scored
                   if s.candidate.type in (MemType.SEMANTIC, MemType.EPISODIC) and s.candidate.type in budgets), default=0.0)
        focus_floor = top - w.focus_margin if focused and top >= w.focus_top else -1.0
        for s in scored:
            c = s.candidate
            b = budgets.get(c.type)
            if b is None:
                s.drop_reason = "type not routed"
                continue
            floor = c.exact_key or "global" in c.hit_kinds
            if c.relevance < b.threshold and not floor:
                s.drop_reason = f"relevance {c.relevance:.2f} < τ {b.threshold:.2f}"
                continue
            # graph-expanded memories were pulled in by a strong hit (its evidence) → not off-topic
            if c.type != MemType.PROCEDURAL and c.relevance < focus_floor and not floor and "graph" not in c.hit_kinds:
                s.drop_reason = f"off-topic (relevance {c.relevance:.2f} ≪ best {top:.2f})"
                continue
            # MMR redundancy — skipped in enumeration mode, where coverage matters more than diversity
            red = max((cosine(c.vector, o.candidate.vector) for o in selected if o.candidate.type == c.type), default=0.0)
            if not enumeration and red >= w.mmr_dup_threshold:
                s.drop_reason = f"redundant (sim {red:.2f})"
                continue
            s.score = round(s.score - w.redundancy * red * (0 if enumeration else 1), 4)
            s.parts["redundancy"] = round(-w.redundancy * red, 4)
            # modality guard: a considering/uncertain fact never answers when a firm one with the same key exists
            if c.type == MemType.SEMANTIC and c.details.get("modality") in ("considering", "uncertain"):
                if any(o.candidate.details.get("fact_key") == c.details.get("fact_key")
                       and o.candidate.details.get("modality") in ("asserted", "decided") for o in selected):
                    c.details["shadowed_by_firm"] = True
            tok = est_tokens(c)
            if used_k[c.type] >= b.k:
                s.drop_reason = f"k={b.k} reached"
                continue
            if used_tokens[c.type] + tok > max(b.tokens, 120) and not floor:
                s.drop_reason = "token budget"
                continue
            used_k[c.type] += 1
            used_tokens[c.type] += tok
            s.selected = True
            selected.append(s)

        # R7 — abstention: explicit NOT_FOUND for the primary type and for each unanswered fact key
        not_found: list[NotFound] = []
        if plan.intent not in MEMORY_SEEKING:
            return selected, not_found
        primary = plan.target_types[0] if plan.target_types else None
        if primary and primary in budgets and not any(s.candidate.type == primary for s in selected):
            best = max((s.candidate.relevance for s in scored if s.candidate.type == primary), default=0.0)
            if not (primary == MemType.SEMANTIC and plan.fact_key_hints):
                not_found.append(NotFound(type=primary, what=plan.query, best_score=round(best, 3),
                                          threshold=budgets[primary].threshold))
        if plan.fact_key_hints and MemType.SEMANTIC in budgets:
            sem = [s.candidate for s in selected if s.candidate.type == MemType.SEMANTIC]
            for key in plan.fact_key_hints:
                words = key.replace("_", " ")
                toks = set(key.split("_"))
                hit = any(c.exact_key or c.details.get("fact_key") == key or words in c.content.lower()
                          or words in (c.details.get("fact_key") or "").replace("_", " ")
                          or (c.details.get("key_match") == "paraphrase" and len(plan.fact_key_hints) == 1)
                          or (toks & set((c.details.get("fact_key") or "").split("_"))
                              and _same_head(_head(key), _head(c.details.get("fact_key") or "")))
                          for c in sem)
                if not hit:
                    best = max((s.candidate.relevance for s in scored if s.candidate.type == MemType.SEMANTIC), default=0.0)
                    not_found.append(NotFound(type=MemType.SEMANTIC, what=key.replace("_", " "),
                                              best_score=round(best, 3), threshold=budgets[MemType.SEMANTIC].threshold))
        return selected, not_found
