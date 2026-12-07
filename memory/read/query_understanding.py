"""R2 — query understanding. Tier 1: regex heuristics (fast, every query). Tier 2: Grok returns a
validated JSON plan, only when tier 1 is unsure (or retrieval came back empty)."""
from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta
from typing import Optional

from ..schemas import LLMQueryPlan, MemType, QueryPlan, now_local
from ..write.normalizer import basic_key
from ..write.rules_check import detect_command

log = logging.getLogger(__name__)

_ENUM = re.compile(r"\b(both|all (?:the |of the )?|list|every|each|how many|which (?:events|tests|things)|"
                   r"what (?:are|were) the|(?:events|tests|things) (?:we|i)|everything)\b", re.I)
_TEMPORAL = re.compile(r"\b(first|last|before|after|latest|most recent|earliest|in order|sequence|next|then)\b", re.I)
_HISTORY = re.compile(r"\b(used to|previously|old(?:er)? (?:value|one)|history|changed|what was my|did i use to|"
                      r"before (?:that|it changed))\b", re.I)
_EVENT = re.compile(r"\b(what did (?:we|i)|remember when|did we|have we|happened|tested|test(?:s)? we|event|"
                    r"yesterday|last (?:time|week|night)|earlier today|when did|we tried|we did|recall)\b", re.I)
_PROC = re.compile(r"\b(your instructions|how should you|what rules|how do you (?:answer|reply)|"
                   r"what did i tell you to)\b", re.I)
_SMALL = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|ok(?:ay)?|cool|great|bye|good (?:morning|night|evening))\b[\s!.]*$", re.I)
_FACT = re.compile(r"\b(what(?:'s| is| are) my|who am i|do you know (?:my|what|where)|what do i (?:like|prefer|do)|"
                   r"where do i|my [a-z]+(?: [a-z]+)?\??)\b", re.I)
_PERSONAL = re.compile(r"\b(i|i'm|i've|i'd|me|my|mine|myself|we|our|us|you remember|do you know|did you|have you)\b", re.I)
_MY = re.compile(r"\bmy ((?:favou?rite |preferred |current |first |last )?[a-z]+)\b", re.I)
_STOP_KEYS = {"name": "name"}


_ASKING = re.compile(
    r"^\s*(?:(?:so|and|but|ok(?:ay)?|hey|please)[, ]+)*(what|who|whom|whose|where|when|why|how|which|do|does|did|is|are|was|were|"
    r"am|can|could|would|will|should|shall|may|have|has|had|tell|remind|recall|list|show|give|describe|summari[sz]e|"
    r"name|explain|find|search|any|anything)\b", re.I)


def is_statement(q: str) -> bool:
    """The user is telling, not asking: no '?' and not opening like a question or request."""
    return "?" not in q and not _ASKING.match(q)


_SPLIT = re.compile(r"\s*(?:,|;|\?|\band also\b|\bas well as\b|\band\b)\s*", re.I)
_ASKS_ABOUT = re.compile(r"\b(my|i|me|we|our|where|what|when|who|which|how|whom|whose)\b", re.I)


def decompose(q: str) -> list[str]:
    """Multi-part question → sub-questions, each retrieved on its own (a whole-sentence embedding of a bundled
    question matches none of its parts well). Splits only when every part asks about something."""
    parts = [p.strip(" .!") for p in _SPLIT.split(q) if p and p.strip(" .!")]
    parts = [p for p in parts if len(p.split()) >= 2 or _ASKS_ABOUT.search(p)]
    if len(parts) < 2 or not all(_ASKS_ABOUT.search(p) for p in parts):
        return []
    return parts[:5]


def _key_hints(q: str) -> list[str]:
    hints = []
    for m in _MY.finditer(q):
        hints.append(basic_key(m.group(1)))
    if re.search(r"\bwho am i\b|\bmy name\b", q, re.I):
        hints.append("name")
    return list(dict.fromkeys(h for h in hints if h not in ("self",)))


def _time_range(q: str, now: datetime) -> Optional[tuple[Optional[str], Optional[str]]]:
    day = lambda d: d.date().isoformat()  # noqa: E731
    ql = q.lower()
    if "yesterday" in ql:
        d = day(now - timedelta(days=1))
        return d, d + "T23:59:59"
    if re.search(r"\b(today|this morning|earlier today)\b", ql):
        return day(now), None
    if "last week" in ql or "this week" in ql:
        return day(now - timedelta(days=7)), None
    return None


class QueryUnderstanding:
    def __init__(self, llm=None, tier2_enabled: bool = True, tier2_confidence: float = 0.5):
        self.llm, self.tier2_enabled, self.tier2_conf = llm, tier2_enabled, tier2_confidence

    def tier1(self, q: str, now: Optional[datetime] = None) -> QueryPlan:
        now = now or now_local()
        cmd = detect_command(q)
        p = QueryPlan(query=q, fact_key_hints=_key_hints(q), time_range=_time_range(q, now),
                      wants_history=bool(_HISTORY.search(q)), subqueries=decompose(q))
        E, S, P = MemType.EPISODIC, MemType.SEMANTIC, MemType.PROCEDURAL
        if cmd.kind in ("remember", "instruction", "forget"):
            p.intent, p.target_types, p.confidence = "remember_command", [S, E], 0.9
        elif cmd.kind == "correction":
            p.intent, p.target_types, p.confidence = "correction", [S, E], 0.8
        elif _SMALL.match(q):
            p.intent, p.target_types, p.confidence = "smalltalk", [], 0.95
        elif is_statement(q):
            p.intent, p.target_types, p.confidence = "statement", [S, E], 0.8
        elif _ENUM.search(q) and (_EVENT.search(q) or re.search(r"\b(events|tests|things we)\b", q, re.I)):
            p.intent, p.target_types, p.expects_multiple, p.confidence = "enumeration", [E, S], True, 0.9
        elif _EVENT.search(q) and _TEMPORAL.search(q):
            p.intent, p.target_types, p.confidence = "temporal_compare", [E, S], 0.8
        elif _EVENT.search(q):
            p.intent, p.target_types, p.confidence = "event_recall", [E, S], 0.8
        elif _PROC.search(q):
            p.intent, p.target_types, p.confidence = "procedure", [P], 0.8
        elif _FACT.search(q) or p.fact_key_hints:
            p.intent, p.target_types, p.confidence = "fact_lookup", [S, E], 0.85
            p.expects_multiple = bool(_ENUM.search(q))
        elif not _PERSONAL.search(q):
            p.intent, p.target_types, p.confidence = "general", [S, E], 0.7
        else:
            p.intent, p.target_types, p.confidence = "fact_lookup", [S, E], 0.4
        if p.subqueries and p.intent in ("fact_lookup", "general", "statement"):
            if p.intent != "fact_lookup":
                p.intent, p.target_types = "fact_lookup", [S, E]
            p.expects_multiple = True
        return p

    def tier2(self, plan: QueryPlan) -> QueryPlan:
        msgs = [
            {"role": "system", "content":
                "Classify a user's question to a personal-memory assistant. Memory types: episodic (events "
                "that happened), semantic (facts/preferences about the user), procedural (instructions for how "
                "the assistant should behave). expects_multiple=true when the user asks for several items "
                "(both/all/list). wants_history=true when asking about past or changed values. fact_key_hints are "
                "snake_case subjects like favorite_color. rewrites: up to 2 paraphrases phrased as statements "
                "that a stored memory would contain."},
            {"role": "user", "content": plan.query},
        ]
        try:
            out = self.llm.chat_json(msgs, LLMQueryPlan, temperature=0.0, model=getattr(self.llm, "aux_model", None))
        except Exception as e:  # noqa: BLE001 — heuristic fallback (R2)
            log.info("tier-2 plan failed, keeping tier 1: %s", e)
            return plan
        return plan.model_copy(update=dict(
            intent=out.intent, target_types=[MemType(t) for t in out.target_types] or plan.target_types,
            fact_key_hints=list(dict.fromkeys(plan.fact_key_hints + [basic_key(k) for k in out.fact_key_hints])),
            expects_multiple=plan.expects_multiple or out.expects_multiple,
            wants_history=plan.wants_history or out.wants_history,
            rewrites=out.rewrites[:2], confidence=max(plan.confidence, 0.75), tier=2))

    def understand(self, q: str, now: Optional[datetime] = None, force_tier2: bool = False) -> QueryPlan:
        p = self.tier1(q, now)
        if self.llm and self.tier2_enabled and p.intent != "smalltalk" and (force_tier2 or p.confidence < self.tier2_conf):
            p = self.tier2(p)
        return p
