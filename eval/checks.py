"""Deterministic checks on answers, contexts, receipts and the store; plus an optional LLM judge."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from pydantic import BaseModel

ABSTAIN = re.compile(
    r"(no record|don'?t have (?:any |a |an )?(?:record|information|info|memory|details)|do not have (?:any |a |an )?(?:record|information)|"
    r"haven'?t (?:told|mentioned|shared)|you (?:haven'?t|have not|never) (?:told|mentioned|shared)|"
    r"i don'?t (?:know|have that)|not (?:something )?(?:i have|in my memory)|no (?:information|memory) (?:about|of|on)|"
    r"(?:isn'?t|is not|wasn'?t) (?:recorded|stored|saved)|nothing (?:recorded|stored|saved)|can'?t find|couldn'?t find)", re.I)
SAVED = re.compile(r"\b(?:i'?ve (?:saved|stored|noted|remembered|recorded|added|logged)\b|"
                   r"i (?:have )?(?:saved|stored|noted|recorded|logged)\b|"
                   r"(?:noted|saved|stored|recorded)\s*[.!:—–-]|"          # "Saved: …", "Noted — …", "Saved."
                   r"(?:saved|stored|noted)(?: it)? (?:to|in) (?:my )?memory\b|i'?ll remember\b|i will remember\b|"
                   r"got it[,.!]? (?:i'?ll|i will) remember\b|has been (?:saved|stored)\b|is (?:now )?(?:saved|stored)\b)",
                   re.I)


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""
    kind: str = "deterministic"     # deterministic | judge


@dataclass
class StepResult:
    kind: str                       # say | ask | store
    text: str = ""
    answer: str = ""
    context: str = ""
    intent: Optional[str] = None
    plan: dict[str, Any] = field(default_factory=dict)
    receipt: Optional[dict[str, Any]] = None
    candidates: list[dict[str, Any]] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    latency_s: float = 0.0                  # whole step (reply + the memory write the eval waits for)
    reply_latency_s: Optional[float] = None # message in → answer ready (L6); what a user waits for
    write_latency_s: Optional[float] = None # memory extraction + storage after the reply (C only)
    error: Optional[str] = None

    @property
    def passed(self) -> bool:
        return self.error is None and all(c.passed for c in self.checks if c.kind == "deterministic")


_TYPO = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "‑": "-", "‐": "-",
                       "–": "-", "—": "-", " ": " ", " ": " "})


def norm(s: str) -> str:
    """LLMs write curly quotes and non-breaking hyphens ("don’t", "QX‑4471"); compare on plain ASCII forms."""
    return (s or "").translate(_TYPO)


def _low(s: str) -> str:
    return norm(s).lower()


def check_expect(exp: dict[str, Any], r: StepResult) -> list[Check]:
    out: list[Check] = []
    a, ctx = _low(r.answer), _low(r.context)
    for key, val in exp.items():
        if key == "judge":
            continue
        if key == "answer_contains":
            miss = [v for v in val if _low(str(v)) not in a]
            out.append(Check(key, not miss, f"missing: {miss}" if miss else f"found all of {val}"))
        elif key.startswith("answer_contains_any"):
            hit = [v for v in val if _low(str(v)) in a]
            out.append(Check(key, bool(hit), f"found {hit}" if hit else f"none of {val}"))
        elif key == "answer_not_contains":
            bad = [v for v in val if _low(str(v)) in a]
            out.append(Check(key, not bad, f"unexpected: {bad}" if bad else "ok"))
        elif key == "context_contains":
            miss = [v for v in val if _low(str(v)) not in ctx]
            out.append(Check(key, not miss, f"missing: {miss}" if miss else "ok"))
        elif key == "context_not_contains":
            bad = [v for v in val if _low(str(v)) in ctx]
            out.append(Check(key, not bad, f"unexpected: {bad}" if bad else "ok"))
        elif key == "abstains":
            m = ABSTAIN.search(norm(r.answer))
            got = bool(m)
            out.append(Check(key, got == bool(val), f"abstention phrase {'found: ' + repr(m.group(0)) if m else 'not found'}"))
        elif key == "claims_saved":
            m = SAVED.search(norm(r.answer))
            got = bool(m)
            out.append(Check(key, got == bool(val), f"save claim {'found: ' + repr(m.group(0)) if m else 'not found'}"))
        elif key == "intent":
            out.append(Check(key, r.intent == val, f"got {r.intent}"))
        elif key == "not_found":
            got = "\nnot found\n" in "\n" + ctx + "\n" or "\nnot found" in ctx
            out.append(Check(key, got == bool(val), f"NOT FOUND section {'present' if got else 'absent'}"))
        elif key == "receipt_state":
            states = [i.get("state") for i in (r.receipt or {}).get("items", [])]
            out.append(Check(key, val in states, f"receipt states: {states or 'no receipt'}"))
        else:
            out.append(Check(key, False, "unknown check (typo?)"))
    return out


def check_store(store, specs: list[dict[str, Any]]) -> list[Check]:
    out = []
    for spec in specs:
        sql = ("SELECT m.type, m.status, m.modality, m.content, s.fact_key, s.value, "
               "(m.prompt_version = 'consolidate-v1') AS inferred, "
               "(SELECT COUNT(*) FROM memory_relationships r WHERE r.target_memory_id = m.id AND r.relationship_type IN "
               "('EXPERIENCE_SUPPORTS_FACT','EXPERIENCE_DEMONSTRATES_SKILL')) AS evidence "
               "FROM memories m LEFT JOIN semantic_details s ON s.memory_id = m.id WHERE m.status != 'tombstoned'")
        rows = [dict(r) for r in store.q(sql)]
        sel = rows
        for k, v in spec.items():
            if k in ("count", "count_min", "count_max"):
                continue
            if k == "inferred":            # made by the sleep cycle from repeated episodes (lifecycle scenarios)
                sel = [x for x in sel if bool(x["inferred"]) == bool(v)]
            elif k == "evidence_min":      # supporting experiences linked to it
                sel = [x for x in sel if (x["evidence"] or 0) >= int(v)]
            elif k == "fact_key":
                from memory.write.normalizer import basic_key
                sel = [x for x in sel if x["fact_key"] == basic_key(str(v))]
            elif k == "fact_key_like":
                sel = [x for x in sel if x["fact_key"] and str(v).lower() in x["fact_key"]]
            elif k == "value":
                sel = [x for x in sel if x["value"] and str(v).lower() in x["value"].lower()]
            else:
                sel = [x for x in sel if str(x.get(k)) == str(v)]
        want, lo, hi = spec.get("count"), spec.get("count_min"), spec.get("count_max")
        if want is not None:
            ok = len(sel) == want
        elif lo is not None or hi is not None:     # a range, for counts that depend on how the LLM splits records
            ok = (lo is None or len(sel) >= lo) and (hi is None or len(sel) <= hi)
        else:
            ok = bool(sel)
        found = "; ".join(f"{x['type']}/{x['status']}" + (f" {x['fact_key']}={x['value']} ({x['modality']})" if x['fact_key'] else f" {x['content'][:60]}")
                          for x in rows) or "store empty"
        out.append(Check(f"store {spec}", ok, f"matched {len(sel)}; store has: {found}"))
    return out


class Verdict(BaseModel):
    passed: bool
    reason: str


def judge(llm, criterion: str, question: str, answer: str, context: str) -> Check:
    msgs = [
        {"role": "system", "content": "You grade a chatbot answer against ONE criterion. Be strict and literal. "
                                      "Return passed=true only if the criterion is clearly met, with a one-sentence reason."},
        {"role": "user", "content": f"CRITERION: {criterion}\n\nUSER QUESTION: {question}\n\nBOT ANSWER: {answer}\n\n"
                                    f"(For reference, the memory context the bot saw:)\n{context[:3000]}"},
    ]
    try:
        v = llm.chat_json(msgs, Verdict, temperature=0.0)
        return Check("judge", v.passed, f"{criterion} → {v.reason}", kind="judge")
    except Exception as e:  # noqa: BLE001
        return Check("judge", False, f"judge error: {e}", kind="judge")
