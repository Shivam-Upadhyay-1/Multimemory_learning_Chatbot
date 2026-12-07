"""R8 — composer: typed sections, memory IDs, dates, "was" annotations, NOT_FOUND, save receipt.
Template follows TRD §IV.8. Sections appear only when non-empty; inside a section the strongest items
go first and last (small models attend least to the middle)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from ..schemas import TYPE_TAG, MemType, NotFound, QueryPlan, Scored, WriteReceipt


def _ends_first(items: list[Scored]) -> list[Scored]:
    """[1,2,3,4,5] (by score) → [1,3,5,4,2]: best at both ends."""
    ranked = sorted(items, key=lambda s: -s.score)
    return ranked[0::2] + ranked[1::2][::-1]


def _date(s: Optional[str]) -> str:
    return (s or "")[:10] or "unknown date"


def label(s: Scored) -> str:
    return f"[{TYPE_TAG[s.candidate.type]}:{s.candidate.seq_no}]"


def render_fact(s: Scored, history_mode: bool) -> str:
    c, d = s.candidate, s.candidate.details
    key = (d.get("fact_key") or "").replace("_", " ")
    value = d.get("value") or c.content
    mod = d.get("modality", "asserted")
    line = f"- {label(s)} {key}: {value}" if key else f"- {label(s)} {c.content}"
    meta = [f"since {_date(d.get('valid_from'))}"]
    if c.status.value == "superseded":
        meta = [f"{_date(d.get('valid_from'))} → {_date(d.get('valid_to'))}", "SUPERSEDED, not current"]
    if mod in ("considering", "uncertain"):
        meta.append(f"{mod} — NOT a decided fact")
    hist = d.get("history") or []
    if hist and not history_mode:
        meta.append(f"was: {hist[0]['value']}, replaced")
    if c.content and key and value.lower() not in c.content.lower():
        meta.append(c.content)
    return f"{line} ({'; '.join(meta)})"


def render_event(s: Scored) -> str:
    c, d = s.candidate, s.candidate.details
    parts = [f"- {label(s)} {_date(d.get('occurred_at') or c.observed_at)}", d.get("title") or c.content]
    if d.get("title"):
        parts.append(c.content)
    if d.get("context"):
        parts.append(f"context: {d['context']}")
    parts.append(f"outcome: {d['outcome']}" if d.get("outcome") else "outcome: not recorded")
    return " | ".join(parts)


def render_instruction(s: Scored) -> str:
    d = s.candidate.details
    trig = d.get("trigger_text") or "always"
    instr = d.get("instruction_text") or s.candidate.content
    return f"- {label(s)} {'Always' if trig.lower() in ('always', 'any', '*') else 'When ' + trig}: {instr}"


def render_skill(s: Scored) -> str:
    d = s.candidate.details
    trig = d.get("trigger_text") or "always"
    how = d.get("instruction_text") or s.candidate.content
    n = int(d.get("evidence_count") or 1)
    basis = "observed" if d.get("evidence_type") == "demonstrated" else "said so"
    when = "In general" if trig.lower() in ("always", "any", "*") else f"For {trig}"
    return f"- {label(s)} {when}: the user {how} ({basis}; seen {n}×)"


def render_receipt(r: WriteReceipt) -> list[str]:
    out = []
    if r.error:
        out.append(f"- NOT SAVED: {r.error}")
    for i in r.items:
        tag = f"[{TYPE_TAG[i.type]}:{i.seq_no}]" if i.seq_no else f"({i.type.value})"
        state = {
            "stored+indexed": "stored, searchable",
            "stored+pending": "stored, NOT yet searchable (indexing pending)",
            "stored+failed": "stored, indexing FAILED — not searchable",
            "reinforced": "already known — confirmed again",
            "skipped": f"NOT stored ({i.note})",
            "working-only": f"kept in working memory for this conversation only, NOT saved long-term ({i.note})",
            "forgotten": "forgotten (removed)",
        }.get(i.state, i.state)
        extra = f"; {i.note}" if i.note and i.state not in ("skipped",) and "supersede" in i.note else ""
        content = "(the memory the user asked to forget — content withheld)" if i.state == "forgotten" else i.content
        out.append(f"- {tag} {content} → {state}{extra}")
    if not r.items and not r.error:
        out.append("- nothing was stored from this message")
    return out


def compose(plan: QueryPlan, selected: list[Scored], not_found: list[NotFound],
            receipt: Optional[WriteReceipt] = None, degraded: bool = False) -> str:
    by = {t: [s for s in selected if s.candidate.type == t] for t in MemType}
    lines = [f"MEMORY CONTEXT (retrieved {datetime.now(timezone.utc).isoformat(timespec='minutes')}). "
             "Use only what is written here about the user's past.",
             "If something is not listed, say you have no record of it."]
    if degraded:
        lines.append("NOTE: memory search is degraded (vector index unavailable); results may be incomplete.")
    facts = by[MemType.SEMANTIC]
    if facts:
        current = [s for s in facts if s.candidate.status.value == "active"]
        old = [s for s in facts if s.candidate.status.value != "active"]
        if current:
            lines += ["", "FACTS (current)"] + [render_fact(s, plan.wants_history) for s in _ends_first(current)]
        if old:
            old.sort(key=lambda s: s.candidate.details.get("valid_from") or "")
            lines += ["", "FACT HISTORY (older values, oldest first)"] + [render_fact(s, True) for s in old]
    events = by[MemType.EPISODIC]
    if events:
        events.sort(key=lambda s: (s.candidate.details.get("event_seq") or 0))
        n = len(events)
        head = "EVENTS (oldest first)" + (f" — {n} matching event{'s' if n != 1 else ''} found" if plan.expects_multiple else "")
        lines += ["", head] + [render_event(s) for s in events]
    procs = by[MemType.PROCEDURAL]
    instr = [s for s in procs if (s.candidate.details.get("kind") or "instruction") != "skill"]
    skills = [s for s in procs if s.candidate.details.get("kind") == "skill"]
    if instr:
        lines += ["", "INSTRUCTIONS TO FOLLOW"] + [render_instruction(s) for s in instr]
    if skills:
        lines += ["", "USER'S PROBLEM-SOLVING STYLE (shape the answer the way the user works)"] +                  [render_skill(s) for s in skills]
    if not_found:
        lines += ["", "NOT FOUND"] + [
            f"- {nf.what}: no record ({nf.type.value}; best score {nf.best_score:.2f} below threshold {nf.threshold:.2f})"
            for nf in not_found]
    if receipt is not None:
        lines += ["", "SAVE RECEIPT (from the storage layer — the only evidence of saving)"] + render_receipt(receipt)
    return "\n".join(lines)
