"""Question-shaped retrieval keys ("cues") for memories that have none.

Why: with a small embedder, a QUESTION matches another QUESTION far better than it matches a STATEMENT
(MiniLM: question↔statement for true matches 0.13–0.70 with false matches up to 0.41; question↔paraphrased question
0.47–0.83 with unrelated questions ≤ 0.25). So every memory should carry a few questions it answers. The extractor
writes them; this module is the fallback for memories written without them (consolidation, older rows)."""
from __future__ import annotations

from typing import Any

_KEY_QUESTIONS = {
    "home_city": ["where do I live?", "which city am I based in?", "where am I from?"],
    "user_name": ["what is my name?", "who am I?", "what should you call me?"],
    "job_title": ["what is my job?", "what do I do for work?", "where do I work?"],
    "favorite_color": ["what's my favourite colour?", "which colour do I like?"],
}


def template_cues(mtype: str, content: str, details: dict[str, Any]) -> list[str]:
    if mtype == "semantic":
        key = str(details.get("fact_key") or "").strip()
        words = key.replace("_", " ").strip()
        subject = str(details.get("subject") or "user")
        if subject.lower() != "user":
            return [f"what is {subject} {words}?", f"tell me about {subject}", f"what do I know about {subject}?"]
        if key in _KEY_QUESTIONS:
            return list(_KEY_QUESTIONS[key])
        return [f"what is my {words}?", f"what's my {words}?", f"do you know my {words}?"] if words else []
    if mtype == "episodic":
        title = str(details.get("title") or "").strip() or " ".join(content.split()[:6])
        return [f"what happened with {title}?", f"tell me about {title}", f"when did {title} happen?"]
    if mtype == "procedural":
        trig = str(details.get("trigger_text") or details.get("trigger") or "").strip()
        if not trig or trig.lower() in ("always", "any", "*"):
            return []
        return [f"help me with {trig}", f"a question about {trig}"]
    return []
