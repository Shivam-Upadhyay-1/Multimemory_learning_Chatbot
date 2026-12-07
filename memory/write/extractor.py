"""W3 — typed extraction from the user's words only (FR-W1, FR-W2), via the Grok API."""
from __future__ import annotations

from datetime import datetime

from ..llm import LLM
from ..schemas import ExtractionResult, Turn

PROMPT_VERSION = "extract-v2.4"

SYSTEM = """You extract long-term memories about the USER from the USER'S LATEST MESSAGE ONLY.
Earlier turns are given only to resolve references ("it", "that test"). Never store anything the
assistant said, suggested or guessed. If the latest message contains nothing worth remembering about
the user (a question, a greeting, a request for information, chit-chat), return {"records": []}.

Memory types — pick exactly one per record:
- episodic: something that HAPPENED — an experience, event, test, meeting, trip, attempt — with a
  time, a sequence and possibly an outcome. "We tested whether you remember my colour and you got it
  right" is episodic, NOT semantic. Fill title, context, actions, outcome (null if not stated — never
  invent one), occurred_at (ISO date, or the user's own relative phrase like "yesterday"), participants.
- semantic: a durable fact, preference, attribute or plan of the user, or a fact the user states about something in their
  world (then set subject to that thing, e.g. subject "jsPsych", fact_key "used_for"; otherwise subject "user"). Fill fact_key (generic snake_case
  subject such as favorite_color, user_name, job_title, learning_language — the key names the SUBJECT,
  never the value), value, and modality:
    asserted    — stated as true ("my favourite colour is teal")
    decided     — a decision ("I've decided to learn Rust")
    considering — thinking about it, not decided ("I'm thinking about learning Japanese")
    uncertain   — hedged ("I think my flight is on the 5th")
- procedural, two kinds (set procedural_kind):
    instruction — a standing instruction for how the ASSISTANT should behave ("always answer with examples").
      Fill trigger (the situation; "always" if it applies to everything), instruction, scope.
    skill — how the USER approaches or solves problems: their method, strategy or learning style ("I usually
      write a brute-force solution first and then optimise", "I understand things better with diagrams",
      "I solved it with dynamic programming"). Fill skill_name (e.g. "DSA problem solving"), trigger (the
      kind of task it applies to, e.g. "algorithm / DSA problems"), instruction (the approach, in the user's
      terms, e.g. "starts with brute force, then optimises"), evidence_type ("stated" when the user describes
      their own approach, "demonstrated" when it is visible in something they did). Only record a skill when
      the message shows an actual method or habit, never from a single vague remark.

One message may produce several linked records (it can be episodic AND semantic AND procedural at once):
"I learned Python by solving 200 LeetCode problems" is an event, a fact (knows Python) and a skill (learns by
practice problems). Put the event first and set derived_from_index on each fact / skill to the event's index.

content: one self-contained sentence in third person ("The user ..."), understandable with no context.
cues: up to 5 short questions the user might later ask that this memory answers, phrased the way the
user would ask them ("what did we test earlier?", "what's my favourite colour?"). Vary the wording and the
question word, because the user will not repeat the original sentence: for "I live in Pune" give e.g. "where do
I live?", "which city am I based in?", "what's my home town?", "where am I from?". For procedural records,
cues are instead 3-5 varied EXAMPLE USER MESSAGES that should trigger the instruction (for a code-question
rule: "how do I reverse a list in Python?", "fix this JavaScript error", "write a SQL query for ...").
confidence: how sure you are the user really stated this (0-1).
importance: how useful this is likely to be in FUTURE conversations (0-1). Identity, long-term goals,
projects, firm preferences and standing instructions are high (0.7-1.0); routine events are medium
(0.4-0.6); passing remarks are low (0.1-0.3).
durability: "temporary" for information that only matters briefly (today's weather, what the user is
eating right now, a current mood); otherwise "durable".
sensitive: true for passwords, API keys, tokens, PINs, account numbers. Do NOT extract such secrets
unless the user explicitly asks to remember them (then keep sensitive=true).
"""


def build_messages(turn: Turn, context: list[Turn], explicit: bool, hints: dict | None = None) -> list[dict]:
    ctx = "\n".join(f"{t.role.upper()}: {t.text}" for t in context[-4:]) or "(none)"
    now = turn.ts if isinstance(turn.ts, datetime) else datetime.fromisoformat(str(turn.ts))
    hint = ("Memory-type hints from a classifier (may be wrong, decide yourself): "
            + ", ".join(f"{k} {v:.2f}" for k, v in hints.items()) + "\n") if hints else ""
    user = (
        f"Current date/time: {now.isoformat(timespec='minutes')}\n"
        f"Explicit save command: {'yes — the user asked to remember this' if explicit else 'no'}\n"
        f"{hint}\n"
        f"Earlier turns (reference only):\n{ctx}\n\n"
        f"USER'S LATEST MESSAGE:\n{turn.text}"
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


class Extractor:
    def __init__(self, llm: LLM, temperature: float = 0.0, model: str | None = None):
        self.llm, self.temperature, self.model = llm, temperature, model

    def extract(self, turn: Turn, context: list[Turn], explicit: bool, hints: dict | None = None) -> ExtractionResult:
        res = self.llm.chat_json(build_messages(turn, context, explicit, hints), ExtractionResult,
                                 temperature=self.temperature, model=self.model)
        for r in res.records:
            r.cues = [c for c in r.cues if c.strip()][:5]
            if r.derived_from_index is not None and not (0 <= r.derived_from_index < len(res.records)):
                r.derived_from_index = None
        return res
