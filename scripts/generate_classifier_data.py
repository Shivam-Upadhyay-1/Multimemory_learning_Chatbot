"""Teacher data for the multi-label memory classifier: the LLM writes diverse, labelled example messages
(distillation — the small PyTorch classifier learns from the big model). Output is saved next to the seed set and
loaded as source 'teacher'. Re-run to regenerate; existing file is overwritten.

    python scripts/generate_classifier_data.py            # ~9 LLM calls, ~200 examples
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory.config import load_settings  # noqa: E402
from memory.llm import build_llm  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "memory" / "classify" / "teacher_data.jsonl"

CATEGORIES = {
    "episodic": "something that HAPPENED to the user (an event with a time), nothing lasting stated",
    "semantic": "a lasting fact, attribute or preference of the user, no specific event",
    "procedural-instruction": "an instruction telling the ASSISTANT how to behave or format answers",
    "procedural-skill": "how the USER habitually approaches, learns or solves things (their method), no event",
    "episodic+semantic": "an event that also establishes a lasting fact (moved city, got a job, adopted a pet)",
    "episodic+procedural": "an event in which the user used their habitual method ('as usual', 'like I always do')",
    "semantic+procedural": "a lasting fact plus the user's habitual method ('I'm a nurse and I always ...')",
    "episodic+semantic+procedural": "an event + a lasting fact + a habitual method in one message",
    "none": "a question or request to the assistant, small talk, thanks, or general-knowledge question - nothing to remember",
}
LABELS = {"episodic": ["episodic"], "semantic": ["semantic"], "procedural-instruction": ["procedural"],
          "procedural-skill": ["procedural"], "episodic+semantic": ["episodic", "semantic"],
          "episodic+procedural": ["episodic", "procedural"], "semantic+procedural": ["semantic", "procedural"],
          "episodic+semantic+procedural": ["episodic", "semantic", "procedural"], "none": []}


class Batch(BaseModel):
    messages: list[str] = Field(description="distinct chat messages a user might send")


def main() -> None:
    s = load_settings()
    llm = build_llm(s)
    rows = []
    for cat, desc in CATEGORIES.items():
        msgs = [{"role": "system", "content":
                 "You write realistic, varied chat messages that a user sends to a personal AI assistant. Vary topics "
                 "(study, work, coding, family, health, hobbies, travel, food, money), length (4-25 words), tone and "
                 "wording. Do not reuse sentence templates. Every message must clearly fit the category."},
                {"role": "user", "content": f"Category: {cat} — {desc}. Write 24 different messages."}]
        out = llm.chat_json(msgs, Batch, temperature=0.9)
        for m in dict.fromkeys(x.strip() for x in out.messages if x.strip()):
            rows.append({"text": m, "labels": LABELS[cat], "category": cat})
        print(f"{cat}: {len(out.messages)}")
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} examples → {OUT}")


if __name__ == "__main__":
    main()
