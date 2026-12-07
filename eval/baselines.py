"""Non-memory baselines for the research comparison (TAS: baselines A and B), same LLM, same scenarios.

    A  plain LLM        — only the current session's recent turns (what a chatbot without memory sees)
    B  conventional RAG — every user message is stored as a raw chunk; top-k by cosine over all past sessions is
                          pasted into the prompt. No typing, no supersession, no gating, no abstention, no learning.

Both expose `process_message(text, session_id)` returning an object shaped like RagRuntime's ChatResult (answer,
bundle.text, bundle.plan, receipt) so the scenario runner can score them with the same checks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

A_PROMPT = "You are a helpful assistant. Answer the user naturally and concisely."
B_PROMPT = ("You are a helpful assistant with access to excerpts from earlier conversations with this user. "
            "Use them when relevant. Answer naturally and concisely.")


@dataclass
class _Bundle:
    text: str = ""
    plan: Any = None
    trace_id: Optional[str] = None


@dataclass
class _Result:
    answer: str
    bundle: _Bundle = field(default_factory=_Bundle)
    receipt: Any = None


class PlainLLMRuntime:
    """Baseline A."""

    def __init__(self, llm, history_turns: int = 6):
        self.llm, self.n = llm, history_turns
        self.sessions: dict[str, list[dict[str, str]]] = {}

    def process_message(self, text: str, session_id: str) -> _Result:
        hist = self.sessions.setdefault(session_id, [])
        msgs = [{"role": "system", "content": A_PROMPT}] + hist[-self.n:] + [{"role": "user", "content": text}]
        answer = self.llm.chat(msgs)
        hist += [{"role": "user", "content": text}, {"role": "assistant", "content": answer}]
        return _Result(answer)

    def close(self) -> None:
        pass


class PlainRAGRuntime(PlainLLMRuntime):
    """Baseline B."""

    def __init__(self, llm, embedder, k: int = 5, history_turns: int = 6):
        super().__init__(llm, history_turns)
        self.embedder, self.k = embedder, k
        self.chunks: list[str] = []
        self.vecs: list[np.ndarray] = []

    def process_message(self, text: str, session_id: str) -> _Result:
        ctx = ""
        if self.chunks:
            q = np.asarray(self.embedder.embed_query(text), dtype=np.float32)
            sims = np.stack(self.vecs) @ q
            top = [self.chunks[i] for i in np.argsort(-sims)[: self.k]]
            ctx = "Excerpts from earlier conversations (user messages):\n" + "\n".join(f"- {c}" for c in top)
        hist = self.sessions.setdefault(session_id, [])
        msgs = [{"role": "system", "content": B_PROMPT}]
        if ctx:
            msgs.append({"role": "system", "content": ctx})
        msgs += hist[-self.n:] + [{"role": "user", "content": text}]
        answer = self.llm.chat(msgs)
        hist += [{"role": "user", "content": text}, {"role": "assistant", "content": answer}]
        self.chunks.append(text)
        self.vecs.append(np.asarray(self.embedder.embed_docs([text])[0], dtype=np.float32))
        return _Result(answer, _Bundle(text=ctx))
