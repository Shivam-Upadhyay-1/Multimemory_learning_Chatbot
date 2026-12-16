"""RAG chat runtime: replaces CognitiveRuntime's Ollama path with MemoryService + Grok (R9–R11)."""
from __future__ import annotations

import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

from .schemas import TAG_TYPE, ContextBundle, Turn, WriteReceipt
from .working import WorkingContext
from .llm import llm_trace
from .service import MemoryService
from .write.rules_check import detect_command

SYSTEM_PROMPT = """You are a helpful assistant with long-term memory of this user.

Rules about memory — follow them exactly:
1. The MEMORY CONTEXT block is the only source of truth about the USER — their past, facts, preferences
   and the events you shared. Never invent personal facts. If the user asks about something about
   THEMSELVES that is not listed there, say plainly that you have no record of it (a NOT FOUND line
   confirms this). These rules cover only the user's own life: general-knowledge questions (geography,
   coding, science, …) are answered normally from your own knowledge.
   When the user is TELLING you something new, respond naturally to it; do not reply that you have
   no record of it.
2. When you use a memory, cite its tag, e.g. [S:12] or [E:7], right after the claim.
3. FACTS (current) are current; a "was:" note is an older value. Values marked considering/uncertain
   are NOT decisions — present them as such.
4. When asked for several events (both/all/list), list every event in EVENTS, in the given order.
5. You may say something was saved ONLY if the SAVE RECEIPT says "stored, searchable" or "confirmed".
   If it says "NOT yet searchable", say it is saved but not yet searchable. If it says NOT stored, or
   there is no SAVE RECEIPT, do not claim to have saved, stored, noted or recorded anything (you may
   still acknowledge what the user said, e.g. "Teal — nice choice.").
   When the user explicitly asked you to remember something and the SAVE RECEIPT says "stored, searchable"
   or "already known — confirmed again", start your reply by confirming it, e.g. "Saved: …" or "Noted — …".
   When the SAVE RECEIPT says "forgotten (removed)", confirm that it has been forgotten; do not repeat its content.
6. Apply INSTRUCTIONS TO FOLLOW whenever their condition holds.
7. USER'S PROBLEM-SOLVING STYLE describes how the user approaches this kind of task. Structure your answer
   the same way (e.g. if they start with brute force, show brute force first and then optimise; if they learn
   from examples, lead with an example), unless they ask for something else. You may mention briefly that you
   are following their usual approach.
8. WORKING MEMORY describes the current conversation thread (topic, task, goals, earlier parts of this thread
   and related earlier discussions). Use it to stay coherent and to continue earlier discussions; if it says
   no earlier discussion was found, say so and ask the user to clarify instead of inventing one.
9. Answer only what was asked. Do not mention other memories just because they are listed.
10. False premises: if the question assumes something about the user that is in neither MEMORY CONTEXT nor this
   conversation ("since I told you I play football…", "which university accepted me?"), say you have no record of
   it and do not answer as if it were true. A plan or wish is not an outcome.
11. Ambiguity: if several memories fit the question equally and it does not say which one (e.g. two projects
   and "which model did I use?"), say what each one is and ask which the user means; do not pick one.
12. Facts about other people (a friend, a colleague) belong to them, not to the user — keep them apart.
13. For events, state only the details recorded; for any detail asked about but not recorded, say it was not
   recorded. Keep separate events separate. When things changed over time, give them oldest first.
14. If two instructions or workflows conflict, the more recent one is current; mention the earlier one only
   when the user asks what changed.
Otherwise answer normally and concisely."""

log = logging.getLogger(__name__)

_CITE = re.compile(r"\[([ESPW]):(\d+)\]")


@dataclass
class ChatResult:
    answer: str
    display: str
    bundle: ContextBundle
    receipt: Optional[WriteReceipt]
    used_tags: list[str]
    working: Optional[WorkingContext] = None
    # L6: {"trace_id", "reply_s" (message in → answer ready), "write_s" (sync write after the reply; None when the
    # write runs in the background — then it lands in message_timings.write_ms), "stages_ms": {stage: ms}}
    timings: dict = field(default_factory=dict)


class RagRuntime:
    def __init__(self, service: Optional[MemoryService] = None, show_citations: bool = False):
        self.mem = service or MemoryService()
        self.show_citations = show_citations

    def process_message(self, user_input: str, session_id: str = "default", *, short_term: bool = True,
                        long_term: bool = True) -> ChatResult:
        """short_term=False: no conversation history or working memory is used (each message stands alone).
        long_term=False: long-term memory is neither read nor written for this message.

        Timing (L6): `reply_s` stops when the answer is ready, before the memory write that follows it; stage times
        and the reply / write latency are stored per message in `message_timings`, and every LLM call made for this
        message is tagged with its trace id in `llm_usage`."""
        trace_id = str(uuid.uuid4())
        t_start = time.perf_counter()
        stages: dict[str, float] = {}
        clock = t_start

        def lap(stage: str) -> None:
            nonlocal clock
            now = time.perf_counter()
            stages[stage] = round(stages.get(stage, 0) + (now - clock) * 1000, 1)
            clock = now

        with llm_trace(self.mem.llm, trace_id):
            turn = self.mem.add_turn(Turn(role="user", text=user_input, session_id=session_id))
            wctx: Optional[WorkingContext] = None
            if not short_term:
                history: list[Turn] = []
            elif self.mem.settings.working.enabled:
                decision = self.mem.wm.observe_user(turn)
                wctx = self.mem.wm.build_context(session_id, user_input, decision, exclude_turn_id=turn.id)
                history = wctx.turns
            else:
                history = self.mem.working.retrieve(session_id, exclude_turn_id=turn.id)
            lap("working_memory")
            cmd = detect_command(user_input)
            receipt: Optional[WriteReceipt] = None
            if not long_term:
                if cmd.explicit or cmd.kind == "forget":
                    receipt = WriteReceipt(turn_id=turn.id, explicit=True,
                                           error="long-term memory is switched off — nothing was saved or forgotten")
                bundle = ContextBundle(trace_id=trace_id, text=(
                    "MEMORY CONTEXT: long-term memory is switched OFF for this message. You know nothing about the user "
                    "beyond the messages of this conversation; if asked about them, say long-term memory is off."
                    + ("\n\nSAVE RECEIPT\n- NOT SAVED: " + receipt.error if receipt else "")))
            elif cmd.kind == "forget":
                receipt = self.mem.forget(cmd.target or user_input, session_id)
            elif cmd.explicit:                                   # FR-W3: synchronous, receipt-backed
                receipt = self.mem.write_turn(turn, mode="sync", context=history)
            lap("sync_write")

            if long_term:
                bundle = self.mem.retrieve_context(user_input, session_id, history, receipt, trace_id=trace_id)
                stages.update({f"retrieval.{k}": v for k, v in bundle.timings.items()})
            lap("retrieval")
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "system", "content": bundle.text}]
            if wctx is not None and wctx.text:
                messages.append({"role": "system", "content": wctx.text})
            messages += [{"role": t.role, "content": t.text} for t in history]
            messages.append({"role": "user", "content": user_input})
            answer = self.mem.llm.chat(messages)
            lap("answer")

            used = list(dict.fromkeys(f"{a}:{b}" for a, b in _CITE.findall(answer)))
            used_ids = [mid for tag in used if (mid := self.mem.store.id_by_seq(int(tag.split(":")[1])))]
            if long_term:
                self.mem.store.update_retrieval(bundle.trace_id, answer=answer, used_ids=used_ids)
                self.mem.learn_from_use(user_input, used_ids)      # fast weights: what helped this answer
            a_turn = self.mem.add_turn(Turn(role="assistant", text=answer, session_id=session_id))
            if wctx is not None:
                self.mem.wm.observe_assistant(a_turn)
            lap("post")
        reply_s = time.perf_counter() - t_start
        try:
            self.mem.store.add_message_timing(trace_id, session_id, round(reply_s * 1000), stages)
        except Exception as e:  # noqa: BLE001 — timing must never break the chat
            log.warning("could not store message timing: %s", e)

        write_s: Optional[float] = None
        if not long_term:
            pass                                               # nothing is written to long-term memory
        elif not cmd.explicit and self.mem.settings.write.async_extraction:   # implicit: after the reply
            self.mem.write_turn_background(turn, history, trace_id=trace_id)
        elif not cmd.explicit:
            t_w = time.perf_counter()
            self.mem.write_turn_traced(turn, history, mode="sync", trace_id=trace_id)
            write_s = time.perf_counter() - t_w

        if wctx is not None:
            self.mem.maintain_working_memory_background(session_id, trace_id=trace_id)
        display = answer if self.show_citations else re.sub(r"\s*\[[ESPW]:\d+\]", "", answer)
        timings = {"trace_id": trace_id, "reply_s": round(reply_s, 3),
                   "write_s": round(write_s, 3) if write_s is not None else None, "stages_ms": stages}
        return ChatResult(answer, display, bundle, receipt, used, wctx, timings)

    def feedback(self, trace_id: str, kind: str, text: Optional[str] = None) -> None:
        self.mem.apply_feedback(trace_id, kind, None, text)

    def close(self) -> None:
        self.mem.close()


__all__ = ["RagRuntime", "ChatResult", "SYSTEM_PROMPT", "TAG_TYPE"]
