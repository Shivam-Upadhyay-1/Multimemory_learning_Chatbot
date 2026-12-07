"""Adapter that gives RagRuntime the interface chat_app.py already uses (D5: keep the existing web
server, smallest possible diff). Mirrors CognitiveRuntime:

    process_message(text)                      -> {"response", "retrieved_memories", "formation_result"}
    provide_feedback(memory_id, type, content) -> dict
    memory_store.get_memory_count()            -> {"total", "active", "archived"}
    close()
"""
from __future__ import annotations

from typing import Any, Optional

from .runtime import RagRuntime
from .schemas import Turn, WriteReceipt


def _receipt_json(r: Optional[WriteReceipt]) -> Any:
    if r is None:
        return None
    out: dict[str, Any] = {"items": [
        {"tag": f"{i.type.value[0].upper()}:{i.seq_no}" if i.seq_no else None, "type": i.type.value,
         "state": i.state, "content": i.content, **({"note": i.note} if i.note else {}),
         **({"needs_review": True} if i.needs_review else {}),
         **({"gate": f"{i.gate['action']} ({i.gate['confidence']:.2f}): {i.gate['explanation']}"} if i.gate else {})}
        for i in r.items]}
    if r.error:
        out["error"] = r.error
    return out


class _StatsView:
    def __init__(self, rt: RagRuntime):
        self.rt = rt

    def get_memory_count(self) -> dict[str, int]:
        rows = self.rt.mem.store.q("SELECT status, COUNT(*) FROM memories GROUP BY status")
        by = {s: n for s, n in rows}
        return {"total": sum(n for s, n in by.items() if s != "tombstoned"),
                "active": by.get("active", 0), "archived": by.get("archived", 0)}


class RagWebRuntime:
    def __init__(self, session_id: str = "web"):
        self.rt = RagRuntime(show_citations=False)
        self.session_id = session_id
        self.memory_store = _StatsView(self.rt)
        self._trace_of: dict[str, str] = {}      # memory_id → last trace that showed it (feedback linkage)

    @property
    def model(self) -> str:
        return self.rt.mem.settings.llm.model

    def process_message(self, user_input: str) -> dict[str, Any]:
        res = self.rt.process_message(user_input, self.session_id)
        b = res.bundle
        memories = []
        for s in b.selected:
            self._trace_of[s["memory_id"]] = b.trace_id
            memories.append({
                "memory_id": s["memory_id"], "content": s["content"],
                "similarity": max(0.0, min(1.0, float(s["score"]))),
                "memory_types": [s["type"], s["tag"]],
                "cited": s["tag"] in res.used_tags,
            })
        formation = {
            "trace_id": b.trace_id,
            "intent": b.plan.intent if b.plan else None,
            "not_found": [f"{n.what} ({n.type.value})" for n in b.not_found],
            "save_receipt": _receipt_json(res.receipt)
            or "no explicit save command — implicit extraction queued in the background",
        }
        if res.working is not None:
            formation["working_memory"] = res.working.trace()
        if b.degraded:
            formation["warning"] = "memory search degraded (vector index unavailable)"
        return {"response": res.display, "retrieved_memories": memories, "formation_result": formation,
                "trace_id": b.trace_id}

    def provide_feedback(self, memory_id: str, feedback_type: str,
                         feedback_content: Optional[str] = None) -> dict[str, Any]:
        mem = self.rt.mem
        if mem.store.get_memory(memory_id) is None:
            raise ValueError(f"unknown memory id {memory_id}")
        trace = self._trace_of.get(memory_id)
        if feedback_type == "confirm":
            mem.apply_feedback(trace, "up", memory_id)
            return {"recorded": "up"}
        if feedback_type == "irrelevant":
            mem.apply_feedback(trace, "down", memory_id)
            return {"recorded": "down"}
        if feedback_type == "forget":
            mem.store.forget(memory_id)
            mem.worker.drain()
            return {"forgotten": memory_id}
        if feedback_type == "correct":
            if not feedback_content or not feedback_content.strip():
                raise ValueError("correction text is required")
            mem.apply_feedback(trace, "wrong", memory_id, feedback_content)
            # FR-F2: the correction goes through the normal write path (supersedes by fact key).
            turn = mem.add_turn(Turn(role="user", text=f"Correction: {feedback_content.strip()}",
                                     session_id=self.session_id))
            receipt = mem.write_turn(turn, mode="sync")
            return {"recorded": "wrong", "correction": _receipt_json(receipt)}
        raise ValueError(f"unknown feedback type {feedback_type}")

    def close(self) -> None:
        self.rt.close()
