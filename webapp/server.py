"""Backend API (Stage 5): one engine, two modes.

    User Mode      /api/chat  /api/feedback  /api/memories[...]  (inspect · correct · forget · restore · pin)
    Research Mode  /api/research/{overview,events,traces,learning,metrics}  /api/sleep

Every number shown in Research Mode is read from what the engine actually recorded (memory_events, retrieval_log,
feedback, attention_models, fast_learning_states) — nothing is simulated.

    python -m webapp.server            → http://127.0.0.1:8000
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
_hf = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
if any(_hf.glob("models--sentence-transformers--*")):      # model already cached → skip the online checks at start
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from memory.llm import LLMError, QuotaExhausted  # noqa: E402
from memory.runtime import RagRuntime  # noqa: E402
from memory.schemas import TYPE_TAG, MemType, Status, Turn  # noqa: E402
from memory.web_adapter import _receipt_json  # noqa: E402

log = logging.getLogger("webapp")
STATIC = Path(__file__).resolve().parent / "static"

@asynccontextmanager
async def lifespan(_app):
    # load the embedder / engine in the background so the first message is not the slow one
    threading.Thread(target=rt, name="warmup", daemon=True).start()
    yield
    if _rt is not None:
        _rt.close()


app = FastAPI(title="Cognitive Memory Assistant", version="1.0", lifespan=lifespan)
_rt: Optional[RagRuntime] = None
_rt_lock = threading.Lock()
_chat_lock = threading.Lock()          # one message at a time: the engine has a single writer
_latency: list[dict[str, Any]] = []    # per-message latency of this server process (Research Mode)


def rt() -> RagRuntime:
    global _rt
    with _rt_lock:
        if _rt is None:
            _rt = RagRuntime(show_citations=False)
        return _rt


def mem():
    return rt().mem


def _tag(m: dict[str, Any]) -> str:
    return f"{TYPE_TAG[MemType(m['type'])]}:{m['seq_no']}"


def _memory_row(m: dict[str, Any]) -> dict[str, Any]:
    keys = ("id", "seq_no", "type", "status", "content", "importance", "strength", "confidence", "salience",
            "access_count", "reinforcement_count", "feedback_score", "pinned", "explicit", "durability",
            "created_at", "last_accessed_at", "observed_at")
    out = {k: m.get(k) for k in keys}
    out["tag"] = _tag(m)
    return out


# ---------------------------------------------------------------------------------------------- pages
@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.exception_handler(QuotaExhausted)
def _quota(_, e: QuotaExhausted):
    return JSONResponse({"error": str(e), "kind": "quota"}, status_code=429)


@app.exception_handler(LLMError)
def _llm(_, e: LLMError):
    return JSONResponse({"error": f"LLM error: {e}", "kind": "llm"}, status_code=502)


# ---------------------------------------------------------------------------------------------- user mode
class ChatIn(BaseModel):
    message: str
    session_id: str = "web"
    short_term: bool = True         # conversation history + working memory
    long_term: bool = True          # read from / write to long-term memory


@app.post("/api/chat")
def chat(body: ChatIn):
    text = body.message.strip()
    if not text:
        raise HTTPException(400, "message is empty")
    t0 = time.perf_counter()
    with _chat_lock:
        res = rt().process_message(text, body.session_id, short_term=body.short_term, long_term=body.long_term)
    ms = round((time.perf_counter() - t0) * 1000)
    b = res.bundle
    _latency.append({"ts": time.time(), "ms": ms})
    del _latency[:-500]
    return {
        "response": res.display, "trace_id": b.trace_id, "latency_ms": ms, "model": mem().settings.llm.model,
        "intent": b.plan.intent if b.plan else None,
        "memories": [{"memory_id": s["memory_id"], "tag": s["tag"], "type": s["type"], "content": s["content"],
                      "score": round(float(s["score"]), 3), "cited": s["tag"] in res.used_tags} for s in b.selected],
        "not_found": [{"what": n.what, "type": n.type.value} for n in b.not_found],
        "receipt": _receipt_json(res.receipt),
        "working": res.working.trace() if res.working is not None else None,
        "degraded": b.degraded,
        "short_term": body.short_term, "long_term": body.long_term,
    }


class FeedbackIn(BaseModel):
    memory_id: str
    kind: str                       # up | down | wrong
    trace_id: Optional[str] = None
    text: Optional[str] = None      # correction text for "wrong"
    session_id: str = "web"


@app.post("/api/feedback")
def feedback(body: FeedbackIn):
    m = mem()
    if m.store.get_memory(body.memory_id) is None:
        raise HTTPException(404, "unknown memory")
    if body.kind not in ("up", "down", "wrong"):
        raise HTTPException(400, "kind must be up, down or wrong")
    with _chat_lock:
        m.apply_feedback(body.trace_id, body.kind, body.memory_id, body.text)
        out: dict[str, Any] = {"recorded": body.kind}
        if body.kind == "wrong" and body.text and body.text.strip():
            out["correction"] = _correct(body.memory_id, body.text, body.session_id)
    return out


def _correct(memory_id: str, text: str, session_id: str) -> Any:
    m = mem()
    turn = m.add_turn(Turn(role="user", text=f"Correction: {text.strip()}", session_id=session_id))
    return _receipt_json(m.write_turn(turn, mode="sync"))


@app.get("/api/memories")
def memories(type: Optional[str] = None, status: Optional[str] = None, q: Optional[str] = None, limit: int = 300):
    sql, args = "SELECT * FROM memories WHERE status != 'tombstoned'", []
    if type:
        sql += " AND type=?"
        args.append(type)
    if status:
        sql += " AND status=?"
        args.append(status)
    if q:
        sql += " AND content LIKE ?"
        args.append(f"%{q}%")
    rows = mem().store.q(sql + " ORDER BY created_at DESC LIMIT ?", (*args, min(limit, 1000)))
    return [_memory_row(dict(r)) for r in rows]


@app.get("/api/memories/search")
def search(q: str, session_id: str = "web"):
    """What retrieval would hand the LLM for this question (no answer is generated)."""
    b = mem().retrieve_context(q, session_id)
    return {"intent": b.plan.intent, "selected": b.selected,
            "not_found": [{"what": n.what, "type": n.type.value} for n in b.not_found], "context": b.text}


@app.get("/api/memories/{mid}")
def memory_detail(mid: str):
    m = mem().store.get_memory(mid)
    if m is None or m["status"] == Status.TOMBSTONED.value:
        raise HTTPException(404, "unknown memory")
    out = _memory_row(m)
    out.update(details={k: v for k, v in m["details"].items() if k != "memory_id"}, cues=m["cues"],
               events=mem().store.events(memory_id=mid, limit=100),
               relationships=_safe(lambda: mem().graph.find_related_memories(mid, depth=1, active_only=False), []),
               evidence=[dict(r) for r in mem().store.q(
                   "SELECT source_type, evidence_content, created_at FROM memory_evidence WHERE memory_id=? "
                   "ORDER BY created_at DESC LIMIT 20", (mid,))])
    return out


def _safe(fn, default):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        log.warning("%s", e)
        return default


class TextIn(BaseModel):
    text: str
    session_id: str = "web"


@app.post("/api/memories/{mid}/correct")
def correct(mid: str, body: TextIn):
    if mem().store.get_memory(mid) is None:
        raise HTTPException(404, "unknown memory")
    with _chat_lock:
        mem().apply_feedback(None, "wrong", mid, body.text)
        return {"correction": _correct(mid, body.text, body.session_id)}


@app.delete("/api/memories/{mid}")
def forget(mid: str):
    m = mem()
    if m.store.get_memory(mid) is None:
        raise HTTPException(404, "unknown memory")
    with _chat_lock:
        m.store.forget(mid)
        m.worker.drain()
    return {"forgotten": mid}


@app.post("/api/memories/{mid}/restore")
def restore(mid: str):
    with _chat_lock:
        mem().retention.restore(mid)
        mem().worker.drain()
    return {"restored": mid}


class PinIn(BaseModel):
    pinned: bool


@app.post("/api/memories/{mid}/pin")
def pin(mid: str, body: PinIn):
    with mem().store.tx() as c:
        c.execute("UPDATE memories SET pinned=? WHERE id=?", (int(body.pinned), mid))
    mem().store.event(mid, "pinned" if body.pinned else "unpinned", "user")
    return {"pinned": body.pinned}


@app.get("/api/stats")
def stats():
    st = mem().store
    by = {(t, s): n for t, s, n in st.q("SELECT type, status, COUNT(*) FROM memories GROUP BY type, status")}
    return {
        "model": mem().settings.llm.model,
        "memories": {t: sum(n for (tt, s), n in by.items() if tt == t and s == "active") for t in
                     ("episodic", "semantic", "procedural")},
        "archived": sum(n for (_, s), n in by.items() if s == "archived"),
        "superseded": sum(n for (_, s), n in by.items() if s == "superseded"),
    }


# ---------------------------------------------------------------------------------------------- research mode
@app.get("/api/research/events")
def events(type: Optional[str] = None, memory_id: Optional[str] = None, limit: int = 200):
    evs = mem().store.events(memory_id=memory_id, event_type=type, limit=min(limit, 1000))
    ids = sorted({e["memory_id"] for e in evs if e["memory_id"]})
    tags = {mid: _tag(m) for mid, m in mem().store.get_memories(ids).items()} if ids else {}
    for e in evs:
        e.pop("metadata_json", None)
        e["tag"] = tags.get(e["memory_id"])
    return evs


@app.get("/api/research/event_types")
def event_types():
    return [{"type": t, "count": n} for t, n in
            mem().store.q("SELECT event_type, COUNT(*) FROM memory_events GROUP BY event_type ORDER BY 2 DESC")]


@app.get("/api/research/traces")
def traces(limit: int = 30):
    out = []
    for r in mem().store.q("SELECT * FROM retrieval_log ORDER BY ts DESC, rowid DESC LIMIT ?", (min(limit, 200),)):
        d = dict(r)
        plan = json.loads(d.get("plan") or "{}")
        router = json.loads(d.get("router") or "{}")
        cands = json.loads(d.get("candidates") or "[]")
        out.append({
            "id": d["id"], "ts": d["ts"], "query": d["query"], "intent": plan.get("intent"),
            "subqueries": plan.get("subqueries"), "tier": plan.get("tier"),
            "answer": (d.get("answer") or "")[:600], "used": json.loads(d.get("used_ids") or "[]"),
            "context_tokens": d.get("context_tokens"),
            "not_found": json.loads(d.get("not_found") or "[]"),
            "budgets": {k: {"weight": v.get("weight"), "threshold": v.get("threshold")} for k, v in router.items()
                        if isinstance(v, dict) and "weight" in v},
            "signals": router.get("graph", {}),
            "candidates": [{k: c.get(k) for k in ("tag", "type", "relevance", "dense", "lexical", "score",
                                                  "selected", "drop", "hits")} for c in cands[:15]],
        })
    return out


@app.get("/api/research/learning")
def learning():
    m = mem()
    models = [{**dict(r), "metrics": json.loads(r["metrics"] or "{}")} for r in m.store.q(
        "SELECT version, active, created_at, metrics FROM attention_models ORDER BY created_at DESC LIMIT 30")] \
        if _has_col(m.store, "attention_models", "created_at") else \
        [{**dict(r), "metrics": json.loads(r["metrics"] or "{}")} for r in m.store.q(
            "SELECT version, active, metrics FROM attention_models ORDER BY rowid DESC LIMIT 30")]
    fw = m.fw.stats() if m.fw is not None else None
    fw_hist = [dict(r) for r in m.store.q("SELECT ts, reason, n_updates, w_norm, interference FROM fast_learning_states "
                                          "ORDER BY ts DESC LIMIT 50")]
    def last(kind):
        e = m.store.events(event_type=kind, limit=1)
        return e[0]["metadata"] if e else None
    return {
        "fast_weights": {"enabled": m.fw is not None, "stats": fw, "history": fw_hist,
                         "rule": m.settings.fast_weights.rule},
        "ranker": {"active": m.ranker.active, "version": m.ranker.version, "alpha": m.ranker.alpha,
                   "last_training": last("ranker_trained")},
        "representation": {"active": m.repr.active, "version": m.repr.version, "beta": m.repr.beta,
                           "last_training": last("representation_trained")},
        "retention": {"active": m.retention_model.active, "version": m.retention_model.version,
                      "gamma": m.retention_model.gamma, "last_training": last("retention_model_trained"),
                      "last_pass": last("retention_pass")},
        "classifier": {"enabled": m.writer.classifier is not None},
        "sleep": {"last": last("sleep_cycle") or last("sleep"), "due": list(m.sleep_due())},
        "models": models,
    }


@app.get("/api/research/llm")
def llm_keys():
    """Key router health (per key, by env-var name: calls, rate limits, resting time; never the keys) and token
    usage: last 24 h and all time from the llm_usage table, plus tokens in the last minute per model."""
    m = mem()
    live = m.llm.stats() if hasattr(m.llm, "stats") else {"keys": []}
    usage_all = m.llm_usage(hours=None)
    answers = (usage_all["by_purpose"].get("answer") or {}).get("calls", 0)
    return {**live,
            "usage_24h": m.llm_usage(hours=24.0),
            "usage_all": usage_all,
            "tokens_per_message": round(usage_all["total"]["total_tokens"] / answers) if answers else None,
            "last_minute": (live.get("usage") or {}).get("last_minute", {}),
            "limits": m.settings.llm.token_limits}


def _has_col(store, table, col) -> bool:
    return any(r[1] == col for r in store.q(f"PRAGMA table_info({table})"))


@app.get("/api/research/metrics")
def metrics():
    st = mem().store
    one = lambda sql, a=(): st.q(sql, a)[0][0] or 0  # noqa: E731
    answered = one("SELECT COUNT(*) FROM retrieval_log WHERE answer IS NOT NULL")
    cited = one("SELECT COUNT(*) FROM retrieval_log WHERE used_ids IS NOT NULL AND used_ids != '[]'")
    abstained = one("SELECT COUNT(*) FROM retrieval_log WHERE not_found IS NOT NULL AND not_found != '[]'")
    fb = {k: n for k, n in st.q("SELECT kind, COUNT(*) FROM feedback GROUP BY kind")}
    ev = {k: n for k, n in st.q("SELECT event_type, COUNT(*) FROM memory_events GROUP BY event_type")}
    lat = [x["ms"] for x in _latency]
    lat_sorted = sorted(lat)
    pct = lambda p: lat_sorted[min(len(lat_sorted) - 1, int(p * len(lat_sorted)))] if lat_sorted else None  # noqa: E731
    reports = sorted((Path(__file__).resolve().parent.parent / "eval" / "reports").glob("*.json"))
    last_eval = None
    if reports:
        try:
            data = json.loads(reports[-1].read_text(encoding="utf-8"))
            last_eval = {"file": reports[-1].name, "summary": data.get("summary") or data.get("meta")}
        except Exception:  # noqa: BLE001
            pass
    return {
        "retrievals": one("SELECT COUNT(*) FROM retrieval_log"), "answered": answered,
        "citation_rate": round(cited / answered, 3) if answered else None,
        "abstention_rate": round(abstained / answered, 3) if answered else None,
        "avg_context_tokens": round(float(one("SELECT AVG(context_tokens) FROM retrieval_log")), 1),
        "feedback": fb,
        "memory_ops": {k: ev.get(k, 0) for k in ("created", "reinforced", "superseded", "archived", "restored",
                                                 "forgotten", "decayed", "retrieved", "fast_weight_update",
                                                 "relationship_created")},
        "latency_ms": {"n": len(lat), "p50": pct(0.5), "p90": pct(0.9)},
        "last_eval": last_eval,
    }


@app.post("/api/sleep")
def sleep():
    with _chat_lock:
        rep = mem().sleep()
    if rep is None:
        return {"status": "already sleeping"}
    return {"summary": rep.summary(), "learners": json.loads(json.dumps(rep.learners, default=str)),
            "consolidated": rep.consolidated, "rejected": rep.rejected[:10]}


@app.post("/api/short_term/clear")
def clear_short_term():
    """Wipe working memory (threads, containers, checkpoints). Long-term memory is kept."""
    with _chat_lock:
        counts = mem().wm.clear()
    return {"cleared": counts}


@app.get("/api/ready")
def ready():
    return {"ready": _rt is not None}


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))
