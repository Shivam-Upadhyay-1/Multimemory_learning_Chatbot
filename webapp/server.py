"""Backend API (Stage 5): one engine, two modes.

Every endpoint takes ?user_id=… (default "default"): each user has an isolated store — own database, vector index
and learned models under data/users/<user_id>/ (improvement plan L5, option B); the default user is the main store.

    User Mode      /api/chat  /api/feedback  /api/memories[...]  (inspect · correct · forget · restore · pin)
    Research Mode  /api/research/{events,event_types,traces,learning,llm,metrics}  /api/sleep
                   /api/research/experiments[/compare | /{run_id}]   (evaluation runs: A / B / C, ablations)

Every number shown in Research Mode is read from what the engine actually recorded (memory_events, retrieval_log,
feedback, attention_models, fast_learning_states) — nothing is simulated.

    python -m webapp.server            → http://127.0.0.1:8000
"""
from __future__ import annotations

import contextvars
import json
import logging
import os
import re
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

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from memory.llm import LLMError, QuotaExhausted  # noqa: E402
from memory.runtime import RagRuntime  # noqa: E402
from memory.schemas import TYPE_TAG, MemType, Status, Turn  # noqa: E402
from memory.web_adapter import _receipt_json  # noqa: E402

log = logging.getLogger("webapp")
STATIC = Path(__file__).resolve().parent / "static"
ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "eval" / "reports"     # evaluation reports (eval/run_eval.py); tests point this elsewhere

@asynccontextmanager
async def lifespan(_app):
    # load the embedder / engine in the background so the first message is not the slow one
    threading.Thread(target=rt, name="warmup", daemon=True).start()
    yield
    for r in [_rt, *_runtimes.values()]:
        if r is not None:
            r.close()
    _runtimes.clear()


app = FastAPI(title="Cognitive Memory Assistant", version="1.0", lifespan=lifespan)
_rt: Optional[RagRuntime] = None                  # the default user's engine (main store)
_runtimes: dict[str, RagRuntime] = {}               # other users' engines, created on first use
_rt_lock = threading.Lock()
_chat_locks: dict[str, threading.Lock] = {}        # one message at a time PER USER: each store has a single writer
_USER: contextvars.ContextVar[str] = contextvars.ContextVar("user_id", default="default")
# per-message reply / write latency and stage timings are persisted by the runtime (message_timings, L6)


@app.middleware("http")
async def _user_scope(request: Request, call_next):
    """?user_id=… selects the user's isolated store for this request (validated: it names a folder)."""
    from memory.config import DEFAULT_USER, USER_ID
    uid = request.query_params.get("user_id") or DEFAULT_USER
    if not USER_ID.fullmatch(uid):
        return JSONResponse({"error": "user id must be 1-32 characters: lowercase letters, digits, '-' or '_'",
                             "kind": "user"}, status_code=400)
    token = _USER.set(uid)
    try:
        return await call_next(request)
    finally:
        _USER.reset(token)


def _make_runtime(uid: str) -> RagRuntime:
    """A user's engine: own store, vector index, learned models and LLM accounting; the embedding model is shared
    (loaded once) with a per-store cache."""
    from memory.config import settings_for_user
    from memory.llm import PooledLLMClient, build_llm
    from memory.service import MemoryService
    from memory.store_sqlite import SQLiteStore
    base = rt("default").mem
    s = settings_for_user(base.settings, uid)
    store = SQLiteStore(s.resolve(s.paths.db))
    llm = build_llm(s) if isinstance(base.llm, PooledLLMClient) else base.llm   # own on_usage / events per store
    svc = MemoryService(s, llm=llm, embedder=base.embedder.for_store(store), store=store,
                        index=None if s.vector.backend != "fake" else type(base.index)(),
                        start_worker=base.worker._thread is not None)
    return RagRuntime(svc, show_citations=False)


def rt(user_id: Optional[str] = None) -> RagRuntime:
    global _rt
    uid = user_id or _USER.get()
    with _rt_lock:
        if uid == "default":
            if _rt is None:
                _rt = RagRuntime(show_citations=False)
            return _rt
    if uid not in _runtimes:
        made = _make_runtime(uid)           # outside the lock: building the default engine may need it
        with _rt_lock:
            if uid in _runtimes:
                made.close()
            else:
                _runtimes[uid] = made
    return _runtimes[uid]


def mem():
    return rt().mem


def chat_lock() -> threading.Lock:
    with _rt_lock:
        return _chat_locks.setdefault(_USER.get(), threading.Lock())


@app.get("/api/users")
def users():
    """Users with a store: the default user plus every folder under <main store>/users/."""
    from memory.config import USER_ID
    root = Path(rt("default").mem.settings.resolve(rt("default").mem.settings.paths.db)).parent / "users"
    found = sorted(p.name for p in root.iterdir() if p.is_dir() and USER_ID.fullmatch(p.name)) if root.exists() else []
    return {"current": _USER.get(), "users": ["default", *[u for u in found if u != "default"]]}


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
    with chat_lock():
        res = rt().process_message(text, body.session_id, short_term=body.short_term, long_term=body.long_term)
    ms = round((time.perf_counter() - t0) * 1000)
    b = res.bundle
    tm = res.timings or {}
    return {
        "response": res.display, "trace_id": b.trace_id, "latency_ms": ms, "model": mem().settings.llm.model,
        "reply_ms": round(tm["reply_s"] * 1000) if tm.get("reply_s") is not None else ms,
        "stages_ms": tm.get("stages_ms"),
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
    with chat_lock():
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
    with chat_lock():
        mem().apply_feedback(None, "wrong", mid, body.text)
        return {"correction": _correct(mid, body.text, body.session_id)}


@app.delete("/api/memories/{mid}")
def forget(mid: str):
    m = mem()
    if m.store.get_memory(mid) is None:
        raise HTTPException(404, "unknown memory")
    with chat_lock():
        m.store.forget(mid)
        m.worker.drain()
    return {"forgotten": mid}


@app.post("/api/memories/{mid}/restore")
def restore(mid: str):
    with chat_lock():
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
            "limits": m.settings.llm.token_limits,
            "timings_24h": _timings(24.0)}


def _timings(hours: Optional[float]) -> dict[str, Any]:
    """Reply / write latency and time per stage from message_timings + llm_usage (L6)."""
    from datetime import timedelta

    from memory.schemas import iso, utcnow
    since = iso(utcnow() - timedelta(hours=hours)) if hours else None
    try:
        return mem().store.timings_summary(since)
    except Exception as e:  # noqa: BLE001 — an older store without migration 009
        return {"error": str(e)}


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
    rep_ms = (_timings(None).get("reply_ms") or {})              # persisted reply latency (survives restarts)
    reports = sorted(REPORTS_DIR.glob("*.json"))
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
        "latency_ms": {"n": rep_ms.get("n", 0), "p50": rep_ms.get("p50"), "p90": rep_ms.get("p90"),
                       "mean": rep_ms.get("mean")},        # reply latency: message in → answer ready
        "last_eval": last_eval,
    }


# ---------------------------------------------------------------------------------------------- experiments (L4)
_RUN_ID = re.compile(r"^\d{8}_\d{6}$")


def _eval_module(name: str):
    sys.path.insert(0, str(ROOT / "eval"))
    import importlib
    return importlib.import_module(name)


def _run_row(rid: str, ts: Optional[str], cfg: dict[str, Any], m: dict[str, Any], source: str,
             git_sha: Optional[str] = None) -> dict[str, Any]:
    ac = m.get("answer_checks") or {}
    return {"id": rid, "ts": ts, "source": source, "system": cfg.get("system") or m.get("system"),
            "model": cfg.get("model") or m.get("model"), "ablations": cfg.get("ablations") or [],
            "scenarios": cfg.get("scenarios") or m.get("scenarios"), "runs": cfg.get("runs"),
            "complete": cfg.get("complete"), "partial": cfg.get("partial"), "strict": cfg.get("strict"),
            "git_sha": _eval_module("compare").short_sha(git_sha or cfg.get("git_sha")),
            "answer_checks": f"{ac.get('passed')}/{ac.get('total')}" if ac.get("total") else None,
            "answer_rate": ac.get("rate"), "recall_accuracy": (m.get("recall_accuracy") or {}).get("rate"),
            "reply_latency_mean_s": (m.get("latency_s") or {}).get("mean"),
            "tokens_per_turn": (m.get("tokens") or {}).get("per_turn")}


@app.get("/api/research/experiments")
def experiments():
    """Every evaluation run, newest first: rows of the store's eval_runs table (written by eval/run_eval.py), plus
    report files from before runs were recorded there."""
    rows, seen = [], set()
    for r in rt("default").mem.store.q("SELECT ts, git_sha, config, metrics FROM eval_runs ORDER BY id DESC"):  # runs live in the main store
        cfg, m = json.loads(r["config"] or "{}"), json.loads(r["metrics"] or "{}")
        rid = cfg.get("id") or r["ts"]
        seen.add(rid)
        rows.append(_run_row(rid, r["ts"], cfg, m, "eval_runs", r["git_sha"]))
    compute = None
    for f in sorted(REPORTS_DIR.glob("*.json"), reverse=True):
        if not _RUN_ID.match(f.stem) or f.stem in seen:
            continue
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            compute = compute or _eval_module("metrics").compute
            meta = data.get("meta", {})
            args = meta.get("args", {})
            cfg = {"system": meta.get("system"), "model": meta.get("model"), "ablations": meta.get("ablations"),
                   "runs": meta.get("runs"), "strict": meta.get("strict"), "git_sha": meta.get("git_sha"),
                   "complete": meta.get("complete", not any("quota" in e.lower() for r in data.get("results", [])
                                                            for e in r.get("errors", []))),
                   "partial": meta.get("partial", bool(args.get("only") or args.get("category") or args.get("file"))),
                   "scenarios": len({r["id"] for r in data.get("results", [])})}
            rows.append(_run_row(f.stem, meta.get("ts"), cfg, compute(data), "report"))
        except Exception as e:  # noqa: BLE001 — one broken file must not hide the rest
            log.warning("could not read report %s: %s", f.name, e)
    return sorted(rows, key=lambda r: r["ts"] or "", reverse=True)


@app.get("/api/research/experiments/compare")
def experiments_compare():
    """The comparison table of eval/compare.py: complete runs grouped by system, model, scenario set and code
    version, mean and min–max over runs, plus the per-category table."""
    return _eval_module("compare").build_comparison(REPORTS_DIR)


@app.get("/api/research/experiments/{run_id}")
def experiment(run_id: str):
    """The full report of one run (per-scenario, per-step results)."""
    f = REPORTS_DIR / f"{run_id}.json"
    if not _RUN_ID.match(run_id) or not f.exists():
        raise HTTPException(404, "unknown run")
    return json.loads(f.read_text(encoding="utf-8"))


@app.post("/api/sleep")
def sleep():
    with chat_lock():
        rep = mem().sleep()
    if rep is None:
        return {"status": "already sleeping"}
    return {"summary": rep.summary(), "learners": json.loads(json.dumps(rep.learners, default=str)),
            "consolidated": rep.consolidated, "rejected": rep.rejected[:10]}


@app.post("/api/short_term/clear")
def clear_short_term():
    """Wipe working memory (threads, containers, checkpoints). Long-term memory is kept."""
    with chat_lock():
        counts = mem().wm.clear()
    return {"cleared": counts}


@app.get("/api/ready")
def ready():
    return {"ready": _rt is not None}


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))
