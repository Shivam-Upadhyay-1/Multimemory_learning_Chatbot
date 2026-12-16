"""Backend API (webapp/server.py): user mode (chat, memories, feedback, correct, pin, forget, restore) and research
mode endpoints, against a test engine (scripted LLM, hash embedder, in-memory index)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from conftest import ScriptedLLM, make_settings
from memory.embedder import HashEmbedder
from memory.runtime import RagRuntime
from memory.service import MemoryService
from memory.store_sqlite import SQLiteStore
from memory.vector_index import FakeIndex

TEAL = "Remember that my favourite colour is teal."
SCRIPT = {TEAL: [dict(type="semantic", content="The user's favourite colour is teal.", confidence=0.95,
                      fact_key="favourite_colour", value="teal", modality="asserted",
                      cues=["what is my favourite colour?"])]}


@pytest.fixture
def client(tmp_path):
    import webapp.server as server

    s = make_settings(tmp_path)
    svc = MemoryService(s, llm=ScriptedLLM(SCRIPT), embedder=HashEmbedder(), index=FakeIndex(),
                        store=SQLiteStore(s.paths.db), start_worker=False)
    server._rt = RagRuntime(svc)
    with TestClient(server.app) as c:
        yield c
    server._rt = None            # the app's shutdown closed the engine


def test_chat_saves_and_returns_receipt(client):
    r = client.post("/api/chat", json={"message": TEAL, "session_id": "t"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["response"] == "ok" and d["trace_id"] and d["latency_ms"] >= 0
    assert d["receipt"]["items"][0]["state"] in ("stored+indexed", "stored+pending")
    assert client.post("/api/chat", json={"message": "  "}).status_code == 400


def test_memory_list_detail_feedback_pin_forget(client):
    client.post("/api/chat", json={"message": TEAL, "session_id": "t"})
    mems = client.get("/api/memories").json()
    assert len(mems) == 1 and mems[0]["tag"].startswith("S:")
    mid = mems[0]["id"]
    det = client.get(f"/api/memories/{mid}").json()
    assert det["details"]["value"] == "teal" and det["events"] and "what is my favourite colour?" in det["cues"]
    assert client.get("/api/memories", params={"q": "teal"}).json()
    assert client.get("/api/memories", params={"type": "episodic"}).json() == []

    assert client.post("/api/feedback", json={"memory_id": mid, "kind": "up"}).json() == {"recorded": "up"}
    after = client.get(f"/api/memories/{mid}").json()
    assert after["reinforcement_count"] == 1                       # confirmed → reinforced (retention)
    assert client.post("/api/feedback", json={"memory_id": mid, "kind": "bogus"}).status_code == 400
    assert client.post("/api/feedback", json={"memory_id": "nope", "kind": "up"}).status_code == 404

    assert client.post(f"/api/memories/{mid}/pin", json={"pinned": True}).json()["pinned"] is True
    assert client.get(f"/api/memories/{mid}").json()["pinned"] == 1

    assert client.delete(f"/api/memories/{mid}").json() == {"forgotten": mid}
    assert client.get("/api/memories").json() == []
    assert client.get(f"/api/memories/{mid}").status_code == 404


def test_research_endpoints(client):
    client.post("/api/chat", json={"message": TEAL, "session_id": "t"})
    client.post("/api/chat", json={"message": "what is my favourite colour?", "session_id": "t"})
    m = client.get("/api/research/metrics").json()
    assert m["retrievals"] == 2 and m["answered"] == 2 and m["memory_ops"]["created"] == 1
    assert m["latency_ms"]["n"] >= 2
    tr = client.get("/api/research/traces").json()
    assert tr[0]["query"] == "what is my favourite colour?" and tr[0]["candidates"]
    assert any(e["event_type"] == "created" for e in client.get("/api/research/events").json())
    assert any(t["type"] == "created" for t in client.get("/api/research/event_types").json())
    ln = client.get("/api/research/learning").json()
    assert set(ln) >= {"fast_weights", "ranker", "representation", "retention", "sleep"}
    assert ln["ranker"]["active"] is False
    st = client.get("/api/stats").json()
    assert st["memories"]["semantic"] == 1
    assert client.post("/api/sleep").status_code == 200
    assert client.get("/").status_code == 200


def test_experiments_endpoints(client, tmp_path, monkeypatch):
    """L4: runs recorded in eval_runs (and older report files) are listed; detail by id; 404 for unknown ids."""
    import json

    import webapp.server as server
    reports = tmp_path / "reports"
    reports.mkdir()
    monkeypatch.setattr(server, "REPORTS_DIR", reports)
    report = {"meta": {"id": "20261217_101500", "ts": "2026-12-17T10:15:00", "system": "full", "model": "m",
                       "git_sha": "abc1234def", "complete": True, "args": {}},
              "results": [{"id": "s1", "category": "c", "run": 1, "errors": [], "steps": [
                  {"kind": "ask", "latency_s": 3.0, "reply_latency_s": 1.0,
                   "checks": [{"name": "answer_contains", "passed": True, "kind": "deterministic", "detail": ""}]}]}]}
    (reports / "20261217_101500.json").write_text(json.dumps(report), encoding="utf-8")
    old = {**report, "meta": {**report["meta"], "id": None, "ts": "2026-12-06T13:17:52", "git_sha": None}}
    (reports / "20261206_131752.json").write_text(json.dumps(old), encoding="utf-8")
    with server.mem().store.tx() as c:          # what eval/run_eval.py record_run() writes
        c.execute("INSERT INTO eval_runs(ts, git_sha, config, metrics) VALUES (?,?,?,?)",
                  ("2026-12-17T10:15:00", "abc1234def",
                   json.dumps({"id": "20261217_101500", "system": "full", "model": "m", "complete": True,
                               "scenarios": 1, "runs": 1}),
                   json.dumps({"answer_checks": {"passed": 1, "total": 1, "rate": 1.0}, "latency_s": {"mean": 1.0}})))
    runs = client.get("/api/research/experiments").json()
    assert [r["id"] for r in runs] == ["20261217_101500", "20261206_131752"]
    assert runs[0]["source"] == "eval_runs" and runs[0]["answer_checks"] == "1/1" and runs[0]["git_sha"] == "abc1234"
    assert runs[1]["source"] == "report" and runs[1]["reply_latency_mean_s"] == 1.0
    assert client.get("/api/research/experiments/20261217_101500").json()["meta"]["system"] == "full"
    assert client.get("/api/research/experiments/20991231_000000").status_code == 404
    assert client.get("/api/research/experiments/..%2Fsecrets").status_code == 404
    comp = client.get("/api/research/experiments/compare").json()
    assert {r["code"] for r in comp["rows"]} == {"abc1234", "untracked"}


def test_reply_latency_is_persisted(client):
    """L6: reply latency comes from message_timings, so it survives a restart; stage timings come back per message."""
    d = client.post("/api/chat", json={"message": TEAL, "session_id": "t"}).json()
    assert d["reply_ms"] <= d["latency_ms"] + 5 and "answer" in d["stages_ms"]
    m = client.get("/api/research/metrics").json()
    assert m["latency_ms"]["n"] == 1 and m["latency_ms"]["p50"] is not None
    t = client.get("/api/research/llm").json()["timings_24h"]
    assert t["reply_ms"]["n"] == 1 and "retrieval" in t["stages_ms"]


def test_users_are_isolated(client):
    """L5 option B: each user has an own store; forget / correct stay within one user; invalid ids are refused."""
    alice = {"user_id": "alice"}
    r = client.post("/api/chat", params=alice, json={"message": TEAL, "session_id": "a"})
    assert r.status_code == 200, r.text
    assert len(client.get("/api/memories", params=alice).json()) == 1
    assert client.get("/api/memories").json() == []                         # the default user saw nothing
    assert client.get("/api/memories", params={"user_id": "bob"}).json() == []
    client.post("/api/chat", json={"message": TEAL, "session_id": "d"})    # default user saves the same fact
    mine = client.get("/api/memories").json()[0]["id"]
    hers = client.get("/api/memories", params=alice).json()[0]["id"]
    assert client.get(f"/api/memories/{hers}").status_code == 404           # not visible across users
    assert client.delete(f"/api/memories/{hers}").status_code == 404        # cannot be forgotten across users
    assert client.post(f"/api/memories/{hers}/correct", json={"text": "blue"}).status_code == 404
    assert client.delete(f"/api/memories/{mine}").json() == {"forgotten": mine}
    assert len(client.get("/api/memories", params=alice).json()) == 1        # alice's memory untouched
    assert {"default", "alice"} <= set(client.get("/api/users").json()["users"])
    for bad in ("../x", "Alice", "a" * 33, "a b"):
        assert client.get("/api/memories", params={"user_id": bad}).status_code == 400


def test_user_store_paths(tmp_path):
    from memory.config import settings_for_user
    s = make_settings(tmp_path)
    u = settings_for_user(s, "alice")
    root = tmp_path / "users" / "alice"
    assert u.paths.db == str(root / "rag_memory.db") and u.fast_weights.path == str(root / "models" / "fw.pt")
    assert settings_for_user(s, "default").paths.db == s.paths.db
    with pytest.raises(ValueError):
        settings_for_user(s, "../evil")
