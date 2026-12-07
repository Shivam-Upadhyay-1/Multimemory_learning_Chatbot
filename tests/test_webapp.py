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
