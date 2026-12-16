"""LLM token usage: every successful call's `usage` is counted by model, purpose and key, persisted in llm_usage,
summarised for the Research view (with the daily budget left) and measured per scenario by the eval runner."""
from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace

import httpx
import pytest
from pydantic import BaseModel

from conftest import make_settings
from memory.config import LLMSettings
from memory.embedder import HashEmbedder
from memory.llm import PooledLLMClient, usage_delta
from memory.runtime import RagRuntime
from memory.service import MemoryService
from memory.store_sqlite import SQLiteStore
from memory.vector_index import FakeIndex

MSG = [{"role": "user", "content": "hi"}]


def _reply(content: str, prompt=100, completion=20, reasoning=5) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}],
                                     "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                                               "total_tokens": prompt + completion,
                                               "completion_tokens_details": {"reasoning_tokens": reasoning}}})


def _groq(r: httpx.Request) -> httpx.Response:
    body = json.loads(r.content)
    if body.get("response_format"):                   # structured calls (extraction etc.)
        return _reply('{"records": []}', prompt=300, completion=10)
    return _reply("Noted.", prompt=100, completion=20)


def _client(monkeypatch, settings_llm: LLMSettings, handler=_groq, keys=("k1", "k2")) -> PooledLLMClient:
    for i, k in enumerate(keys, 1):
        monkeypatch.setenv(f"{settings_llm.api_key_env}_{i}", k)
    c = PooledLLMClient(SimpleNamespace(llm=settings_llm))
    c.http = httpx.Client(base_url="https://example.invalid/v1", transport=httpx.MockTransport(handler))
    c.env_path = c.env_path.parent / "no-such-.env"   # never read the real .env in tests
    c._env_mtime = c._env_stamp()
    return c


def _llm_settings(env="TUSAGE_KEY") -> LLMSettings:
    return LLMSettings(api_key_env=env, base_url="https://example.invalid/v1", model="big", aux_model="small")


# ---------------------------------------------------------------------------------------------- client meter
def test_usage_is_counted_by_model_purpose_and_key(monkeypatch):
    c = _client(monkeypatch, _llm_settings())
    got = []
    c.on_usage = got.append

    class TopicRoute(BaseModel):                       # schema name → purpose label "topic_tiebreak"
        records: list = []

    class SomethingNew(BaseModel):                     # unknown schema → its own name
        records: list = []
    c.chat(MSG)
    c.chat_json(MSG, TopicRoute, model="small")
    c.chat_json(MSG, SomethingNew)
    u = c.usage()
    assert u["by_model"]["big"]["calls"] == 2 and u["by_model"]["small"]["total_tokens"] == 310
    assert set(u["by_purpose"]) == {"answer", "topic_tiebreak", "SomethingNew"}
    ans = dict(u["by_purpose"]["answer"])
    assert ans.pop("latency_ms") >= 0 and ans.pop("wait_ms") == 0     # LLM time / rate-limit wait per purpose (L6)
    assert ans == {"calls": 1, "prompt_tokens": 100, "completion_tokens": 20, "reasoning_tokens": 5,
                   "total_tokens": 120}
    assert set(u["by_key"]) == {"TUSAGE_KEY_1", "TUSAGE_KEY_2"}
    assert u["last_minute"]["big"] == 430
    assert [g["purpose"] for g in got] == ["answer", "topic_tiebreak", "SomethingNew"]
    assert got[0]["key"] == "TUSAGE_KEY_1" and got[0]["latency_ms"] >= 0 and "k1" not in repr(got)


def test_failed_attempts_are_not_counted(monkeypatch):
    def handler(r):
        if r.headers["authorization"].endswith("k1"):
            return httpx.Response(429, text="Rate limit ... tokens per minute (TPM) ... Please try again in 3s.")
        return _groq(r)
    c = _client(monkeypatch, _llm_settings("TUSAGE_FAIL"), handler)
    c.chat(MSG)
    u = c.usage()
    assert u["by_model"]["big"]["calls"] == 1 and list(u["by_key"]) == ["TUSAGE_FAIL_2"]


def test_usage_delta_leaves_out_the_eval_judge():
    before = {"by_purpose": {"answer": {"calls": 1, "prompt_tokens": 10, "completion_tokens": 5,
                                        "reasoning_tokens": 0, "total_tokens": 15}}}
    after = {"by_purpose": {"answer": {"calls": 3, "prompt_tokens": 30, "completion_tokens": 15,
                                       "reasoning_tokens": 2, "total_tokens": 45},
                            "eval_judge": {"calls": 1, "prompt_tokens": 500, "completion_tokens": 50,
                                           "reasoning_tokens": 0, "total_tokens": 550}}}
    d = usage_delta(before, after)
    assert d["total_tokens"] == 30 and d["calls"] == 2
    assert d["by_purpose"]["eval_judge"]["total_tokens"] == 550      # listed, not counted


# ---------------------------------------------------------------------------------------------- persisted + API
@pytest.fixture
def engine(tmp_path, monkeypatch):
    s = make_settings(tmp_path)
    s.working.llm_tiebreak = False
    s.llm = _llm_settings("TUSAGE_SVC")
    s.llm.token_limits = {"big": {"per_day": 1000, "per_minute": 100}}
    llm = _client(monkeypatch, s.llm)
    svc = MemoryService(s, llm=llm, embedder=HashEmbedder(), index=FakeIndex(), store=SQLiteStore(s.paths.db),
                        start_worker=False)
    yield svc
    try:
        svc.close()
    except sqlite3.ProgrammingError:                  # the web app's shutdown already closed it
        pass


def test_chat_message_usage_is_persisted_and_summarised(engine):
    rt = RagRuntime(engine)
    rt.process_message("I just started learning Rust.", "s1")
    rows = engine.store.q("SELECT key_label, model, purpose, prompt_tokens, completion_tokens, reasoning_tokens, "
                          "total_tokens FROM llm_usage ORDER BY id")
    purposes = [r["purpose"] for r in rows]
    assert "answer" in purposes and "extraction" in purposes
    ans = rows[purposes.index("answer")]
    assert (ans["model"], ans["prompt_tokens"], ans["completion_tokens"], ans["reasoning_tokens"]) == \
        ("big", 100, 20, 5)
    assert all(r["key_label"].startswith("TUSAGE_SVC_") for r in rows)

    day = engine.llm_usage(24.0)
    big = day["by_model"]["big"]
    assert big["capacity"] == 2000                     # 1000 per account × 2 keys
    assert big["left"] == 2000 - big["total_tokens"]
    assert day["total"]["calls"] == len(rows)
    assert engine.llm_usage(None)["total"]["total_tokens"] == sum(r["total_tokens"] for r in rows)


def test_research_endpoint_reports_usage(engine):
    from fastapi.testclient import TestClient
    import webapp.server as server

    server._rt = RagRuntime(engine)
    try:
        with TestClient(server.app) as c:
            assert c.post("/api/chat", json={"message": "My sister lives in Kyoto.", "session_id": "t"}).status_code == 200
            d = c.get("/api/research/llm").json()
    finally:
        server._rt = None
    assert d["usage_24h"]["total"]["calls"] >= 2 and d["tokens_per_message"] > 0
    assert d["usage_24h"]["by_model"]["big"]["capacity"] == 2000
    assert d["limits"] == {"big": {"per_day": 1000, "per_minute": 100}}
    assert {k["label"] for k in d["keys"]} == {"TUSAGE_SVC_1", "TUSAGE_SVC_2"}
    assert "k1" not in json.dumps(d["keys"])
