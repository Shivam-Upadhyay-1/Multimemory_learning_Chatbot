"""Daily quota: the client says so clearly, and picks up a fresh key from .env without a restart."""
from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from memory.config import LLMSettings
from memory.llm import GrokClient, QuotaExhausted

OLD, NEW = "test-key-old", "test-key-new"


def _handler(req: httpx.Request) -> httpx.Response:
    if req.headers.get("authorization") == f"Bearer {OLD}":
        return httpx.Response(429, text='{"error":{"message":"Rate limit reached ... tokens per day (TPD) ..."}}')
    return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", OLD)
    s = LLMSettings(api_key_env="TEST_LLM_KEY", base_url="https://example.invalid/v1", model="m")
    c = GrokClient(SimpleNamespace(llm=s))
    c.http = httpx.Client(base_url="https://example.invalid/v1", transport=httpx.MockTransport(_handler),
                          headers={"Authorization": f"Bearer {OLD}"})
    c.env_path = tmp_path / ".env"
    c.env_path.write_text(f"TEST_LLM_KEY={OLD}\n")
    c._env_mtime = c._env_stamp()
    return c


def test_quota_message_is_clear(client):
    with pytest.raises(QuotaExhausted) as e:
        client.chat([{"role": "user", "content": "hi"}])
    msg = str(e.value)
    assert "Daily limit reached" in msg and "TEST_LLM_KEY" in msg and OLD not in msg


def test_fresh_key_in_env_is_used_without_restart(client):
    with pytest.raises(QuotaExhausted):
        client.chat([{"role": "user", "content": "hi"}])
    client.env_path.write_text(f"TEST_LLM_KEY={NEW}\n")     # the user drops in a fresh key
    assert client.chat([{"role": "user", "content": "hi"}]) == "hello"
    assert client.http.headers["Authorization"] == f"Bearer {NEW}"
