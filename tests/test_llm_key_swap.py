"""LLM key router: calls are spread over every key in .env, a rate-limited key is skipped until its reset, the
daily-quota message is clear, and keys added to .env are picked up without a restart. Keys never leak."""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import httpx
import pytest

from memory.config import LLMSettings, discover_api_keys
from memory.llm import GrokClient, LLMError, PooledLLMClient, QuotaExhausted

OLD, NEW = "test-key-old", "test-key-new"
DAILY = ('{"error":{"message":"Rate limit reached for model `m` in organization `org_%s` service tier `on_demand` on '
         'tokens per day (TPD): Limit 200000, Used 199990, Requested 500. Please try again in 7m12.5s."}}')
MINUTE = ('{"error":{"message":"Rate limit reached for model `m` in organization `org_%s` on tokens per minute (TPM):'
          ' Limit 8000, Used 7990, Requested 500. Please try again in 2.5s."}}')
OK = {"choices": [{"message": {"content": "hello"}}]}
MSG = [{"role": "user", "content": "hi"}]


def _client(tmp_path, monkeypatch, env: dict[str, str], handler) -> PooledLLMClient:
    for name in [n for n in list(__import__("os").environ) if n.startswith("TEST_LLM_KEY")]:
        monkeypatch.delenv(name)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr("memory.llm.time.sleep", lambda s: None)
    s = LLMSettings(api_key_env="TEST_LLM_KEY", base_url="https://example.invalid/v1", model="m")
    c = GrokClient(SimpleNamespace(llm=s))
    c.http = httpx.Client(base_url="https://example.invalid/v1", transport=httpx.MockTransport(handler))
    c.env_path = tmp_path / ".env"
    c.env_path.write_text("".join(f"{k}={v}\n" for k, v in env.items()))
    c._env_mtime = c._env_stamp()
    return c


def _key(req: httpx.Request) -> str:
    return req.headers["authorization"].removeprefix("Bearer ")


# ---------------------------------------------------------------------------------------------- discovery
def test_discovers_single_numbered_and_list_keys_in_order_without_duplicates():
    env = {"G": "a", "G_2": "c", "G_1": "b", "G10": "d", "GS": "e, b ,f", "G_3": "", "OTHER": "x"}
    assert discover_api_keys("G", env) == [("G", "a"), ("G_1", "b"), ("G_2", "c"), ("G10", "d"),
                                           ("GS[1]", "e"), ("GS[3]", "f")]


def test_missing_keys_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("NOPE_KEY", raising=False)
    with pytest.raises(LLMError, match="NOPE_KEY_1"):
        PooledLLMClient(SimpleNamespace(llm=LLMSettings(api_key_env="NOPE_KEY")))


# ---------------------------------------------------------------------------------------------- routing
def test_calls_are_spread_evenly_over_all_keys(tmp_path, monkeypatch):
    seen = Counter()
    c = _client(tmp_path, monkeypatch, {f"TEST_LLM_KEY_{i}": f"k{i}" for i in range(1, 16)},
                lambda r: seen.update([_key(r)]) or httpx.Response(200, json=OK))
    for _ in range(30):
        assert c.chat(MSG) == "hello"
    assert len(seen) == 15 and set(seen.values()) == {2}


def test_rotation_is_strict_even_when_the_clock_does_not_move(tmp_path, monkeypatch):
    """Windows' clock ticks every ~15 ms: calls in one tick must still rotate key 1 → 2 → … → 15 → 1."""
    order = []
    c = _client(tmp_path, monkeypatch, {f"TEST_LLM_KEY_{i}": f"k{i}" for i in range(1, 16)},
                lambda r: order.append(_key(r)) or httpx.Response(200, json=OK))
    monkeypatch.setattr("memory.llm.time.time", lambda: 1000.0)
    for _ in range(45):
        c.chat(MSG)
    assert order == [f"k{i}" for i in range(1, 16)] * 3


def test_rotation_keeps_every_key_under_a_per_minute_limit(tmp_path, monkeypatch):
    """Mock Groq with a per-key limit of 2 requests/minute: 30 calls in one minute over 15 keys → no 429 at all,
    while a single key would be limited from the third call."""
    clock = [1000.0]
    window: dict[str, list[float]] = {}
    limited = []

    def groq(r):
        k = _key(r)
        recent = [x for x in window.get(k, []) if clock[0] - x < 60]
        if len(recent) >= 2:
            limited.append(k)
            return httpx.Response(429, text=MINUTE.replace("tokens per minute (TPM)", "requests per minute (RPM)")
                                  % k, headers={"retry-after": "30"})
        window[k] = recent + [clock[0]]
        return httpx.Response(200, json=OK)

    def tick():
        clock[0] += 1.5                               # 30 calls spread over 45 s: well inside one minute
        return clock[0]
    c = _client(tmp_path, monkeypatch, {f"TEST_LLM_KEY_{i}": f"k{i}" for i in range(1, 16)}, groq)
    monkeypatch.setattr("memory.llm.time.time", lambda: clock[0])
    for _ in range(30):
        tick()
        assert c.chat(MSG) == "hello"
    assert limited == []

    one = _client(tmp_path, monkeypatch, {"TEST_LLM_KEY_1": "solo"}, groq)
    one.chat(MSG); one.chat(MSG)
    with pytest.raises(QuotaExhausted, match="rate-limited"):
        one.chat(MSG)                                 # same per-minute limit, nothing to rotate to
    assert limited == ["solo"]


def test_limit_hit_switches_key_within_the_same_call(tmp_path, monkeypatch):
    """The changing mechanism: a 429 is not returned to the chat, the same call is re-sent on the next key."""
    seen = []

    def handler(r):
        seen.append(_key(r))
        return httpx.Response(429, text=MINUTE % _key(r)) if _key(r) in ("k1", "k2") else \
            httpx.Response(200, json=OK)
    c = _client(tmp_path, monkeypatch, {f"TEST_LLM_KEY_{i}": f"k{i}" for i in range(1, 5)}, handler)
    assert c.chat(MSG) == "hello"
    assert seen == ["k1", "k2", "k3"]


def test_rate_limited_key_is_skipped_until_reset(tmp_path, monkeypatch):
    seen = []

    def handler(r):
        seen.append(_key(r))
        return httpx.Response(429, text=MINUTE % "a") if _key(r) == "k1" else httpx.Response(200, json=OK)
    c = _client(tmp_path, monkeypatch, {"TEST_LLM_KEY_1": "k1", "TEST_LLM_KEY_2": "k2", "TEST_LLM_KEY_3": "k3"},
                handler)
    for _ in range(6):
        assert c.chat(MSG) == "hello"
    assert seen.count("k1") == 1                       # hit once, then resting; the call moved on immediately
    st = {k["label"]: k for k in c.stats()["keys"]}
    assert st["TEST_LLM_KEY_1"]["rate_limited"] == 1
    assert 0 < st["TEST_LLM_KEY_1"]["resting"]["m"]["seconds_left"] <= 2.5
    assert st["TEST_LLM_KEY_1"]["resting"]["m"]["reason"] == "minute"


def test_daily_limit_rests_only_that_model(tmp_path, monkeypatch):
    def handler(r):
        model = __import__("json").loads(r.content)["model"]
        if _key(r) == "k1" and model == "m":
            return httpx.Response(429, text=DAILY % "a")
        return httpx.Response(200, json=OK)
    c = _client(tmp_path, monkeypatch, {"TEST_LLM_KEY_1": "k1", "TEST_LLM_KEY_2": "k2"}, handler)
    c.chat(MSG)
    c.chat(MSG)
    st = c.stats()["keys"][0]
    assert st["resting"]["m"]["reason"] == "daily" and st["resting"]["m"]["seconds_left"] > 400
    assert "aux" not in st["resting"]
    calls_before = st["calls"]
    c.chat(MSG, model="aux")                           # other model: k1 is usable again
    c.chat(MSG, model="aux")
    assert c.stats()["keys"][0]["calls"] == calls_before + 1


def test_keys_of_one_groq_organisation_rest_together(tmp_path, monkeypatch):
    seen = []
    org = {"k1": "same", "k2": "same", "k3": "other"}

    def handler(r):
        seen.append(_key(r))
        return httpx.Response(429, text=DAILY % org[_key(r)]) if org[_key(r)] == "same" else \
            httpx.Response(200, json=OK)
    c = _client(tmp_path, monkeypatch, {"TEST_LLM_KEY_1": "k1", "TEST_LLM_KEY_2": "k2", "TEST_LLM_KEY_3": "k3"},
                handler)
    c.chat(MSG)                                        # k1 limited, org learned → k3 serves it
    for _ in range(4):
        c.chat(MSG)
    assert seen.count("k1") == 1 and seen.count("k2") <= 1    # k2 shares k1's limit once its org is known
    groups = {k["label"]: k["org_group"] for k in c.stats()["keys"]}
    assert groups["TEST_LLM_KEY_1"] == 1 and groups["TEST_LLM_KEY_3"] is None


def test_invalid_key_is_disabled_and_others_carry_on(tmp_path, monkeypatch):
    events = []
    c = _client(tmp_path, monkeypatch, {"TEST_LLM_KEY_1": "bad", "TEST_LLM_KEY_2": "k2"},
                lambda r: httpx.Response(401, text="invalid api key") if _key(r) == "bad"
                else httpx.Response(200, json=OK))
    c.on_event = lambda kind, meta: events.append((kind, meta))
    for _ in range(3):
        assert c.chat(MSG) == "hello"
    assert c.stats()["keys"][0]["disabled"].startswith("HTTP 401")
    assert events == [("llm_key_disabled", {"key": "TEST_LLM_KEY_1", "reason": "HTTP 401 (invalid or revoked key)"})]


def test_all_keys_invalid_is_an_llm_error_not_quota(tmp_path, monkeypatch):
    c = _client(tmp_path, monkeypatch, {"TEST_LLM_KEY_1": "a", "TEST_LLM_KEY_2": "b"},
                lambda r: httpx.Response(401, text="invalid api key"))
    with pytest.raises(LLMError, match="rejected") as e:
        c.chat(MSG)
    assert not isinstance(e.value, QuotaExhausted)


def test_short_wait_when_every_key_is_briefly_limited(tmp_path, monkeypatch):
    n = Counter()

    def handler(r):
        n[_key(r)] += 1
        return httpx.Response(429, text=MINUTE % _key(r)) if n[_key(r)] == 1 else httpx.Response(200, json=OK)
    slept = []
    c = _client(tmp_path, monkeypatch, {"TEST_LLM_KEY_1": "k1", "TEST_LLM_KEY_2": "k2"}, handler)
    monkeypatch.setattr("memory.llm.time.sleep", lambda s: slept.append(s))
    monkeypatch.setattr("memory.llm.time.time", lambda: 1000.0 + 3.0 * len(slept))   # sleeping moves the clock
    assert c.chat(MSG) == "hello"
    assert slept and max(slept) <= 2.5


def test_stats_and_events_never_contain_keys(tmp_path, monkeypatch):
    events = []
    c = _client(tmp_path, monkeypatch, {"TEST_LLM_KEY_1": "secret-aaa", "TEST_LLM_KEY_2": "secret-bbb"},
                lambda r: httpx.Response(429, text=DAILY % "x"))
    c.on_event = lambda kind, meta: events.append((kind, meta))
    with pytest.raises(QuotaExhausted) as e:
        c.chat(MSG)
    blob = repr(c.stats()) + repr(events) + str(e.value) + repr(c.pool.keys)
    assert "secret-" not in blob


# ---------------------------------------------------------------------------------------------- quota + .env reload
def test_quota_message_is_clear(tmp_path, monkeypatch):
    c = _client(tmp_path, monkeypatch, {"TEST_LLM_KEY": OLD}, lambda r: httpx.Response(429, text=DAILY % "a"))
    with pytest.raises(QuotaExhausted) as e:
        c.chat(MSG)
    msg = str(e.value)
    assert "Daily limit reached" in msg and "TEST_LLM_KEY_1" in msg and "7m" in msg and OLD not in msg


def test_fresh_key_in_env_is_used_without_restart(tmp_path, monkeypatch):
    c = _client(tmp_path, monkeypatch, {"TEST_LLM_KEY": OLD},
                lambda r: httpx.Response(429, text=DAILY % "a") if _key(r) == OLD else httpx.Response(200, json=OK))
    with pytest.raises(QuotaExhausted):
        c.chat(MSG)
    c.env_path.write_text(f"TEST_LLM_KEY={NEW}\n")     # the user drops in a fresh key
    assert c.chat(MSG) == "hello"
    assert [k.label for k in c.pool.keys] == ["TEST_LLM_KEY"]


def test_keys_added_to_env_join_the_pool_and_keep_existing_state(tmp_path, monkeypatch):
    c = _client(tmp_path, monkeypatch, {"TEST_LLM_KEY_1": "k1"},
                lambda r: httpx.Response(429, text=DAILY % "a") if _key(r) == "k1" else httpx.Response(200, json=OK))
    with pytest.raises(QuotaExhausted):
        c.chat(MSG)
    c.env_path.write_text("TEST_LLM_KEY_1=k1\nTEST_LLM_KEY_2=k2\n")
    assert c.chat(MSG) == "hello"
    st = {k["label"]: k for k in c.stats()["keys"]}
    assert set(st) == {"TEST_LLM_KEY_1", "TEST_LLM_KEY_2"}
    assert st["TEST_LLM_KEY_1"]["resting"]["m"]["reason"] == "daily"    # still resting after the reload
