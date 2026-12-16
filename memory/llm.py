"""LLM client: OpenAI-compatible chat completions (Groq by default; xAI or any compatible endpoint via
`llm.provider` / `llm.base_url` in config/settings.yaml or env), routed over a pool of API keys.

Key router (`KeyPool`): every key in .env — GROQ_API_KEY, GROQ_API_KEY_1 … GROQ_API_KEY_N, or a comma list in
GROQ_API_KEYS — is used. Each call goes to the least-busy, least-recently-used key; a key that gets a 429 rests
for that model until its reset time (per-minute or daily) and the call moves straight on to the next key, so a
rate limit costs one fast extra request instead of a wait. Keys of the same Groq organisation rest together
(Groq limits are per organisation). 401 disables a key until .env changes. .env is re-read when it changes.

Token usage: every successful call's `usage` (prompt / completion / reasoning tokens) is counted by model, purpose
(answer, extraction, query_rewrite, topic_tiebreak, wm_summary, sleep, …) and key in `UsageMeter`, and handed to
`on_usage` (MemoryService persists it in `llm_usage`; the eval runner puts it in its reports).

`chat_json()` asks for schema-constrained output (response_format=json_schema), falls back to
json_object if the endpoint rejects the schema, validates with Pydantic and retries with the
validation error fed back (W3).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class QuotaExhausted(LLMError):
    """Every key in the pool is at its limit for this model. Keys added to .env are picked up on the next call."""


class LLM(Protocol):
    def chat(self, messages: list[dict], *, temperature: Optional[float] = None,
             model: Optional[str] = None, max_tokens: int = 1024) -> str: ...

    def chat_json(self, messages: list[dict], schema: type[T], *, temperature: float = 0.0,
                  model: Optional[str] = None) -> T: ...


def _extract_json(text: str) -> str:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
    return text[start:] if start > 0 else text


# which part of the system made a call: chat_json schema → purpose label (plain chat() calls are "answer")
PURPOSES = {
    "ExtractionResult": "extraction", "LLMQueryPlan": "query_rewrite", "TopicRoute": "topic_tiebreak",
    "CheckpointSummary": "wm_summary", "ConsolidationProposal": "sleep", "Verdict": "eval_judge",
    "Batch": "classifier_data",
}


def usage_of(data: dict) -> dict:
    """Token counts from an OpenAI-compatible response (`usage`), incl. gpt-oss hidden reasoning tokens."""
    u = data.get("usage") or {}
    prompt, completion = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
    details = u.get("completion_tokens_details") or {}
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": int(u.get("total_tokens") or prompt + completion),
            "reasoning_tokens": int(details.get("reasoning_tokens") or 0)}


class UsageMeter:
    """Running token totals (since start) by model, purpose and key, plus a 60 s window per model."""

    FIELDS = ("calls", "prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens", "latency_ms",
              "wait_ms")      # wait_ms: time spent waiting for a key that was not rate-limited (L6)

    def __init__(self):
        self._lock = threading.Lock()
        self.by_model: dict[str, dict] = {}
        self.by_purpose: dict[str, dict] = {}
        self.by_key: dict[str, dict] = {}
        self._window: dict[str, list[tuple[float, int]]] = {}

    def _add(self, table: dict, name: str, u: dict) -> None:
        row = table.setdefault(name, dict.fromkeys(self.FIELDS, 0))
        row["calls"] += 1
        for f in self.FIELDS[1:]:
            row[f] += u.get(f, 0)

    def add(self, key: str, model: str, purpose: str, u: dict, now: float) -> None:
        with self._lock:
            self._add(self.by_model, model, u)
            self._add(self.by_purpose, purpose, u)
            self._add(self.by_key, key, u)
            w = [x for x in self._window.get(model, []) if now - x[0] < 60] + [(now, u.get("total_tokens", 0))]
            self._window[model] = w

    def snapshot(self) -> dict:
        now = time.time()
        with self._lock:
            return {"by_model": {k: dict(v) for k, v in self.by_model.items()},
                    "by_purpose": {k: dict(v) for k, v in self.by_purpose.items()},
                    "by_key": {k: dict(v) for k, v in self.by_key.items()},
                    "last_minute": {m: sum(n for ts, n in w if now - ts < 60) for m, w in self._window.items()}}


def usage_delta(before: dict, after: dict, exclude: tuple[str, ...] = ("eval_judge",)) -> dict:
    """Tokens spent between two UsageMeter snapshots, by purpose, plus a total that leaves out `exclude`
    (the eval judge is measurement, not the system's cost)."""
    out: dict = {"by_purpose": {}}
    for p, row in after["by_purpose"].items():
        prev = before["by_purpose"].get(p, {})
        d = {f: row.get(f, 0) - prev.get(f, 0) for f in UsageMeter.FIELDS}   # older snapshots lack latency_ms
        if d["calls"]:
            out["by_purpose"][p] = d
    kept = [d for p, d in out["by_purpose"].items() if p not in exclude]
    for f in UsageMeter.FIELDS:
        out[f] = sum(d[f] for d in kept)
    return out


# ---------------------------------------------------------------------------------------------- key pool
_RETRY_IN = re.compile(r"try again in\s+((?:\d+(?:\.\d+)?(?:ms|h|m|s))+)", re.I)
_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_ORG = re.compile(r"organization\s+`?(org_[A-Za-z0-9]+)`?")


def _duration_s(text: str) -> Optional[float]:
    """'7m12.5s' / '2.3s' / '450ms' / '1h2m' → seconds (Groq's retry hints and x-ratelimit-reset-* headers)."""
    parts = _DURATION_PART.findall(text or "")
    if not parts:
        return None
    mult = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}
    return sum(float(n) * mult[u] for n, u in parts)


def _retry_after_s(r: httpx.Response) -> Optional[float]:
    m = _RETRY_IN.search(r.text)
    if m:                                   # the body names the exact limit's reset (best for daily limits)
        return _duration_s(m.group(1))
    try:
        return float(r.headers["retry-after"])
    except (KeyError, ValueError):
        return None


def _is_daily(text: str) -> bool:
    return "per day" in text or "(TPD)" in text or "(RPD)" in text


def _est_tokens(payload: dict) -> int:
    chars = sum(len(str(m.get("content") or "")) for m in payload.get("messages", []))
    return chars // 4 + int(payload.get("max_tokens") or 0) // 4


def _fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:12]


@dataclass
class _Key:
    label: str                                  # env-var name, safe to show
    key: str = field(repr=False)                # never logged, never returned
    fp: str = ""
    org: Optional[str] = None                   # Groq organisation (learned from 429 bodies); limits are per org
    disabled: Optional[str] = None              # e.g. "HTTP 401 (invalid key)" — skipped until .env changes
    in_flight: int = 0
    last_used: float = 0.0                      # wall time, for the dashboard
    turn: int = 0                               # rotation order: the key used longest ago has the lowest
    calls: int = 0
    ok: int = 0
    rate_limited: int = 0
    errors: int = 0
    until: dict = field(default_factory=dict)   # model → wall time this key may be used again for it
    why: dict = field(default_factory=dict)     # model → "daily" | "minute" | "forbidden"
    budget: dict = field(default_factory=dict)  # model → (remaining tokens this minute, reset wall time)


class KeyPool:
    """Router over several API keys. Calls rotate round-robin: every call goes to the next key (the least-busy,
    least-recently-used one not resting for that model), so no key takes the per-minute load alone; a key that hits a limit rests (per model) until its reset, and keys sharing a Groq organisation
    rest together because Groq counts limits per organisation, not per key."""

    def __init__(self, entries: list[tuple[str, str]], on_event: Optional[Callable[[str, dict], None]] = None):
        self._lock = threading.Lock()
        self._tick = 0                          # call counter (a clock can tie: ~15 ms ticks on Windows)
        self.keys: list[_Key] = []
        self.on_event = on_event
        self.load(entries)

    def __len__(self) -> int:
        return len(self.keys)

    def load(self, entries: list[tuple[str, str]]) -> bool:
        """(Re)load keys; a key already known keeps its state (rest times, counters). True if the set changed."""
        with self._lock:
            old = {k.fp: k for k in self.keys}
            new: list[_Key] = []
            for label, key in entries:
                fp = _fingerprint(key)
                k = old.get(fp) or _Key(label=label, key=key, fp=fp)
                k.label = label
                new.append(k)
            changed = [k.fp for k in new] != [k.fp for k in self.keys]
            self.keys = new
            return changed

    def _emit(self, kind: str, meta: dict) -> None:
        if self.on_event:
            try:
                self.on_event(kind, meta)
            except Exception:  # noqa: BLE001 — logging must never break a call
                pass

    def acquire(self, model: str, est_tokens: int = 0) -> tuple[Optional[_Key], float]:
        """(key, 0) — or (None, seconds until the first key frees up; inf if none ever will)."""
        now = time.time()
        with self._lock:
            live = [k for k in self.keys if not k.disabled]
            ready = [k for k in live if k.until.get(model, 0.0) <= now]
            if not ready:
                return None, (min(k.until[model] for k in live) - now) if live else math.inf

            def low_budget(k: _Key) -> bool:       # header says this minute's tokens won't cover the call
                rem, reset = k.budget.get(model, (None, 0.0))
                return rem is not None and reset > now and rem < est_tokens

            # strict round-robin over ready keys: every call moves on to the next key, so the per-minute load
            # is spread evenly; a key already busy or short of this minute's tokens is passed over first
            k = min(ready, key=lambda k: (k.in_flight, low_budget(k), k.turn))
            self._tick += 1
            k.turn = self._tick
            k.in_flight += 1
            k.calls += 1
            k.last_used = now
            return k, 0.0

    def release(self, k: _Key, *, ok: bool = False, error: bool = False) -> None:
        with self._lock:
            k.in_flight = max(0, k.in_flight - 1)
            k.ok += ok
            k.errors += error

    def observe(self, k: _Key, model: str, headers: httpx.Headers) -> None:
        """Groq's x-ratelimit-* headers: remaining tokens this minute and requests today, with reset times."""
        now = time.time()
        with self._lock:
            try:
                rem = int(headers["x-ratelimit-remaining-tokens"])
                k.budget[model] = (rem, now + (_duration_s(headers.get("x-ratelimit-reset-tokens", "")) or 60.0))
            except (KeyError, ValueError):
                pass
            try:
                if int(headers["x-ratelimit-remaining-requests"]) <= 0:
                    reset = _duration_s(headers.get("x-ratelimit-reset-requests", "")) or 60.0
                    k.until[model], k.why[model] = max(k.until.get(model, 0.0), now + reset), "daily"
            except (KeyError, ValueError):
                pass

    def rest(self, k: _Key, model: str, seconds: float, reason: str, org: Optional[str] = None) -> list[str]:
        """Rest this key (and every key of the same organisation) for `model`. Returns the labels rested."""
        now = time.time()
        with self._lock:
            k.rate_limited += reason in ("daily", "minute")
            if org:
                k.org = org
            group = [x for x in self.keys if x is k or (k.org and x.org == k.org)]
            for x in group:
                x.until[model] = max(x.until.get(model, 0.0), now + seconds)
                x.why[model] = reason
            labels = [x.label for x in group]
        self._emit("llm_key_rested", {"keys": labels, "model": model, "reason": reason, "seconds": round(seconds, 1)})
        return labels

    def disable(self, k: _Key, reason: str) -> None:
        with self._lock:
            k.disabled = reason
            k.errors += 1
        self._emit("llm_key_disabled", {"key": k.label, "reason": reason})

    def summary(self, model: str) -> dict:
        now = time.time()
        with self._lock:
            live = [k for k in self.keys if not k.disabled]
            resting = [k for k in live if k.until.get(model, 0.0) > now]
            daily = [k for k in resting if k.why.get(model) == "daily"]
            soonest = min((k.until[model] - now for k in resting), default=0.0)
            return {"total": len(self.keys), "disabled": len(self.keys) - len(live), "resting": len(resting),
                    "daily": len(daily), "soonest_s": soonest}

    def stats(self) -> dict:
        """For the research dashboard: per-key health, never the keys themselves."""
        now = time.time()
        with self._lock:
            orgs = {o: i + 1 for i, o in enumerate(dict.fromkeys(k.org for k in self.keys if k.org))}
            return {"keys": [{
                "label": k.label, "org_group": orgs.get(k.org), "disabled": k.disabled, "in_flight": k.in_flight,
                "calls": k.calls, "ok": k.ok, "rate_limited": k.rate_limited, "errors": k.errors,
                "resting": {m: {"reason": k.why.get(m), "seconds_left": round(u - now, 1)}
                            for m, u in k.until.items() if u > now},
            } for k in self.keys]}


def _fmt_wait(s: float) -> str:
    if s == math.inf:
        return "never"
    s = max(0, int(s))
    return f"{s // 3600}h {s % 3600 // 60}m" if s >= 3600 else f"{s // 60}m {s % 60}s" if s >= 60 else f"{s}s"


class PooledLLMClient:
    """OpenAI-compatible chat client (Groq by default) that routes every call over a pool of API keys."""

    def __init__(self, settings, on_event: Optional[Callable[[str, dict], None]] = None):
        s = settings.llm
        entries = s.api_keys
        if not entries:
            raise LLMError(f"Missing API key: set {s.api_key_env} (or {s.api_key_env}_1 … _N) in .env.")
        self.s = s
        self.http = httpx.Client(base_url=s.base_url.rstrip("/"), timeout=s.timeout_s)
        self._schema_ok = True           # flips to False if the endpoint rejects json_schema
        self.pool = KeyPool(entries, on_event)
        self.meter = UsageMeter()                 # token usage since start (by model / purpose / key)
        self.on_usage: Optional[Callable[[dict], None]] = None   # one record per successful call (persisted)
        self._tl = threading.local()              # purpose of the call in flight on this thread
        from .config import PROJECT_ROOT
        self.env_path = PROJECT_ROOT / ".env"
        self._env_mtime = self._env_stamp()

    @property
    def on_event(self):
        return self.pool.on_event

    @on_event.setter
    def on_event(self, fn) -> None:
        self.pool.on_event = fn

    @property
    def aux_model(self) -> Optional[str]:
        """Model for background helper calls (query rewrite, topic tie-break, summaries, sleep). On Groq each
        model has its own daily quota, so these calls stop eating the answer model's budget."""
        return self.s.aux_model

    def stats(self) -> dict:
        return {"base_url": self.s.base_url, "model": self.s.model, "aux_model": self.s.aux_model,
                **self.pool.stats(), "usage": self.meter.snapshot()}

    def usage(self) -> dict:
        return self.meter.snapshot()

    @contextmanager
    def trace(self, trace_id: Optional[str]):
        """Tag every call made on this thread inside the block with `trace_id` (one chat message → its calls)."""
        prev = getattr(self._tl, "trace_id", None)
        self._tl.trace_id = trace_id
        try:
            yield
        finally:
            self._tl.trace_id = prev

    def _record(self, k: "_Key", model: str, data: dict, latency_s: float, wait_s: float = 0.0) -> None:
        u = {**usage_of(data), "latency_ms": int(latency_s * 1000), "wait_ms": int(wait_s * 1000)}
        purpose = getattr(self._tl, "purpose", None) or "answer"
        now = time.time()
        self.meter.add(k.label, model, purpose, u, now)
        if self.on_usage:
            try:
                self.on_usage({"ts": now, "key": k.label, "model": model, "purpose": purpose,
                               "trace_id": getattr(self._tl, "trace_id", None), **u})
            except Exception:  # noqa: BLE001 — accounting must never break a call
                pass

    # ------------------------------------------------------------------ .env hot reload
    def _env_stamp(self) -> float:
        try:
            return self.env_path.stat().st_mtime
        except OSError:
            return 0.0

    def refresh_keys(self, force: bool = False) -> bool:
        """Re-read .env if it changed (or `force`); add / replace keys without a restart. True if the key set
        changed. Keys are never logged or returned."""
        stamp = self._env_stamp()
        if not force and stamp == self._env_mtime:
            return False
        self._env_mtime = stamp
        try:
            from dotenv import load_dotenv
            load_dotenv(self.env_path, override=True)
        except ImportError:  # pragma: no cover
            return False
        entries = self.s.api_keys
        return bool(entries) and self.pool.load(entries)

    refresh_key = refresh_keys          # old name

    # ------------------------------------------------------------------ routing
    def _post(self, payload: dict) -> dict:
        self.refresh_keys()                     # the user may have added / replaced keys in .env
        model, est = payload.get("model", ""), _est_tokens(payload)
        attempts = max(8, 2 * len(self.pool) + 4)
        backoff, reloaded, transient = 1.0, False, 0
        waited = 0.0                            # rate-limit / retry waiting before the call that succeeded
        for attempt in range(attempts):
            last = attempt == attempts - 1
            k, wait = self.pool.acquire(model, est)
            if k is None:                       # every key is resting (or rejected) for this model
                if not reloaded and self.refresh_keys(force=True):
                    reloaded = True             # fresh keys just appeared in .env → use them
                    continue
                if wait <= self.s.pool_max_wait_s and not last:
                    time.sleep(max(wait, 0.05))
                    waited += max(wait, 0.05)
                    continue
                self._raise_unavailable(model)
            t0 = time.time()
            try:
                r = self.http.post("/chat/completions", json=payload,
                                   headers={"Authorization": f"Bearer {k.key}"})
            except httpx.HTTPError as e:
                self.pool.release(k, error=True)
                transient += 1
                if last or transient >= 4:
                    raise LLMError(f"network error: {e}") from e
                time.sleep(backoff); backoff = min(backoff * 2, 30)
                continue
            self.pool.observe(k, model, r.headers)
            if r.status_code == 429:
                # rate limit on this key → rest it (and its organisation) and move straight on to the next key
                daily = _is_daily(r.text)
                secs = _retry_after_s(r) or (self.s.pool_daily_cooldown_s if daily else self.s.pool_minute_cooldown_s)
                m = _ORG.search(r.text)
                self.pool.release(k)
                self.pool.rest(k, model, secs, "daily" if daily else "minute", m.group(1) if m else None)
                continue
            if r.status_code == 401:
                self.pool.release(k)
                self.pool.disable(k, "HTTP 401 (invalid or revoked key)")
                continue
            if r.status_code == 403:            # this key may not use this model
                self.pool.release(k)
                self.pool.rest(k, model, self.s.pool_daily_cooldown_s, "forbidden")
                continue
            if r.status_code == 400 and "tool_use_failed" in r.text and not last:
                # gpt-oss models occasionally emit a stray tool call in plain chat; a fresh sample fixes it
                self.pool.release(k)
                time.sleep(0.5)
                continue
            if r.status_code in (500, 502, 503, 504) and not last:
                self.pool.release(k, error=True)
                transient += 1
                time.sleep(backoff); backoff = min(backoff * 2, 30)
                continue
            if r.status_code >= 400:
                self.pool.release(k, error=True)
                raise LLMError(f"HTTP {r.status_code}: {r.text[:400]}")
            self.pool.release(k, ok=True)
            data = r.json()
            self._record(k, model, data, time.time() - t0, waited)
            return data
        raise LLMError("exhausted retries")

    def _raise_unavailable(self, model: str) -> None:
        s = self.pool.summary(model)
        env = self.s.api_key_env
        if s["disabled"] == s["total"]:
            raise LLMError(f"All {s['total']} API key(s) were rejected (HTTP 401). Check {env} / {env}_1 … in .env.")
        if s["daily"]:
            raise QuotaExhausted(
                f"Daily limit reached for model '{model}' on all {s['total'] - s['disabled']} usable API key(s) "
                f"({s['daily']} at their daily limit, {s['disabled']} rejected); the first frees up in "
                f"{_fmt_wait(s['soonest_s'])}. Add more keys to .env ({env}_1 … {env}_N) and send the message "
                "again; no restart needed. Keys from the same Groq account share one limit.")
        raise QuotaExhausted(
            f"All {s['total'] - s['disabled']} usable API key(s) are rate-limited for model '{model}'; the first "
            f"frees up in {_fmt_wait(s['soonest_s'])}. Try again shortly or add keys ({env}_1 … {env}_N) to .env.")

    def chat(self, messages: list[dict], *, temperature: Optional[float] = None,
             model: Optional[str] = None, max_tokens: int = 1024, response_format: Optional[dict] = None,
             purpose: Optional[str] = None) -> str:
        """purpose labels the call in token accounting (default "answer"; chat_json sets it from the schema)."""
        payload = {
            "model": model or self.s.model,
            "messages": messages,
            "temperature": self.s.temperature if temperature is None else temperature,
            "max_tokens": max_tokens,
        }
        # gpt-oss models spend hidden reasoning tokens that count against the daily quota; "low" cuts them sharply
        if self.s.reasoning_effort and "gpt-oss" in payload["model"]:
            payload["reasoning_effort"] = self.s.reasoning_effort
        if response_format:
            payload["response_format"] = response_format
        self._tl.purpose = purpose or "answer"
        try:
            data = self._post(payload)
        finally:
            self._tl.purpose = None
        return data["choices"][0]["message"].get("content") or ""

    def chat_json(self, messages: list[dict], schema: type[T], *, temperature: float = 0.0,
                  model: Optional[str] = None) -> T:
        schema_hint = {"role": "system", "content":
                       "Reply with a JSON object only, matching this JSON schema:\n" + json.dumps(schema.model_json_schema())}
        msgs = list(messages)
        last_err = ""
        for _ in range(self.s.max_retries + 1):
            if self._schema_ok:
                rf = {"type": "json_schema",
                      "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema(), "strict": False}}
                send = msgs
            else:
                rf = {"type": "json_object"}       # json_object mode requires the word "JSON" in the prompt
                send = msgs + [schema_hint]
            try:
                raw = self.chat(send, temperature=temperature, model=model, max_tokens=2048, response_format=rf,
                                purpose=PURPOSES.get(schema.__name__, schema.__name__))
            except LLMError as e:
                err = str(e)
                if "HTTP 400" in err and ("json_validate_failed" in err or "failed_generation" in err):
                    # The model's output didn't fit the schema: retry with feedback, keep the mode.
                    last_err = err[:400]
                    msgs = msgs + [{"role": "user", "content": "Your previous output was not valid for the required "
                                                               "JSON schema. Return valid JSON only."}]
                    continue
                if self._schema_ok and "HTTP 400" in err and re.search(r"response_format|json_schema|not supported", err, re.I):
                    self._schema_ok = False      # endpoint genuinely doesn't take json_schema: degrade
                    continue
                raise
            try:
                return schema.model_validate_json(_extract_json(raw))
            except ValidationError as e:
                last_err = str(e)[:800]
                msgs = msgs + [{"role": "assistant", "content": raw},
                               {"role": "user", "content": f"That JSON failed validation:\n{last_err}\nReturn corrected JSON only."}]
        raise LLMError(f"schema validation failed after retries: {last_err}")


class FakeLLM:
    """Deterministic stand-in for tests. `json_handler(messages, schema)` returns a model instance;
    `chat_handler(messages)` returns text."""

    def __init__(self, json_handler: Optional[Callable] = None, chat_handler: Optional[Callable] = None):
        self.json_handler = json_handler
        self.chat_handler = chat_handler or (lambda msgs: "ok")
        self.calls: list[tuple[str, list[dict]]] = []

    def chat(self, messages, *, temperature=None, model=None, max_tokens=1024, response_format=None) -> str:
        self.calls.append(("chat", messages))
        return self.chat_handler(messages)

    def chat_json(self, messages, schema, *, temperature=0.0, model=None):
        self.calls.append(("json", messages))
        if not self.json_handler:
            raise LLMError("FakeLLM has no json_handler")
        out = self.json_handler(messages, schema)
        return out if isinstance(out, schema) else schema.model_validate(out)


GrokClient = PooledLLMClient          # old name, kept for imports


@contextmanager
def llm_trace(llm, trace_id: Optional[str]):
    """`llm.trace(trace_id)` when the client supports it (the pooled client); a no-op for fakes."""
    fn = getattr(llm, "trace", None)
    if fn is None:
        yield
        return
    with fn(trace_id):
        yield


def build_llm(settings, on_event: Optional[Callable[[str, dict], None]] = None) -> LLM:
    return PooledLLMClient(settings, on_event)
