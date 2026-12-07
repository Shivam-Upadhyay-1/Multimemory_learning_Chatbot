"""LLM client for the Grok API (xAI), OpenAI-compatible chat completions.

Replaces the Ollama calls of the legacy code. Also works with Groq or any OpenAI-compatible endpoint
by changing `llm.provider` / `llm.base_url` in config/settings.yaml or env (LLM_PROVIDER=groq).

`chat_json()` asks for schema-constrained output (response_format=json_schema), falls back to
json_object if the endpoint rejects the schema, validates with Pydantic and retries with the
validation error fed back (W3).
"""
from __future__ import annotations

import json
import re
import threading
import time
from typing import Callable, Optional, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class QuotaExhausted(LLMError):
    """The provider's daily limit for this key is used up. Put a fresh key in .env: it is picked up on the next call."""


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


class GrokClient:
    def __init__(self, settings):
        s = settings.llm
        if not s.api_key:
            raise LLMError(f"Missing API key: set {s.api_key_env} in .env or the environment.")
        self.s = s
        self.http = httpx.Client(base_url=s.base_url.rstrip("/"), timeout=s.timeout_s,
                                 headers={"Authorization": f"Bearer {s.api_key}"})
        self._schema_ok = True           # flips to False if the endpoint rejects json_schema
        self._lock = threading.Lock()    # one in-flight call at a time keeps rate limits predictable
        from .config import PROJECT_ROOT
        self.env_path = PROJECT_ROOT / ".env"
        self._key = s.api_key
        self._env_mtime = self._env_stamp()

    @property
    def aux_model(self) -> Optional[str]:
        """Model for background helper calls (query rewrite, topic tie-break, summaries, sleep). On Groq each
        model has its own daily quota, so these calls stop eating the answer model's budget."""
        return self.s.aux_model

    # ------------------------------------------------------------------ API key hot-swap
    def _env_stamp(self) -> float:
        try:
            return self.env_path.stat().st_mtime
        except OSError:
            return 0.0

    def refresh_key(self, force: bool = False) -> bool:
        """Re-read .env if it changed (or `force`); swap to the new key without a restart. True if the key changed.
        The key itself is never logged or returned."""
        stamp = self._env_stamp()
        if not force and stamp == self._env_mtime:
            return False
        self._env_mtime = stamp
        try:
            from dotenv import load_dotenv
            load_dotenv(self.env_path, override=True)
        except ImportError:  # pragma: no cover
            return False
        new = self.s.api_key
        if not new or new == self._key:
            return False
        self._key = new
        self.http.headers["Authorization"] = f"Bearer {new}"
        return True

    def _post(self, payload: dict) -> dict:
        self.refresh_key()                     # the user may have dropped a fresh key into .env
        backoff, attempts = 1.0, 7
        swapped = False
        for attempt in range(attempts):
            last = attempt == attempts - 1
            try:
                with self._lock:
                    r = self.http.post("/chat/completions", json=payload)
            except httpx.HTTPError as e:
                if last:
                    raise LLMError(f"network error: {e}") from e
                time.sleep(backoff); backoff = min(backoff * 2, 30)
                continue
            if r.status_code == 429 and ("per day" in r.text or "(TPD)" in r.text or "(RPD)" in r.text):
                # daily quota exhausted: waiting will not help today → fail fast instead of hanging the chat
                if not swapped and self.refresh_key(force=True):
                    swapped = True             # a fresh key is already in .env → retry once with it
                    continue
                raise QuotaExhausted(
                    f"Daily limit reached for model '{payload.get('model')}' on the current API key. "
                    f"Put a fresh key in .env ({self.s.api_key_env}=...) and send the message again; "
                    "no restart needed. (Or set LLM_MODEL to another model and restart.)")
            if r.status_code == 400 and "tool_use_failed" in r.text and not last:
                # gpt-oss models occasionally emit a stray tool call in plain chat; a fresh sample fixes it
                time.sleep(0.5)
                continue
            if r.status_code in (429, 500, 502, 503, 504) and not last:
                # Free-tier rate limits: honour Retry-After when the provider sends it.
                try:
                    wait = float(r.headers.get("retry-after", backoff))
                except ValueError:
                    wait = backoff
                time.sleep(min(max(wait, 0.5), 60)); backoff = min(backoff * 2, 30)
                continue
            if r.status_code >= 400:
                raise LLMError(f"HTTP {r.status_code}: {r.text[:400]}")
            return r.json()
        raise LLMError("exhausted retries")

    def chat(self, messages: list[dict], *, temperature: Optional[float] = None,
             model: Optional[str] = None, max_tokens: int = 1024, response_format: Optional[dict] = None) -> str:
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
        data = self._post(payload)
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
                raw = self.chat(send, temperature=temperature, model=model, max_tokens=2048, response_format=rf)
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


def build_llm(settings) -> LLM:
    return GrokClient(settings)
