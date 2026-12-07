"""Verify the Grok API key and list the models your key can use.

    python scripts/check_llm.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory.config import load_settings  # noqa: E402


def main() -> None:
    s = load_settings().llm
    if not s.api_key:
        sys.exit(f"{s.api_key_env} is not set. Put it in .env (see .env.example).")
    r = httpx.get(s.base_url.rstrip("/") + "/models", headers={"Authorization": f"Bearer {s.api_key}"}, timeout=20)
    if r.status_code != 200:
        sys.exit(f"HTTP {r.status_code}: {r.text[:300]}")
    models = sorted(m["id"] for m in r.json().get("data", []))
    print(f"provider={s.provider} base_url={s.base_url}")
    print("available models:\n  " + "\n  ".join(models))
    print(f"\nconfigured model: {s.model} -> {'OK' if s.model in models else 'NOT in list — set LLM_MODEL or edit config/settings.yaml'}")


if __name__ == "__main__":
    main()
