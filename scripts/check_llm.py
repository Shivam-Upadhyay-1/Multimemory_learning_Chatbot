"""Check every API key in the pool and list the models they can use. Keys are never printed, only their
env-var names.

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
    keys = s.api_keys
    if not keys:
        sys.exit(f"No key found. Put {s.api_key_env}_1=… ({s.api_key_env}_2=…, …) in .env (see .env.example).")
    print(f"provider={s.provider} base_url={s.base_url} keys found: {len(keys)}\n")
    models: set[str] = set()
    good = 0
    for label, key in keys:
        try:
            r = httpx.get(s.base_url.rstrip("/") + "/models", headers={"Authorization": f"Bearer {key}"}, timeout=20)
        except httpx.HTTPError as e:
            print(f"  {label:<22} network error: {type(e).__name__}")
            continue
        if r.status_code != 200:
            print(f"  {label:<22} HTTP {r.status_code}  {r.text[:120]}")
            continue
        ids = {m["id"] for m in r.json().get("data", [])}
        models |= ids
        good += 1
        flags = [f"{m} {'OK' if m in ids else 'MISSING'}" for m in dict.fromkeys(filter(None, (s.model, s.aux_model)))]
        print(f"  {label:<22} OK   " + " · ".join(flags))
    print(f"\n{good}/{len(keys)} keys usable.")
    if models:
        print("available models:\n  " + "\n  ".join(sorted(models)))
    print("\nNote: Groq counts limits per account (organisation): keys from the same account share one limit.")
    if not good:
        sys.exit(1)


if __name__ == "__main__":
    main()
