"""Live check of the LLM key router: sends a few tiny requests and shows which key served each one.

    python scripts/try_key_router.py              # 2 rounds over all keys on the cheap helper model
    python scripts/try_key_router.py --calls 5    # fewer calls
    python scripts/try_key_router.py --main       # use the answer model (spends its quota)

Keys are shown by their .env name only (GROQ_API_KEY_3), never the key itself. Each call costs a few
dozen tokens.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory.config import load_settings  # noqa: E402
from memory.llm import LLMError, build_llm  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=0, help="number of requests (default: 2 per key, max 30)")
    ap.add_argument("--main", action="store_true", help="use the answer model instead of the helper model")
    args = ap.parse_args()

    s = load_settings()
    llm = build_llm(s, on_event=lambda kind, meta: print(f"      ! {kind}: {meta}"))
    last: dict = {}
    llm.on_usage = lambda rec: last.update(rec)
    model = s.llm.model if args.main else (s.llm.aux_model or s.llm.model)
    n = args.calls or min(2 * len(llm.pool), 30)
    print(f"{len(llm.pool)} key(s) in the pool · model {model} · {n} calls\n")

    def ok_counts() -> dict[str, int]:
        return {k["label"]: k["ok"] for k in llm.stats()["keys"]}

    failures = 0
    for i in range(1, n + 1):
        before, t0 = ok_counts(), time.time()
        try:
            llm.chat([{"role": "user", "content": "Reply with the single word: ok"}], model=model, max_tokens=64)
            served = [k for k, v in ok_counts().items() if v > before.get(k, 0)]
            print(f"  call {i:>2} → {', '.join(served) or '?':<22} {time.time() - t0:5.2f}s  "
                  f"{last.get('prompt_tokens', 0)} in + {last.get('completion_tokens', 0)} out tokens")
        except LLMError as e:
            failures += 1
            print(f"  call {i:>2} → FAILED: {e}")

    print("\nper key:")
    print(f"  {'key':<22} {'calls':>5} {'ok':>4} {'429s':>5}  status")
    for k in llm.stats()["keys"]:
        status = k["disabled"] or ", ".join(f"resting {m} ({r['reason']}, {r['seconds_left']:.0f}s)"
                                            for m, r in k["resting"].items()) or "ready"
        print(f"  {k['label']:<22} {k['calls']:>5} {k['ok']:>4} {k['rate_limited']:>5}  {status}")
    u = llm.usage()["by_model"].get(model, {})
    print(f"\n{n - failures}/{n} calls succeeded · {u.get('total_tokens', 0)} tokens used "
          f"({u.get('reasoning_tokens', 0)} of them hidden reasoning)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
