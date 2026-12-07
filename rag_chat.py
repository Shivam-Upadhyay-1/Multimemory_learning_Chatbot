"""Terminal chat for the Cognitive Memory RAG (Grok API + typed memory).

    python rag_chat.py [--session NAME] [--debug]

Commands:  /context  show the memory context the model saw     /trace   candidates + scores + drops
           /health   store / index counts                       /up /down  feedback on the last answer
           /debug    toggle printing context every turn         /sleep  run the consolidation cycle now
           /quit
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from memory.runtime import RagRuntime


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="default")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--citations", action="store_true", help="keep [S:12]-style tags in answers")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass

    print("Loading memory system (embedding model, vector index)…")
    rt = RagRuntime(show_citations=args.citations)
    debug, last = args.debug, None
    print(f"Ready. LLM: {rt.mem.settings.llm.model} @ {rt.mem.settings.llm.base_url}. Type /quit to exit.\n")
    try:
        while True:
            try:
                msg = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not msg:
                continue
            if msg in ("/quit", "/exit"):
                break
            if msg == "/debug":
                debug = not debug
                print(f"debug {'on' if debug else 'off'}")
                continue
            if msg == "/health":
                print(json.dumps(rt.mem.health(), indent=2))
                continue
            if msg == "/sleep":
                print("sleeping (offline consolidation)…")
                rep = rt.mem.sleep()
                print(json.dumps(rep.summary() if rep else "already sleeping", indent=2, default=str))
                for c in (rep.consolidated if rep else []):
                    print(f"  learned: {c['statement']}  ← {c['from']} ({c['action']})")
                continue
            if msg in ("/context", "/trace", "/up", "/down"):
                if not last:
                    print("(no previous answer)")
                elif msg == "/context":
                    print(last.bundle.text)
                elif msg == "/trace":
                    row = rt.mem.store.q("SELECT plan, candidates FROM retrieval_log WHERE id=?", (last.bundle.trace_id,))[0]
                    plan = json.loads(row["plan"])
                    print(f"intent={plan['intent']} types={plan['target_types']} multiple={plan['expects_multiple']} "
                          f"history={plan['wants_history']} keys={plan['fact_key_hints']} tier={plan['tier']}")
                    for c in json.loads(row["candidates"]):
                        mark = "✔" if c["selected"] else "✘"
                        print(f" {mark} {c['tag']:>6} rel={c['relevance']:.2f} score={c['score']:.2f} "
                              f"hits={','.join(c['hits'])} {c['drop'] or ''}")
                else:
                    rt.feedback(last.bundle.trace_id, msg[1:])
                    print("feedback recorded")
                continue
            try:
                last = rt.process_message(msg, args.session)
            except Exception as e:  # noqa: BLE001
                print(f"[error] {e}")
                continue
            if debug:
                print("\n--- context ---\n" + last.bundle.text + "\n---------------")
            print(f"bot> {last.display}\n")
    finally:
        print("Flushing memory writes…")
        rt.close()


if __name__ == "__main__":
    main()
