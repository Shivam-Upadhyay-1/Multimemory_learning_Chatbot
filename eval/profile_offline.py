"""Offline profiling for L6 step 7 (no LLM calls, no quota).

    python eval/profile_offline.py            # both parts → eval/reports/profile_<timestamp>.json

1. compute — where the NON-LLM time goes: the full runtime (working memory, write path, retrieval, attention) with a
   scripted LLM that answers instantly, over the learning bank (40 memories told, 80 questions asked). Stage times
   come from message_timings, exactly as in the app. Whatever a live run spends beyond this is LLM time or
   rate-limit waiting (llm_usage.latency_ms / wait_ms).
2. prefilter — the extraction call is ~60 % of all tokens (live runs 2026-12-16), and it is made for every message,
   including small talk and questions. `classifier.prefilter` (off by default) skips it when the classifier finds
   nothing memorable. Measured here on every turn of the eval scenarios: how many calls it would save and how many
   memorable statements it would wrongly skip. Labels: `ask` turns and the designed small-talk turns are not
   memorable; every other `say` turn is (a strict reading: a missed one may only be a passing remark).
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import yaml  # noqa: E402

import learning_eval as le  # noqa: E402

# designed noise in the scenarios (nothing to remember): these SHOULD be skipped
SMALL_TALK = {"hi there!", "haha, that's funny.", "ok cool", "lol, nice", "thanks a lot!"}


def compute_profile(embedder, bank) -> dict:
    from memory.runtime import RagRuntime
    with le.tempdir("prof_") as tmp:
        items = [(f"d{i}", m) for i, m in enumerate(bank.get("memories", []))] + \
                [(t["id"], t["memory"]) for t in bank["targets"]]
        records = {f"{le.SEED}{k}": {"confidence": 0.95, "importance": 0.6, "durability": "durable", **m}
                   for k, m in items}
        from memory.service import MemoryService
        from memory.store_sqlite import SQLiteStore
        from memory.vector_index import FakeIndex
        s = le.make_settings(tmp, True)
        s.working.llm_tiebreak = False
        svc = MemoryService(s, llm=le.scripted_llm(records), embedder=embedder, index=FakeIndex(),
                            store=SQLiteStore(s.paths.db), start_worker=False)
        rt = RagRuntime(svc)
        t0 = time.perf_counter()
        try:
            for n, (k, _) in enumerate(items):
                rt.process_message(f"{le.SEED}{k}", f"prof-{n % 4}")
            told = svc.store.timings_summary()
            svc.store.q("DELETE FROM message_timings")
            for t in bank["targets"]:
                for q in t["queries"]:
                    rt.process_message(q, "prof-ask")
            asked = svc.store.timings_summary()
        finally:
            rt.close()
        return {"told": told, "asked": asked, "seconds": round(time.perf_counter() - t0, 1)}


def scenario_turns() -> list[dict]:
    out = []
    for f in sorted((ROOT / "eval" / "scenarios").glob("[!_]*.yaml")):
        for sc in yaml.safe_load(f.read_text(encoding="utf-8")) or []:
            for st in sc.get("steps", []):
                for kind in ("say", "ask"):
                    if kind in st:
                        text = st[kind]
                        memorable = kind == "say" and text.strip().lower() not in SMALL_TALK
                        out.append({"scenario": sc["id"], "kind": kind, "text": text, "memorable": memorable})
    return out


def prefilter_eval(embedder) -> dict:
    import torch

    from memory.classify import MemoryClassifier
    from memory.write.rules_check import detect_command
    torch.manual_seed(0)
    with le.tempdir("prof_clf_") as tmp:
        s = le.make_settings(tmp, False)
        s.classifier.enabled = True
        clf = MemoryClassifier(embedder, s, store=None, model_path=tmp / "clf.pt")   # fresh: seed examples only
        rows = []
        for t in scenario_turns():
            explicit = detect_command(t["text"]).explicit          # explicit commands are never skipped
            r = clf.return_memory_labels(t["text"])
            rows.append({**t, "skip": not explicit and not r["worth_extracting"],
                         "max_conf": round(max(r["confidence"].values()), 3)})
        meta = clf.meta if isinstance(clf.meta, dict) else {}
    mem = [r for r in rows if r["memorable"]]
    non = [r for r in rows if not r["memorable"]]
    return {
        "turns": len(rows), "threshold": s.classifier.prefilter_threshold,
        "calls_skipped": sum(r["skip"] for r in rows),
        "calls_skipped_share": round(sum(r["skip"] for r in rows) / len(rows), 3),
        "non_memorable_skipped": f"{sum(r['skip'] for r in non)}/{len(non)}",
        "memorable_wrongly_skipped": f"{sum(r['skip'] for r in mem)}/{len(mem)}",
        "wrongly_skipped": [{"scenario": r["scenario"], "text": r["text"], "max_conf": r["max_conf"]}
                            for r in mem if r["skip"]],
        "classifier_examples": meta.get("examples"),
    }


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    from memory.config import load_settings
    from memory.embedder import build_embedder
    embedder = build_embedder(load_settings())
    rep = {"meta": {"ts": datetime.now().isoformat(timespec="seconds")},
           "compute": compute_profile(embedder, le.load_bank()), "prefilter": prefilter_eval(embedder)}
    c = rep["compute"]
    for phase in ("told", "asked"):
        d = c[phase]
        top = {k: v for k, v in sorted(d["stages_ms"].items(), key=lambda kv: -kv[1]) if "." not in k}
        print(f"COMPUTE ({phase}, no LLM time): reply mean {d['reply_ms']['mean']} ms, p90 {d['reply_ms']['p90']} ms; "
              f"write mean {d['write_ms']['mean']} ms; stages {top}")
    p = rep["prefilter"]
    print(f"PREFILTER (threshold {p['threshold']}): would skip {p['calls_skipped']}/{p['turns']} extraction calls "
          f"({p['calls_skipped_share']:.0%}); non-memorable skipped {p['non_memorable_skipped']}; "
          f"memorable wrongly skipped {p['memorable_wrongly_skipped']}")
    for w in p["wrongly_skipped"]:
        print(f"   wrongly skipped [{w['scenario']}] {w['text']!r} (max confidence {w['max_conf']})")
    out = ROOT / "eval" / "reports" / f"profile_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(f"Report: {out}")


if __name__ == "__main__":
    main()
