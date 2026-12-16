"""Build a usage store so the gated learners can be trained on realistic traffic (improvement plan L3, steps 5–6).

    python scripts/build_usage_store.py                      # scenarios + 30 generated conversations, then train
    python scripts/build_usage_store.py --generated 60
    python scripts/build_usage_store.py --train-only         # retrain on an existing store

What it does, on its own store (data/usage_store — the real store is never touched):
  1. replays the core and synthetic eval scenarios (say / ask / new_session) through the full runtime;
  2. generates N extra conversations with the LLM (a persona states facts in one session and asks about them in a
     later one, with the expected answer words), and replays them the same way;
  3. simulates feedback from the expected answers: an answer that passes its answer checks gives a thumbs-up to
     every memory it cited; one that fails gives "wrong" to the memories it cited (the labels a real user's
     buttons would give);
  4. runs sleep cycles at virtual times (+1, +3, +7 days) so replay, consolidation and retention passes happen;
  5. trains the learned ranker, the representation adapter and the retention model; each switches itself on only
     if it beats its rule baseline on held-out data. Their gate reports → eval/reports/learners_<timestamp>.json.

All calls use the AUX model (gpt-oss-20b by default) for answers and extraction too, to save the answer model's quota.
Known limit: events are stamped with real time, so a same-day replay gives the retention model almost no temporal
history (its label is "used within 7 days of a snapshot"); expect it to report too few examples.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import yaml  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

TOPICS = ["a nurse who cycles", "a PhD student in robotics", "a chef who grows herbs", "a teacher learning German",
          "a software engineer with two cats", "a photographer who travels", "a retired banker who gardens",
          "a medical student who plays chess", "a marathon runner who is vegetarian", "an architect who sails",
          "a data analyst learning piano", "a startup founder who hikes", "a librarian who bakes",
          "a pilot who collects stamps", "a game developer who climbs", "a pharmacist who paints"]


class GenQuestion(BaseModel):
    question: str = Field(description="A question the user asks in a LATER conversation about what they said")
    expected: list[str] = Field(description="1-2 short words that a correct answer must contain")


class GenConversation(BaseModel):
    statements: list[str] = Field(description="5-8 first-person messages stating facts, preferences, events or "
                                              "instructions about the user, as they would type them")
    questions: list[GenQuestion] = Field(description="3-5 questions about those statements")


def generate(llm, model: str, n: int, seed: int = 0) -> list[dict]:
    out = []
    for i in range(n):
        topic = TOPICS[(i + seed) % len(TOPICS)]
        msgs = [{"role": "system", "content": "You write test conversations for a personal assistant with long-term "
                 "memory. Vary the wording; questions must not repeat the statements' words verbatim; expected "
                 "words must be in the statements."},
                {"role": "user", "content": f"Persona #{i}: {topic}. Write the statements and questions."}]
        try:
            g = llm.chat_json(msgs, GenConversation, temperature=0.9, model=model)
        except Exception as e:  # noqa: BLE001
            print(f"  generation {i} failed: {e}")
            continue
        steps = [{"say": s} for s in g.statements] + [{"new_session": True}] + \
                [{"ask": q.question, "expect": {"answer_contains": q.expected}} for q in g.questions if q.expected]
        out.append({"id": f"gen{i:03d}", "steps": steps})
    return out


def replay(rt, scenarios: list[dict], log) -> dict:
    from checks import StepResult, check_expect
    from run_eval import is_answer_check
    stats = {"turns": 0, "asks": 0, "passed": 0, "up": 0, "wrong": 0, "errors": 0}
    for sc in scenarios:
        session = 1
        for step in sc.get("steps", []):
            if step.get("new_session"):
                session += 1
                continue
            kind = "ask" if "ask" in step else "say" if "say" in step else None
            if kind is None:
                continue
            text = step[kind]
            try:
                res = rt.process_message(text, f"usage-{sc['id']}-s{session}")
            except Exception as e:  # noqa: BLE001
                stats["errors"] += 1
                log(f"  ! {sc['id']}: {type(e).__name__}: {str(e)[:160]}")
                if "QuotaExhausted" in type(e).__name__:
                    raise
                continue
            stats["turns"] += 1
            exp = {k: v for k, v in (step.get("expect") or {}).items() if is_answer_check(k)}
            if kind != "ask" or not exp:
                continue
            stats["asks"] += 1
            r = StepResult(kind=kind, text=text, answer=res.answer, context=res.bundle.text)
            ok = all(c.passed for c in check_expect(exp, r))
            stats["passed"] += ok
            cited = [s["memory_id"] for s in res.bundle.selected if s["tag"] in res.used_tags]
            for mid in cited:          # the label a user's 👍 / "wrong" button would give
                rt.mem.apply_feedback(res.bundle.trace_id, "up" if ok else "wrong", mid)
                stats["up" if ok else "wrong"] += 1
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(ROOT / "data" / "usage_store"))
    ap.add_argument("--generated", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-only", action="store_true")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    os.environ["MEMORY_DATA_DIR"] = args.dir                # separate store: db, vectors, models
    from memory.config import load_settings
    from memory.runtime import RagRuntime
    from memory.service import MemoryService
    from memory.schemas import utcnow

    s = load_settings()
    s.llm.model = s.llm.aux_model or s.llm.model            # 20b for everything: keep the 120b quota for the eval
    s.llm.extraction_model = None
    s.write.async_extraction = False
    s.consolidation.auto = False
    svc = MemoryService(s, start_worker=False)
    rt = RagRuntime(svc, show_citations=True)
    log = lambda m: print(m, flush=True)  # noqa: E731
    t0 = time.time()
    report: dict = {"meta": {"ts": datetime.now().isoformat(timespec="seconds"), "store": args.dir,
                             "model": s.llm.model, "generated": args.generated}}
    try:
        if not args.train_only:
            scen = []
            for f in ("core.yaml", "synthetic.yaml"):
                scen += yaml.safe_load((ROOT / "eval" / "scenarios" / f).read_text(encoding="utf-8")) or []
            log(f"Replaying {len(scen)} eval scenarios on {s.llm.model} …")
            report["scenarios"] = replay(rt, scen, log)
            log(f"  {report['scenarios']}")
            if args.generated:
                log(f"Generating {args.generated} conversations …")
                gen = generate(svc.llm, s.llm.model, args.generated, args.seed)
                (Path(args.dir) / "generated_conversations.json").write_text(json.dumps(gen, indent=1),
                                                                              encoding="utf-8")
                log(f"Replaying {len(gen)} generated conversations …")
                report["generated"] = replay(rt, gen, log)
                log(f"  {report['generated']}")
            report["sleep"] = []
            for days in (1, 3, 7):
                rep = svc.sleep(now=utcnow() + timedelta(days=days))
                report["sleep"].append({"days": days, **(rep.summary() if rep else {"status": "skipped"})})
                log(f"  sleep at +{days} d: {report['sleep'][-1]}")
        log("Training the gated learners …")
        report["learner_gates"] = json.loads(json.dumps({
            "ranker": svc.ranker.train(),
            "representation": svc.repr.train(),
            "retention": svc.retention_model.train(),
        }, default=str))
        report["active"] = {"ranker": svc.ranker.active, "representation": svc.repr.active,
                            "retention": svc.retention_model.active}
        report["store_counts"] = svc.store.counts()
        report["llm_usage"] = svc.llm_usage(hours=None)["total"]
    finally:
        rt.close()
    report["meta"]["seconds"] = round(time.time() - t0)
    for k, g in report["learner_gates"].items():
        log(f"  gate {k}: activated={g.get('activated')} reason={g.get('reason', '')}")
    out = ROOT / "eval" / "reports" / f"learners_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    log(f"Report: {out}")


if __name__ == "__main__":
    main()
