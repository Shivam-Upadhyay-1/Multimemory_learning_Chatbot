"""Scenario test runner (PRD T1.6 / Part IX) against the REAL LLM.

    python eval/run_eval.py                       # all scenarios in eval/scenarios/*.yaml
    python eval/run_eval.py --only t9_two_events  # one scenario (comma-separate for several)
    python eval/run_eval.py --category fact_update
    python eval/run_eval.py --runs 3              # repeat to expose LLM variance
    python eval/run_eval.py --no-judge            # skip LLM-judge checks (fewer API calls)
    python eval/run_eval.py --file my_tests.yaml  # one scenario file
    python eval/run_eval.py --system A            # baseline A: plain LLM (no long-term memory)
    python eval/run_eval.py --system B            # baseline B: conventional RAG over raw past messages
    python eval/run_eval.py --ablate fast_weights,working   # full system with components switched off
    python eval/run_eval.py --strict-model        # stop (and mark the run incomplete) if the model's quota runs out
    python eval/compare.py                        # table of the latest report per system / ablation

Every scenario runs on a fresh, empty, temporary memory store, so tests never touch data/rag_memory.db.
Writes eval/reports/<timestamp>.html (open in a browser) and .json, and records the run in the store's eval_runs
table (Research mode → Experiments).

Scenario steps: say / ask (with expect), new_session, store (database checks), advance_days: N (moves a virtual
clock N days forward and runs one sleep cycle at that time, so decay and consolidation happen inside the eval).
Latency: reply_latency_s per step is message in → answer ready; latency_s is the whole step, which also includes the
memory write (the eval writes synchronously so every turn sees the previous one's memories).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
import subprocess
import time
import webbrowser
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import yaml  # noqa: E402

from checks import StepResult, check_expect, check_store, judge  # noqa: E402
from report import write_report  # noqa: E402

SCEN_DIR = Path(__file__).resolve().parent / "scenarios"
ANSWER_CHECKS = ("answer_contains", "answer_not_contains", "abstains", "claims_saved")
ABLATIONS = {   # name → how the full system is changed (TAS ablation study)
    "fast_weights": lambda s: setattr(s.fast_weights, "enabled", False),
    "working": lambda s: setattr(s.working, "enabled", False),
    "graph": lambda s: setattr(s.graph, "enabled", False),
    "classifier": lambda s: setattr(s.classifier, "enabled", False),
    "tier2": lambda s: setattr(s.read, "tier2_enabled", False),
    "learned_ranker": lambda s: setattr(s.ranker, "enabled", False),
    "representation": lambda s: setattr(s.representation, "enabled", False),
    "episodic": lambda s: s.read.disabled_types.append("episodic"),
    "semantic": lambda s: s.read.disabled_types.append("semantic"),
    "procedural": lambda s: s.read.disabled_types.append("procedural"),
    # TAS 10.3 lifecycle ablations (L2)
    "gate": lambda s: (setattr(s.gate, "store_threshold", 0.0), setattr(s.gate, "discard_threshold", 0.0),
                       setattr(s.gate, "temporary_protect_importance", 0.0),
                       setattr(s.write, "min_store_confidence", 0.0)),          # store everything (secrets still not)
    "decay": lambda s: (setattr(s.retention, "archive_threshold", 0.0),
                        setattr(s.retention_learning, "enabled", False)),       # never archive
    "consolidation": lambda s: setattr(s.consolidation, "generalise", False),   # no episodes → facts / skills
    "prefilter": lambda s: setattr(s.classifier, "prefilter", False),           # L6: extract every message (before)
}


def is_answer_check(name: str) -> bool:
    return name.startswith(ANSWER_CHECKS) or name == "answer_contains_any" or name.startswith("answer_contains_any")
REPORT_DIR = Path(__file__).resolve().parent / "reports"


def load_scenarios(args) -> list[dict]:
    files = [Path(args.file)] if args.file else sorted(p for p in SCEN_DIR.glob("*.yaml") if not p.name.startswith("_"))
    out = []
    for f in files:
        for sc in yaml.safe_load(f.read_text(encoding="utf-8")) or []:
            sc["_file"] = f.name
            out.append(sc)
    if args.only:
        want = set(args.only.split(","))
        out = [s for s in out if s["id"] in want]
    if args.category:
        out = [s for s in out if s.get("category") == args.category]
    return out


def run_scenario(sc: dict, base_settings, llm, embedder, use_judge: bool, run_no: int, system: str = "full") -> dict:
    from memory.runtime import RagRuntime
    from memory.service import MemoryService
    from memory.store_sqlite import SQLiteStore
    from memory.vector_index import FakeIndex
    from baselines import PlainLLMRuntime, PlainRAGRuntime

    tmp = tempfile.mkdtemp(prefix=f"eval_{sc['id']}_")
    s = base_settings.model_copy(deep=True)
    s.paths.db = str(Path(tmp) / "m.db")
    s.write.async_extraction = False          # deterministic: every write completes before the next turn
    for name in ("fast_weights", "ranker", "representation", "retention_learning"):
        blk = getattr(s, name)
        blk.path = str(Path(tmp) / "models" / Path(blk.path).name)
    svc = None
    if system == "A":
        rt = PlainLLMRuntime(llm)
    elif system == "B":
        rt = PlainRAGRuntime(llm, embedder)
    else:
        svc = MemoryService(s, llm=llm, embedder=embedder, index=FakeIndex(), store=SQLiteStore(s.paths.db),
                            start_worker=False)
        rt = RagRuntime(svc, show_citations=True)
    session_no, steps = 1, []
    offset_days = 0.0                          # virtual clock (advance_days steps)
    t0 = time.time()
    try:
        for step in sc.get("steps", []):
            if step.get("new_session"):
                session_no += 1
                steps.append(StepResult(kind="new_session", text="— new session (short-term history cleared) —"))
                continue
            if "advance_days" in step:
                offset_days += float(step["advance_days"])
                r = StepResult(kind="advance_days", text=f"— {step['advance_days']} day(s) later (virtual clock "
                                                         f"+{offset_days:g} d): sleep cycle —")
                if svc is not None:            # baselines have no lifecycle: the step is a no-op for them
                    from memory.schemas import utcnow
                    t = time.time()
                    try:
                        rep = svc.sleep(now=utcnow() + timedelta(days=offset_days))
                        r.context = json.dumps(rep.summary() if rep else {"status": "already sleeping"}, default=str)
                    except Exception as e:  # noqa: BLE001
                        r.error = f"{type(e).__name__}: {e}"
                    r.latency_s = round(time.time() - t, 2)
                steps.append(r)
                continue
            if "store" in step:
                if svc is not None:
                    steps.append(StepResult(kind="store", text="database check",
                                            checks=check_store(svc.store, step["store"])))
                continue
            kind = "ask" if "ask" in step else "say"
            text = step[kind]
            r = StepResult(kind=kind, text=text)
            t = time.time()
            try:
                res = rt.process_message(text, f"{sc['id']}-s{session_no}")
                r.answer = res.answer
                r.context = res.bundle.text
                r.intent = res.bundle.plan.intent if res.bundle.plan else None
                r.plan = res.bundle.plan.model_dump(mode="json") if res.bundle.plan else {}
                r.receipt = res.receipt.model_dump(mode="json") if res.receipt else None
                if svc is not None:
                    row = svc.store.q("SELECT candidates FROM retrieval_log WHERE id=?", (res.bundle.trace_id,))
                    r.candidates = json.loads(row[0]["candidates"]) if row and row[0]["candidates"] else []
                tm = getattr(res, "timings", None) or {}
                r.reply_latency_s = tm.get("reply_s")
                r.write_latency_s = tm.get("write_s")
            except Exception as e:  # noqa: BLE001
                r.error = f"{type(e).__name__}: {e}"
            r.latency_s = round(time.time() - t, 2)
            if r.reply_latency_s is None and r.error is None:
                r.reply_latency_s = r.latency_s     # baselines A / B: the whole step is the reply
            exp = step.get("expect") or {}
            if svc is None:      # baselines have no memory internals: score what the user sees (the answer)
                exp = {k: v for k, v in exp.items() if is_answer_check(k) or k == "judge"}
            if r.error is None:
                r.checks = check_expect(exp, r)
                if use_judge and exp.get("judge"):
                    r.checks.append(judge(llm, exp["judge"], text, r.answer, r.context))
            steps.append(r)
    finally:
        rt.close()
        shutil.rmtree(tmp, ignore_errors=True)
    det = [c for st in steps for c in st.checks if c.kind == "deterministic"]
    jud = [c for st in steps for c in st.checks if c.kind == "judge"]
    errors = [st.error for st in steps if st.error]
    ans = [c for c in det if is_answer_check(c.name)]
    return {
        "answer_checks": len(ans), "answer_failed": sum(not c.passed for c in ans),
        "answer_passed": not errors and all(c.passed for c in ans),
        "id": sc["id"], "category": sc.get("category", "uncategorised"), "description": sc.get("description", ""),
        "file": sc.get("_file"), "run": run_no, "seconds": round(time.time() - t0, 1),
        "passed": not errors and all(c.passed for c in det),
        "judge_passed": all(c.passed for c in jud) if jud else None,
        "n_checks": len(det), "n_failed": sum(not c.passed for c in det), "errors": errors,
        "steps": [asdict(st) | {"passed": st.passed} for st in steps],
    }


def git_sha() -> str | None:
    """HEAD commit, with "-dirty" when tracked files have uncommitted changes (such runs never group with the
    committed code's runs in compare.py)."""
    try:
        run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout  # noqa: E731
        sha = run("rev-parse", "HEAD").strip()
        dirty = bool(run("status", "--porcelain", "--untracked-files=no").strip())
        return (sha + ("-dirty" if dirty else "")) or None
    except Exception:  # noqa: BLE001
        return None


def record_run(settings, report: dict) -> None:
    """One row per run in the store's eval_runs table (Research mode → Experiments, L4). The JSON report stays the
    full record; this row is the index. Never fails the run."""
    try:
        from memory.store_sqlite import SQLiteStore
        from metrics import compute
        meta = report["meta"]
        config = {k: meta.get(k) for k in ("id", "system", "model", "aux_model", "ablations", "runs", "strict",
                                           "judge", "complete", "partial", "models_used")}
        config["scenarios"] = len({r["id"] for r in report["results"]})
        store = SQLiteStore(settings.resolve(settings.paths.db))
        try:
            with store.tx() as c:
                c.execute("INSERT INTO eval_runs(ts, git_sha, config, metrics) VALUES (?,?,?,?)",
                          (meta["ts"], meta.get("git_sha"), json.dumps(config), json.dumps(compute(report), default=str)))
        finally:
            store.close()
    except Exception as e:  # noqa: BLE001
        print(f"(could not record the run in eval_runs: {e})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only")
    ap.add_argument("--category")
    ap.add_argument("--file")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--no-open", action="store_true", help="don't open the report in a browser")
    ap.add_argument("--system", choices=["full", "A", "B"], default="full",
                    help="full = cognitive memory; A = plain LLM; B = conventional RAG")
    ap.add_argument("--ablate", default="", help="comma list: " + ",".join(ABLATIONS))
    ap.add_argument("--strict-model", action="store_true",
                    help="stop the run and mark it incomplete when the configured model's quota runs out on every key, "
                         "instead of carrying on with errors (results never mix models or partial runs)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass

    from memory.config import load_settings
    from memory.embedder import build_embedder
    from memory.llm import build_llm, usage_delta

    sha_at_start = git_sha()                    # the code this process runs (later edits don't relabel the run)
    scenarios = load_scenarios(args)
    if not scenarios:
        sys.exit("no scenarios matched")
    settings = load_settings()
    # per-minute limits (Groq: tokens per minute) clear within a minute: an eval waits them out instead of failing;
    # only a daily limit ends a run (and --strict-model then marks it incomplete)
    settings.llm.pool_max_wait_s = max(settings.llm.pool_max_wait_s, 70.0)
    ablate = [a for a in args.ablate.split(",") if a]
    for a in ablate:
        if a not in ABLATIONS:
            sys.exit(f"unknown ablation {a!r}; choose from {', '.join(ABLATIONS)}")
        ABLATIONS[a](settings)
    label = {"A": "A_plain_llm", "B": "B_plain_rag"}.get(args.system) or ("full" + "".join(f"-no_{a}" for a in ablate))
    print(f"System: {label}")
    print(f"LLM: {settings.llm.model} @ {settings.llm.base_url}")
    print(f"{len(scenarios)} scenario(s) × {args.runs} run(s). Loading embedding model…", flush=True)
    llm = build_llm(settings)
    embedder = build_embedder(settings)

    results = []
    stopped = None                              # --strict-model: why the run was cut short
    for run in range(1, args.runs + 1):
        if stopped:
            break
        for sc in scenarios:
            print(f"  [{run}] {sc['id']:<32}", end="", flush=True)
            before = llm.usage() if hasattr(llm, "usage") else None
            res = run_scenario(sc, settings, llm, embedder, not args.no_judge, run, args.system)
            if before is not None:      # tokens the system spent on this scenario (judge calls listed, not counted)
                res["tokens"] = usage_delta(before, llm.usage())
            results.append(res)
            j = {None: "", True: "  judge ✔", False: "  judge ✘"}[res["judge_passed"]]
            status = "PASS" if res["passed"] else ("ERROR" if res["errors"] else "FAIL")
            tok = f", {res['tokens']['total_tokens']:,} tokens" if res.get("tokens") else ""
            print(f"{status:<5} {res['n_checks'] - res['n_failed']}/{res['n_checks']} checks{j}  ({res['seconds']}s{tok})")
            for st in res["steps"]:
                for c in st["checks"]:
                    if not c["passed"]:
                        print(f"        ✘ [{st['kind']}] {st['text'][:50]!r}: {c['name']} — {c['detail'][:160]}")
                if st.get("error"):
                    print(f"        ! {st['error'][:200]}")
            if args.strict_model and any("QuotaExhausted" in e or "Daily limit" in e for e in res["errors"]):
                stopped = f"quota exhausted for {settings.llm.model} during {sc['id']} (run {run})"
                print(f"\n--strict-model: {stopped} — stopping; this run is marked incomplete.")
                break

    usage = llm.usage() if hasattr(llm, "usage") else None
    quota_hit = any("QuotaExhausted" in e or "Daily limit" in e for r in results for e in r.get("errors", []))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    meta = {"id": stamp, "ts": datetime.now().isoformat(timespec="seconds"), "model": settings.llm.model,
            "aux_model": settings.llm.aux_model, "provider": settings.llm.provider,
            "embed_model": settings.embedding.model, "runs": args.runs, "judge": not args.no_judge, "system": label,
            "ablations": ablate, "strict": args.strict_model,
            "complete": not stopped and not quota_hit, "stopped": stopped,
            "models_used": sorted((usage or {}).get("by_model", {})),
            "partial": bool(args.only or args.category or args.file),
            "git_sha": sha_at_start, "thresholds": settings.read.thresholds, "args": vars(args), "token_usage": usage}
    REPORT_DIR.mkdir(exist_ok=True)
    report = {"meta": meta, "results": results}
    (REPORT_DIR / f"{stamp}.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    html_path = write_report(REPORT_DIR / f"{stamp}.html", meta, results)
    record_run(settings, report)
    n = len(results)
    p = sum(r["passed"] for r in results)
    jr = [r for r in results if r["judge_passed"] is not None]
    pa = sum(r["answer_passed"] for r in results)
    ac = sum(r["answer_checks"] for r in results)
    af = sum(r["answer_failed"] for r in results)
    print(f"\n[{label}] answer-level: {pa}/{n} scenarios, {ac - af}/{ac} answer checks")
    print(f"{p}/{n} scenarios passed deterministic checks"
          + (f"; judge passed {sum(r['judge_passed'] for r in jr)}/{len(jr)}" if jr else ""))
    tot = sum((r.get("tokens") or {}).get("total_tokens", 0) for r in results)
    turns = sum(len(r["steps"]) for r in results)
    if tot:
        print(f"LLM tokens (system, judge excluded): {tot:,} total, {round(tot / max(turns, 1)):,} per turn")
    rl = sorted(st["reply_latency_s"] for r in results for st in r["steps"] if st.get("reply_latency_s") is not None)
    if rl:
        print(f"Reply latency: mean {sum(rl) / len(rl):.2f} s, p90 {rl[min(len(rl) - 1, int(0.9 * len(rl)))]:.2f} s "
              f"over {len(rl)} replies")
    if not meta["complete"]:
        print("Run INCOMPLETE (quota) — compare.py ignores it.")
    print(f"Report: {html_path}")
    if not args.no_open:
        webbrowser.open(html_path.as_uri())


if __name__ == "__main__":
    main()
