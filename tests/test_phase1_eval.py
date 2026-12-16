"""Phase 1 measurement tooling (improvement plan L1, L2, L6), offline: scripted LLM, fake index, real embedder.

L2: the gate / decay / consolidation ablation switches and the `advance_days` virtual-clock step.
L1: compare.py groups runs by system, model, scenario set and code version, and skips partial / incomplete runs.
L6: reply latency is measured separately from the memory write and stored per message with a trace id.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from conftest import ScriptedLLM, make_settings

EVAL = Path(__file__).resolve().parent.parent / "eval"
sys.path.insert(0, str(EVAL))

import compare  # noqa: E402
import run_eval  # noqa: E402
from metrics import compute  # noqa: E402

LUNCH = "I had pasta for lunch today."
NAME = "My name is Ananya Rao."
SCRIPT = {
    LUNCH: [dict(type="episodic", content="The user had pasta for lunch.", confidence=0.9, importance=0.2,
                 durability="durable", title="Pasta lunch", occurred_at="today",
                 cues=["what did I have for lunch?"])],
    NAME: [dict(type="semantic", content="The user's name is Ananya Rao.", confidence=0.95, importance=0.95,
                fact_key="user_name", value="Ananya Rao", modality="asserted", cues=["what is my name?"])],
}


# ---------------------------------------------------------------------------------------------- L2 switches
def test_lifecycle_ablation_switches(tmp_path):
    s = make_settings(tmp_path)
    run_eval.ABLATIONS["gate"](s)
    assert s.gate.store_threshold == s.gate.discard_threshold == s.write.min_store_confidence == 0
    assert s.gate.temporary_protect_importance == 0          # temporary info is stored too
    run_eval.ABLATIONS["decay"](s)
    assert s.retention.archive_threshold == 0 and s.retention_learning.enabled is False
    run_eval.ABLATIONS["consolidation"](s)
    assert s.consolidation.generalise is False


def test_consolidation_switch_skips_generalisation_but_keeps_retention(make_service, monkeypatch):
    svc = make_service(SCRIPT)
    svc.settings.consolidation.generalise = False
    monkeypatch.setattr(svc.consolidation, "cluster_episodes",
                        lambda *a, **k: pytest.fail("clustering must not run with generalise off"))
    rep = svc.sleep()
    assert rep is not None and rep.clusters == 0 and rep.consolidated == []
    assert rep.retention is not None                          # decay still ran


# ---------------------------------------------------------------------------------------------- L2 virtual clock
def _lifecycle(st_embedder, tmp_path, ablate=()):
    s = make_settings(tmp_path)
    for a in ablate:
        run_eval.ABLATIONS[a](s)
    sc = {"id": "t_decay", "steps": [
        {"say": NAME}, {"say": LUNCH},
        {"advance_days": 60},
        {"store": [{"status": "archived", "count_min": 1}, {"fact_key": "user_name", "status": "active"}]},
    ]}
    return run_eval.run_scenario(sc, s, ScriptedLLM(SCRIPT), st_embedder, use_judge=False, run_no=1)


def test_advance_days_lets_decay_happen_inside_a_scenario(st_embedder, tmp_path):
    res = _lifecycle(st_embedder, tmp_path)
    kinds = [st["kind"] for st in res["steps"]]
    assert "advance_days" in kinds
    clock = next(st for st in res["steps"] if st["kind"] == "advance_days")
    assert clock["error"] is None and json.loads(clock["context"])["retention"]
    assert res["passed"], [c for st in res["steps"] for c in st["checks"] if not c["passed"]]


def test_decay_ablation_archives_nothing(st_embedder, tmp_path):
    res = _lifecycle(st_embedder, tmp_path, ablate=("decay",))
    store = next(st for st in res["steps"] if st["kind"] == "store")
    archived = next(c for c in store["checks"] if "archived" in c["name"])
    assert archived["passed"] is False and "matched 0" in archived["detail"]


def test_reply_latency_is_recorded_per_step(st_embedder, tmp_path):
    res = run_eval.run_scenario({"id": "t_lat", "steps": [{"say": NAME}, {"ask": "What is my name?"}]},
                                make_settings(tmp_path), ScriptedLLM(SCRIPT), st_embedder, False, 1)
    for st in res["steps"]:
        assert 0 <= st["reply_latency_s"] <= st["latency_s"] + 0.01
    assert res["steps"][0]["write_latency_s"] is not None    # implicit fact written after the reply (sync in eval)


# ---------------------------------------------------------------------------------------------- L6 runtime timing
def test_message_timing_and_trace_are_stored(make_service):
    from memory.runtime import RagRuntime
    svc = make_service(SCRIPT)
    rt = RagRuntime(svc)
    res = rt.process_message(NAME, "s1")
    tm = res.timings
    assert tm["trace_id"] == res.bundle.trace_id and tm["reply_s"] >= 0
    assert {"working_memory", "retrieval", "answer", "post"} <= set(tm["stages_ms"])
    row = svc.store.q("SELECT reply_ms, write_ms, stages FROM message_timings WHERE trace_id=?", (tm["trace_id"],))[0]
    assert row["reply_ms"] >= 0 and row["write_ms"] is not None and json.loads(row["stages"])["answer"] >= 0
    summ = svc.store.timings_summary()
    assert summ["reply_ms"]["n"] == 1 and "answer" in summ["stages_ms"]


def test_llm_usage_rows_carry_the_message_trace(make_service):
    from memory.runtime import RagRuntime
    svc = make_service(SCRIPT)
    seen: list[str | None] = []

    class Traced(ScriptedLLM):        # a fake that behaves like the pooled client's trace() + on_usage
        def __init__(self, script):
            super().__init__(script)
            self._tid = None

        def trace(self, tid):
            from contextlib import contextmanager

            @contextmanager
            def cm():
                prev, self._tid = self._tid, tid
                try:
                    yield
                finally:
                    self._tid = prev
            return cm()

        def chat(self, messages, **kw):
            svc.store.add_llm_usage({"key": "K", "model": "m", "purpose": "answer", "total_tokens": 7,
                                     "trace_id": self._tid})
            seen.append(self._tid)
            return "ok"

    svc.llm = Traced(SCRIPT)
    res = RagRuntime(svc).process_message("What is my name?", "s1")
    assert seen and seen[0] == res.timings["trace_id"]
    assert svc.store.q("SELECT COUNT(*) FROM llm_usage WHERE trace_id=?", (res.timings["trace_id"],))[0][0] == 1


# ---------------------------------------------------------------------------------------------- L1 comparison
def _report(system="full", run=1, sha="abc1234def", complete=True, only=None, rate=1.0, reply=1.0):
    passed = rate >= 0.5
    steps = [{"kind": "ask", "latency_s": reply + 2, "reply_latency_s": reply, "write_latency_s": 2.0,
              "checks": [{"name": "answer_contains", "passed": passed, "kind": "deterministic", "detail": ""}]}]
    return {"meta": {"system": system, "model": "m", "git_sha": sha, "complete": complete,
                     "args": {"only": only}},
            "results": [{"id": "s1", "category": "c", "run": run, "errors": [], "steps": steps}]}


def test_compare_groups_runs_and_skips_partial_or_incomplete(tmp_path):
    files = {"1.json": _report(run=1, rate=1.0), "2.json": _report(run=1, rate=0.0),
             "3.json": _report(complete=False), "4.json": _report(only="s1"),
             "5.json": _report(sha="fff0000aaa"), "6.json": _report(system="B_plain_rag", sha=None)}
    for n, d in files.items():
        (tmp_path / n).write_text(json.dumps(d), encoding="utf-8")
    comp = compare.build_comparison(tmp_path)
    rows = {(r["system"], r["code"]): r for r in comp["rows"]}
    assert set(rows) == {("full", "abc1234"), ("full", "fff0000"), ("B_plain_rag", "untracked")}
    two = rows[("full", "abc1234")]
    assert two["runs"] == 2 and two["answer_checks"] == {"mean": 0.5, "min": 0.0, "max": 1.0, "n": 2}
    assert two["reply_latency_mean_s"]["mean"] == 1.0          # reply latency, not the whole step
    assert "| full |" in comp["markdown"]


def test_metrics_prefer_reply_latency_and_sum_llm_time():
    rep = _report(reply=0.5)
    rep["results"][0]["tokens"] = {"total_tokens": 10, "prompt_tokens": 8, "completion_tokens": 2, "calls": 2,
                                   "by_purpose": {"answer": {"latency_ms": 300}, "eval_judge": {"latency_ms": 900}}}
    m = compute(rep)
    assert m["latency_s"]["mean"] == 0.5 and m["step_latency_s"]["mean"] == 2.5
    assert m["write_latency_s"]["mean"] == 2.0 and m["llm_ms_by_purpose"] == {"answer": 300}


def test_runs_on_uncommitted_code_are_labelled_dirty():
    assert compare.short_sha("627031b96b8b20f5ba08fe7941edd9898067bdb7-dirty") == "627031b-dirty"
    assert compare.short_sha("627031b96b8b20f5ba08fe7941edd9898067bdb7") == "627031b"
    assert compare.short_sha(None) == "untracked"
