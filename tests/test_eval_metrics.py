"""Eval metrics + baselines plumbing (no LLM quota): metric routing of checks, answer-check detection, baselines."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

from baselines import PlainLLMRuntime, PlainRAGRuntime  # noqa: E402
from memory.embedder import HashEmbedder  # noqa: E402
from memory.llm import FakeLLM  # noqa: E402
from metrics import compute  # noqa: E402
from run_eval import ABLATIONS, is_answer_check  # noqa: E402


def chk(name, ok, kind="deterministic"):
    return {"name": name, "passed": ok, "kind": kind}


def test_metrics_route_checks():
    report = {"meta": {"system": "full", "model": "m"}, "results": [
        {"category": "fact_update", "errors": [], "steps": [{"latency_s": 2.0, "checks": [
            chk("answer_contains", True), chk("context_contains", True), chk("judge", False, "judge")]}]},
        {"category": "abstention", "errors": [], "steps": [{"latency_s": 4.0, "checks": [
            chk("abstains", False), chk("store {}", True)]}]},
        {"category": "forget", "errors": [], "steps": [{"checks": [chk("answer_not_contains", True)]}]},
    ]}
    m = compute(report)
    assert m["answer_checks"] == {"passed": 2, "total": 3, "rate": 0.667}
    assert m["recall_accuracy"]["total"] == 1 and m["update_correctness"]["passed"] == 1
    assert m["abstention_correctness"] == {"passed": 0, "total": 1, "rate": 0.0}
    assert m["forgetting_compliance"]["passed"] == 1
    assert m["internal_checks"]["total"] == 2 and m["judge"]["total"] == 1
    assert m["latency_s"]["mean"] == 3.0


def test_answer_check_names():
    assert is_answer_check("answer_contains_any_2") and is_answer_check("abstains")
    assert not is_answer_check("context_contains") and not is_answer_check("receipt_state")
    assert {"fast_weights", "working", "episodic"} <= set(ABLATIONS)


def test_baselines_answer_and_retrieve():
    seen = []
    llm = FakeLLM(chat_handler=lambda msgs: seen.append(msgs) or "ok")
    a = PlainLLMRuntime(llm)
    a.process_message("my code is QX-1", "s1")
    a.process_message("what is my code?", "s2")
    assert all("QX-1" not in m["content"] for m in seen[-1])          # A: nothing carries across sessions
    b = PlainRAGRuntime(llm, HashEmbedder())
    b.process_message("my code is QX-1", "s1")
    r = b.process_message("what is my code?", "s2")
    assert "QX-1" in r.bundle.text                                     # B: raw past messages are retrieved
