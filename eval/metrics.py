"""Research metrics from an eval report (docs/experiments.md §1) — identical for every system (A, B, C, ablations).

Only answer-level checks feed the cross-system metrics, so baselines without a memory store are scored fairly.
Internal correctness (context / receipt / store checks) is reported separately for the cognitive system.
Cost: LLM tokens the system spent per turn (from the provider's `usage`; eval-judge calls excluded), when recorded.
"""
from __future__ import annotations

from typing import Any

METRICS = {   # metric → which deterministic checks feed it
    "recall_accuracy": lambda name, cat: name.startswith("answer_contains") and cat not in ("abstention",),
    "abstention_correctness": lambda name, cat: name == "abstains",
    "update_correctness": lambda name, cat: cat == "fact_update" and name.startswith("answer_"),
    "forgetting_compliance": lambda name, cat: cat == "forget" and name.startswith(("answer_", "abstains")),
    "save_claim_honesty": lambda name, cat: name == "claims_saved",
}
ANSWER = ("answer_contains", "answer_not_contains", "abstains", "claims_saved")
INTERNAL = ("context_contains", "context_not_contains", "receipt_state", "store", "not_found", "intent")


def _rate(xs: list[bool]) -> dict[str, Any]:
    return {"passed": sum(xs), "total": len(xs), "rate": round(sum(xs) / len(xs), 3) if xs else None}


def compute(report: dict[str, Any]) -> dict[str, Any]:
    per: dict[str, list[bool]] = {m: [] for m in METRICS}
    answer: list[bool] = []
    internal: list[bool] = []
    judge: list[bool] = []
    lat: list[float] = []
    for r in report["results"]:
        cat = r.get("category", "")
        for st in r["steps"]:
            if st.get("latency_s"):
                lat.append(float(st["latency_s"]))
            for c in st["checks"]:
                name, ok = c["name"], bool(c["passed"])
                if c["kind"] == "judge":
                    judge.append(ok)
                    continue
                if name.startswith(ANSWER):
                    answer.append(ok)
                elif name.startswith(INTERNAL):
                    internal.append(ok)
                for m, f in METRICS.items():
                    if f(name, cat):
                        per[m].append(ok)
    lat.sort()
    tok = [r["tokens"] for r in report["results"] if r.get("tokens")]
    turns = sum(len(r["steps"]) for r in report["results"] if r.get("tokens"))
    tokens = None
    if tok:      # cost: what the system spent (the eval judge is excluded in run_eval)
        total = sum(t["total_tokens"] for t in tok)
        tokens = {"total": total, "per_turn": round(total / turns) if turns else None,
                  "prompt": sum(t["prompt_tokens"] for t in tok), "completion": sum(t["completion_tokens"] for t in tok),
                  "calls": sum(t["calls"] for t in tok)}
    return {
        "system": report["meta"].get("system", "full"), "model": report["meta"].get("model"),
        "scenarios": len(report["results"]),
        "answer_checks": _rate(answer),
        **{m: _rate(v) for m, v in per.items()},
        "internal_checks": _rate(internal),
        "judge": _rate(judge),
        "latency_s": {"mean": round(sum(lat) / len(lat), 2) if lat else None,
                      "p90": lat[min(len(lat) - 1, int(0.9 * len(lat)))] if lat else None},
        "errors": sum(len(r.get("errors", [])) for r in report["results"]),
        "tokens": tokens,
    }
