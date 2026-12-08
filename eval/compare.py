"""Compare systems: the latest complete report of each system / ablation, side by side (research question of the TAS).

    python eval/compare.py              → prints the tables and writes eval/reports/comparison.md
    python eval/plots.py                → the same as a chart (eval/reports/comparison.html)

Answer-level = only checks on what the user sees (answer contains / does not contain, abstains, claims saved), so all
systems — including baselines without a memory store — are scored the same way (eval/metrics.py). Internal checks
(context, receipts, memory store) exist only for the cognitive system. Partial runs (--only / --category) and runs
cut short by the LLM's daily quota are excluded. Runs over different scenario sets are labelled with their size.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import METRICS, compute  # noqa: E402
from run_eval import is_answer_check  # noqa: E402

REPORTS = Path(__file__).resolve().parent / "reports"
ORDER = ["A_plain_llm", "B_plain_rag", "full"]


def latest_reports() -> dict[str, tuple[str, dict]]:
    latest: dict[str, tuple[str, dict]] = {}
    for f in sorted(REPORTS.glob("*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        meta = data.get("meta", {})
        if "results" not in data or meta.get("args", {}).get("only") or meta.get("args", {}).get("category"):
            continue
        if any("QuotaExhausted" in e or "quota" in e.lower() for r in data["results"] for e in r.get("errors", [])):
            continue
        latest[meta.get("system", "full")] = (f.name, data)
    return dict(sorted(latest.items(), key=lambda kv: (ORDER.index(kv[0]) if kv[0] in ORDER else 99, kv[0])))


def _cats(data: dict) -> dict[str, str]:
    cats: dict[str, list[bool]] = defaultdict(list)
    for r in data["results"]:
        ans = [c for st in r["steps"] for c in st["checks"] if c["kind"] == "deterministic" and is_answer_check(c["name"])]
        if ans:
            cats[r["category"]].append(not r["errors"] and all(c["passed"] for c in ans))
    return {k: f"{sum(v)}/{len(v)}" for k, v in sorted(cats.items())}


def main() -> None:
    latest = latest_reports()
    if not latest:
        sys.exit("no complete reports yet — run eval/run_eval.py (with --system A / B / --ablate …)")
    ms = {s: compute(d) for s, (_, d) in latest.items()}
    fmt = lambda x: f"{x['passed']}/{x['total']} ({round(100 * x['rate'])}%)" if x["total"] else "–"  # noqa: E731
    lines = ["| system | model | scenarios | answer checks | " + " | ".join(METRICS) + " | internal checks | latency mean / p90 | tokens / turn | report |",
             "|---|---|---|---|" + "---|" * len(METRICS) + "---|---|---|---|"]
    for s, m in ms.items():
        internal = fmt(m["internal_checks"]) if s not in ("A_plain_llm", "B_plain_rag") else "n/a"
        lines.append(f"| {s} | {m['model']} | {m['scenarios']} | {fmt(m['answer_checks'])} | "
                     + " | ".join(fmt(m[k]) for k in METRICS)
                     + f" | {internal} | {m['latency_s']['mean']} / {m['latency_s']['p90']} s"
                     + f" | {(m.get('tokens') or {}).get('per_turn') or '–'} | {latest[s][0]} |")
    cats = {s: _cats(d) for s, (_, d) in latest.items()}
    allc = sorted({c for v in cats.values() for c in v})
    lines += ["", "Scenarios whose answer-level checks all passed, per category:", "",
              "| category | " + " | ".join(ms) + " |", "|---|" + "---|" * len(ms)]
    for c in allc:
        lines.append(f"| {c} | " + " | ".join(cats[s].get(c, "–") for s in ms) + " |")
    out = "\n".join(lines)
    print(out)
    (REPORTS / "comparison.md").write_text("# System comparison (latest complete run per system)\n\n" + out + "\n",
                                           encoding="utf-8")


if __name__ == "__main__":
    main()
