"""Compare systems: every complete run, grouped by system / ablation, model, scenario set and code version (git
commit) — mean and min–max over repeated runs (TAS criteria 7–8: comparison with the baselines, reproducible results).

    python eval/compare.py              → prints the tables and writes eval/reports/comparison.md
    python eval/plots.py                → the latest run per system as a chart (eval/reports/comparison.html)

A "run" is one pass over the scenario set: a report made with `--runs 3` holds three. Answer-level = only checks on
what the user sees (answer contains / does not contain, abstains, claims saved), so all systems — including baselines
without a memory store — are scored the same way (eval/metrics.py). Internal checks (context, receipts, memory store)
exist only for the cognitive system. Partial runs (--only / --category / --file) and incomplete runs (cut short by
the LLM quota, `meta.complete` false) are left out. Latency is the reply latency (L6).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import METRICS, compute  # noqa: E402

REPORTS = Path(__file__).resolve().parent / "reports"
ORDER = ["A_plain_llm", "B_plain_rag", "full"]
BASELINES = ("A_plain_llm", "B_plain_rag")
ANSWER = ("answer_contains", "answer_not_contains", "abstains", "claims_saved")


def _usable(data: dict) -> bool:
    meta = data.get("meta", {})
    args = meta.get("args", {})
    if "results" not in data or meta.get("partial") or args.get("only") or args.get("category") or args.get("file"):
        return False
    if meta.get("complete") is False:
        return False
    return not any("QuotaExhausted" in e or "quota" in e.lower() for r in data["results"] for e in r.get("errors", []))


def load_reports(reports_dir: Path = REPORTS) -> list[tuple[str, dict]]:
    out = []
    for f in sorted(reports_dir.glob("*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(data, dict) and _usable(data):
            out.append((f.name, data))
    return out


def split_runs(name: str, data: dict) -> list[tuple[str, dict]]:
    """A report with --runs N → N single-run reports (run id "file#k")."""
    by_run: dict[int, list] = defaultdict(list)
    for r in data["results"]:
        by_run[int(r.get("run", 1))].append(r)
    return [(f"{name}#{k}", {"meta": data["meta"], "results": rs}) for k, rs in sorted(by_run.items())]


def latest_reports(reports_dir: Path = REPORTS) -> dict[str, tuple[str, dict]]:
    """The latest usable report per system (used by plots.py)."""
    latest = {d.get("meta", {}).get("system", "full"): (n, d) for n, d in load_reports(reports_dir)}
    return dict(sorted(latest.items(), key=lambda kv: (ORDER.index(kv[0]) if kv[0] in ORDER else 99, kv[0])))


def short_sha(sha: str | None) -> str:
    """'627031b96b…-dirty' → '627031b-dirty'; None → 'untracked' (reports from before runs were recorded)."""
    if not sha:
        return "untracked"
    return sha[:7] + ("-dirty" if sha.endswith("-dirty") else "")


def _agg(vals: list[float | None]) -> dict[str, Any]:
    v = [x for x in vals if x is not None]
    if not v:
        return {"mean": None, "min": None, "max": None, "n": 0}
    return {"mean": round(sum(v) / len(v), 4), "min": round(min(v), 4), "max": round(max(v), 4), "n": len(v)}


def _cat_pass(data: dict) -> dict[str, list[bool]]:
    cats: dict[str, list[bool]] = defaultdict(list)
    for r in data["results"]:
        ans = [c for st in r["steps"] for c in st["checks"]
               if c["kind"] == "deterministic" and c["name"].startswith(ANSWER)]
        if ans:
            cats[r["category"]].append(not r["errors"] and all(c["passed"] for c in ans))
    return cats


def build_comparison(reports_dir: Path = REPORTS) -> dict[str, Any]:
    """Rows grouped by (system, model, number of scenarios), each aggregated over its runs, plus a per-category
    table. Shared by this script and GET /api/research/experiments/compare."""
    groups: dict[tuple, list[tuple[str, dict, dict]]] = defaultdict(list)
    for name, data in load_reports(reports_dir):
        for run_id, run in split_runs(name, data):
            m = compute(run)
            sha = short_sha(run["meta"].get("git_sha"))       # never average different code versions
            key = (m["system"], m["model"], len({r["id"] for r in run["results"]}), sha)
            groups[key].append((run_id, run, m))
    rows, cats = [], {}
    for (system, model, n_sc, sha), runs in sorted(
            groups.items(), key=lambda kv: (ORDER.index(kv[0][0]) if kv[0][0] in ORDER else 99, kv[0][0], -kv[0][2],
                                            kv[1][-1][0])):
        ms = [m for _, _, m in runs]
        label = f"{system} · {model} · {n_sc} scenarios · {sha}"
        row: dict[str, Any] = {
            "label": label, "system": system, "model": model, "scenarios": n_sc, "code": sha, "runs": len(runs),
            "run_ids": [rid for rid, _, _ in runs],
            "answer_checks": _agg([m["answer_checks"]["rate"] for m in ms]),
            "answer_checks_last": ms[-1]["answer_checks"],
            **{k: _agg([m[k]["rate"] for m in ms]) for k in METRICS},
            "internal_checks": None if system in BASELINES else _agg([m["internal_checks"]["rate"] for m in ms]),
            "reply_latency_mean_s": _agg([m["latency_s"]["mean"] for m in ms]),
            "reply_latency_p90_s": _agg([m["latency_s"]["p90"] for m in ms]),
            "write_latency_mean_s": _agg([(m.get("write_latency_s") or {}).get("mean") for m in ms]),
            "tokens_per_turn": _agg([(m.get("tokens") or {}).get("per_turn") for m in ms]),
        }
        rows.append(row)
        merged: dict[str, list[bool]] = defaultdict(list)
        for _, run, _ in runs:
            for c, v in _cat_pass(run).items():
                merged[c] += v
        cats[label] = {c: f"{sum(v)}/{len(v)}" for c, v in sorted(merged.items())}
    return {"rows": rows, "categories": cats, "markdown": to_markdown(rows, cats)}


def _pct(a: dict[str, Any] | None) -> str:
    if not a or a["mean"] is None:
        return "–"
    s = f"{round(100 * a['mean'])}%"
    if a["n"] > 1:
        s += f" ({round(100 * a['min'])}–{round(100 * a['max'])})"
    return s


def _num(a: dict[str, Any] | None, unit: str = "") -> str:
    if not a or a["mean"] is None:
        return "–"
    f = lambda x: f"{round(x, 2):g}"  # noqa: E731
    s = f"{f(a['mean'])}{unit}"
    if a["n"] > 1 and a["min"] != a["max"]:
        s += f" ({f(a['min'])}–{f(a['max'])})"
    return s


def to_markdown(rows: list[dict[str, Any]], cats: dict[str, dict[str, str]]) -> str:
    if not rows:
        return "No complete runs yet."
    head = ["system", "model", "scenarios", "code", "runs", "answer checks", *METRICS, "internal checks",
            "reply latency mean / p90", "write latency", "tokens / turn"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        lines.append("| " + " | ".join([
            r["system"], r["model"] or "?", str(r["scenarios"]), r["code"], str(r["runs"]), _pct(r["answer_checks"]),
            *[_pct(r[k]) for k in METRICS], _pct(r["internal_checks"]) if r["internal_checks"] else "n/a",
            f"{_num(r['reply_latency_mean_s'], ' s')} / {_num(r['reply_latency_p90_s'], ' s')}",
            _num(r["write_latency_mean_s"], " s"), _num(r["tokens_per_turn"])]) + " |")
    labels = [r["label"] for r in rows]
    allc = sorted({c for v in cats.values() for c in v})
    lines += ["", "Values are the mean over runs, (min–max) when there are several. Latency is the reply latency "
              "(message in → answer ready).", "",
              "Scenario runs whose answer-level checks all passed, per category:", "",
              "| category | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    for c in allc:
        lines.append(f"| {c} | " + " | ".join(cats[lb].get(c, "–") for lb in labels) + " |")
    return "\n".join(lines)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")     # Windows consoles default to cp1252
    except Exception:  # noqa: BLE001
        pass
    comp = build_comparison()
    if not comp["rows"]:
        sys.exit("no complete reports yet — run eval/run_eval.py (with --system A / B / --ablate …)")
    print(comp["markdown"])
    (REPORTS / "comparison.md").write_text("# System comparison (complete runs, grouped by system, model and "
                                           "scenario set)\n\n" + comp["markdown"] + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
