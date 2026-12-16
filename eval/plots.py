"""Plots for the system comparison (Plotly, one self-contained HTML file).

    python eval/plots.py              → eval/reports/comparison.html
    python eval/plots.py --learning   → eval/reports/learning.html (latest learning_*.json: adaptation curve,
                                        retrieval benchmark, interference — eval/learning_eval.py)

Uses the latest complete report per system (same selection as compare.py). Also appends every complete run's
metrics to eval/reports/runs.jsonl — the experiment-tracking log (MLflow-style, without the extra dependency).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import latest_reports  # noqa: E402
from metrics import METRICS, compute  # noqa: E402

REPORTS = Path(__file__).resolve().parent / "reports"
LABELS = {"answer_checks": "All answer checks", "recall_accuracy": "Recall", "abstention_correctness": "Abstention",
          "update_correctness": "Updates", "forgetting_compliance": "Forgetting", "save_claim_honesty": "Save honesty"}


def learning(path: Path | None = None) -> Path:
    """Charts for the learning-half experiments (improvement plan L3 step 8)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    files = sorted(REPORTS.glob("learning_*.json"))
    path = path or (files[-1] if files else None)
    if path is None:
        sys.exit("no learning report yet — run python eval/learning_eval.py all")
    rep = json.loads(Path(path).read_text(encoding="utf-8"))
    fig = make_subplots(rows=2, cols=2, vertical_spacing=0.16, horizontal_spacing=0.1, subplot_titles=(
        "Adaptation: recall@1 on the queries the rules miss", "Adaptation: MRR, all queries",
        "Retrieval benchmark, held-out wordings", "Interference: set-1 recall@1 after learning set 2"))
    colors = {"fast_weights_on": "#3b5bdb", "fast_weights_off": "#868e96"}
    a = rep.get("adaptation", {}).get("conditions", {})
    reps = ["1", "2", "3", "4", "5", "1 again"]
    for cond, d in a.items():
        name = "fast weights on" if cond.endswith("on") else "fast weights off"
        fig.add_scatter(x=reps, y=[c["recall@1"] for c in d["curve_hard"]], mode="lines+markers", name=name,
                        line=dict(color=colors[cond]), row=1, col=1, legendgroup=cond)
        fig.add_scatter(x=reps, y=[c["mrr"] for c in d["curve"]], mode="lines+markers", name=name, showlegend=False,
                        line=dict(color=colors[cond], dash="dot"), row=1, col=2, legendgroup=cond)
    bm = rep.get("benchmark", {}).get("conditions", {})
    palette = ["#868e96", "#3b5bdb", "#f59f00", "#0c8599", "#7048e8"]
    for i, (cond, m) in enumerate(bm.items()):
        fig.add_bar(x=["recall@1", "recall@5", "MRR", "in context", "recall@1 (hard)"],
                    y=[m["all"]["recall@1"], m["all"]["recall@5"], m["all"]["mrr"], m["all"].get("in_context"),
                       m["hard"]["recall@1"]], name=cond.replace("_", " "), marker_color=palette[i % len(palette)],
                    row=2, col=1)
    for i, (load, d) in enumerate(rep.get("interference", {}).items()):
        for j, rule in enumerate(("delta", "hebbian")):
            if rule not in d:
                continue
            fig.add_bar(x=[f"{load}: trained", f"{load}: held-out"],
                        y=[d[rule]["after_set2"]["set1"], d[rule]["after_set2"]["set1_heldout"]],
                        name=f"{rule} rule", marker_color=["#3b5bdb", "#e8590c"][j], showlegend=i == 0,
                        legendgroup=rule, row=2, col=2)
    fig.update_yaxes(range=[0, 1.05])
    fig.update_layout(title=f"Learning half — {rep['meta'].get('targets')} targets, "
                            f"{rep['meta'].get('distractors')} distractors, {rep['meta'].get('embed_model')} "
                            f"({Path(path).name})", barmode="group", template="plotly_white", height=820,
                      legend=dict(orientation="h", y=-0.08))
    out = REPORTS / "learning.html"
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"wrote {out}")
    return out


def main() -> None:
    if "--learning" in sys.argv:
        learning()
        return
    import plotly.graph_objects as go

    latest = latest_reports()
    if not latest:
        sys.exit("no complete reports yet")
    rows = {s: compute(d) for s, (_, d) in latest.items()}
    track = REPORTS / "runs.jsonl"
    seen = set()
    if track.exists():
        seen = {json.loads(line).get("report") for line in track.read_text(encoding="utf-8").splitlines() if line.strip()}
    with track.open("a", encoding="utf-8") as fh:
        for s, (name, _) in latest.items():
            if name not in seen:
                fh.write(json.dumps({"report": name, **rows[s]}) + "\n")

    keys = ["answer_checks", *METRICS]
    fig = go.Figure()
    palette = ["#868e96", "#f59f00", "#3b5bdb", "#0c8599", "#7048e8", "#e8590c"]
    for i, (s, m) in enumerate(rows.items()):
        vals = [(m[k]["rate"] or 0) * 100 if m[k]["total"] else None for k in keys]
        text = [f"{m[k]['passed']}/{m[k]['total']}" if m[k]["total"] else "n/a" for k in keys]
        fig.add_bar(name=f"{s} ({m['model']})", x=[LABELS[k] for k in keys], y=vals, text=text,
                    textposition="outside", marker_color=palette[i % len(palette)])
    fig.update_layout(title="Answer-level accuracy by system (latest complete run each)", barmode="group",
                      yaxis=dict(title="% of checks passed", range=[0, 110]), template="plotly_white",
                      legend=dict(orientation="h", y=-0.2), height=520)
    out = REPORTS / "comparison.html"
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
