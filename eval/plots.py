"""Plots for the system comparison (Plotly, one self-contained HTML file).

    python eval/plots.py      → eval/reports/comparison.html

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


def main() -> None:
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
