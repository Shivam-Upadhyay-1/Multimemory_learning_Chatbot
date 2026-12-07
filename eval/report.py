"""Self-contained HTML report for an eval run: summary, per-category table, and per-step analysis
(answer, checks, the exact memory context the model saw, every retrieval candidate with scores)."""
from __future__ import annotations

import html
import json
from collections import defaultdict
from pathlib import Path

CSS = """
:root{--bg:#0f1218;--panel:#161b24;--panel2:#1c2330;--line:#2a3344;--text:#e6ebf3;--muted:#8e99ab;
--ok:#3fb27f;--bad:#e5534b;--warn:#d6a243;--accent:#7aa2f7}
@media (prefers-color-scheme: light){:root{--bg:#f6f7f9;--panel:#fff;--panel2:#f0f2f6;--line:#dde2ea;
--text:#1b2230;--muted:#5c6779;--ok:#1f8a5b;--bad:#c93c35;--warn:#a8761a;--accent:#3b62d6}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);
font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1100px;margin:0 auto;padding:28px 20px 80px}
h1{font-size:22px;margin:0 0 4px}.meta{color:var(--muted);font-size:12.5px;margin-bottom:22px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:22px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.card .v{font-size:26px;font-weight:650;font-variant-numeric:tabular-nums}.card .l{color:var(--muted);font-size:12px}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}
th{color:var(--muted);font-weight:600;font-size:12px}td.num{font-variant-numeric:tabular-nums}
.box{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:22px}
.filters{display:flex;gap:8px;margin:0 0 14px}.filters button{background:var(--panel);color:var(--text);
border:1px solid var(--line);border-radius:999px;padding:5px 14px;cursor:pointer;font:inherit;font-size:13px}
.filters button.on{border-color:var(--accent);color:var(--accent)}
details.sc{background:var(--panel);border:1px solid var(--line);border-radius:10px;margin-bottom:10px}
details.sc>summary{cursor:pointer;padding:12px 16px;display:flex;gap:12px;align-items:center;list-style:none}
details.sc>summary::-webkit-details-marker{display:none}
.badge{font-size:11.5px;font-weight:700;padding:2px 9px;border-radius:999px;letter-spacing:.02em}
.pass{background:color-mix(in srgb,var(--ok) 18%,transparent);color:var(--ok)}
.fail{background:color-mix(in srgb,var(--bad) 18%,transparent);color:var(--bad)}
.warnb{background:color-mix(in srgb,var(--warn) 18%,transparent);color:var(--warn)}
.sid{font-weight:600}.cat{color:var(--muted);font-size:12px}.sp{flex:1}
.body{padding:0 16px 14px}.desc{color:var(--muted);margin:0 0 10px}
.step{border-left:3px solid var(--line);padding:6px 0 6px 14px;margin:10px 0}
.step.okb{border-left-color:var(--ok)}.step.badb{border-left-color:var(--bad)}
.who{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.05em}
.user{font-weight:600;margin:2px 0 6px}.bot{background:var(--panel2);border-radius:8px;padding:8px 12px;white-space:pre-wrap}
.sess{color:var(--muted);font-style:italic;font-size:12.5px}
ul.checks{list-style:none;margin:8px 0;padding:0}ul.checks li{padding:2px 0;font-size:13px}
.ok{color:var(--ok)}.bad{color:var(--bad)}.j{color:var(--warn)}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0}.chip{background:var(--panel2);border:1px solid var(--line);
border-radius:6px;padding:1px 8px;font-size:12px;color:var(--muted)}
details.sub{margin-top:6px}details.sub summary{cursor:pointer;color:var(--accent);font-size:12.5px}
pre{background:var(--panel2);border:1px solid var(--line);border-radius:8px;padding:10px;overflow:auto;
font-size:12px;white-space:pre-wrap;margin:6px 0}
td.sel{color:var(--ok)}td.drop{color:var(--muted)}
"""

JS = """
const bs=[...document.querySelectorAll('.filters button')];
bs.forEach(b=>b.onclick=()=>{bs.forEach(x=>x.classList.toggle('on',x===b));const f=b.dataset.f;
document.querySelectorAll('details.sc').forEach(d=>{d.style.display=(f==='all'||d.dataset[f]==='1')?'':'none'})});
"""

e = lambda s: html.escape(str(s if s is not None else ""))  # noqa: E731


def _checks(st) -> str:
    if not st["checks"]:
        return ""
    items = []
    for c in st["checks"]:
        if c["kind"] == "judge":
            cls, mark = ("ok", "✔") if c["passed"] else ("j", "⚖ ✘")
            items.append(f'<li class="{cls}">{mark} <b>judge</b> — {e(c["detail"])}</li>')
        else:
            cls, mark = ("ok", "✔") if c["passed"] else ("bad", "✘")
            items.append(f'<li class="{cls}">{mark} <b>{e(c["name"])}</b> — {e(c["detail"])}</li>')
    return f'<ul class="checks">{"".join(items)}</ul>'


def _candidates(st) -> str:
    if not st["candidates"]:
        return "<p class='desc'>No candidates retrieved.</p>"
    rows = "".join(
        f"<tr><td>{e(c['tag'])}</td><td>{e(c['type'])}</td><td class='num'>{c['relevance']:.2f}</td>"
        f"<td class='num'>{c['dense']:.2f}</td><td class='num'>{c['lexical']:.2f}</td><td class='num'>{c['score']:.2f}</td>"
        f"<td>{e(','.join(c.get('hits') or []))}</td>"
        f"<td class='{'sel' if c['selected'] else 'drop'}'>{'selected' if c['selected'] else e(c.get('drop') or '')}</td></tr>"
        for c in st["candidates"])
    return ("<table><tr><th>tag</th><th>type</th><th>relevance</th><th>dense</th><th>lexical</th><th>score</th>"
            f"<th>matched via</th><th>decision</th></tr>{rows}</table>")


def _step(st) -> str:
    if st["kind"] == "new_session":
        return f'<div class="step"><div class="sess">{e(st["text"])}</div></div>'
    cls = "okb" if st["passed"] else "badb"
    if st["kind"] == "store":
        return f'<div class="step {cls}"><div class="who">database check</div>{_checks(st)}</div>'
    p = st.get("plan") or {}
    chips = [f"intent: {p.get('intent')}", f"types: {', '.join(p.get('target_types') or [])}"]
    if p.get("expects_multiple"):
        chips.append("expects multiple")
    if p.get("wants_history"):
        chips.append("wants history")
    if p.get("fact_key_hints"):
        chips.append("keys: " + ", ".join(p["fact_key_hints"]))
    if p.get("tier") == 2:
        chips.append("tier-2 LLM plan" + (f" · rewrites: {p.get('rewrites')}" if p.get("rewrites") else ""))
    chips.append(f"{st['latency_s']}s")
    rec = ""
    if st.get("receipt"):
        items = st["receipt"].get("items") or []
        lines = [f"{i['type']}: {i['state']} — {i['content']}" + (f"  [{i['note']}]" if i.get("note") else "") for i in items]
        if st["receipt"].get("error"):
            lines.append("ERROR: " + st["receipt"]["error"])
        rec = f"<details class='sub' open><summary>Save receipt</summary><pre>{e(chr(10).join(lines) or 'nothing stored')}</pre></details>"
    err = f"<pre class='bad'>{e(st['error'])}</pre>" if st.get("error") else ""
    return (f'<div class="step {cls}"><div class="who">user · {e(st["kind"])}</div><div class="user">{e(st["text"])}</div>'
            f'<div class="who">bot</div><div class="bot">{e(st["answer"])}</div>{err}'
            f'<div class="chips">{"".join(f"<span class=chip>{e(c)}</span>" for c in chips)}</div>'
            f'{_checks(st)}{rec}'
            f"<details class='sub'><summary>Memory context the model saw</summary><pre>{e(st['context'])}</pre></details>"
            f"<details class='sub'><summary>Retrieval candidates ({len(st['candidates'])})</summary>{_candidates(st)}</details>"
            "</div>")


def write_report(path: Path, meta: dict, results: list[dict]) -> Path:
    n, p = len(results), sum(r["passed"] for r in results)
    jr = [r for r in results if r["judge_passed"] is not None]
    jp = sum(r["judge_passed"] for r in jr)
    asks = [st for r in results for st in r["steps"] if st["kind"] in ("ask", "say") and not st.get("error")]
    avg_lat = sum(st["latency_s"] for st in asks) / len(asks) if asks else 0
    cats: dict[str, list] = defaultdict(list)
    for r in results:
        cats[r["category"]].append(r)
    def judge_cell(rs: list[dict]) -> str:
        j = [x for x in rs if x["judge_passed"] is not None]
        return f"{sum(x['judge_passed'] for x in j)}/{len(j)}" if j else "—"

    cat_rows = "".join(
        f"<tr><td>{e(c)}</td><td class='num'>{sum(x['passed'] for x in rs)}/{len(rs)}</td>"
        f"<td class='num'>{judge_cell(rs)}</td></tr>"
        for c, rs in sorted(cats.items()))
    scen = []
    for r in results:
        if r["errors"]:
            badge = '<span class="badge fail">ERROR</span>'
        elif r["passed"]:
            badge = '<span class="badge pass">PASS</span>'
        else:
            badge = '<span class="badge fail">FAIL</span>'
        jb = {None: "", True: '<span class="badge pass">judge ✔</span>',
              False: '<span class="badge warnb">judge ✘</span>'}[r["judge_passed"]]
        failed = "1" if not r["passed"] else "0"
        jfail = "1" if r["judge_passed"] is False else "0"
        run = f" · run {r['run']}" if meta.get("runs", 1) > 1 else ""
        scen.append(
            f'<details class="sc" data-failed="{failed}" data-judge="{jfail}" {"open" if failed == "1" else ""}>'
            f'<summary>{badge}{jb}<span class="sid">{e(r["id"])}</span><span class="cat">{e(r["category"])}{run}</span>'
            f'<span class="sp"></span><span class="cat">{r["n_checks"] - r["n_failed"]}/{r["n_checks"]} checks · {r["seconds"]}s</span></summary>'
            f'<div class="body"><p class="desc">{e(r["description"])}</p>{"".join(_step(st) for st in r["steps"])}</div></details>')
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Memory RAG eval · {e(meta['ts'])}</title><style>{CSS}</style></head><body><main>
<h1>Memory RAG — scenario evaluation</h1>
<div class="meta">{e(meta['ts'])} · LLM {e(meta['model'])} ({e(meta['provider'])}) · embeddings {e(meta['embed_model'])} ·
thresholds {e(json.dumps(meta['thresholds']))}</div>
<div class="cards">
<div class="card"><div class="v">{p}/{n}</div><div class="l">scenarios passed (deterministic checks)</div></div>
<div class="card"><div class="v">{f'{jp}/{len(jr)}' if jr else '—'}</div><div class="l">LLM-judge checks passed</div></div>
<div class="card"><div class="v">{avg_lat:.1f}s</div><div class="l">avg turn latency (retrieval + LLM + write)</div></div>
</div>
<div class="box"><table><tr><th>category</th><th>passed</th><th>judge</th></tr>{cat_rows}</table></div>
<div class="filters"><button class="on" data-f="all">All</button><button data-f="failed">Failed</button>
<button data-f="judge">Judge failed</button></div>
{''.join(scen)}
<p class="desc">Deterministic checks decide PASS/FAIL. The LLM judge is shown separately (triage only — verify by reading the answer).</p>
</main><script>{JS}</script></body></html>"""
    path.write_text(doc, encoding="utf-8")
    return path
