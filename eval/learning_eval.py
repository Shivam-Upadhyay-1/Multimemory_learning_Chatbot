"""Learning-half experiments (improvement plan L3, Phase 2) — offline: no answer LLM, no Groq calls.

    python eval/learning_eval.py baseline        # dry run: baseline rank of every target wording (curate the data)
    python eval/learning_eval.py adaptation      # rank of the target per repetition, fast weights on vs off
    python eval/learning_eval.py interference    # learn set 1, then set 2, re-test set 1: delta rule vs Hebbian
    python eval/learning_eval.py benchmark       # retrieval-stage recall@1/@5, MRR per learner (rules, +fw, +ranker,
                                                 #   +representation, +all) and the learners' gate results
    python eval/learning_eval.py all             # everything above → one report

Memories come from eval/scenarios/learning/adaptation.yaml and are written through the REAL write path (gate,
policy, cues, indexing) with a scripted extractor, so the store looks exactly like one built from chats. Retrieval is
the real read path (`MemoryService.retrieve_context`); the rank of a target is its position among the scored
candidates of that retrieval (attention score, after every learned adjustment), or a miss when it was not a
candidate at all. "Using" a memory = what the runtime does after an answer that cites it: the retrieval trace gets
the memory as used (training label for the ranker / representation learner) and `learn_from_use` updates the fast
weights. Every condition starts from a fresh temporary store.

"Hard" subset: the queries the rule-only baseline does not rank first. Every metric is reported on all queries and
on that subset (the data is not edited to make the baseline fail, so the subset is chosen by the baseline itself).

Writes eval/reports/learning_<timestamp>.json (and prints the tables).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np  # noqa: E402
import yaml  # noqa: E402

DATA = Path(__file__).resolve().parent / "scenarios" / "learning" / "adaptation.yaml"
REPORT_DIR = Path(__file__).resolve().parent / "reports"
SEED = "seed memory "            # turn text prefix → scripted extraction


# ---------------------------------------------------------------------------------------------- setup
def load_bank(path: Path = DATA) -> dict[str, Any]:
    bank = yaml.safe_load(path.read_text(encoding="utf-8"))
    for t in bank["targets"]:
        if len(t["queries"]) < 5:
            raise ValueError(f"target {t['id']} needs 5 query wordings")
    return bank


def scripted_llm(records: dict[str, dict]):
    """Extraction answers come from `records` (turn text → one record); nothing else may call the LLM."""
    from memory.llm import FakeLLM, LLMError
    from memory.schemas import ExtractionResult

    def handler(messages, schema):
        if schema is not ExtractionResult:
            raise LLMError(f"no LLM in the offline learning eval ({schema.__name__})")
        text = messages[-1]["content"].split("USER'S LATEST MESSAGE:\n", 1)[-1].strip()
        rec = records.get(text)
        return ExtractionResult(records=[rec] if rec else [])
    return FakeLLM(json_handler=handler, chat_handler=lambda m: "(no answer model in the offline eval)")


def make_settings(tmp: Path, fast_weights: bool = True, rule: str = "delta"):
    from memory.config import load_settings
    s = load_settings()
    s.paths.db = str(tmp / "m.db")
    s.vector.backend = "fake"
    s.read.tier2_enabled = False              # no LLM: tier-1 query understanding only (the deterministic baseline)
    s.write.async_extraction = False
    s.classifier.enabled = False              # advisory only; keeps the run fast and deterministic
    s.working.llm_tiebreak = False
    s.consolidation.auto = False
    s.fast_weights.enabled = fast_weights
    s.fast_weights.rule = rule
    for blk in (s.fast_weights, s.ranker, s.representation, s.retention_learning):
        blk.path = str(tmp / "models" / Path(blk.path).name)
    return s


def build(embedder, bank: dict[str, Any], tmp: Path, *, fast_weights: bool = True, rule: str = "delta"):
    """A MemoryService on a fresh store holding every memory of `bank`. Returns (service, {target id: memory id})."""
    from memory.schemas import Turn
    from memory.service import MemoryService
    from memory.store_sqlite import SQLiteStore
    from memory.vector_index import FakeIndex

    items = [(f"d{i}", m) for i, m in enumerate(bank.get("memories", []))] + \
            [(t["id"], t["memory"]) for t in bank["targets"]]
    records = {f"{SEED}{k}": {"confidence": 0.95, "importance": 0.6, "durability": "durable", **m} for k, m in items}
    s = make_settings(tmp, fast_weights, rule)
    svc = MemoryService(s, llm=scripted_llm(records), embedder=embedder, index=FakeIndex(),
                        store=SQLiteStore(s.paths.db), start_worker=False)
    ids: dict[str, str] = {}
    for n, (k, _) in enumerate(items):
        turn = svc.add_turn(Turn(role="user", text=f"{SEED}{k}", session_id=f"seed-{n % 4}"))
        rec = svc.write_turn(turn, mode="sync", context=[])
        stored = [i for i in rec.items if i.memory_id]
        if not stored:
            raise RuntimeError(f"memory {k} was not stored: {[(i.state, i.note) for i in rec.items]}")
        ids[k] = stored[0].memory_id
    svc.worker.drain()
    return svc, ids


def rank(svc, query: str, target: str) -> dict[str, Any]:
    """Rank (1-based) of `target` among the scored candidates of a real retrieval; None = not a candidate."""
    b = svc.retrieve_context(query, "learning-eval")
    row = svc.store.q("SELECT candidates FROM retrieval_log WHERE id=?", (b.trace_id,))
    cands = sorted(json.loads(row[0]["candidates"] or "[]"), key=lambda c: -c["score"]) if row else []
    pos = next((i + 1 for i, c in enumerate(cands) if c["id"] == target), None)
    sel = next((bool(c["selected"]) for c in cands if c["id"] == target), False)
    return {"rank": pos, "selected": sel, "candidates": len(cands), "trace": b.trace_id,
            "top": cands[0]["id"] if cands else None}


def use(svc, query: str, target: str, trace: str) -> None:
    """What the runtime does after an answer that cites `target`: label the trace, update the fast weights."""
    svc.store.update_retrieval(trace, answer="(simulated answer citing the memory)", used_ids=[target])
    svc.learn_from_use(query, [target])


def summarise(ranks: list[Optional[int]], selected: Optional[list[bool]] = None) -> dict[str, Any]:
    n = len(ranks) or 1
    out = {"n": len(ranks),
           "recall@1": round(sum(r == 1 for r in ranks) / n, 3),
           "recall@5": round(sum(r is not None and r <= 5 for r in ranks) / n, 3),
           "mrr": round(sum(1 / r for r in ranks if r) / n, 3),
           "miss": round(sum(r is None for r in ranks) / n, 3)}
    if selected is not None:
        out["in_context"] = round(sum(selected) / n, 3)
    return out


@contextmanager
def tempdir(prefix: str):
    d = Path(tempfile.mkdtemp(prefix=prefix))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------------------------- experiments
def baseline(embedder, bank) -> dict[str, Any]:
    """Dry run for curating the data: the rule-only rank of every wording of every target."""
    with tempdir("learn_base_") as tmp:
        svc, ids = build(embedder, bank, tmp, fast_weights=False)
        try:
            rows = {t["id"]: [rank(svc, q, ids[t["id"]])["rank"] for q in t["queries"]] for t in bank["targets"]}
        finally:
            svc.close()
    flat = [r for v in rows.values() for r in v]
    return {"per_target": rows, "summary": summarise(flat),
            "missed_by_baseline": round(sum(r != 1 for r in flat) / max(1, len(flat)), 3)}


def adaptation(embedder, bank, rule: str = "delta") -> dict[str, Any]:
    """For each target, wordings 1..5 in turn: measure the target's rank, then 'use' it (cited answer). Two
    conditions on fresh stores: fast weights on (rule) and off. Curve = metrics per repetition across targets."""
    out: dict[str, Any] = {"rule": rule, "conditions": {}}
    for cond, fw in (("fast_weights_on", True), ("fast_weights_off", False)):
        with tempdir(f"learn_adapt_{cond}_") as tmp:
            svc, ids = build(embedder, bank, tmp, fast_weights=fw, rule=rule)
            try:
                per: dict[str, list] = {}
                for t in bank["targets"]:
                    seq = []
                    for q in t["queries"][:5]:
                        r = rank(svc, q, ids[t["id"]])
                        seq.append({"rank": r["rank"], "selected": r["selected"]})
                        use(svc, q, ids[t["id"]], r["trace"])
                    # after all five: the FIRST wording again (retention of what was learned, with later learning
                    # of other targets in between)
                    r = rank(svc, t["queries"][0], ids[t["id"]])
                    per[t["id"]] = seq + [{"rank": r["rank"], "selected": r["selected"], "repeat_of": 1}]
                curve = [summarise([per[k][i]["rank"] for k in per], [per[k][i]["selected"] for k in per])
                         for i in range(6)]
                out["conditions"][cond] = {"curve": curve, "per_target": per,
                                           "fast_weights": svc.fw.stats() if svc.fw is not None else None}
            finally:
                svc.close()
    # hard subset: per repetition, the targets the OFF condition (= the rule baseline: nothing learns) misses
    off = out["conditions"]["fast_weights_off"]["per_target"]
    for cond, d in out["conditions"].items():
        per = d["per_target"]
        d["curve_hard"] = []
        for i in range(6):
            hard = [k for k in per if off[k][i]["rank"] != 1]
            d["curve_hard"].append(summarise([per[k][i]["rank"] for k in hard], [per[k][i]["selected"] for k in hard]))
    return out


def interference(embedder, bank) -> dict[str, Any]:
    """Fast-weight memory alone (no retrieval), delta rule vs plain Hebbian, two loads:
      light — set 1 = targets 1–6, set 2 = targets 7–12, one wording each (12 associations, the plan's test);
      heavy — set 1 = targets 1–8, set 2 = targets 9–16, wordings 1–3 each (48 associations).
    Learn set 1, test, learn set 2, re-test. Recall@1 = the query's own memory has the highest association among all
    bank memories; tested on the trained wordings and on wordings never trained (transfer)."""
    from memory.learning.fast_weights import FastWeightMemory

    t = bank["targets"]
    contents = [m["content"] for m in bank.get("memories", [])] + [x["memory"]["content"] for x in t]
    keys = [f"d{i}" for i in range(len(bank.get("memories", [])))] + [x["id"] for x in t]
    V = {k: v for k, v in zip(keys, embedder.embed_docs(contents))}
    Q = {(x["id"], i): v for x in t for i, v in enumerate(embedder.embed_queries(x["queries"])
                                                           if hasattr(embedder, "embed_queries")
                                                           else [embedder.embed_query(q) for q in x["queries"]])}

    def recall(fw, group, wordings) -> Optional[float]:
        pairs = [(x["id"], i) for x in group for i in wordings if (x["id"], i) in Q]
        if not pairs:
            return None
        hits = 0
        for k, i in pairs:
            a = fw.associate(Q[(k, i)], V)
            hits += bool(a) and max(a, key=a.get) == k
        return round(hits / len(pairs), 3)

    loads = {"light": (6, [0], [1, 2, 3, 4]), "heavy": (8, [0, 1, 2], [3, 4])}
    out: dict[str, Any] = {}
    with tempdir("learn_interf_") as tmp:
        for load, (n, trained, held) in loads.items():
            if len(t) < 2 * n:
                continue
            s1, s2 = t[:n], t[n:2 * n]
            out[load] = {"associations": 2 * n * len(trained)}
            for rule in ("delta", "hebbian"):
                s = make_settings(tmp, True, rule)
                fw = FastWeightMemory(len(next(iter(V.values()))), s, store=None, path=tmp / f"fw_{load}_{rule}.pt")

                def learn(group):
                    for x in group:
                        for i in trained:
                            fw.update(Q[(x["id"], i)], V[x["id"]], memory_id=x["id"], mtype=x["memory"]["type"],
                                      source="eval")
                learn(s1)
                before = {"set1": recall(fw, s1, trained), "set1_heldout": recall(fw, s1, held)}
                learn(s2)
                after = {"set1": recall(fw, s1, trained), "set1_heldout": recall(fw, s1, held),
                         "set2": recall(fw, s2, trained), "set2_heldout": recall(fw, s2, held),
                         "probe_recall@1": fw.interference()}
                out[load][rule] = {"after_set1": before, "after_set2": after,
                                   "set1_forgetting": round(before["set1"] - after["set1"], 3),
                                   "set1_heldout_forgetting": round(before["set1_heldout"] - after["set1_heldout"], 3),
                                   "w_norm": round(float(fw.W.norm()), 3)}
    return out


@contextmanager
def learners(svc, fw: bool, ranker: bool, representation: bool):
    """Switch learned components off for one evaluation condition (the trained state is kept)."""
    saved = (svc.fw, svc.ranker.adjust, svc.repr.adjust)
    if not fw:
        svc.fw = None
    if not ranker:
        svc.ranker.adjust = lambda feats, cands: []
    if not representation:
        svc.repr.adjust = lambda qvec, cands: []
    try:
        yield
    finally:
        svc.fw, svc.ranker.adjust, svc.repr.adjust = saved


CONFIGS = {   # condition → (fast weights, ranker, representation)
    "rules_only": (False, False, False),
    "+fast_weights": (True, False, False),
    "+ranker": (False, True, False),
    "+representation": (False, False, True),
    "+all": (True, True, True),
}


def benchmark(embedder, bank, train_wordings: int = 3, seed: int = 7) -> dict[str, Any]:
    """Usage phase: each target is asked with wordings 1..train_wordings and 'used' (cited); every distractor is
    asked with its first cue and used, so the ranker sees ordinary traffic too (all in a fixed shuffled order). Then the ranker and the
    representation adapter train (each switches itself on only if it beats the rules on held-out data). Test phase:
    the remaining wordings, never seen in training, under each learner condition."""
    with tempdir("learn_bench_") as tmp:
        svc, ids = build(embedder, bank, tmp, fast_weights=True)
        try:
            usage = [(q, ids[t["id"]]) for t in bank["targets"] for q in t["queries"][:train_wordings]]
            usage += [(m["cues"][0], ids[f"d{i}"]) for i, m in enumerate(bank.get("memories", [])) if m.get("cues")]
            # mixed order: the ranker judges itself on the NEWEST traces, so they must not all be one kind of query
            random.Random(seed).shuffle(usage)
            for q, mid in usage:
                r = rank(svc, q, mid)
                use(svc, q, mid, r["trace"])
            gates = {"ranker": svc.ranker.train(), "representation": svc.repr.train()}
            tests = [(t["id"], q) for t in bank["targets"] for q in t["queries"][train_wordings:]]
            res: dict[str, Any] = {}
            ranks: dict[str, list] = {}
            for name, (fw, rk, rp) in CONFIGS.items():
                with learners(svc, fw, rk, rp):
                    ranks[name] = [rank(svc, q, ids[k]) for k, q in tests]
            hard = [i for i, r in enumerate(ranks["rules_only"]) if r["rank"] != 1]
            for name, rs in ranks.items():
                res[name] = {"all": summarise([r["rank"] for r in rs], [r["selected"] for r in rs]),
                             "hard": summarise([rs[i]["rank"] for i in hard], [rs[i]["selected"] for i in hard])}
            return {"train_wordings": train_wordings, "test_queries": len(tests), "hard_queries": len(hard),
                    "conditions": res,
                    "learner_gates": json.loads(json.dumps(gates, default=str)),
                    "active": {"ranker": svc.ranker.active, "representation": svc.repr.active}}
        finally:
            svc.close()


# ---------------------------------------------------------------------------------------------- report
def _row(name: str, m: dict[str, Any]) -> str:
    cols = ["recall@1", "recall@5", "mrr", "miss"] + (["in_context"] if "in_context" in m else [])
    return f"  {name:<22}" + "".join(f"{c} {m[c]:<6} " for c in cols)


def print_report(rep: dict[str, Any]) -> None:
    if "baseline" in rep:
        b = rep["baseline"]
        print("\nBASELINE (rules only, every wording):", _row("", b["summary"]).strip())
        print(f"  missed by the baseline (rank ≠ 1): {b['missed_by_baseline']:.0%}")
        for k, v in b["per_target"].items():
            print(f"    {k:<18} ranks {v}")
    if "adaptation" in rep:
        a = rep["adaptation"]
        print(f"\nADAPTATION (rule {a['rule']}): metrics per repetition (6 = first wording again at the end)")
        for cond, d in a["conditions"].items():
            print(f"  {cond}  (all targets | hard subset = the baseline misses this repetition's wording)")
            for i, (m, h) in enumerate(zip(d["curve"], d["curve_hard"]), 1):
                print(_row(f"rep {i}", m) + f"| hard n={h['n']} r@1 {h['recall@1']} mrr {h['mrr']}")
    if "interference" in rep:
        print("\nINTERFERENCE: set-1 recall@1 after learning set 1 → after learning set 2 (trained | held-out wordings)")
        for load, d in rep["interference"].items():
            print(f"  {load} load ({d['associations']} associations)")
            for rule in ("delta", "hebbian"):
                b, a = d[rule]["after_set1"], d[rule]["after_set2"]
                print(f"    {rule:<8} set1 {b['set1']} → {a['set1']} | held-out {b['set1_heldout']} → {a['set1_heldout']}"
                      f"   set2 {a['set2']} | held-out {a['set2_heldout']}   probe recall@1 {a['probe_recall@1']}")
    if "benchmark" in rep:
        bm = rep["benchmark"]
        print(f"\nRETRIEVAL BENCHMARK: {bm['test_queries']} held-out wordings (trained on {bm['train_wordings']} per "
              f"target); hard subset = {bm['hard_queries']} the rules miss")
        for name, m in bm["conditions"].items():
            print(_row(name, m["all"]) + f"| hard r@1 {m['hard']['recall@1']} mrr {m['hard']['mrr']}")
        for k, g in bm["learner_gates"].items():
            print(f"  gate {k}: activated={g.get('activated')} " + json.dumps(
                {x: g[x] for x in g if x not in ("activated",) and not isinstance(g[x], (dict, list))})[:300])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["baseline", "adaptation", "interference", "benchmark", "all"])
    ap.add_argument("--rule", choices=["delta", "hebbian"], default="delta", help="fast-weight rule for adaptation")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    from memory.config import load_settings
    from memory.embedder import build_embedder

    bank = load_bank(Path(args.data))
    embedder = build_embedder(load_settings())
    rep: dict[str, Any] = {"meta": {"ts": datetime.now().isoformat(timespec="seconds"), "data": Path(args.data).name,
                                    "embed_model": getattr(embedder, "model_name", "?"),
                                    "targets": len(bank["targets"]), "distractors": len(bank.get("memories", []))}}
    if args.what in ("baseline", "all"):
        rep["baseline"] = baseline(embedder, bank)
    if args.what in ("adaptation", "all"):
        rep["adaptation"] = adaptation(embedder, bank, args.rule)
    if args.what in ("interference", "all"):
        rep["interference"] = interference(embedder, bank)
    if args.what in ("benchmark", "all"):
        rep["benchmark"] = benchmark(embedder, bank)
    print_report(rep)
    if not args.no_save:
        REPORT_DIR.mkdir(exist_ok=True)
        out = REPORT_DIR / f"learning_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        out.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
        print(f"\nReport: {out}")


if __name__ == "__main__":
    main()
