"""Retrieval learning (Module 02 §11.3; PDF Stage B) — a learned residual on top of the rule-based scorer.

    relevance' = relevance + α · Δ(features),   Δ ∈ [-1, 1] from a small PyTorch MLP

Training data comes from the system's own traces (retrieval_log): every candidate's feature vector is logged at
retrieval time; labels come afterwards from what actually happened —
    cited in the answer / thumbs-up → 1   ·   marked wrong / irrelevant → 0 (strong)
    shown but not cited → 0.3 (weak)      ·   not shown → 0 (weak)
α is chosen on held-out traces (later in time than the training traces) by selection F1 against those labels; the
model is only switched on if it beats α = 0 (the non-learned baseline) by `min_gain` with at least `min_traces`
labelled traces. Otherwise it stays off — so it can never make retrieval worse than the rules on the data it saw.
Trained during sleep (learner hook) and by `scripts/train_ranker.py`; versions recorded in `attention_models`.
"""
from __future__ import annotations

import json
import logging
import math
from datetime import datetime
from typing import Any, Optional

import numpy as np

from ..schemas import Candidate, MemType, TypeBudget, iso, utcnow

log = logging.getLogger(__name__)

HITS = ("content", "cue", "lexical", "exact_key", "entity", "graph", "fast_weight", "trigger_keyword", "global",
        "trigger", "instruction")
FEATURES = (["relevance", "dense", "lexical", "salience", "confidence", "recency", "type_prior",
             "t_episodic", "t_semantic", "t_procedural", "key_exact", "key_near", "key_none"]
            + [f"h_{h}" for h in HITS])


def _age_days(ts: Optional[str]) -> float:
    if not ts:
        return 365.0
    try:
        t = datetime.fromisoformat(str(ts))
    except ValueError:
        return 365.0
    t = t if t.tzinfo else t.astimezone()
    return max(0.0, (utcnow() - t).total_seconds() / 86400)


def features(c: Candidate, budgets: dict[MemType, TypeBudget]) -> dict[str, float]:
    km = c.details.get("key_match")
    f = {
        "relevance": c.relevance, "dense": c.dense, "lexical": c.lexical, "salience": c.salience,
        "confidence": c.confidence,
        "recency": math.exp(-_age_days(c.details.get("occurred_at") or c.observed_at) / 30),
        "type_prior": budgets.get(c.type, TypeBudget()).weight,
        "t_episodic": float(c.type == MemType.EPISODIC), "t_semantic": float(c.type == MemType.SEMANTIC),
        "t_procedural": float(c.type == MemType.PROCEDURAL),
        "key_exact": float(km == "exact"), "key_near": float(km == "near"), "key_none": float(km in ("none", "clash")),
    }
    for h in HITS:
        f[f"h_{h}"] = float(h in c.hit_kinds)
    return {k: round(float(v), 4) for k, v in f.items()}


def _vec(f: dict[str, float]) -> list[float]:
    return [float(f.get(k, 0.0)) for k in FEATURES]


class LearnedRanker:
    def __init__(self, store, settings):
        self.store, self.cfg = store, settings.ranker
        self.path = settings.resolve(self.cfg.path)
        self.net = None
        self.alpha = 0.0
        self.version: Optional[str] = None
        self._load_active()

    # ------------------------------------------------------------------ data from traces
    def examples(self) -> list[dict[str, Any]]:
        """One row per logged candidate of a trace that got an answer (labels need an outcome)."""
        fb: dict[tuple[str, str], str] = {}
        for rid, mid, kind in self.store.q("SELECT retrieval_id, memory_id, kind FROM feedback "
                                           "WHERE retrieval_id IS NOT NULL AND memory_id IS NOT NULL"):
            fb[(rid, mid)] = kind
        rows = []
        for r in self.store.q("SELECT id, ts, candidates, router, used_ids FROM retrieval_log "
                              "WHERE used_ids IS NOT NULL ORDER BY ts"):
            used = set(json.loads(r["used_ids"] or "[]"))
            router = json.loads(r["router"] or "{}")
            for c in json.loads(r["candidates"] or "[]"):
                if "feat" not in c:
                    continue
                k = fb.get((r["id"], c["id"]))
                if k == "up" or c["id"] in used:
                    y, w = 1.0, 1.0 + (0.5 if k == "up" else 0.0)
                elif k in ("down", "wrong", "irrelevant"):
                    y, w = 0.0, 2.0
                elif c.get("selected"):
                    y, w = 0.3, 0.5
                else:
                    y, w = 0.0, 0.5
                tau = (router.get(c["type"]) or {}).get("threshold", 0.35)
                rows.append({"trace": r["id"], "x": _vec(c["feat"]), "y": y, "w": w, "tau": tau,
                             "rel": c["feat"]["relevance"]})
        return rows

    # ------------------------------------------------------------------ training + gated activation
    def _fit(self, X, y, w):
        import torch
        from torch import nn

        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(X.shape[1], self.cfg.hidden), nn.ReLU(), nn.Linear(self.cfg.hidden, 1))
        opt = torch.optim.Adam(net.parameters(), lr=self.cfg.lr, weight_decay=1e-4)
        xt, yt, wt = torch.tensor(X), torch.tensor(y).unsqueeze(1), torch.tensor(w).unsqueeze(1)
        for _ in range(self.cfg.epochs):
            opt.zero_grad()
            loss = (nn.functional.binary_cross_entropy_with_logits(net(xt), yt, reduction="none") * wt).mean()
            loss.backward()
            opt.step()
        net.eval()
        return net, float(loss.detach())

    def _delta(self, net, X) -> np.ndarray:
        import torch

        with torch.no_grad():
            return (2 * (torch.sigmoid(net(torch.tensor(X))) - 0.5)).squeeze(1).numpy()

    @staticmethod
    def _f1(rows, rel_new) -> float:
        tp = fp = fn = 0
        for r, rel in zip(rows, rel_new):
            pos, sel = r["y"] >= 0.5, rel >= r["tau"]
            tp += pos and sel
            fp += (not pos) and sel and r["w"] >= 1.0          # only count strong negatives as false positives
            fn += pos and not sel
        return 2 * tp / (2 * tp + fp + fn) if tp else 0.0

    def train(self) -> dict[str, Any]:
        rows = self.examples()
        traces = list(dict.fromkeys(r["trace"] for r in rows))
        res: dict[str, Any] = {"traces": len(traces), "examples": len(rows), "activated": False}
        if len(traces) < self.cfg.min_traces or not any(r["y"] >= 0.5 for r in rows):
            res["reason"] = f"not enough labelled traces ({len(traces)} < {self.cfg.min_traces})"
            return res
        cut = int(len(traces) * (1 - self.cfg.val_fraction))
        train_ids, val_ids = set(traces[:cut]), set(traces[cut:])
        tr = [r for r in rows if r["trace"] in train_ids]
        va = [r for r in rows if r["trace"] in val_ids]
        X = np.array([r["x"] for r in tr], dtype=np.float32)
        net, loss = self._fit(X, np.array([r["y"] for r in tr], dtype=np.float32),
                              np.array([r["w"] for r in tr], dtype=np.float32))
        Xv = np.array([r["x"] for r in va], dtype=np.float32)
        dv = self._delta(net, Xv) if len(va) else np.zeros(0)
        base = self._f1(va, [r["rel"] for r in va])
        best_a, best = 0.0, base
        for a in self.cfg.alphas:
            f1 = self._f1(va, [min(1.0, max(0.0, r["rel"] + a * d)) for r, d in zip(va, dv)])
            if f1 > best + 1e-9:
                best_a, best = a, f1
        gain = best - base
        res.update(loss=round(loss, 4), val_f1_baseline=round(base, 4), val_f1_learned=round(best, 4),
                   alpha=best_a, gain=round(gain, 4))
        if best_a > 0 and gain >= self.cfg.min_gain:
            # refit on all data for deployment, keep the α chosen on held-out traces
            Xa = np.array([r["x"] for r in rows], dtype=np.float32)
            net, _ = self._fit(Xa, np.array([r["y"] for r in rows], dtype=np.float32),
                               np.array([r["w"] for r in rows], dtype=np.float32))
            self._activate(net, best_a, res)
            res["activated"] = True
        else:
            res["reason"] = f"no held-out gain over the rule baseline (gain {gain:.3f} < {self.cfg.min_gain})"
        self.store.event(None, "ranker_trained", "learned retrieval ranker", res)
        return res

    def _activate(self, net, alpha: float, metrics: dict[str, Any]) -> None:
        import torch

        version = "ranker-" + iso(utcnow()).replace(":", "").replace("+", "_")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        path = self.path.with_name(f"{self.path.stem}_{version}{self.path.suffix}")
        torch.save({"state": net.state_dict(), "features": FEATURES, "hidden": self.cfg.hidden}, path)
        with self.store.tx() as c:
            c.execute("UPDATE attention_models SET active=0 WHERE version LIKE 'ranker-%'")   # other learned models stay
            c.execute("INSERT INTO attention_models(version, path, train_data_hash, metrics, active) VALUES (?,?,?,?,1)",
                      (version, str(path), str(metrics.get("examples")), json.dumps({**metrics, "alpha": alpha})))
        self.net, self.alpha, self.version = net, alpha, version

    def _load_active(self) -> None:
        r = self.store.q("SELECT version, path, metrics FROM attention_models WHERE active=1 AND version LIKE 'ranker-%'")
        if not r:
            return
        try:
            import torch
            from torch import nn

            ck = torch.load(r[0]["path"], map_location="cpu", weights_only=False)
            if ck.get("features") != FEATURES:
                log.info("ranker features changed; ignoring %s", r[0]["version"])
                return
            net = nn.Sequential(nn.Linear(len(FEATURES), ck["hidden"]), nn.ReLU(), nn.Linear(ck["hidden"], 1))
            net.load_state_dict(ck["state"])
            net.eval()
            self.net, self.version = net, r[0]["version"]
            self.alpha = float(json.loads(r[0]["metrics"] or "{}").get("alpha", 0.0))
        except Exception as e:  # noqa: BLE001
            log.warning("could not load ranker %s: %s", r[0]["version"], e)

    def deactivate(self) -> None:
        with self.store.tx() as c:
            c.execute("UPDATE attention_models SET active=0 WHERE version LIKE 'ranker-%'")
        self.net, self.alpha, self.version = None, 0.0, None

    # ------------------------------------------------------------------ inference
    @property
    def active(self) -> bool:
        return self.cfg.enabled and self.net is not None and self.alpha > 0

    def adjust(self, feats: dict[str, dict[str, float]], cands: list[Candidate]) -> list[dict[str, Any]]:
        if not self.active or not cands:
            return []
        X = np.array([_vec(feats[c.memory_id]) for c in cands], dtype=np.float32)
        d = self._delta(self.net, X)
        out = []
        for c, dd in zip(cands, d):
            adj = float(self.alpha * dd)
            if abs(adj) > 0.01:
                c.relevance = round(min(1.0, max(0.0, c.relevance + adj)), 4)
                if "learned" not in c.hit_kinds:
                    c.hit_kinds.append("learned")
                out.append({"id": c.memory_id, "delta": round(adj, 4)})
        return out
