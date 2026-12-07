"""Retention learning (Module 02 §7 "hybrid adaptive retention", TAS §5.6) — learns which memories will be needed.

The rule score (strength × importance × usefulness × repetition × confidence) guesses future value from fixed
weights. This model learns it from what actually happened:

    label(memory, t) = 1 if, within `horizon_days` after t, the memory was cited in an answer, got a thumbs-up,
                         or the user repeated it (reinforced); 0 otherwise (and 0 if marked wrong / irrelevant).
    features(memory, t) = everything known *as of t*, replayed from the event log: the rule score and its parts,
                          age, time since last use, how often it was retrieved / cited / reinforced, feedback,
                          importance, confidence, explicit, temporary, type.

Snapshots are taken on a time grid over the history. Model: L2 logistic regression (numpy, ~20 weights — cheap,
interpretable, cloud-friendly). It enters as a residual on the rule score:

    score' = clip(rule + γ · (p − base_rate), 0, 1)

Gated on *later* time (temporal hold-out): switched on only if score' ranks future use better than the rule score
(AUC + `min_gain`) AND it would not archive more of the memories that turned out to be needed (false-forgetting
rate not higher). γ is chosen there. Safeguards in the retention engine (pinned / explicit / important / too
recent) still override everything — the model can never archive a protected memory.
"""
from __future__ import annotations

import bisect
import json
import logging
import math
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Optional

import numpy as np

from ..schemas import iso, utcnow

log = logging.getLogger(__name__)

DAY = 86400.0
FEATURES = ["rule", "strength", "importance", "usefulness", "repetition", "confidence", "log_age", "log_since",
            "log_retrieved", "log_cited", "log_reinforced", "up", "down", "explicit", "temporary",
            "t_episodic", "t_semantic", "t_procedural"]


def _ts(s: Optional[str]) -> Optional[float]:
    if not s:
        return None
    d = datetime.fromisoformat(str(s))
    return (d if d.tzinfo else d.astimezone()).timestamp()


def _auc(scores: np.ndarray, y: np.ndarray) -> float:
    pos, neg = scores[y == 1], scores[y == 0]
    if not len(pos) or not len(neg):
        return 0.5
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(allv):                     # average ranks for ties
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


class RetentionLearner:
    def __init__(self, store, settings, engine):
        self.store, self.cfg, self.engine = store, settings.retention_learning, engine
        self.rcfg = settings.retention
        self.path = settings.resolve(self.cfg.path)
        self.w: Optional[np.ndarray] = None
        self.mu: Optional[np.ndarray] = None
        self.sd: Optional[np.ndarray] = None
        self.gamma = 0.0
        self.base_rate = 0.0
        self.version: Optional[str] = None
        self._cache: dict[str, dict[str, Any]] = {}
        self._load_active()

    # ------------------------------------------------------------------ history replay
    def history(self, ids: Optional[list[str]] = None) -> dict[str, dict[str, Any]]:
        """memory_id → {created, end, retrieved[], cited[], reinforced[], up[], down[]} (sorted epoch seconds)."""
        h: dict[str, dict[str, Any]] = defaultdict(lambda: {"retrieved": [], "cited": [], "reinforced": [],
                                                            "up": [], "down": [], "end": None})
        flt, args = "", ()
        if ids is not None:
            if not ids:
                return {}
            flt, args = f" AND memory_id IN ({','.join('?' * len(ids))})", tuple(ids)
        for mid, et, reason, ts in self.store.q(
                "SELECT memory_id, event_type, reason, ts FROM memory_events WHERE memory_id IS NOT NULL"
                " AND event_type IN ('retrieved','reinforced','feedback','forgotten','superseded')" + flt, args):
            t = _ts(ts)
            if et == "feedback":
                if reason == "up":
                    h[mid]["up"].append(t)
                elif reason in ("down", "wrong", "irrelevant"):
                    h[mid]["down"].append(t)
            elif et in ("forgotten", "superseded"):
                h[mid]["end"] = min(t, h[mid]["end"] or t)
            else:
                h[mid][et].append(t)
        want = set(ids) if ids is not None else None
        for ts, used in self.store.q("SELECT ts, used_ids FROM retrieval_log WHERE used_ids IS NOT NULL"):
            for mid in json.loads(used or "[]"):
                if want is None or mid in want:
                    h[mid]["cited"].append(_ts(ts))
        for v in h.values():
            for k in ("retrieved", "cited", "reinforced", "up", "down"):
                v[k].sort()
        return dict(h)

    def _row_features(self, m: dict[str, Any], h: dict[str, Any], t: float) -> list[float]:
        def n(k):
            return bisect.bisect_right(h.get(k, []), t)

        def last(k):
            i = n(k)
            return h[k][i - 1] if i else None

        created = _ts(m.get("created_at")) or t
        lasts = [x for x in (created, last("retrieved"), last("cited"), last("reinforced")) if x]
        n_ret, n_cit, n_rein, n_up, n_down = n("retrieved"), n("cited"), n("reinforced"), n("up"), n("down")
        when = datetime.fromtimestamp(t).astimezone()
        base_stab = float(m.get("stability_days") or 7.0) / (self.rcfg.stability_growth ** int(m.get("reinforcement_count") or 0))
        m_t = {**m, "access_count": n_ret, "reinforcement_count": n_rein,
               "feedback_score": 0.25 * (n_up - n_down),
               "stability_days": base_stab * self.rcfg.stability_growth ** n_rein,
               "last_accessed_at": iso(datetime.fromtimestamp(max(lasts)).astimezone()),
               "last_reinforced_at": None}
        rule, parts = self.engine.calculate_rule_score(m_t, when)
        typ = m.get("type")
        return [rule, parts["strength"], parts["importance"], parts["usefulness"], parts["repetition"],
                parts["confidence"], math.log1p(max(0.0, (t - created) / DAY)),
                math.log1p(max(0.0, (t - max(lasts)) / DAY)), math.log1p(n_ret), math.log1p(n_cit),
                math.log1p(n_rein), float(n_up), float(n_down), float(bool(m.get("explicit") or m.get("pinned"))),
                float(m.get("durability") == "temporary"), float(typ == "episodic"), float(typ == "semantic"),
                float(typ == "procedural")]

    @staticmethod
    def _label(h: dict[str, Any], t: float, horizon: float) -> int:
        def any_in(k):
            xs = h.get(k, [])
            i = bisect.bisect_right(xs, t)
            return i < len(xs) and xs[i] <= t + horizon
        if any_in("down") and not any_in("cited") and not any_in("up"):
            return 0
        return int(any_in("cited") or any_in("up") or any_in("reinforced"))

    def examples(self, now: Optional[datetime] = None) -> list[dict[str, Any]]:
        now_t = (now or utcnow()).timestamp()
        horizon, step = self.cfg.horizon_days * DAY, self.cfg.snapshot_days * DAY
        mems = [dict(r) for r in self.store.q("SELECT * FROM memories WHERE status != 'tombstoned'")]
        if not mems:
            return []
        hist = self.history()
        start = min(_ts(m["created_at"]) or now_t for m in mems)
        rows = []
        t = start + step
        while t <= now_t - horizon:                       # only snapshots whose future window is fully observed
            for m in mems:
                created = _ts(m["created_at"]) or now_t
                h = hist.get(m["id"], {"retrieved": [], "cited": [], "reinforced": [], "up": [], "down": [],
                                       "end": None})
                if created > t or (h["end"] is not None and h["end"] <= t):
                    continue
                rows.append({"t": t, "id": m["id"], "x": self._row_features(m, h, t), "y": self._label(h, t, horizon)})
            t += step
        return rows

    # ------------------------------------------------------------------ model
    def _fit(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu, sd = X.mean(0), X.std(0)
        sd[sd < 1e-6] = 1.0
        Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
        pos = max(1, int(y.sum()))
        cw = np.where(y == 1, len(y) / (2 * pos), len(y) / (2 * max(1, len(y) - pos)))   # balanced classes
        w = np.zeros(Z.shape[1])
        for _ in range(self.cfg.iters):
            p = 1 / (1 + np.exp(-(Z @ w)))
            g = Z.T @ (cw * (p - y)) / len(y) + self.cfg.l2 * np.r_[w[:-1], 0.0]
            w -= self.cfg.lr * g
        return w, mu, sd

    @staticmethod
    def _prob(X: np.ndarray, w, mu, sd) -> np.ndarray:
        Z = np.hstack([(np.atleast_2d(X) - mu) / sd, np.ones((len(np.atleast_2d(X)), 1))])
        return 1 / (1 + np.exp(-(Z @ w)))

    def combine(self, rule: float, p: float, gamma: Optional[float] = None, base: Optional[float] = None) -> float:
        g = self.gamma if gamma is None else gamma
        b = self.base_rate if base is None else base
        return float(min(1.0, max(0.0, rule + g * (p - b))))

    # ------------------------------------------------------------------ train + gated activation
    def train(self, now: Optional[datetime] = None, dry_run: bool = False) -> dict[str, Any]:
        rows = self.examples(now)
        times = sorted({r["t"] for r in rows})
        res: dict[str, Any] = {"examples": len(rows), "snapshots": len(times), "activated": False,
                               "positives": int(sum(r["y"] for r in rows))}
        if len(rows) < self.cfg.min_examples or res["positives"] < self.cfg.min_positives or len(times) < 3:
            res["reason"] = (f"not enough history ({len(rows)} examples / {res['positives']} used; need "
                             f"{self.cfg.min_examples} / {self.cfg.min_positives})")
            return res
        cut = times[int(len(times) * (1 - self.cfg.val_fraction))]
        tr = [r for r in rows if r["t"] < cut]
        va = [r for r in rows if r["t"] >= cut]
        X, y = np.array([r["x"] for r in tr]), np.array([r["y"] for r in tr], dtype=float)
        Xv, yv = np.array([r["x"] for r in va]), np.array([r["y"] for r in va], dtype=float)
        if len(set(y)) < 2 or len(set(yv)) < 2:
            res["reason"] = "train or held-out period has only one class"
            return res
        w, mu, sd = self._fit(X, y)
        base = float(y.mean())
        pv = self._prob(Xv, w, mu, sd)
        rule_v = Xv[:, 0]
        thr = self.rcfg.archive_threshold

        def false_forget(scores):          # needed later, but would be archived now
            return float(np.mean(scores[yv == 1] < thr))

        rule_auc, rule_ff = _auc(rule_v, yv), false_forget(rule_v)
        best = (0.0, rule_auc, rule_ff)
        for g in self.cfg.gammas:
            s = np.array([self.combine(r, p, g, base) for r, p in zip(rule_v, pv)])
            auc, ff = _auc(s, yv), false_forget(s)
            if auc > best[1] + 1e-9 and ff <= rule_ff + 1e-9:
                best = (g, auc, ff)
        gain = best[1] - rule_auc
        lo = 0.0
        if best[0] > 0:        # significance: resample held-out *memories* (rows of one memory are correlated)
            learned_v = np.array([self.combine(r, p, best[0], base) for r, p in zip(rule_v, pv)])
            mids = np.array([r["id"] for r in va])
            uniq = np.unique(mids)
            groups = {m: np.where(mids == m)[0] for m in uniq}
            rng = np.random.default_rng(0)
            gains = []
            for _ in range(self.cfg.bootstrap):
                idx = np.concatenate([groups[m] for m in rng.choice(uniq, len(uniq))])
                gains.append(_auc(learned_v[idx], yv[idx]) - _auc(rule_v[idx], yv[idx]))
            lo = float(np.quantile(gains, 0.05))
        res.update(train=len(tr), heldout=len(va), base_rate=round(base, 4), gain_ci_low=round(lo, 4),
                   heldout_auc_rule=round(rule_auc, 4), heldout_auc_learned=round(best[1], 4),
                   heldout_false_forget_rule=round(rule_ff, 4), heldout_false_forget_learned=round(best[2], 4),
                   gamma=best[0], gain=round(gain, 4),
                   weights={f: round(float(v), 3) for f, v in zip(FEATURES, w[:-1])})
        if best[0] > 0 and gain >= self.cfg.min_gain and lo <= 0:
            res["reason"] = f"held-out gain {gain:.3f} is not significant (95% lower bound {lo:.3f} ≤ 0)"
        elif best[0] > 0 and gain >= self.cfg.min_gain:
            if dry_run:
                res["reason"] = "dry run: would be switched on"
            else:
                Xa, ya = np.array([r["x"] for r in rows]), np.array([r["y"] for r in rows], dtype=float)
                w, mu, sd = self._fit(Xa, ya)
                self._activate(w, mu, sd, best[0], float(ya.mean()), res)
                res["activated"] = True
        else:
            res["reason"] = f"no held-out gain over the rule score (gain {gain:.3f} < {self.cfg.min_gain})"
        if not dry_run:
            self.store.event(None, "retention_model_trained", "learned retention utility",
                             {k: v for k, v in res.items() if k != "weights"})
        return res

    def _activate(self, w, mu, sd, gamma: float, base: float, metrics: dict[str, Any]) -> None:
        version = "retention-" + iso(utcnow()).replace(":", "").replace("+", "_")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        path = self.path.with_name(f"{self.path.stem}_{version}.npz")
        np.savez(path, w=w, mu=mu, sd=sd, gamma=gamma, base=base, features=np.array(FEATURES))
        with self.store.tx() as c:
            c.execute("UPDATE attention_models SET active=0 WHERE version LIKE 'retention-%'")
            c.execute("INSERT INTO attention_models(version, path, train_data_hash, metrics, active) VALUES (?,?,?,?,1)",
                      (version, str(path), str(metrics.get("examples")),
                       json.dumps({**metrics, "gamma": gamma, "base_rate": base})))
        self.w, self.mu, self.sd, self.gamma, self.base_rate, self.version = w, mu, sd, gamma, base, version

    def _load_active(self) -> None:
        r = self.store.q("SELECT version, path FROM attention_models WHERE active=1 AND version LIKE 'retention-%'")
        if not r:
            return
        try:
            z = np.load(r[0]["path"])
            if list(z["features"]) != FEATURES:
                log.info("retention features changed; ignoring %s", r[0]["version"])
                return
            self.w, self.mu, self.sd = z["w"], z["mu"], z["sd"]
            self.gamma, self.base_rate, self.version = float(z["gamma"]), float(z["base"]), r[0]["version"]
        except Exception as e:  # noqa: BLE001
            log.warning("could not load retention model %s: %s", r[0]["version"], e)

    def deactivate(self) -> None:
        with self.store.tx() as c:
            c.execute("UPDATE attention_models SET active=0 WHERE version LIKE 'retention-%'")
        self.w = None
        self.gamma, self.version = 0.0, None

    # ------------------------------------------------------------------ inference (used by the retention engine)
    @property
    def active(self) -> bool:
        return self.cfg.enabled and self.w is not None and self.gamma > 0

    def prepare(self, ids: list[str]) -> None:
        """Load the event history of many memories in one go (a retention pass)."""
        self._cache = self.history(ids) if self.active else {}

    def predict(self, m: dict[str, Any], now: Optional[datetime] = None) -> float:
        h = self._cache.get(m["id"]) or self.history([m["id"]]).get(m["id"]) or \
            {"retrieved": [], "cited": [], "reinforced": [], "up": [], "down": [], "end": None}
        x = self._row_features(m, h, (now or utcnow()).timestamp())
        return float(self._prob(np.array([x]), self.w, self.mu, self.sd)[0])
