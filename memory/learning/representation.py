"""Representation learning (Module 02 §11.2; TAS slow learning) — a learned query adapter over the frozen embedder.

    q' = normalize(q + U Vᵀ q)          (low-rank residual; U = 0 at start → exactly the base embedding)

Why the query side only: MiniLM matches question↔question well but question↔statement badly (true matches as low as
0.13). The adapter learns to move a *question* toward the *statement* it is about, so stored memory vectors and the
vector index stay untouched (no re-indexing; the frozen embedder remains the slow, shared representation).

Training pairs (query vector → memory it should find), all from the system's own data:
    cue       the example questions stored with each memory (self-supervised, plentiful)
    cited     retrieval traces whose answer cited the memory; thumbs-up counts more, wrong/irrelevant is excluded
    fast      the fast-weight associations still held in W_fast — distilled here during sleep, before sleep decay
              fades them: the fast → slow transfer of complementary learning systems.
Loss: InfoNCE over the whole memory bank (every other memory is a negative) + an L2 pull toward identity, so the
adapter changes the geometry only where the data asks for it.

Gated like the ranker: memories are split, the adapter is trained on pairs of the training memories and evaluated
on pairs of held-out memories (unseen during training). It is switched on only if held-out MRR improves by
`min_gain` and recall@1 does not drop; the mix β is chosen there too. Otherwise retrieval stays exactly the base.
At retrieval time it re-scores candidates: relevance += clip(β · (cos(q', m) − cos(q, m)), ±max_delta).
"""
from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Optional

import numpy as np

from ..schemas import Candidate, iso, utcnow

log = logging.getLogger(__name__)


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n == 0, 1.0, n)


def _held_out(memory_id: str, fraction: float) -> bool:
    return int(hashlib.sha1(memory_id.encode()).hexdigest()[:8], 16) % 1000 < fraction * 1000


class RepresentationLearner:
    def __init__(self, store, embedder, settings, fw=None):
        self.store, self.embedder, self.cfg, self.fw = store, embedder, settings.representation, fw
        self.path = settings.resolve(self.cfg.path)
        self.U: Optional[np.ndarray] = None          # d × r
        self.V: Optional[np.ndarray] = None          # d × r
        self.beta = 0.0
        self.version: Optional[str] = None
        self._load_active()

    # ------------------------------------------------------------------ training data
    def bank(self) -> tuple[list[str], np.ndarray]:
        rows = self.store.q("SELECT id, content FROM memories WHERE status IN ('active','superseded') "
                            "ORDER BY observed_at DESC LIMIT ?", (self.cfg.max_bank,))
        ids = [r[0] for r in rows]
        if not ids:
            return [], np.zeros((0, 0), dtype=np.float32)
        return ids, _unit(np.asarray(self.embedder.embed_docs([r[1] for r in rows]), dtype=np.float32))

    def pairs(self, ids: list[str]) -> list[dict[str, Any]]:
        """[{q: vector, mid, w, source}] — only memories in the bank."""
        known = set(ids)
        out: list[dict[str, Any]] = []
        texts: list[tuple[str, str, float, str]] = []
        for mid, text in self.store.q("SELECT memory_id, text FROM cues"):
            if mid in known:
                texts.append((text, mid, 1.0, "cue"))
        bad: set[tuple[str, str]] = set()
        good: set[tuple[str, str]] = set()
        for rid, mid, kind in self.store.q("SELECT retrieval_id, memory_id, kind FROM feedback "
                                           "WHERE retrieval_id IS NOT NULL AND memory_id IS NOT NULL"):
            (good if kind == "up" else bad if kind in ("down", "wrong", "irrelevant") else set()).add((rid, mid))
        for rid, query, used in self.store.q("SELECT id, query, used_ids FROM retrieval_log WHERE used_ids IS NOT NULL"):
            cited = set(json.loads(used or "[]")) | {m for r, m in good if r == rid}
            for mid in cited:
                if mid in known and (rid, mid) not in bad:
                    texts.append((query, mid, 1.5 if (rid, mid) in good else 1.0, "cited"))
        texts = texts[: self.cfg.max_pairs]
        for text, mid, w, src in texts:
            out.append({"q": np.asarray(self.embedder.embed_query(text), dtype=np.float32), "mid": mid, "w": w,
                        "source": src})
        if self.fw is not None:                       # distil the fast associations before they decay
            for k, mid in list(self.fw.probe):
                if mid in known:
                    out.append({"q": np.asarray(k, dtype=np.float32), "mid": mid, "w": 1.0, "source": "fast"})
        return out

    # ------------------------------------------------------------------ model
    def _fit(self, Q: np.ndarray, tgt: np.ndarray, w: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        import torch

        torch.manual_seed(0)
        d, r = B.shape[1], min(self.cfg.rank, B.shape[1])
        U = torch.zeros(d, r, requires_grad=True)
        V = (0.01 * torch.randn(d, r)).requires_grad_(True)
        opt = torch.optim.Adam([U, V], lr=self.cfg.lr)
        qt, bt = torch.tensor(Q), torch.tensor(B)
        tt, wt = torch.tensor(tgt, dtype=torch.long), torch.tensor(w)
        loss = torch.tensor(0.0)
        for _ in range(self.cfg.epochs):
            opt.zero_grad()
            qp = torch.nn.functional.normalize(qt + (qt @ V) @ U.T, dim=1)
            logits = qp @ bt.T / self.cfg.temperature
            ce = torch.nn.functional.cross_entropy(logits, tt, reduction="none")
            loss = (ce * wt).sum() / wt.sum() + self.cfg.reg * (U @ V.T).pow(2).sum()
            loss.backward()
            opt.step()
        return U.detach().numpy(), V.detach().numpy(), float(loss.detach())

    @staticmethod
    def _project(Q: np.ndarray, U: Optional[np.ndarray], V: Optional[np.ndarray]) -> np.ndarray:
        Q = np.atleast_2d(Q).astype(np.float32)
        return _unit(Q if U is None else Q + (Q @ V) @ U.T)

    def _scores(self, Q, B, U, V, beta) -> np.ndarray:
        base = _unit(np.atleast_2d(Q)) @ B.T
        if U is None or beta == 0:
            return base
        delta = np.clip(beta * (self._project(Q, U, V) @ B.T - base), -self.cfg.max_delta, self.cfg.max_delta)
        return base + delta

    @staticmethod
    def _rank_metrics(S: np.ndarray, tgt: np.ndarray) -> tuple[float, float]:
        true = S[np.arange(len(tgt)), tgt][:, None]
        rank = 1 + (S > true).sum(axis=1)
        return float(np.mean(1.0 / rank)), float(np.mean(rank == 1))

    # ------------------------------------------------------------------ train + gated activation
    def train(self, dry_run: bool = False) -> dict[str, Any]:
        ids, B = self.bank()
        res: dict[str, Any] = {"memories": len(ids), "activated": False}
        if len(ids) < self.cfg.min_memories:
            res["reason"] = f"not enough memories ({len(ids)} < {self.cfg.min_memories})"
            return res
        res.update(self.train_on(ids, B, self.pairs(ids), dry_run=dry_run))
        if not dry_run:
            self.store.event(None, "representation_trained", "learned query adapter", res)
        return res

    def train_on(self, ids: list[str], B: np.ndarray, pairs: list[dict[str, Any]],
                 dry_run: bool = False) -> dict[str, Any]:
        idx = {m: i for i, m in enumerate(ids)}
        pairs = [p for p in pairs if p["mid"] in idx]
        res: dict[str, Any] = {"pairs": len(pairs), "activated": False,
                               "sources": {s: sum(p["source"] == s for p in pairs) for s in ("cue", "cited", "fast")}}
        tr = [p for p in pairs if not _held_out(p["mid"], self.cfg.val_fraction)]
        va = [p for p in pairs if _held_out(p["mid"], self.cfg.val_fraction)]
        if len(tr) < self.cfg.min_pairs or len(va) < self.cfg.min_val_pairs:
            res["reason"] = (f"not enough pairs (train {len(tr)}/{self.cfg.min_pairs}, "
                             f"held-out {len(va)}/{self.cfg.min_val_pairs})")
            return res

        def arr(ps):
            return (np.stack([p["q"] for p in ps]).astype(np.float32), np.array([idx[p["mid"]] for p in ps]),
                    np.array([p["w"] for p in ps], dtype=np.float32))

        Qt, tt, wt = arr(tr)
        Qv, tv, _ = arr(va)
        U, V, loss = self._fit(Qt, tt, wt, B)
        base_mrr, base_r1 = self._rank_metrics(self._scores(Qv, B, None, None, 0), tv)
        best = (0.0, base_mrr, base_r1)
        for beta in self.cfg.betas:
            mrr, r1 = self._rank_metrics(self._scores(Qv, B, U, V, beta), tv)
            if mrr > best[1] + 1e-9 and r1 >= base_r1:
                best = (beta, mrr, r1)
        gain = best[1] - base_mrr
        lo = 0.0
        if best[0] > 0:        # significance: resample held-out memories (pairs of one memory are correlated)
            rr_b = 1.0 / (1 + (self._scores(Qv, B, None, None, 0) > self._scores(Qv, B, None, None, 0)[
                np.arange(len(tv)), tv][:, None]).sum(1))
            Sl = self._scores(Qv, B, U, V, best[0])
            rr_l = 1.0 / (1 + (Sl > Sl[np.arange(len(tv)), tv][:, None]).sum(1))
            mids = np.array([p["mid"] for p in va])
            uniq = np.unique(mids)
            groups = {m: np.where(mids == m)[0] for m in uniq}
            rng = np.random.default_rng(0)
            gains = [float(np.mean(rr_l[i]) - np.mean(rr_b[i])) for i in
                     (np.concatenate([groups[m] for m in rng.choice(uniq, len(uniq))]) for _ in range(self.cfg.bootstrap))]
            lo = float(np.quantile(gains, 0.05))
        res["gain_ci_low"] = round(lo, 4)
        if best[0] > 0 and gain >= self.cfg.min_gain and lo <= 0:
            res.update(beta=best[0], gain=round(gain, 4), heldout_mrr_base=round(base_mrr, 4),
                       heldout_mrr_learned=round(best[1], 4),
                       reason=f"held-out gain {gain:.3f} is not significant (95% lower bound {lo:.3f} ≤ 0)")
            return res
        res.update(train_pairs=len(tr), heldout_pairs=len(va), loss=round(loss, 4),
                   heldout_mrr_base=round(base_mrr, 4), heldout_mrr_learned=round(best[1], 4),
                   heldout_r1_base=round(base_r1, 4), heldout_r1_learned=round(best[2], 4),
                   beta=best[0], gain=round(gain, 4))
        if best[0] > 0 and gain >= self.cfg.min_gain and dry_run:
            res["reason"] = "dry run: would be switched on"
        elif best[0] > 0 and gain >= self.cfg.min_gain:
            Qa, ta, wa = arr(pairs)                    # refit on everything; keep the β chosen on held-out memories
            U, V, _ = self._fit(Qa, ta, wa, B)
            self._activate(U, V, best[0], res)
            res["activated"] = True
        else:
            res["reason"] = f"no held-out gain over the base embedding (gain {gain:.3f} < {self.cfg.min_gain})"
        return res

    def _activate(self, U, V, beta: float, metrics: dict[str, Any]) -> None:
        version = "repr-" + iso(utcnow()).replace(":", "").replace("+", "_")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        path = self.path.with_name(f"{self.path.stem}_{version}.npz")
        np.savez(path, U=U, V=V, beta=beta)
        with self.store.tx() as c:
            c.execute("UPDATE attention_models SET active=0 WHERE version LIKE 'repr-%'")
            c.execute("INSERT INTO attention_models(version, path, train_data_hash, metrics, active) VALUES (?,?,?,?,1)",
                      (version, str(path), str(metrics.get("pairs")), json.dumps({**metrics, "beta": beta})))
        self.U, self.V, self.beta, self.version = U, V, beta, version

    def _load_active(self) -> None:
        r = self.store.q("SELECT version, path FROM attention_models WHERE active=1 AND version LIKE 'repr-%'")
        if not r:
            return
        try:
            z = np.load(r[0]["path"])
            self.U, self.V, self.beta, self.version = z["U"], z["V"], float(z["beta"]), r[0]["version"]
        except Exception as e:  # noqa: BLE001
            log.warning("could not load representation adapter %s: %s", r[0]["version"], e)

    def deactivate(self) -> None:
        with self.store.tx() as c:
            c.execute("UPDATE attention_models SET active=0 WHERE version LIKE 'repr-%'")
        self.U = self.V = None
        self.beta, self.version = 0.0, None

    # ------------------------------------------------------------------ inference
    @property
    def active(self) -> bool:
        return self.cfg.enabled and self.U is not None and self.beta > 0

    def adjust(self, qvec, cands: list[Candidate]) -> list[dict[str, Any]]:
        if not self.active or qvec is None:
            return []
        cs = [c for c in cands if c.vector is not None and len(c.vector) == self.U.shape[0]]
        if not cs:
            return []
        M = _unit(np.asarray([c.vector for c in cs], dtype=np.float32))
        q = np.asarray(qvec, dtype=np.float32)
        delta = self._scores(q, M, self.U, self.V, self.beta)[0] - (_unit(q[None]) @ M.T)[0]
        out = []
        for c, d in zip(cs, delta):
            if abs(d) > 0.01:
                c.relevance = round(min(1.0, max(0.0, c.relevance + float(d))), 4)
                if "representation" not in c.hit_kinds:
                    c.hit_kinds.append("representation")
                out.append({"id": c.memory_id, "delta": round(float(d), 4)})
        return out
