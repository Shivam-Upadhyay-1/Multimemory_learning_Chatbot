"""Fast-weight learning (TAS §6.2, overview §9) — W_slow stays frozen (the hosted LLM + the embedder); W_fast changes
while the assistant is used.

    association matrix   W ∈ R^{d×d}   query embedding k  →  embedding v of the memory that actually helped
    type router          R ∈ R^{3×d}   query embedding k  →  which memory type helped (episodic/semantic/procedural)

Hebbian update ("fire together, wire together"), with the adaptation controls TAS §6.3 asks for:
    W ← λ·W + η·s·(v kᵀ)        λ decay per update (unused associations fade), η learning rate,
                                 s = +1 for a useful memory, −neg for one marked wrong / irrelevant (reversal)
    ‖W‖ clipped to max_norm      update-magnitude control (one turn cannot dominate)
Read:
    r = W q;  association(m) = cos(r, m) · min(1, ‖r‖ / conf_ref)    (confidence grows with evidence)
Uses: a relevance boost in retrieval, a type prior for the router, and familiarity (predicted → less novel) for the
memory gate. Interference monitoring: recall@1 on a probe of recent associations. Everything is resettable, persisted
to disk, snapshotted in `fast_learning_states`, and switchable off for the ablation (fast_weights.enabled).
This is learning, not storage: no fact is written here — what changes is how the system behaves for a query.
"""
from __future__ import annotations

import json
import logging
import threading
from collections import deque
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..schemas import iso, utcnow

log = logging.getLogger(__name__)
TYPES = ("episodic", "semantic", "procedural")


class FastWeightMemory:
    def __init__(self, dim: int, settings, store=None, path: Optional[Path] = None):
        import torch

        self.torch = torch
        self.cfg = settings.fast_weights
        self.dim, self.store = dim, store
        self.path = path or settings.resolve(self.cfg.path)
        self._lock = threading.RLock()
        self.W = torch.zeros(dim, dim)
        self.R = torch.zeros(len(TYPES), dim)
        self.n_updates = 0
        self.probe: deque = deque(maxlen=self.cfg.probe_size)   # (key, memory_id) of recent associations
        self.values: dict[str, np.ndarray] = {}                # memory_id → value vector (for the probe)
        self._load()

    # ------------------------------------------------------------------ helpers
    def _t(self, v) -> "Any":
        t = self.torch.as_tensor(np.asarray(v, dtype=np.float32))
        n = float(t.norm())
        return t / n if n > 0 else t

    def _clip(self) -> None:
        for name in ("W", "R"):
            m = getattr(self, name)
            n = float(m.norm())
            if n > self.cfg.max_norm:
                setattr(self, name, m * (self.cfg.max_norm / n))

    # ------------------------------------------------------------------ learning
    def update(self, key, value, *, sign: float = 1.0, memory_id: Optional[str] = None,
               mtype: Optional[str] = None, source: str = "used", strength: float = 1.0) -> float:
        """One Hebbian step. Returns the update magnitude (logged)."""
        with self._lock:
            k, v = self._t(key), self._t(value)
            before = self.W.clone()
            onehot = None
            if mtype in TYPES:
                onehot = self.torch.zeros(len(TYPES))
                onehot[TYPES.index(mtype)] = 1.0
            if self.cfg.rule == "delta":
                # delta rule (Widrow–Hoff; "fast weight programmers"): move W k toward the target, so a learned key
                # recalls its memory exactly, repeated updates saturate instead of growing, and other keys are
                # disturbed only through their overlap with k (less interference than plain Hebbian).
                eta = min(1.0, (self.cfg.lr if sign > 0 else self.cfg.neg_lr) * strength)
                target = v if sign > 0 else -self.cfg.neg_target * v          # reversal: push below zero
                self.W = self.cfg.decay * self.W + eta * self.torch.outer(target - self.W @ k, k)
                if onehot is not None:
                    rt = onehot if sign > 0 else -self.cfg.neg_target * onehot
                    self.R = self.cfg.decay * self.R + eta * self.torch.outer(rt - self.R @ k, k)
            else:                                                             # plain Hebbian (ablation option)
                eta = (self.cfg.lr if sign > 0 else -self.cfg.neg_lr) * strength
                self.W = self.cfg.decay * self.W + eta * self.torch.outer(v, k)
                if onehot is not None:
                    self.R = self.cfg.decay * self.R + eta * self.torch.outer(onehot, k)
            self._clip()
            mag = float((self.W - before).norm())
            self.n_updates += 1
            if memory_id and sign > 0:
                self.probe.append((np.asarray(k), memory_id))
                self.values[memory_id] = np.asarray(v)
            elif memory_id and sign < 0:
                self.probe = deque(((kk, m) for kk, m in self.probe if m != memory_id), maxlen=self.cfg.probe_size)
            if self.store is not None:
                self.store.event(memory_id, "fast_weight_update", source,
                                 {"sign": sign, "eta": round(eta, 4), "magnitude": round(mag, 5), "type": mtype,
                                  "w_norm": round(float(self.W.norm()), 4), "n_updates": self.n_updates})
            if self.cfg.save_every and self.n_updates % self.cfg.save_every == 0:
                self.save("update")
            return mag

    def decay(self, factor: float, reason: str = "decay") -> None:
        with self._lock:
            self.W = self.W * factor
            self.R = self.R * factor

    def reset(self) -> None:
        with self._lock:
            self.W.zero_()
            self.R.zero_()
            self.n_updates = 0
            self.probe.clear()
            self.values.clear()
            self.save("reset")

    # ------------------------------------------------------------------ reading
    def recall(self, query) -> tuple[np.ndarray, float]:
        """r = W q and its confidence (how much the fast weights have to say about this query)."""
        with self._lock:
            r = self.W @ self._t(query)
            n = float(r.norm())
            # ‖W q‖ ≈ similarity of q to the learned keys. Calibrated to the embedder: below the noise floor
            # (unrelated questions, MiniLM ≤ 0.25) → 0; at paraphrase level (≥ conf_ref, MiniLM ~0.55) → 1.
            lo, hi = self.cfg.noise_floor, max(self.cfg.conf_ref, self.cfg.noise_floor + 1e-6)
            return r.numpy(), max(0.0, min(1.0, (n - lo) / (hi - lo)))

    def associate(self, query, vectors: dict[str, Any]) -> dict[str, float]:
        """memory_id → association score in [-1, 1] × confidence."""
        r, conf = self.recall(query)
        if conf <= 1e-6:
            return {}
        rn = r / (np.linalg.norm(r) or 1.0)
        out = {}
        for mid, vec in vectors.items():
            if vec is None:
                continue
            m = np.asarray(vec, dtype=np.float32)
            m = m / (np.linalg.norm(m) or 1.0)
            if m.shape == rn.shape:
                out[mid] = float(rn @ m) * conf
        return out

    def type_affinity(self, query) -> dict[str, float]:
        with self._lock:
            a = (self.R @ self._t(query)).numpy()
        return {t: float(x) for t, x in zip(TYPES, a)}

    def familiarity(self, key, value) -> float:
        """How well the fast weights already predict `value` from `key` (0 = surprising, 1 = expected)."""
        s = self.associate(key, {"v": value}).get("v", 0.0)
        return max(0.0, s)

    # ------------------------------------------------------------------ monitoring
    def interference(self) -> Optional[float]:
        """recall@1 over recent associations: does each stored key still retrieve its own memory best?"""
        with self._lock:
            pairs = [(k, m) for k, m in self.probe if m in self.values]
            if not pairs:
                return None
            ids = list(dict.fromkeys(m for _, m in pairs))
            V = np.stack([self.values[m] for m in ids])
            hits = 0
            for k, m in pairs:
                r = (self.W @ self._t(k)).numpy()
                hits += ids[int(np.argmax(V @ r))] == m
            return round(hits / len(pairs), 4)

    def stats(self) -> dict[str, Any]:
        return {"n_updates": self.n_updates, "w_norm": round(float(self.W.norm()), 4),
                "r_norm": round(float(self.R.norm()), 4), "probe": len(self.probe), "dim": self.dim}

    # ------------------------------------------------------------------ persistence
    def save(self, reason: str = "save") -> None:
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.torch.save({"W": self.W, "R": self.R, "n": self.n_updates, "dim": self.dim,
                                 "probe": [(k.tolist(), m) for k, m in self.probe],
                                 "values": {m: v.tolist() for m, v in self.values.items()}}, self.path)
            except OSError as e:  # pragma: no cover
                log.warning("could not save fast weights: %s", e)
            if self.store is not None and reason != "update":
                self.snapshot(reason)

    def snapshot(self, reason: str, meta: Optional[dict[str, Any]] = None) -> None:
        if self.store is None:
            return
        s = self.stats()
        with self.store.tx() as c:
            c.execute("INSERT INTO fast_learning_states(ts, reason, n_updates, w_norm, r_norm, interference, path, "
                      "metadata_json) VALUES (?,?,?,?,?,?,?,?)",
                      (iso(utcnow()), reason, s["n_updates"], s["w_norm"], s["r_norm"], self.interference(),
                       str(self.path), json.dumps(meta or {}, default=str)))

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            ck = self.torch.load(self.path, map_location="cpu", weights_only=False)
            if ck.get("dim") != self.dim:
                log.info("fast weights on disk have dim %s, need %s → starting fresh", ck.get("dim"), self.dim)
                return
            self.W, self.R, self.n_updates = ck["W"], ck["R"], ck["n"]
            self.probe = deque(((np.asarray(k, dtype=np.float32), m) for k, m in ck.get("probe", [])),
                               maxlen=self.cfg.probe_size)
            self.values = {m: np.asarray(v, dtype=np.float32) for m, v in ck.get("values", {}).items()}
        except Exception as e:  # noqa: BLE001
            log.warning("could not load fast weights (%s); starting fresh", e)

    # ------------------------------------------------------------------ sleep
    def sleep(self) -> dict[str, Any]:
        """After consolidation the fast trace fades (what mattered is now in long-term memory / slow learners)."""
        before = self.interference()
        self.decay(self.cfg.sleep_decay, "sleep")
        self.save("sleep")
        return {**self.stats(), "interference_before": before, "interference_after": self.interference()}
