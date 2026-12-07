"""Memory Retention Engine (concept doc Module 02 §7, TAS §5.6) — hybrid adaptive retention.

Rule-based safeguards (this file, the non-learned baseline):
    strength(t)  = exp(-Δt / S)              Δt = days since last reinforcement / use / creation
    S            = stability_days · access_growth^access_count      (S itself grows ×1.5 per reinforcement)
    rule score   = Σ w·[strength, importance, usefulness, repetition, confidence]
    decision     = keep | archive         (archive = less accessible, restorable, evidence kept)

Safeguards that override the score: explicit user instructions (pinned) are never decayed away; important memories
(importance ≥ protect_importance) are never archived; nothing younger than min_age_days is archived; old memories
are NOT forgotten just for being old — they must also be unimportant and unused.

`predict_memory_utility` is the hook for the learned retention model (`memory/learning/retention_model.py`):
it returns None until a model has beaten this rule score on held-out time; then score' = rule + γ·(p − base rate).
The safeguards above still override the learned score.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from ..schemas import Status, iso, utcnow


def _dt(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    d = datetime.fromisoformat(str(s))
    return d if d.tzinfo else d.astimezone()


@dataclass
class RetentionDecision:
    memory_id: str
    action: str                     # keep | archive
    score: float
    strength: float
    parts: dict[str, float]
    reason: str


@dataclass
class RetentionReport:
    evaluated: int = 0
    kept: int = 0
    archived: list[str] = field(default_factory=list)
    decayed: list[str] = field(default_factory=list)
    protected: int = 0
    decisions: list[RetentionDecision] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {"evaluated": self.evaluated, "kept": self.kept, "archived": len(self.archived),
                "decayed": len(self.decayed), "protected": self.protected}


class MemoryRetentionEngine:
    def __init__(self, store, settings, utility_model=None):
        self.store, self.cfg, self.utility_model = store, settings.retention, utility_model

    # ------------------------------------------------------------------ rule score
    def stability(self, m: dict[str, Any]) -> float:
        growth = self.cfg.access_stability_growth ** min(int(m.get("access_count") or 0), 20)
        return float(m.get("stability_days") or 7.0) * growth

    def current_strength(self, m: dict[str, Any], now: datetime) -> float:
        times = [t for t in (_dt(m.get("last_reinforced_at")), _dt(m.get("last_accessed_at")),
                             _dt(m.get("created_at"))) if t]
        if not times:
            return float(m.get("strength") or 1.0)
        days = max(0.0, (now - max(times)).total_seconds() / 86400)
        return math.exp(-days / max(self.stability(m), 1e-6))

    def calculate_rule_score(self, m: dict[str, Any], now: datetime) -> tuple[float, dict[str, float]]:
        strength = self.current_strength(m, now)
        access = 1 - math.exp(-int(m.get("access_count") or 0) / 3)
        fb = min(1.0, max(0.0, 0.5 + float(m.get("feedback_score") or 0)))
        parts = {
            "strength": strength,
            "importance": float(m.get("importance") or 0.5),
            "usefulness": 0.6 * access + 0.4 * fb,
            "repetition": 1 - math.exp(-int(m.get("reinforcement_count") or 0) / 2),
            "confidence": float(m.get("confidence") or 0.5),
        }
        w = self.cfg.weights
        score = sum(w.get(k, 0.0) * v for k, v in parts.items())
        return round(score, 4), {k: round(v, 4) for k, v in parts.items()}

    def predict_memory_utility(self, m: dict[str, Any], now: Optional[datetime] = None) -> Optional[float]:
        """Learned retention: P(memory is used within the horizon). None = no active model → rule score only."""
        um = self.utility_model
        if um is None or not getattr(um, "active", True):
            return None
        try:
            return float(um.predict(m, now))
        except Exception:  # noqa: BLE001 — a broken model must never break retention: fall back to the rules
            return None

    # ------------------------------------------------------------------ decision
    def evaluate_retention(self, m: dict[str, Any], now: Optional[datetime] = None) -> RetentionDecision:
        now = now or utcnow()
        score, parts = self.calculate_rule_score(m, now)
        learned = self.predict_memory_utility(m, now)
        if learned is not None:
            parts["learned_utility"] = round(learned, 4)
            parts["rule_score"] = score
            combine = getattr(self.utility_model, "combine", None)
            score = round(combine(score, learned) if combine else 0.5 * score + 0.5 * learned, 4)
        strength = parts["strength"]
        mk = lambda action, reason: RetentionDecision(m["id"], action, score, strength, parts, reason)  # noqa: E731
        age = (now - (_dt(m.get("created_at")) or now)).total_seconds() / 86400
        if m.get("pinned") or m.get("explicit"):
            return mk("keep", "explicit user instruction")
        if parts["importance"] >= self.cfg.protect_importance:
            return mk("keep", "important memory (protected)")
        if age < self.cfg.min_age_days:
            return mk("keep", "too recent to judge")
        if score < self.cfg.archive_threshold:
            return mk("archive", f"low retention score {score:.2f} < {self.cfg.archive_threshold}"
                                 f" (strength {strength:.2f}, importance {parts['importance']:.2f})")
        return mk("keep", f"retention score {score:.2f}")

    # ------------------------------------------------------------------ pass over the store
    def run(self, now: Optional[datetime] = None, dry_run: bool = False) -> RetentionReport:
        now = now or utcnow()
        rows = [dict(r) for r in self.store.q("SELECT * FROM memories WHERE status='active'")]
        if self.utility_model is not None and hasattr(self.utility_model, "prepare"):
            self.utility_model.prepare([m["id"] for m in rows])      # one history load for the whole pass
        rep = RetentionReport()
        strengths: list[tuple[float, str]] = []
        for m in rows:
            d = self.evaluate_retention(m, now)
            rep.evaluated += 1
            rep.decisions.append(d)
            if d.reason in ("explicit user instruction", "important memory (protected)"):
                rep.protected += 1
            strengths.append((round(d.strength, 4), m["id"]))
            dropped = float(m.get("strength") or 1.0) - d.strength
            if dropped >= self.cfg.decay_event_delta:
                rep.decayed.append(m["id"])
                if not dry_run:
                    self.store.event(m["id"], "decayed", f"strength {m.get('strength'):.2f} → {d.strength:.2f}",
                                     {"strength": d.strength, "score": d.score, "parts": d.parts})
            if d.action == "archive":
                rep.archived.append(m["id"])
                if not dry_run:
                    self.store.set_status(m["id"], Status.ARCHIVED, d.reason, "archived",
                                          {"score": d.score, "parts": d.parts})
            else:
                rep.kept += 1
        if not dry_run:
            self.store.set_strengths(strengths)
            learned = getattr(self.utility_model, "version", None) if self.predict_memory_utility_active else None
            self.store.event(None, "retention_pass", "learned + rule retention" if learned else "rule-based retention",
                             {**rep.summary(), "at": iso(now), "model": learned})
        return rep

    @property
    def predict_memory_utility_active(self) -> bool:
        return self.utility_model is not None and bool(getattr(self.utility_model, "active", True))

    def restore(self, memory_id: str, reason: str = "restored by user") -> None:
        """Archived memories come back on request (user control); strength reset."""
        self.store.set_status(memory_id, Status.ACTIVE, reason, "restored")
        self.store.set_strengths([(1.0, memory_id)])
        with self.store.tx() as c:
            c.execute("UPDATE memories SET last_reinforced_at=? WHERE id=?", (iso(utcnow()), memory_id))
