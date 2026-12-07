"""Memory Classification Engine (Module 02 §5) — hybrid multi-label classification.

    classify_with_rules(text)  → per-label scores from interpretable cues (clear cases)
    classify_with_model(text)  → per-label probabilities from a small PyTorch network over sentence embeddings
                                 (ambiguous cases); trained on seed examples + silver labels from LLM extraction
    combine_predictions(...)   → weighted blend; a rule that fires strongly is trusted more
    return_memory_labels(text) → {"labels": [...], "confidence": {label: p}, "rules": ..., "model": ...}

A candidate can carry several labels at once ("I learned Python by solving problems" → episodic + semantic +
procedural). Labels are hints and second opinions — the LLM extractor still writes the records; the classifier's
output is passed to it, cross-checks it, and is logged so classification accuracy can be measured (TAS §10).
The classifier keeps learning: every extraction adds a silver example; `retrain()` refits on all of them.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..schemas import iso, utcnow
from .seed import SEED

log = logging.getLogger(__name__)
TEACHER_FILE = Path(__file__).parent / "teacher_data.jsonl"
LABELS = ("episodic", "semantic", "procedural")

_RULES: dict[str, list[tuple[re.Pattern, float]]] = {
    "episodic": [
        (re.compile(r"\b(yesterday|today|this (?:morning|afternoon|evening|week)|last (?:night|week|month|year|time)|"
                    r"\d+ (?:days?|weeks?|months?) ago|on (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b", re.I), 0.7),
        (re.compile(r"\b(i|we) (?:went|visited|attended|met|tested|tried|ran|finished|started|completed|had|gave|"
                    r"submitted|fixed|built|solved|cracked|passed|failed|got|moved|switched|learned|learnt)\b", re.I), 0.6),
    ],
    "semantic": [
        (re.compile(r"\bmy (?:\w+ ){0,2}(?:is|are|was)\b", re.I), 0.7),
        (re.compile(r"\bi(?:'m| am) (?:a|an|from|allergic|vegetarian|vegan|thinking|planning)\b", re.I), 0.6),
        (re.compile(r"\bi (?:like|love|prefer|hate|dislike|live|work|study|use|switched to|decided)\b", re.I), 0.6),
    ],
    "procedural": [
        (re.compile(r"\b(from now on|whenever i|every time i|always (?:answer|reply|respond|use|show|give)|never use|"
                    r"call me|keep your answers)\b", re.I), 0.8),
        (re.compile(r"\bi (?:usually|always|tend to|like to|prefer to)\b.*\b(solve|solution|approach|write|code|debug|"
                    r"learn|study|revise|start|break|sketch|test)\w*", re.I), 0.7),
        (re.compile(r"\b(my approach|the way i|i learn best|i understand (?:things )?better|brute force|"
                    r"dynamic programming|step by step)\b", re.I), 0.5),
    ],
}
_QUESTION = re.compile(r"^\s*(what|who|where|when|why|how|which|can|could|would|is|are|do|does|did|explain|"
                       r"write|give|show|translate|summari[sz]e|tell)\b|\?\s*$", re.I)


_ASKS_ASSISTANT = re.compile(r"\?\s*$|^\s*(?:please\s+)?(?:can|could|would|will) you\b|"
                             r"^\s*(?:please\s+)?(?:explain|write|give|show|make|translate|summari[sz]e|tell me|list)\b",
                             re.I)


class MemoryClassifier:
    def __init__(self, embedder, settings, store=None, model_path: Optional[Path] = None):
        self.embedder, self.store = embedder, store
        self.cfg = settings.classifier
        base = model_path or settings.resolve(self.cfg.model_path)
        tag = re.sub(r"[^a-zA-Z0-9]+", "_", getattr(embedder, "model_name", "emb"))[-40:]
        self.model_path = base.with_name(f"{base.stem}_{tag}{base.suffix}")   # one model per embedder
        self._net = None
        self._meta: dict[str, Any] = {}

    # ------------------------------------------------------------------ rules
    def classify_with_rules(self, text: str) -> dict[str, float]:
        out = {}
        for label, rules in _RULES.items():
            out[label] = max([w for rx, w in rules if rx.search(text or "")], default=0.0)
        if _QUESTION.search(text or "") and max(out.values()) < 0.75:
            out = {k: v * 0.3 for k, v in out.items()}             # questions rarely carry new memories
        return out

    # ------------------------------------------------------------------ model
    def _vec(self, texts: list[str]) -> np.ndarray:
        return np.stack([np.asarray(self.embedder.embed_query(t), dtype=np.float32) for t in texts])

    def _examples(self) -> tuple[list[str], np.ndarray, dict[str, int]]:
        texts, ys = [t for t, _ in SEED], [list(lbl) for _, lbl in SEED]
        counts = {"seed": len(SEED), "teacher": 0, "extraction": 0, "feedback": 0}
        if self.cfg.use_teacher_data and TEACHER_FILE.exists():   # LLM-written labelled examples (distillation)
            for line in TEACHER_FILE.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    texts.append(r["text"])
                    ys.append(r["labels"])
                    counts["teacher"] += 1
        if self.store is not None:
            for r in self.store.q("SELECT text, labels, source FROM classifier_examples ORDER BY id"):
                texts.append(r[0])
                ys.append(json.loads(r[1]))
                counts[r[2]] = counts.get(r[2], 0) + 1
        y = np.array([[1.0 if lbl in yy else 0.0 for lbl in LABELS] for yy in ys], dtype=np.float32)
        return texts, y, counts

    def train(self) -> dict[str, Any]:
        import torch
        from torch import nn

        texts, y, counts = self._examples()
        x = torch.tensor(self._vec(texts))
        t = torch.tensor(y)
        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(x.shape[1], self.cfg.hidden), nn.ReLU(), nn.Dropout(0.1),
                            nn.Linear(self.cfg.hidden, len(LABELS)))
        opt = torch.optim.Adam(net.parameters(), lr=self.cfg.lr, weight_decay=1e-4)
        loss_fn = nn.BCEWithLogitsLoss()
        net.train()
        for _ in range(self.cfg.epochs):
            opt.zero_grad()
            loss = loss_fn(net(x), t)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pred = (torch.sigmoid(net(x)) >= 0.5).float()
        train_acc = float((pred == t).float().mean())
        self._net = net
        self._meta = {"embed_model": getattr(self.embedder, "model_name", "?"), "dim": int(x.shape[1]),
                      "examples": counts, "train_label_accuracy": round(train_acc, 4), "loss": round(float(loss.detach()), 4),
                      "trained_at": iso(utcnow())}
        try:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": net.state_dict(), "meta": self._meta, "hidden": self.cfg.hidden}, self.model_path)
        except OSError as e:  # pragma: no cover
            log.warning("could not save classifier: %s", e)
        if self.store is not None:
            self.store.event(None, "classifier_trained", "multi-label memory classifier (re)trained", self._meta)
        return self._meta

    def _load(self) -> None:
        if self._net is not None:
            return
        import torch
        from torch import nn

        dim = int(self._vec(["x"]).shape[1])
        name = getattr(self.embedder, "model_name", "?")
        if self.model_path.exists():
            try:
                ck = torch.load(self.model_path, map_location="cpu", weights_only=False)
                meta = ck["meta"]
                if meta.get("dim") == dim and meta.get("embed_model") == name:
                    net = nn.Sequential(nn.Linear(dim, ck["hidden"]), nn.ReLU(), nn.Dropout(0.1),
                                        nn.Linear(ck["hidden"], len(LABELS)))
                    net.load_state_dict(ck["state"])
                    net.eval()
                    self._net, self._meta = net, meta
                    return
            except Exception as e:  # noqa: BLE001 — stale / incompatible file → retrain
                log.info("classifier checkpoint unusable (%s); retraining", e)
        self.train()

    def classify_with_model(self, text: str) -> dict[str, float]:
        import torch

        self._load()
        with torch.no_grad():
            p = torch.sigmoid(self._net(torch.tensor(self._vec([text]))))[0].tolist()
        return {lbl: round(float(v), 4) for lbl, v in zip(LABELS, p)}

    # ------------------------------------------------------------------ hybrid
    def combine_predictions(self, rules: dict[str, float], model: dict[str, float]) -> dict[str, float]:
        out = {}
        for lbl in LABELS:
            r, m = rules.get(lbl, 0.0), model.get(lbl, 0.0)
            w = self.cfg.rule_weight if r > 0 else 0.0           # a silent rule is not evidence against
            blend = w * r + (1 - w) * m
            if r >= self.cfg.strong_rule:                        # clear case: a strongly firing rule is trusted
                blend = max(blend, self.cfg.label_threshold)     # (the model can add labels, not veto this one)
            out[lbl] = round(blend, 4)
        return out

    def return_memory_labels(self, text: str) -> dict[str, Any]:
        rules = self.classify_with_rules(text)
        try:
            model = self.classify_with_model(text)
        except Exception as e:  # noqa: BLE001 — model unavailable → rules only
            log.warning("classifier model unavailable (%s); rules only", e)
            model = {}
        conf = self.combine_predictions(rules, model) if model else rules
        if _ASKS_ASSISTANT.search(text or "") and max(rules.values()) < self.cfg.strong_rule:
            conf = {k: round(v * 0.5, 4) for k, v in conf.items()}   # questions / requests rarely carry memories
        labels = [lbl for lbl in LABELS if conf[lbl] >= self.cfg.label_threshold]
        return {"labels": labels, "confidence": conf, "rules": rules, "model": model,
                "worth_extracting": max(conf.values()) >= self.cfg.prefilter_threshold}

    # ------------------------------------------------------------------ learning from experience
    def add_example(self, text: str, labels: list[str], source: str = "extraction",
                    turn_id: Optional[int] = None) -> None:
        if self.store is None:
            return
        with self.store.tx() as c:
            c.execute("INSERT INTO classifier_examples(text, labels, source, turn_id, created_at) VALUES (?,?,?,?,?)",
                      (text, json.dumps(sorted(set(labels))), source, turn_id, iso(utcnow())))

    def retrain(self) -> dict[str, Any]:
        self._net = None
        return self.train()

    @property
    def meta(self) -> dict[str, Any]:
        return self._meta
