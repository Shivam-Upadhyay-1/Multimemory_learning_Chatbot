"""R3 — router (Stage A: lookup table by intent). Splits the context budget per type."""
from __future__ import annotations

from ..schemas import MemType, QueryPlan, TypeBudget

E, S, P = MemType.EPISODIC, MemType.SEMANTIC, MemType.PROCEDURAL

TABLE: dict[str, dict[MemType, float]] = {
    "fact_lookup":      {S: 0.70, E: 0.30},
    "event_recall":     {E: 0.75, S: 0.25},
    "enumeration":      {E: 0.90, S: 0.10},
    "temporal_compare": {E: 0.80, S: 0.20},
    "procedure":        {P: 1.00},
    "correction":       {S: 0.80, E: 0.20},
    "remember_command": {S: 0.50, E: 0.50},
    "smalltalk":        {},
    "general":          {S: 0.60, E: 0.40},
    "statement":        {S: 0.60, E: 0.40},
}
PROCEDURAL_TOKENS = 200   # procedures get their own slot: instructions apply to every answer


def route(plan: QueryPlan, settings) -> dict[MemType, TypeBudget]:
    r = settings.read
    weights = dict(TABLE.get(plan.intent, TABLE["fact_lookup"]))
    budgets: dict[MemType, TypeBudget] = {}
    for t, w in weights.items():
        if t == E and plan.expects_multiple:
            k, tau = r.k["episodic_enumeration"], r.thresholds["enumeration"]
        else:
            k, tau = r.k[t.value], r.thresholds[t.value]
        budgets[t] = TypeBudget(weight=w, k=k, tokens=int(w * r.token_budget), threshold=tau)
    if P not in budgets:
        budgets[P] = TypeBudget(weight=0.0, k=r.k["procedural"], tokens=PROCEDURAL_TOKENS,
                                threshold=r.thresholds["procedural"])
    for t in list(budgets):                      # ablation switch: a memory system that is not consulted
        if t.value in r.disabled_types:
            del budgets[t]
    return budgets
