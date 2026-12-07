"""Relationship types (Module 02 TABLE 5) — which memory types each may connect, default strength, and how the
older write-path link names map onto them. Pure data/functions: no store or LLM dependency."""
from __future__ import annotations

from typing import Optional

ANY = "*"

# type → (allowed source type, allowed target type, default strength, description)
RELATIONSHIP_TYPES: dict[str, tuple[str, str, float, str]] = {
    "EXPERIENCE_SUPPORTS_FACT":      ("episodic", "semantic", 0.8, "an experience is evidence for a fact"),
    "EXPERIENCE_DEMONSTRATES_SKILL": ("episodic", "procedural", 0.7, "an experience shows a problem-solving approach"),
    "SKILL_USED_IN_EXPERIENCE":      ("procedural", "episodic", 0.7, "a known approach was used again in an experience"),
    "FACT_RELATES_TO_FACT":          ("semantic", "semantic", 0.5, "facts stated together / about the same thing"),
    "MEMORY_UPDATES_MEMORY":         (ANY, ANY, 1.0, "a newer memory replaces an older one (history kept)"),
    "RELATED_EXPERIENCE":            ("episodic", "episodic", 0.6, "near-duplicate or connected experiences"),
    "CONTRADICTS":                   (ANY, ANY, 0.8, "two memories disagree; flagged for review"),
    "SHARES_ENTITY":                 (ANY, ANY, 0.3, "both mention the same named thing"),
    "DERIVED_FROM":                  (ANY, ANY, 0.6, "derived from the same message"),
    "RELATED":                       (ANY, ANY, 0.5, "generic relation"),
}
SAME_TYPE_ONLY = {"MEMORY_UPDATES_MEMORY", "CONTRADICTS"}

# relationships that carry evidence worth following during retrieval (graph expansion)
EXPANDABLE = ("EXPERIENCE_SUPPORTS_FACT", "EXPERIENCE_DEMONSTRATES_SKILL", "SKILL_USED_IN_EXPERIENCE",
              "FACT_RELATES_TO_FACT", "RELATED_EXPERIENCE")


def validate(rtype: str, src_type: str, dst_type: str) -> tuple[bool, str]:
    spec = RELATIONSHIP_TYPES.get(rtype)
    if spec is None:
        return False, f"unknown relationship type {rtype}"
    s, t, _, _ = spec
    if s != ANY and s != src_type:
        return False, f"{rtype} needs a {s} source, got {src_type}"
    if t != ANY and t != dst_type:
        return False, f"{rtype} needs a {t} target, got {dst_type}"
    if rtype in SAME_TYPE_ONLY and src_type != dst_type:
        return False, f"{rtype} connects memories of the same type"
    return True, "ok"


def default_strength(rtype: str) -> float:
    return RELATIONSHIP_TYPES.get(rtype, (ANY, ANY, 0.5, ""))[2]


def map_link(relation: str, src_type: str, dst_type: str, src_id: str, dst_id: str) -> Optional[tuple[str, str, str]]:
    """Old write-path link (src, dst, relation) → (source, target, RELATIONSHIP_TYPE)."""
    if relation == "derived_from":                     # fact/skill (src) derived_from event (dst)
        if src_type == "semantic" and dst_type == "episodic":
            return dst_id, src_id, "EXPERIENCE_SUPPORTS_FACT"
        if src_type == "procedural" and dst_type == "episodic":
            return dst_id, src_id, "EXPERIENCE_DEMONSTRATES_SKILL"
        return dst_id, src_id, "DERIVED_FROM"
    if relation == "supersedes":
        return src_id, dst_id, "MEMORY_UPDATES_MEMORY"
    if relation == "contradicts":
        return src_id, dst_id, "CONTRADICTS"
    if relation == "related":
        if src_type == dst_type == "episodic":
            return src_id, dst_id, "RELATED_EXPERIENCE"
        if src_type == dst_type == "semantic":
            return src_id, dst_id, "FACT_RELATES_TO_FACT"
        return src_id, dst_id, "RELATED"
    if relation in ("reinforces", "part_of", "follows"):
        return src_id, dst_id, "RELATED"
    return None
