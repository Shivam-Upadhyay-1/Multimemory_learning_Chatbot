"""Pydantic contracts (TRD §IV.4, §IV.9). One source of truth: the extraction JSON schema
sent to the LLM is generated from these models."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def now_local() -> datetime:
    """Timezone-aware local time: relative phrases ("today", "yesterday") resolve in the user's day."""
    return datetime.now().astimezone()


def iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat(timespec="seconds") if dt else None


class MemType(str, Enum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    WORKING = "working"


STORED_TYPES = (MemType.EPISODIC, MemType.SEMANTIC, MemType.PROCEDURAL)
TYPE_TAG = {MemType.EPISODIC: "E", MemType.SEMANTIC: "S", MemType.PROCEDURAL: "P", MemType.WORKING: "W"}
TAG_TYPE = {v: k for k, v in TYPE_TAG.items()}


class Status(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    ARCHIVED = "archived"
    TOMBSTONED = "tombstoned"


class Modality(str, Enum):
    ASSERTED = "asserted"
    UNCERTAIN = "uncertain"
    CONSIDERING = "considering"
    DECIDED = "decided"


FIRM_MODALITIES = (Modality.ASSERTED, Modality.DECIDED)


class IndexState(str, Enum):
    PENDING = "pending"
    INDEXED = "indexed"
    FAILED = "failed"


class Relation(str, Enum):
    NEW = "new"
    REINFORCE = "reinforce"
    SUPERSEDE = "supersede"
    CONFLICT = "conflict"
    RELATED = "related"
    REPLAY = "replay"
    SKIP = "skip"


# --------------------------------------------------------------------------- turns
class Turn(BaseModel):
    role: Literal["user", "assistant"]
    text: str
    session_id: str = "default"
    ts: datetime = Field(default_factory=now_local)
    id: Optional[int] = None
    turn_no: Optional[int] = None


# --------------------------------------------------------------------------- extraction contract (W3)
class ExtractedRecord(BaseModel):
    """One typed memory proposed by the extractor. Flat on purpose: small and mid-size models
    fill a flat object with a `type` discriminator more reliably than a oneOf union."""

    type: Literal["episodic", "semantic", "procedural"]
    content: str = Field(description="Self-contained statement of the memory, in third person about the user")
    confidence: float = Field(ge=0, le=1)
    cues: list[str] = Field(default_factory=list, description="Up to 3 questions this memory would answer")
    uncertainty_note: Optional[str] = None
    sensitive: bool = Field(False, description="True for secrets, passwords, keys, codes")
    importance: Optional[float] = Field(None, ge=0, le=1, description="Long-term usefulness to the user (0-1)")
    durability: Optional[Literal["durable", "temporary"]] = Field(
        None, description="temporary = only matters for a short time (today's weather, current mood)")
    # episodic
    title: Optional[str] = None
    context: Optional[str] = None
    actions: Optional[str] = None
    outcome: Optional[str] = Field(None, description="null if the user did not state an outcome; never invent one")
    occurred_at: Optional[str] = Field(None, description="ISO date/time, or the user's relative phrase e.g. 'yesterday'")
    participants: list[str] = Field(default_factory=list)
    # semantic
    fact_key: Optional[str] = Field(None, description="snake_case subject key e.g. favorite_color, user_name")
    value: Optional[str] = None
    modality: Optional[Literal["asserted", "uncertain", "considering", "decided"]] = None
    subject: Optional[str] = Field(None, description="semantic: who/what the fact is about; 'user' for the user")
    # procedural
    trigger: Optional[str] = Field(None, description="Situation in which the instruction applies; 'always' if global")
    instruction: Optional[str] = None
    scope: Optional[Literal["global", "task"]] = None
    procedural_kind: Optional[Literal["instruction", "skill"]] = Field(
        None, description="instruction = how the assistant should behave; skill = how the USER solves problems")
    skill_name: Optional[str] = Field(None, description="skill: short name, e.g. 'DSA problem solving'")
    evidence_type: Optional[Literal["stated", "demonstrated"]] = Field(
        None, description="skill: stated = the user described their approach; demonstrated = shown in what they did")
    # links
    derived_from_index: Optional[int] = Field(None, description="Index of the episodic record in this list that states this fact")


class ExtractionResult(BaseModel):
    records: list[ExtractedRecord] = Field(default_factory=list)


# --------------------------------------------------------------------------- query plan (R2)
Intent = Literal[
    "fact_lookup", "event_recall", "enumeration", "temporal_compare",
    "procedure", "correction", "smalltalk", "remember_command",
    "general",   # not about the user (e.g. "how do I reverse a list?"): retrieve, but never abstain
    "statement", # the user is TELLING something ("my favourite colour is teal"): never abstain
]
MEMORY_SEEKING = ("fact_lookup", "event_recall", "enumeration", "temporal_compare", "correction")


class QueryPlan(BaseModel):
    query: str
    intent: Intent = "fact_lookup"
    target_types: list[MemType] = Field(default_factory=lambda: [MemType.SEMANTIC, MemType.EPISODIC])
    entities: list[str] = Field(default_factory=list)
    fact_key_hints: list[str] = Field(default_factory=list)
    time_range: Optional[tuple[Optional[str], Optional[str]]] = None
    expects_multiple: bool = False
    wants_history: bool = False
    rewrites: list[str] = Field(default_factory=list)
    subqueries: list[str] = Field(default_factory=list)   # "my name, my job and where I live" → 3 parts
    confidence: float = 0.5
    tier: int = 1


class LLMQueryPlan(BaseModel):
    """Tier-2 plan the LLM fills (subset of QueryPlan)."""

    intent: Intent
    target_types: list[Literal["episodic", "semantic", "procedural"]]
    fact_key_hints: list[str] = Field(default_factory=list)
    expects_multiple: bool = False
    wants_history: bool = False
    rewrites: list[str] = Field(default_factory=list, description="Up to 2 paraphrases that would match stored memories")


class TypeBudget(BaseModel):
    weight: float = 0.0
    k: int = 5
    tokens: int = 300
    threshold: float = 0.3


# --------------------------------------------------------------------------- read-side objects
class Candidate(BaseModel):
    memory_id: str
    type: MemType
    seq_no: int = 0
    content: str
    dense: float = 0.0          # best cosine over content / cue / trigger vectors
    lexical: float = 0.0        # normalised BM25 (0..1)
    exact_key: bool = False
    retriever_rank: int = 0
    rrf: float = 0.0
    relevance: float = 0.0
    status: Status = Status.ACTIVE
    salience: float = 0.5
    confidence: float = 0.5
    observed_at: Optional[str] = None
    details: dict[str, Any] = Field(default_factory=dict)
    vector: Optional[list[float]] = None
    hit_kinds: list[str] = Field(default_factory=list)


class Scored(BaseModel):
    candidate: Candidate
    score: float
    parts: dict[str, float] = Field(default_factory=dict)
    selected: bool = False
    drop_reason: Optional[str] = None


class NotFound(BaseModel):
    type: MemType
    what: str
    best_score: float
    threshold: float


class ContextBundle(BaseModel):
    text: str
    selected: list[dict[str, Any]] = Field(default_factory=list)
    not_found: list[NotFound] = Field(default_factory=list)
    trace_id: Optional[str] = None
    plan: Optional[QueryPlan] = None
    degraded: bool = False
    timings: dict[str, float] = Field(default_factory=dict)   # retrieval stage → ms (L6)


# --------------------------------------------------------------------------- write-side objects
class ReceiptItem(BaseModel):
    memory_id: Optional[str]
    seq_no: Optional[int] = None
    type: MemType
    state: str                  # stored+indexed | stored+pending | stored+failed | reinforced | skipped | forgotten
    content: str
    note: str = ""              # e.g. "supersedes S:12 (teal)", skip reason
    needs_review: bool = False
    gate: Optional[dict[str, Any]] = None   # memory-gate verdict: action, confidence, explanation, factors


class WriteReceipt(BaseModel):
    turn_id: Optional[int] = None
    items: list[ReceiptItem] = Field(default_factory=list)
    explicit: bool = False
    error: Optional[str] = None

    def searchable_all(self) -> bool:
        return all(i.state in ("stored+indexed", "reinforced", "skipped", "forgotten", "working-only")
                   for i in self.items)


class GateDecision(BaseModel):
    action: Literal["store", "skip", "ask"]
    relation: Relation = Relation.NEW
    target_id: Optional[str] = None
    targets: list[str] = Field(default_factory=list)   # all rows affected (e.g. several superseded facts)
    needs_review: bool = False
    reason: str = ""
    confidence: float = 0.5
