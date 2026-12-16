"""Settings loaded from config/settings.yaml, validated with Pydantic, LLM block overridable from env."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Mapping, Optional

import yaml
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent

try:  # .env is optional
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:  # pragma: no cover
    pass


class Paths(BaseModel):
    db: str = "data/rag_memory.db"
    qdrant: str = "data/qdrant"
    logs: str = "data/logs"


class LLMSettings(BaseModel):
    provider: str = "xai"
    base_url: str = "https://api.x.ai/v1"
    model: str = "grok-4-fast-non-reasoning"
    extraction_model: Optional[str] = None
    aux_model: Optional[str] = None           # helper calls (rewrite, tie-break, summaries, sleep); None = model
    reasoning_effort: Optional[str] = None    # gpt-oss only: low | medium | high (None = provider default)
    api_key_env: str = "XAI_API_KEY"
    temperature: float = 0.4
    extraction_temperature: float = 0.0
    timeout_s: float = 60
    max_retries: int = 2
    # key pool / router (memory/llm.py): every key found under api_key_env is used, see discover_api_keys()
    pool_max_wait_s: float = 20.0             # all keys cooling, the first frees up within this → wait for it
    pool_minute_cooldown_s: float = 10.0      # per-minute 429 without a retry time → rest that key this long
    pool_daily_cooldown_s: float = 3600.0     # daily 429 without a retry time → rest that key this long
    # Groq limits per account and model, for "budget left" in the Research view: {model: {per_day, per_minute}}
    token_limits: dict[str, dict[str, int]] = {}

    @property
    def api_key(self) -> Optional[str]:
        keys = self.api_keys
        return keys[0][1] if keys else None

    @property
    def api_keys(self) -> list[tuple[str, str]]:
        """Every configured key as (env-var label, key); see discover_api_keys."""
        return discover_api_keys(self.api_key_env, os.environ)


def discover_api_keys(base: str, env: Mapping[str, str]) -> list[tuple[str, str]]:
    """Keys for the router, in order: BASE, BASE_1 … BASE_N (numeric order, `BASE1` also accepted), then the
    comma-separated BASES list. Empty values and repeated keys are skipped. The label is the env-var name, so
    logs and the dashboard can name a key without ever showing it."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(label: str, value: Optional[str]) -> None:
        v = (value or "").strip().strip('"').strip("'")
        if v and v not in seen:
            seen.add(v)
            out.append((label, v))

    add(base, env.get(base))
    pat = re.compile(re.escape(base) + r"_?(\d+)")
    for _, name in sorted((int(m.group(1)), n) for n in env if (m := pat.fullmatch(n))):
        add(name, env.get(name))
    for i, v in enumerate((env.get(base + "S") or "").split(","), 1):
        add(f"{base}S[{i}]", v)
    return out


class EmbeddingSettings(BaseModel):
    backend: str = "sentence_transformers"
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    query_prefix: str = ""
    doc_prefix: str = ""
    batch_size: int = 32


class VectorSettings(BaseModel):
    backend: str = "qdrant"


class WriteSettings(BaseModel):
    min_store_confidence: float = 0.35
    related_band: float = 0.70
    same_trigger_band: float = 0.85
    same_instruction_band: float = 0.88
    fact_key_match_band: float = 0.86
    async_extraction: bool = True


class AttentionWeights(BaseModel):
    relevance: float = 1.0
    type_prior: float = 0.25
    recency: float = 0.10
    salience: float = 0.10
    confidence: float = 0.10
    redundancy: float = 0.35
    mmr_dup_threshold: float = 0.92
    focus_top: float = 0.80        # single-subject question with a hit this strong …
    focus_margin: float = 0.35     # … drops facts/events that are this much weaker (off-topic noise)


class ReadSettings(BaseModel):
    working_turns: int = 6
    token_budget: int = 1500
    tier2_enabled: bool = True
    tier2_confidence: float = 0.5
    key_clash_exempt_dense: float = 0.85    # stored wording this close to the question overrides a key-name clash
    disabled_types: list[str] = []          # ablation: memory types never retrieved (e.g. ["episodic"])
    thresholds: dict[str, float] = {
        "semantic": 0.38, "episodic": 0.30, "procedural": 0.45, "enumeration": 0.18,
    }
    k: dict[str, int] = {
        "semantic": 8, "episodic": 5, "episodic_enumeration": 20, "procedural": 3,
    }
    attention: AttentionWeights = AttentionWeights()


class RetentionSettings(BaseModel):
    """Hybrid adaptive retention (Module 02 §7). Rule-based baseline; a learned utility model plugs in later."""
    stability_days: dict[str, float] = {"episodic": 7.0, "semantic": 30.0, "procedural": 60.0}
    temporary_stability_days: float = 1.0
    stability_growth: float = 1.5           # each reinforcement multiplies stability (slower decay)
    access_stability_growth: float = 1.15   # being retrieved and used also slows decay a little
    weights: dict[str, float] = {"strength": 0.35, "importance": 0.30, "usefulness": 0.15,
                                 "repetition": 0.10, "confidence": 0.10}
    archive_threshold: float = 0.25         # rule score below this → archive (never delete)
    protect_importance: float = 0.7         # at or above → never archived by decay
    min_age_days: float = 1.0               # never archive anything younger than this
    decay_event_delta: float = 0.2          # log a 'decayed' event when strength drops this much

    def stability_for(self, mtype: str, durability: str) -> float:
        return self.temporary_stability_days if durability == "temporary" else self.stability_days.get(mtype, 7.0)


class RankerSettings(BaseModel):
    """Learned retrieval ranker (Module 02 §11.3): residual on the rule scorer, switched on only if it wins."""
    enabled: bool = True
    min_traces: int = 30                    # labelled traces (with an answer) before training is attempted
    val_fraction: float = 0.2               # most recent traces held out to choose α / decide activation
    min_gain: float = 0.02                  # held-out selection-F1 gain needed to switch the model on
    alphas: list[float] = [0.05, 0.1, 0.2, 0.3]
    hidden: int = 16
    lr: float = 0.01
    epochs: int = 300
    path: str = "data/models/ranker.pt"


class RetentionLearningSettings(BaseModel):
    """Learned retention utility: P(memory used within horizon), residual on the rule score, switched on only if it wins."""
    enabled: bool = True
    horizon_days: float = 7.0               # "will it be needed within a week?"
    snapshot_days: float = 1.0              # history replayed on a daily grid
    val_fraction: float = 0.3               # latest snapshots held out
    min_examples: int = 200
    min_positives: int = 20
    min_gain: float = 0.02                  # held-out AUC gain over the rule score
    gammas: list[float] = [0.1, 0.2, 0.3, 0.5]
    bootstrap: int = 200                    # held-out memories resampled: 95% lower bound of the gain must be > 0
    l2: float = 0.01
    lr: float = 0.5
    iters: int = 400
    path: str = "data/models/retention"


class RepresentationSettings(BaseModel):
    """Representation learning: low-rank query adapter over the frozen embedder, switched on only if it wins."""
    enabled: bool = True
    rank: int = 32                          # U, V ∈ R^{d×r}: 2·384·32 ≈ 25k parameters
    temperature: float = 0.05               # InfoNCE over the whole memory bank
    reg: float = 0.05                       # pull toward the identity (base embedding)
    lr: float = 0.01
    epochs: int = 200
    min_memories: int = 10
    min_pairs: int = 40                     # training pairs (cues + cited + fast) needed
    min_val_pairs: int = 10                 # pairs of held-out memories needed to judge it
    val_fraction: float = 0.2               # memories held out (by id hash)
    min_gain: float = 0.02                  # held-out MRR gain needed to switch on
    betas: list[float] = [0.25, 0.5, 1.0]   # mix of adapter vs base similarity, chosen on held-out memories
    max_delta: float = 0.15                 # cap on the relevance change per candidate
    bootstrap: int = 200                    # held-out memories resampled: 95% lower bound of the gain must be > 0
    max_bank: int = 3000
    max_pairs: int = 5000
    path: str = "data/models/representation"


class FastWeightSettings(BaseModel):
    """Fast-weight learning (TAS §6.2): association matrix over embeddings, learned online."""
    enabled: bool = True
    rule: str = "delta"                     # delta (Widrow-Hoff / fast weight programmers) | hebbian (ablation)
    lr: float = 0.7                         # η for a useful memory (cited in an answer / thumbs up)
    neg_lr: float = 0.7                     # η for a memory marked wrong / irrelevant (reversal)
    neg_target: float = 0.3                 # reversal pushes the association to −0.3 (suppress), not just 0
    feedback_strength: float = 1.5          # explicit feedback counts more than a citation
    decay: float = 0.995                    # λ per update: unused associations fade
    sleep_decay: float = 0.7                # after consolidation the fast trace fades
    max_norm: float = 5.0                   # update-magnitude control
    noise_floor: float = 0.25               # ‖W q‖ below this = unrelated question (MiniLM: unrelated ≤ 0.25)
    conf_ref: float = 0.55                  # ‖W q‖ at which fast weights are fully confident (MiniLM paraphrases 0.47-0.83)
    alpha: float = 0.5                      # retrieval: relevance += alpha · max(0, association − min_assoc)
    min_assoc: float = 0.10
    router_beta: float = 0.30               # routing: type weight ×(1 + beta · affinity)
    gate_familiarity: float = 0.5           # gate: novelty ×(1 − this · familiarity)
    probe_size: int = 50                    # recent associations kept for interference monitoring
    save_every: int = 1
    path: str = "data/models/fast_weights.pt"


class ConsolidationSettings(BaseModel):
    """Sleep / consolidation cycle (TAS §7, Module 02 §9): replay → cluster → dedupe → conflicts → reinforce →
    episodes → facts / skills → decay → retrain learned models."""
    enabled: bool = True
    auto: bool = True                       # run by itself when the user is idle
    generalise: bool = True                 # episodes → facts / skills (clustering, LLM proposal, skill proficiency);
                                            # false = the "without consolidation" ablation: replay, dedupe, conflicts,
                                            # reinforcement, retention and learner training still run
    idle_minutes: float = 10.0
    min_interval_hours: float = 6.0
    min_new_memories: int = 3               # nothing new → no sleep
    check_seconds: float = 60.0
    replay_budget: int = 60                 # memories revisited per cycle
    replay_weights: dict[str, float] = {"importance": 0.30, "novelty": 0.20, "recency": 0.15,
                                        "contradiction": 0.20, "underrepresented": 0.10, "candidate": 0.05}
    replay_importance: float = 0.7          # replayed memories this important are strengthened
    replay_stability_growth: float = 1.2
    cluster_sim: float = 0.55               # episodes this similar form a cluster (pattern)
    min_support: int = 3                    # experiences needed before a generalisation is proposed
    min_contexts: int = 2                   # ... from at least this many different sessions or days (independence)
    max_proposals: int = 5                  # LLM calls per cycle
    min_proposal_confidence: float = 0.6
    semantic_dup_sim: float = 0.92          # two active facts this similar with the same value = duplicate


class GraphSettings(BaseModel):
    """Memory Relationship System (Module 02 §10) and its retrieval signals."""
    enabled: bool = True
    entity_boost: float = 0.10              # relevance bonus when a memory mentions an entity from the query
    expand_margin: float = 0.10             # seeds must clear their type threshold by this much
    expand_factor: float = 0.75             # expanded relevance = seed relevance × edge strength × this
    max_seeds: int = 3
    max_expansions: int = 3
    max_entity_links: int = 5               # SHARES_ENTITY edges created per new memory
    max_entity_fanout: int = 25             # entities mentioned by more memories than this are too generic to link


class ClassifierSettings(BaseModel):
    """Hybrid multi-label memory classifier (Module 02 §5)."""
    enabled: bool = True
    prefilter: bool = True                  # skip the LLM extraction call when nothing looks memorable …
    prefilter_scope: str = "questions"      # … only for questions ("questions", measured safe) or for any message ("all")
    prefilter_threshold: float = 0.15
    label_threshold: float = 0.5
    rule_weight: float = 0.4                # weight of a firing rule vs the neural model
    strong_rule: float = 0.6                # a rule at least this strong sets the label even if the model disagrees
    hidden: int = 64
    lr: float = 0.01
    epochs: int = 300
    retrain_every: int = 50                 # retrain after this many new silver examples (0 = never automatically)
    use_teacher_data: bool = True           # train on LLM-written labelled examples (memory/classify/teacher_data.jsonl)
    model_path: str = "data/models/memory_classifier.pt"


class GateSettings(BaseModel):
    """Memory Gate (TAS §5.4): 5 decisions with a confidence and an explanation."""
    store_threshold: float = 0.45           # score ≥ this → long-term memory
    discard_threshold: float = 0.25         # score < this → do not retain; in between → working memory only
    temporary_protect_importance: float = 0.7   # temporary info this important is still stored
    repetition_sim: float = 0.60            # earlier user message this similar counts as a repetition
    repetition_window: int = 30             # how many earlier user messages to check
    consolidation_repetitions: int = 2      # event mentioned this often before → candidate for consolidation
    weights: dict[str, float] = {"importance": 0.30, "relevance": 0.10, "novelty": 0.15, "repetition": 0.10,
                                 "confidence": 0.15, "temporal": 0.10, "usefulness": 0.10}


class WorkingMemorySettings(BaseModel):
    """Working Memory (Module 01): active branch, inactive containers, checkpoints, hybrid branch retrieval."""
    enabled: bool = True
    recent_turns: int = 6                   # raw turns of the active branch kept verbatim in context
    session_tail_turns: int = 2             # last turns of the session, always kept (resolves "that", "it")
    related_threshold: float = 0.30         # message ↔ active branch similarity to continue it
    reactivate_threshold: float = 0.42      # hybrid score to resume an older branch instead of starting a new one
    multi_assoc_threshold: float = 0.45     # extra (non-primary) branch associations
    container_related_threshold: float = 0.35
    container_capacity_tokens: int = 4000   # inactive container is frozen + summarised when full
    segment_tokens: int = 800               # un-checkpointed branch text before a segment checkpoint is made
    top_containers: int = 3
    summary_sufficient_threshold: float = 0.35   # below → fetch original messages instead of the summary
    max_original_turns: int = 4
    context_tokens: int = 700               # budget for the WORKING MEMORY block
    llm_tiebreak: bool = True               # ask the LLM only when leaving the thread without strong evidence
    tiebreak_margin: float = 0.10           # a resume this far above the bar is "clear" (no LLM call)
    weights: dict[str, float] = {"semantic": 0.55, "keyword": 0.15, "entity": 0.15,
                                 "temporal": 0.05, "branch": 0.10}


class Settings(BaseModel):
    backend: str = "rag"
    paths: Paths = Paths()
    llm: LLMSettings = LLMSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    vector: VectorSettings = VectorSettings()
    write: WriteSettings = WriteSettings()
    read: ReadSettings = ReadSettings()
    retention: RetentionSettings = RetentionSettings()
    working: WorkingMemorySettings = WorkingMemorySettings()
    gate: GateSettings = GateSettings()
    classifier: ClassifierSettings = ClassifierSettings()
    graph: GraphSettings = GraphSettings()
    consolidation: ConsolidationSettings = ConsolidationSettings()
    fast_weights: FastWeightSettings = FastWeightSettings()
    ranker: RankerSettings = RankerSettings()
    representation: RepresentationSettings = RepresentationSettings()
    retention_learning: RetentionLearningSettings = RetentionLearningSettings()

    def resolve(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else PROJECT_ROOT / p


_ENV_OVERRIDES = {
    "LLM_PROVIDER": "provider",
    "LLM_BASE_URL": "base_url",
    "LLM_MODEL": "model",
    "LLM_EXTRACTION_MODEL": "extraction_model",
    "LLM_AUX_MODEL": "aux_model",
    "LLM_API_KEY_ENV": "api_key_env",
}

PROVIDER_PRESETS = {
    "xai": {"base_url": "https://api.x.ai/v1", "api_key_env": "XAI_API_KEY"},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "api_key_env": "GROQ_API_KEY"},
}


def load_settings(path: Optional[str | Path] = None) -> Settings:
    path = Path(path) if path else PROJECT_ROOT / "config" / "settings.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    s = Settings.model_validate(data or {})
    env_provider = os.getenv("LLM_PROVIDER")
    if env_provider and env_provider in PROVIDER_PRESETS:
        for k, v in PROVIDER_PRESETS[env_provider].items():
            setattr(s.llm, k, v)
    for env, field in _ENV_OVERRIDES.items():
        if os.getenv(env):
            setattr(s.llm, field, os.getenv(env))
    if os.getenv("MEMORY_BACKEND"):
        s.backend = os.environ["MEMORY_BACKEND"]
    if os.getenv("MEMORY_DATA_DIR"):           # a separate store (demo / test instance); the default store is untouched
        rebase_data_dir(s, Path(os.environ["MEMORY_DATA_DIR"]).resolve())
    return s


def rebase_data_dir(s: Settings, root: Path) -> Settings:
    """Every per-store path (database, vectors, logs, all learned models) under `root`, in place. The trained
    classifier is copied in as a starting point; only the copy is retrained."""
    s.paths.db, s.paths.qdrant, s.paths.logs = str(root / "rag_memory.db"), str(root / "qdrant"), str(root / "logs")
    for block, attr in ((s.fast_weights, "path"), (s.ranker, "path"), (s.representation, "path"),
                        (s.retention_learning, "path")):
        setattr(block, attr, str(root / "models" / Path(getattr(block, attr)).name))
    src = s.resolve(s.classifier.model_path)
    (root / "models").mkdir(parents=True, exist_ok=True)
    for f in src.parent.glob(f"{src.stem}*"):
        if not (root / "models" / f.name).exists():
            (root / "models" / f.name).write_bytes(f.read_bytes())
    s.classifier.model_path = str(root / "models" / src.name)
    return s


USER_ID = re.compile(r"^[a-z0-9_-]{1,32}$")
DEFAULT_USER = "default"


def settings_for_user(base: Settings, user_id: str) -> Settings:
    """Settings for one user's isolated store (improvement plan L5, option B): a copy of `base` with every path under
    <base store folder>/users/<user_id>/ — own database, vector index and learned models. The default user keeps
    the base store unchanged. `user_id` must match ^[a-z0-9_-]{1,32}$ so it can never leave that folder."""
    if not USER_ID.fullmatch(user_id or ""):
        raise ValueError("user id must be 1–32 characters: lowercase letters, digits, '-' or '_'")
    s = base.model_copy(deep=True)
    if user_id == DEFAULT_USER:
        return s
    return rebase_data_dir(s, base.resolve(base.paths.db).parent / "users" / user_id)
