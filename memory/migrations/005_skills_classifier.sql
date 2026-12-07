-- 005: procedural memory, second kind — the USER'S problem-solving style / skills (Module 02 TABLE 4:
-- skill_name, procedure, evidence_count, proficiency_estimate, last_practiced) next to assistant instructions;
-- plus training examples for the hybrid multi-label memory classifier (Module 02 §5).

ALTER TABLE procedural_details ADD COLUMN kind TEXT NOT NULL DEFAULT 'instruction';   -- instruction | skill
ALTER TABLE procedural_details ADD COLUMN skill_name TEXT;
ALTER TABLE procedural_details ADD COLUMN evidence_type TEXT;          -- stated | demonstrated | instruction
ALTER TABLE procedural_details ADD COLUMN evidence_count INTEGER NOT NULL DEFAULT 1;
ALTER TABLE procedural_details ADD COLUMN proficiency_estimate REAL;
ALTER TABLE procedural_details ADD COLUMN last_practiced TEXT;

CREATE TABLE IF NOT EXISTS classifier_examples (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    text        TEXT NOT NULL,
    labels      TEXT NOT NULL,        -- JSON list, subset of ["episodic","semantic","procedural"] (empty = nothing to keep)
    source      TEXT NOT NULL,        -- seed | extraction (silver, from the LLM) | feedback (gold, from the user)
    turn_id     INTEGER,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_clf_source ON classifier_examples(source);
