-- 007: fast-learning states (TAS §9 table fast_learning_states): snapshots of the fast-weight module so its
-- evolution (norm, number of updates, interference) is traceable and the dashboard can plot it.
CREATE TABLE IF NOT EXISTS fast_learning_states (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            TEXT NOT NULL,
    reason        TEXT NOT NULL,          -- update | sleep | reset | load
    n_updates     INTEGER NOT NULL,
    w_norm        REAL NOT NULL,
    r_norm        REAL NOT NULL,
    interference  REAL,                   -- recall@1 on recent associations (1.0 = nothing forgotten)
    path          TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);
