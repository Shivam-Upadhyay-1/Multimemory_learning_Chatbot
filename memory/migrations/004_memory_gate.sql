-- 004: Memory Gate (TAS §5.4, Module 01 §14). Two homes the gate needs:
--   * memories.consolidation_candidate — "consider for semantic consolidation" (picked up by the sleep cycle)
--   * wm_branches.notes               — "keep temporarily in working memory" (lives with the active thread only)
ALTER TABLE memories ADD COLUMN consolidation_candidate INTEGER NOT NULL DEFAULT 0;
ALTER TABLE wm_branches ADD COLUMN notes TEXT NOT NULL DEFAULT '[]';
CREATE INDEX IF NOT EXISTS ix_mem_consolidation ON memories(consolidation_candidate, status);
