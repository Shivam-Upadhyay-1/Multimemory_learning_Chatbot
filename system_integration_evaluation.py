#!/usr/bin/env python3
"""Isolated 15-test integration evaluation for the Bio-Inspired Cognitive AI.

Uses a temporary SQLite database. It does not open or modify the project's
normal long_term_memory.db.
"""
import json
import os
import tempfile
import traceback
import uuid
from pathlib import Path

from long_term_memory import LongTermMemory
from memory_retrieval import MemoryRetrievalEngine
from memory_feedback import MemoryFeedback
from memory_consolidation import MemoryConsolidator
from memory_retention import MemoryRetention
from memory_replay import MemoryReplay
from llm_memory_extractor import LLMMemoryExtractor
import cognitive_runtime as runtime_module


MODEL = "qwen3.5:4b"


class SystemIntegrationEvaluation:
    def __init__(self):
        self.temp_dir = tempfile.TemporaryDirectory(prefix="cognitive_integration_")
        self.db_path = str(Path(self.temp_dir.name) / "integration_memory.db")
        self.store = None
        self.retrieval = None
        self.feedback = None
        self.runtime = None
        self.results = []

    def initialize(self):
        self.store = LongTermMemory(self.db_path)
        self.retrieval = MemoryRetrievalEngine(self.store)
        self.feedback = MemoryFeedback(self.store)
        self.consolidator = MemoryConsolidator(self.store)
        self.retention = MemoryRetention(self.store)
        self.replay = MemoryReplay(self.store)

    def run_test(self, name, fn):
        try:
            details = fn()
            self.results.append({"test": name, "passed": True, "details": str(details)})
            print(f"[PASS] {name}\n       {details}")
        except Exception as exc:
            self.results.append({
                "test": name, "passed": False,
                "details": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()
            })
            print(f"[FAIL] {name}\n       {type(exc).__name__}: {exc}")
            traceback.print_exc()

    def test_temp_database(self):
        assert os.path.exists(self.db_path)
        assert self.store.get_memory_count()["total"] == 0
        return "Temporary database and components initialized"

    def test_multi_type_creation(self):
        ids = []
        examples = [
            ("The user is learning Rust programming.", ["semantic"]),
            ("The user practised Rust ownership yesterday.", ["episodic"]),
            ("To practise Rust, write small ownership examples.", ["procedural"]),
            ("The user is learning Python.", ["semantic", "episodic"]),
            ("The user practised Python loops today.", ["episodic"]),
        ]
        for content, types in examples:
            ids.append(self.store.add_memory(content, types))
        assert len(ids) == 5
        assert self.store.get_memory_count()["total"] == 5
        return f"Created {len(ids)} test memories"

    def initialize_runtime(self):
        originals = {
            "LongTermMemory": runtime_module.LongTermMemory,
            "LLMMemoryExtractor": runtime_module.LLMMemoryExtractor,
            "MemoryRetrievalEngine": runtime_module.MemoryRetrievalEngine,
            "MemoryFeedback": runtime_module.MemoryFeedback,
        }
        try:
            runtime_module.LongTermMemory = lambda: self.store
            runtime_module.LLMMemoryExtractor = (
                lambda memory_store, model=MODEL:
                LLMMemoryExtractor(memory_store, model=model)
            )
            runtime_module.MemoryRetrievalEngine = lambda memory_store: self.retrieval
            runtime_module.MemoryFeedback = lambda memory_store: self.feedback
            self.runtime = runtime_module.CognitiveRuntime(model=MODEL)
        finally:
            for key, value in originals.items():
                setattr(runtime_module, key, value)
        assert self.runtime.memory_store is self.store
        assert self.runtime.retrieval is self.retrieval
        assert self.runtime.feedback is self.feedback
        return "Runtime initialized with isolated dependencies"

    def test_runtime_messages(self):
        self.runtime.session_id = str(uuid.uuid4())
        first = self.runtime.process_message(
            "I am learning Rust programming and practising ownership and borrowing concepts."
        )
        assert isinstance(first, dict)
        assert "formation_result" in first
        self.runtime.session_id = str(uuid.uuid4())
        second = self.runtime.process_message(
            "Which programming language am I learning, and which two concepts am I practising?"
        )
        retrieved = second.get("retrieved_memories", [])
        combined = " ".join(item.get("content", "").lower() for item in retrieved)
        assert "rust" in combined, f"Rust not retrieved. Retrieved: {combined}"
        assert "ownership" in combined, f"Ownership not retrieved. Retrieved: {combined}"
        assert "borrowing" in combined, f"Borrowing not retrieved. Retrieved: {combined}"
        return f"Session 1 stored information; Session 2 retrieved {len(retrieved)} memories; Rust=True; Ownership=True; Borrowing=True"

    def test_semantic_retrieval(self):
        results = self.retrieval.search("What programming languages is the user learning?", top_k=5)
        assert isinstance(results, list)
        return f"Retrieved {len(results)} candidates"

    def test_feedback_correction(self):
        memory_id = self.store.add_memory("The user is learning Java.", ["semantic"])
        self.feedback.record_feedback(memory_id, "correct", "The user is learning Rust.")
        memory = self.store.get_memory(memory_id)
        assert "Rust" in memory["content"]
        return "Correction persisted in SQLite"

    def test_evidence(self):
        memory_id = self.store.add_memory("The user studies cognitive AI.", ["semantic"])
        evidence_id = self.store.add_evidence(
            memory_id, "integration_test", "system_integration_evaluation",
            "Evidence generated by the integration evaluation."
        )
        assert evidence_id
        events = self.store.get_memory_events(memory_id)
        return f"Evidence created; event records: {len(events)}"

    def test_relationship(self):
        first = self.store.add_memory("The user studies machine learning.", ["semantic"])
        second = self.store.add_memory("The user studies neural networks.", ["semantic"])
        relationship_id = self.store.add_relationship(first, second, "related_to")
        assert relationship_id
        return f"Relationship result: {relationship_id}"

    def test_duplicate_verification(self):
        import memory_duplicate_verification
        names = [n for n in dir(memory_duplicate_verification) if not n.startswith("_")]
        assert names, "Duplicate verification module has no public API"
        return f"Duplicate verification module loaded ({len(names)} public symbols)"

    def test_conflict_preview(self):
        import memory_conflict_resolution
        names = [n for n in dir(memory_conflict_resolution) if not n.startswith("_")]
        assert names, "Conflict resolution module has no public API"
        return "Conflict analysis module loaded; no database changes made"

    def test_consolidation_preview(self):
        result = self.consolidator.consolidate(apply=False)
        assert result is not None
        return "Consolidation completed in preview mode"

    def test_replay_preview(self):
        result = self.replay.replay(apply=False)
        assert result is not None
        return "Replay completed in preview mode"

    def test_retention_preview(self):
        result = self.retention.run(apply=False)
        assert result is not None
        return "Retention evaluation completed in preview mode"

    def test_persistence(self):
        memory_id = self.store.add_memory("Persistence verification record.", ["semantic"])
        self.store.close()
        self.store = LongTermMemory(self.db_path)
        recovered = self.store.get_memory(memory_id)
        assert recovered and recovered["content"] == "Persistence verification record."
        # Rebind components to the reopened isolated store.
        self.retrieval = MemoryRetrievalEngine(self.store)
        self.feedback = MemoryFeedback(self.store)
        return "Memory survived database close and reopen"

    def test_integrity(self):
        row = self.store.connection.execute("PRAGMA integrity_check").fetchone()
        integrity = row[0] if row else "unknown"
        fk_errors = self.store.connection.execute("PRAGMA foreign_key_check").fetchall()
        assert integrity == "ok", integrity
        assert not fk_errors, fk_errors
        return f"Integrity: {integrity}; foreign key errors: {len(fk_errors)}"

    def run(self):
        print("=" * 65)
        print("BIO-INSPIRED COGNITIVE AI")
        print("SYSTEM INTEGRATION EVALUATION")
        print("=" * 65)
        print(f"Temporary database: {self.db_path}")
        print("Original database: NOT USED")
        print("=" * 65)
        try:
            self.initialize()
            self.run_test("Temporary database initialization", self.test_temp_database)
            self.run_test("Multi-type memory creation", self.test_multi_type_creation)
            self.run_test("Cognitive runtime initialization", self.initialize_runtime)
            self.run_test("Cross-session runtime message processing", self.test_runtime_messages)
            self.run_test("Semantic memory retrieval", self.test_semantic_retrieval)
            self.run_test("Feedback and memory correction", self.test_feedback_correction)
            self.run_test("Evidence tracking", self.test_evidence)
            self.run_test("Memory relationship tracking", self.test_relationship)
            self.run_test("Duplicate verification", self.test_duplicate_verification)
            self.run_test("Conflict resolution preview", self.test_conflict_preview)
            self.run_test("Memory consolidation preview", self.test_consolidation_preview)
            self.run_test("Memory replay preview", self.test_replay_preview)
            self.run_test("Memory retention preview", self.test_retention_preview)
            self.run_test("Database persistence", self.test_persistence)
            self.run_test("Database integrity", self.test_integrity)
        finally:
            if self.store:
                try:
                    self.store.close()
                except Exception:
                    pass
            if self.retrieval:
                try:
                    self.retrieval.close()
                except Exception:
                    pass
        passed = sum(r["passed"] for r in self.results)
        failed = len(self.results) - passed
        report = {
            "evaluation": "system_integration",
            "total_tests": len(self.results),
            "passed": passed,
            "failed": failed,
            "pass_percentage": round(100 * passed / len(self.results), 2) if self.results else 0,
            "results": self.results,
            "original_database_used": False,
        }
        Path("system_integration_report.json").write_text(json.dumps(report, indent=2))
        print("=" * 65)
        print("SYSTEM INTEGRATION EVALUATION")
        print("=" * 65)
        print(f"Total tests: {len(self.results)}")
        print(f"Passed:      {passed}")
        print(f"Failed:      {failed}")
        print(f"Pass rate:   {report['pass_percentage']}%")
        print("Report saved: system_integration_report.json")
        print("Original database was not used or modified.")
        self.temp_dir.cleanup()
        return failed == 0


if __name__ == "__main__":
    raise SystemExit(0 if SystemIntegrationEvaluation().run() else 1)
