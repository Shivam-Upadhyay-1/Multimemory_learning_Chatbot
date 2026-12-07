
import inspect
import json
import tempfile
from pathlib import Path

from long_term_memory import LongTermMemory
from memory_retrieval import MemoryRetrievalEngine
from memory_consolidation import MemoryConsolidator
from memory_retention import MemoryRetention
from memory_feedback import MemoryFeedback
from memory_replay import MemoryReplay


MODEL = "qwen3.5:4b"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"


def create_isolated_store(database_path):
    """Create LongTermMemory using its supported database-path argument."""
    signature = inspect.signature(LongTermMemory)
    parameters = signature.parameters

    path_names = (
        "db_path",
        "database_path",
        "db_file",
        "database_file",
        "db_name",
        "path",
    )

    for name in path_names:
        if name in parameters:
            return LongTermMemory(**{name: str(database_path)})

    raise RuntimeError(
        "Could not identify the database-path argument in "
        "LongTermMemory.__init__. Check its constructor before running."
    )


def print_result(name, passed, details=""):
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}")
    if details:
        print(f"       {details}")


def run_evaluation():
    print("\n" + "=" * 65)
    print("CONTINUAL LEARNING EVALUATION")
    print("=" * 65)

    with tempfile.TemporaryDirectory(prefix="cognitive_test_") as temp:
        temp = Path(temp)

        database_path = temp / "test_memory.db"
        embedding_path = temp / "test_embeddings.db"

        store = None
        retrieval = None

        results = {}

        try:
            # --------------------------------------------------
            # 1. INITIALIZE ISOLATED MEMORY SYSTEM
            # --------------------------------------------------

            store = create_isolated_store(database_path)

            retrieval = MemoryRetrievalEngine(
                memory_store=store,
                embedding_model="nomic-embed-text",
                index_database=str(embedding_path),
                llm_model=MODEL,
                ollama_url=OLLAMA_BASE_URL,
            )

            print("\n1. MEMORY SYSTEM INITIALIZATION")

            results["initialization"] = (
                database_path.exists()
            )

            print_result(
                "Temporary memory database initialized",
                results["initialization"],
            )

            # --------------------------------------------------
            # 2. LEARNING NEW INFORMATION
            # --------------------------------------------------

            print("\n2. NEW EXPERIENCE LEARNING")

            fact_id = store.add_memory(
                content="The user is learning machine learning with Python.",
                memory_types=["semantic"],
                metadata={"test_record": True},
            )

            retrieved = retrieval.search(
                "What is the user learning?",
                top_k=5,
            )

            learning_success = any(
                item["memory_id"] == fact_id
                for item in retrieved
            )

            results["new_learning"] = learning_success

            print_result(
                "New fact stored and retrieved",
                learning_success,
                f"Memory ID: {fact_id}",
            )

            # --------------------------------------------------
            # 3. LEARNING FROM MULTIPLE EXPERIENCES
            # --------------------------------------------------

            print("\n3. EPISODIC EXPERIENCE STORAGE")

            episode_1 = store.add_memory(
                content="The user watered tomato plants on Monday.",
                memory_types=["episodic"],
                metadata={"test_record": True},
            )

            episode_2 = store.add_memory(
                content="The user watered tomato plants on Wednesday.",
                memory_types=["episodic"],
                metadata={"test_record": True},
            )

            episode_3 = store.add_memory(
                content="The user watered tomato plants on Friday.",
                memory_types=["episodic"],
                metadata={"test_record": True},
            )

            episodes = [
                episode_1,
                episode_2,
                episode_3,
            ]

            episode_success = all(
                store.get_memory(memory_id) is not None
                for memory_id in episodes
            )

            results["episodic_learning"] = episode_success

            print_result(
                "Three episodic experiences stored",
                episode_success,
            )

            # --------------------------------------------------
            # 4. MEMORY CORRECTION
            # --------------------------------------------------

            print("\n4. MEMORY CORRECTION")

            store.update_memory(
                fact_id,
                content="The user is learning machine learning with Python and scikit-learn.",
            )

            updated_memory = store.get_memory(fact_id)

            correction_success = (
                updated_memory is not None
                and "scikit-learn" in updated_memory["content"]
            )

            results["memory_correction"] = correction_success

            print_result(
                "Existing memory successfully corrected",
                correction_success,
            )

            # --------------------------------------------------
            # 5. DUPLICATE DETECTION
            # --------------------------------------------------

            print("\n5. DUPLICATE DETECTION")

            duplicate_id = store.add_memory(
                content="The user is learning machine learning with Python and scikit-learn.",
                memory_types=["semantic"],
                metadata={"test_record": True},
            )

            consolidator = MemoryConsolidator(
                memory_store=store,
                model=MODEL,
                ollama_url=OLLAMA_CHAT_URL,
            )

            duplicate_preview = consolidator.consolidate(
                apply=False
            )

            print_result(
                "Duplicate detection preview executed",
                duplicate_preview is not None,
                "No changes applied to the database.",
            )

            results["duplicate_detection"] = (
                duplicate_preview is not None
            )

            # --------------------------------------------------
            # 6. EVIDENCE LINKING
            # --------------------------------------------------

            print("\n6. EVIDENCE AND PROVENANCE")

            store.add_evidence(
                memory_id=fact_id,
                source_type="evaluation",
                source_reference="continual_learning_test",
                evidence_content="Test evidence supporting the corrected memory.",
            )

            evidence = store.connection.execute(
                """
                SELECT COUNT(*)
                FROM memory_evidence
                WHERE memory_id = ?
                """,
                (fact_id,),
            ).fetchone()[0]

            evidence_success = evidence >= 1

            results["evidence_tracking"] = evidence_success

            print_result(
                "Evidence successfully linked to memory",
                evidence_success,
                f"Evidence records: {evidence}",
            )

            # --------------------------------------------------
            # 7. EPISODIC-TO-SEMANTIC REPLAY
            # --------------------------------------------------

            print("\n7. MEMORY CONSOLIDATION AND REPLAY")

            replay_engine = MemoryReplay(
                memory_store=store,
                model=MODEL,
                ollama_url=OLLAMA_CHAT_URL,
            )

            replay_result = replay_engine.replay(
                apply=False
            )

            results["replay_preview"] = (
                replay_result is not None
            )

            print_result(
                "Replay process executed",
                results["replay_preview"],
                "Preview only; no generated memories were saved.",
            )

            # --------------------------------------------------
            # 8. RETENTION EVALUATION
            # --------------------------------------------------

            print("\n8. MEMORY RETENTION")

            retention_engine = MemoryRetention(store)

            retention_result = retention_engine.run(
                apply=False
            )

            results["retention_evaluation"] = (
                retention_result is not None
            )

            print_result(
                "Retention evaluation executed",
                results["retention_evaluation"],
                "Preview only; no memories were archived or expired.",
            )

            # --------------------------------------------------
            # 9. FORGETTING
            # --------------------------------------------------

            print("\n9. SELECTIVE FORGETTING")

            feedback_engine = MemoryFeedback(store)

            feedback_engine.record_feedback(
                memory_id=duplicate_id,
                feedback_type="forget",
                feedback_content="Temporary evaluation memory.",
            )

            forgotten_memory = store.get_memory(duplicate_id)

            forgetting_success = (
                forgotten_memory is not None
                and forgotten_memory["status"] == "archived"
            )

            results["selective_forgetting"] = forgetting_success

            print_result(
                "Forget instruction archived the memory",
                forgetting_success,
            )

            # --------------------------------------------------
            # 10. FINAL RESULTS
            # --------------------------------------------------

            print("\n" + "=" * 65)
            print("FINAL CONTINUAL LEARNING RESULTS")
            print("=" * 65)

            passed = sum(results.values())
            total = len(results)

            summary = {
                "total_tests": total,
                "passed": passed,
                "failed": total - passed,
                "success_rate": round(
                    passed / total * 100, 2
                ),
                "results": results,
            }

            print(json.dumps(summary, indent=4))

            output_path = Path(
                "continual_learning_evaluation_results.json"
            )

            with open(output_path, "w") as file:
                json.dump(summary, file, indent=4)

            print(f"\nResults saved to: {output_path}")

        finally:
            if retrieval is not None:
                retrieval.close()

            if store is not None:
                store.close()

    print("\nTemporary test database removed.")
    print("Your original memory database was not modified.")


if __name__ == "__main__":
    run_evaluation()
