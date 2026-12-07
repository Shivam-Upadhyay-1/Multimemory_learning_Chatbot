
import inspect
import json
import tempfile
from pathlib import Path

from long_term_memory import LongTermMemory
from memory_retrieval import MemoryRetrievalEngine
from memory_replay import MemoryReplay


MODEL = "qwen3.5:4b"
OLLAMA_BASE_URL = "http://localhost:11434"


def create_isolated_store(database_path):
    signature = inspect.signature(LongTermMemory)
    parameters = signature.parameters

    possible_names = (
        "db_path",
        "database_path",
        "db_file",
        "database_file",
        "db_name",
        "path",
    )

    for name in possible_names:
        if name in parameters:
            return LongTermMemory(
                **{name: str(database_path)}
            )

    raise RuntimeError(
        "Could not identify the database path argument "
        "in LongTermMemory.__init__."
    )


def check(name, passed, details=""):
    print(f"[{'PASS' if passed else 'FAIL'}] {name}")

    if details:
        print(f"       {details}")

    return bool(passed)


def run_evaluation():

    print("\n" + "=" * 65)
    print("MEMORY INTERFERENCE EVALUATION")
    print("=" * 65)

    results = {}
    store = None
    retrieval = None

    with tempfile.TemporaryDirectory(
        prefix="memory_interference_"
    ) as temp_directory:

        temp_directory = Path(temp_directory)

        database_path = temp_directory / "interference.db"
        embedding_path = temp_directory / "embeddings.db"

        try:

            # ------------------------------------------------
            # 1. INITIALIZATION
            # ------------------------------------------------

            print("\n1. INITIALIZATION")

            store = create_isolated_store(database_path)

            retrieval = MemoryRetrievalEngine(
                memory_store=store,
                embedding_model="nomic-embed-text",
                index_database=str(embedding_path),
                llm_model=MODEL,
                ollama_url=OLLAMA_BASE_URL,
            )

            results["initialization"] = check(
                "Isolated memory system initialized",
                store is not None and retrieval is not None,
            )

            # ------------------------------------------------
            # 2. CONTRADICTORY INFORMATION
            # ------------------------------------------------

            print("\n2. CONTRADICTORY INFORMATION")

            memory_a = store.add_memory(
                content="The user prefers Visual Studio Code as their code editor.",
                memory_types=["semantic"],
                metadata={"test_record": True},
            )

            memory_b = store.add_memory(
                content="The user prefers Vim as their code editor.",
                memory_types=["semantic"],
                metadata={"test_record": True},
            )

            record_a = store.get_memory(memory_a)
            record_b = store.get_memory(memory_b)

            contradiction_preserved = (
                record_a is not None
                and record_b is not None
                and record_a["content"] != record_b["content"]
                and memory_a != memory_b
            )

            results["contradictory_memory_preservation"] = check(
                "Conflicting claims remain separately identifiable",
                contradiction_preserved,
                "This tests preservation, not automatic conflict resolution.",
            )

            # ------------------------------------------------
            # 3. EVIDENCE PRESERVATION
            # ------------------------------------------------

            print("\n3. EVIDENCE PRESERVATION")

            store.add_evidence(
                memory_id=memory_a,
                source_type="evaluation",
                source_reference="interference_test_1",
                evidence_content="Initial claim: prefers Visual Studio Code.",
            )

            store.add_evidence(
                memory_id=memory_b,
                source_type="evaluation",
                source_reference="interference_test_2",
                evidence_content="Conflicting claim: prefers Vim.",
            )

            evidence_count = store.connection.execute(
                """
                SELECT COUNT(*)
                FROM memory_evidence
                WHERE memory_id IN (?, ?)
                """,
                (memory_a, memory_b),
            ).fetchone()[0]

            results["conflict_evidence"] = check(
                "Evidence retained for both conflicting claims",
                evidence_count == 2,
                f"Evidence records: {evidence_count}",
            )

            # ------------------------------------------------
            # 4. OUTDATED MEMORY UPDATE
            # ------------------------------------------------

            print("\n4. OUTDATED MEMORY UPDATE")

            outdated_id = store.add_memory(
                content="The user is currently learning Java.",
                memory_types=["semantic"],
                metadata={"test_record": True},
            )

            store.add_evidence(
                memory_id=outdated_id,
                source_type="evaluation",
                source_reference="old_learning_information",
                evidence_content="Earlier information: learning Java.",
            )

            store.update_memory(
                outdated_id,
                content="The user is currently learning Python.",
            )

            updated = store.get_memory(outdated_id)

            update_success = (
                updated is not None
                and "Python" in updated["content"]
                and "Java" not in updated["content"]
            )

            results["outdated_memory_update"] = check(
                "Outdated memory successfully updated",
                update_success,
            )

            # ------------------------------------------------
            # 5. PROVENANCE AFTER UPDATE
            # ------------------------------------------------

            print("\n5. PROVENANCE AFTER UPDATE")

            preserved_evidence = store.connection.execute(
                """
                SELECT COUNT(*)
                FROM memory_evidence
                WHERE memory_id = ?
                """,
                (outdated_id,),
            ).fetchone()[0]

            results["provenance_after_update"] = check(
                "Original evidence remains after memory update",
                preserved_evidence == 1,
                f"Evidence records: {preserved_evidence}",
            )

            # ------------------------------------------------
            # 6. UNRELATED RETRIEVAL INTERFERENCE
            # ------------------------------------------------

            print("\n6. UNRELATED RETRIEVAL INTERFERENCE")

            unrelated_results = retrieval.search(
                "Explain the process of photosynthesis.",
                top_k=10,
            )

            test_ids = {
                memory_a,
                memory_b,
                outdated_id,
            }

            unrelated_test_matches = [
                item
                for item in unrelated_results
                if item["memory_id"] in test_ids
            ]

            results["unrelated_retrieval"] = check(
                "Unrelated query does not retrieve test memories",
                len(unrelated_test_matches) == 0,
                f"Unrelated test memories retrieved: "
                f"{len(unrelated_test_matches)}",
            )

            # ------------------------------------------------
            
            # ------------------------------------------------
            # 7. SINGLE-EXPERIENCE GENERALIZATION GUARD
            # ------------------------------------------------

            print("\n7. SINGLE-EXPERIENCE GENERALIZATION")

            import inspect

            replay_engine = MemoryReplay(
                memory_store=store,
                model=MODEL,
                ollama_url="http://localhost:11434/api/chat",
            )

            single_episode = store.add_memory(
                content="The user watered a tomato plant on Monday.",
                memory_types=["episodic"],
                metadata={"test_record": True},
            )

            episode_data = store.get_memory(single_episode)

            print("\nDiagnostic information:")
            print("Episode exists:", episode_data is not None)
            print("Episode data:", episode_data)

            print("\nReplay method source:")
            print(inspect.getsource(
                replay_engine.generate_knowledge_candidates
            ))

            candidates = replay_engine.generate_knowledge_candidates(
                [episode_data]
            )

            print("\nActual replay output:")
            print("Output type:", type(candidates).__name__)
            print("Output value:", repr(candidates))

            no_unsupported_generalization = (
                candidates is None
                or (
                    isinstance(candidates, (list, tuple, set))
                    and len(candidates) == 0
                )
                or (
                    isinstance(candidates, dict)
                    and len(candidates.get("candidates", [])) == 0
                )
            )

            results["single_experience_guard"] = check(
                "Single episode does not generate generalized knowledge",
                no_unsupported_generalization,
            )


            # ------------------------------------------------
            # 8. FINAL RESULTS
            # ------------------------------------------------

            print("\n" + "=" * 65)
            print("FINAL MEMORY INTERFERENCE RESULTS")
            print("=" * 65)

            passed = sum(results.values())
            total = len(results)

            summary = {
                "total_tests": total,
                "passed": passed,
                "failed": total - passed,
                "success_rate": round(
                    (passed / total) * 100, 2
                ),
                "results": results,
                "limitations": [
                    "Automatic contradiction resolution is not tested.",
                    "Conflicting claims are preserved separately.",
                    "Retrieval isolation is evaluated only on this test set.",
                ],
            }

            print(json.dumps(summary, indent=4))

            output_file = Path(
                "memory_interference_evaluation_results.json"
            )

            with open(output_file, "w") as file:
                json.dump(summary, file, indent=4)

            print(f"\nResults saved to: {output_file}")

        finally:

            if retrieval is not None:
                retrieval.close()

            if store is not None:
                store.close()

    print("\nTemporary database removed.")
    print("Original project database remains untouched.")


if __name__ == "__main__":
    run_evaluation()
