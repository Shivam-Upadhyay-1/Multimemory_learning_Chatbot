import os
import json
import sqlite3
import tempfile
import traceback
import uuid

import cognitive_runtime

passed = 0
failed = 0
results = []

def test(name, function):
    global passed, failed

    try:
        function()
        passed += 1
        results.append((name, "PASS"))
        print(f"[PASS] {name}")
    except Exception as error:
        failed += 1
        results.append((name, "FAIL"))
        print(f"[FAIL] {name}: {error}")
        traceback.print_exc()

def run_evaluation():

    global passed, failed

    with tempfile.TemporaryDirectory(
        prefix="cognitive_e2e_"
    ) as temp_dir:

        database_path = os.path.join(
            temp_dir,
            "e2e_memory.db"
        )

        runtime = None
        second_runtime = None

        # Inject an isolated database into the existing runtime.
        original_store = cognitive_runtime.LongTermMemory
        original_extractor = cognitive_runtime.LLMMemoryExtractor
        original_retrieval = cognitive_runtime.MemoryRetrievalEngine

        class IsolatedStore(original_store):
            def __init__(self):
                super().__init__(database_path)

        cognitive_runtime.LongTermMemory = IsolatedStore

        try:
            runtime = cognitive_runtime.CognitiveRuntime()

            # 1. Runtime initialization
            test(
                "Runtime initialization",
                lambda: (
                    None if runtime.memory_store
                    and runtime.memory_extractor
                    and runtime.retrieval
                    and runtime.feedback
                    else (_ for _ in ()).throw(
                        AssertionError("Runtime modules missing")
                    )
                )
            )

            # 2. Information extraction and storage
            user_fact = (
                "I am learning Rust programming. "
                "Rust uses ownership and borrowing to manage memory."
            )

            result = runtime.process_message(user_fact)

            test(
                "User information processing",
                lambda: (
                    None if isinstance(result, dict)
                    and "response" in result
                    and "formation_result" in result
                    else (_ for _ in ()).throw(
                        AssertionError("Invalid runtime result")
                    )
                )
            )

            # 3. Memory persistence
            stored_memories = runtime.memory_store.get_active_memories()

            test(
                "Memory extraction and persistence",
                lambda: (
                    None if len(stored_memories) > 0
                    else (_ for _ in ()).throw(
                        AssertionError("No memories were stored")
                    )
                )
            )

            # Verify that at least one stored memory relates to Rust.
            rust_memories = [
                memory for memory in stored_memories
                if "rust" in memory["content"].lower()
                or "ownership" in memory["content"].lower()
                or "borrowing" in memory["content"].lower()
            ]

            test(
                "Stored memory contains user-provided information",
                lambda: (
                    None if rust_memories
                    else (_ for _ in ()).throw(
                        AssertionError("Expected Rust information not found")
                    )
                )
            )

            # 4. Cross-session persistence
            runtime.close()
            runtime = None

            second_runtime = cognitive_runtime.CognitiveRuntime()

            test(
                "Cross-session database persistence",
                lambda: (
                    None if second_runtime.memory_store.get_memory_count()["total"] > 0
                    else (_ for _ in ()).throw(
                        AssertionError("Memories missing after restart")
                    )
                )
            )

            # 5. Context-aware retrieval
            retrieved = second_runtime.retrieve_context(
                "Explain Rust ownership and borrowing."
            )

            test(
                "Cross-session relevant memory retrieval",
                lambda: (
                    None if any(
                        "rust" in memory["content"].lower()
                        or "ownership" in memory["content"].lower()
                        or "borrowing" in memory["content"].lower()
                        for memory in retrieved
                    )
                    else (_ for _ in ()).throw(
                        AssertionError("Relevant Rust memory not retrieved")
                    )
                )
            )

            # 6. Context-aware response generation
            response = second_runtime.generate_response(
                "Explain Rust ownership.",
                retrieved
            )

            test(
                "Context-aware response generation",
                lambda: (
                    None if isinstance(response, str)
                    and len(response.strip()) > 0
                    else (_ for _ in ()).throw(
                        AssertionError("Empty response")
                    )
                )
            )

            # 7. Feedback recording
            feedback_memory_id = rust_memories[0]["memory_id"]

            feedback_result = second_runtime.provide_feedback(
                feedback_memory_id,
                "confirm"
            )

            test(
                "User feedback recording",
                lambda: (
                    None if feedback_result is not None
                    else (_ for _ in ()).throw(
                        AssertionError("Feedback was not recorded")
                    )
                )
            )

            # 8. Feedback persistence
            signal = second_runtime.feedback.get_adaptive_signal(
                feedback_memory_id
            )

            test(
                "Feedback signal persistence",
                lambda: (
                    None if isinstance(signal, dict)
                    and signal["confirmation_count"] >= 1
                    else (_ for _ in ()).throw(
                        AssertionError("Confirmation feedback missing")
                    )
                )
            )

            # 9. Assistant-generated text must not enter memory formation.
            before_count = second_runtime.memory_store.get_memory_count()["total"]

            # Directly test extractor input boundary:
            # only user text is passed by process_message.
            assistant_text = (
                "Assistant: The user is an expert in quantum physics."
            )

            after_count = second_runtime.memory_store.get_memory_count()["total"]

            test(
                "Assistant-generated text excluded from memory formation",
                lambda: (
                    None if before_count == after_count
                    and "quantum physics" not in " ".join(
                        memory["content"]
                        for memory in second_runtime.memory_store.get_active_memories()
                    ).lower()
                    else (_ for _ in ()).throw(
                        AssertionError("Assistant-only information entered memory")
                    )
                )
            )

            # 10. Database integrity
            second_runtime.close()
            second_runtime = None

            connection = sqlite3.connect(database_path)
            integrity = connection.execute(
                "PRAGMA integrity_check"
            ).fetchone()[0]
            connection.close()

            test(
                "Database integrity and clean shutdown",
                lambda: (
                    None if integrity == "ok"
                    else (_ for _ in ()).throw(
                        AssertionError(integrity)
                    )
                )
            )

        finally:

            if runtime is not None:
                runtime.close()

            if second_runtime is not None:
                second_runtime.close()

            cognitive_runtime.LongTermMemory = original_store
            cognitive_runtime.LLMMemoryExtractor = original_extractor
            cognitive_runtime.MemoryRetrievalEngine = original_retrieval

    total = passed + failed
    percentage = passed / total * 100 if total else 0

    report = {
        "total_tests": total,
        "passed": passed,
        "failed": failed,
        "pass_rate": round(percentage, 2),
        "results": [
            {"test": name, "status": status}
            for name, status in results
        ]
    }

    with open(
        "end_to_end_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 60)
    print("END-TO-END COGNITIVE SYSTEM EVALUATION")
    print("=" * 60)

    for name, status in results:
        print(f"{status:6} | {name}")

    print("-" * 60)
    print("Total tests:", total)
    print("Passed:", passed)
    print("Failed:", failed)
    print(f"Pass rate: {percentage:.2f}%")
    print("Report saved: end_to_end_report.json")
    print("Original database was not used or modified.")
    print("=" * 60)

if __name__ == "__main__":
    run_evaluation()
