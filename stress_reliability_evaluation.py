import os
import sqlite3
import tempfile
import traceback

from long_term_memory import LongTermMemory
from memory_feedback import MemoryFeedback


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

    with tempfile.TemporaryDirectory(prefix="memory_stress_") as temp_dir:
        database_path = os.path.join(temp_dir, "stress_test.db")

        store = LongTermMemory(database_path)
        feedback = MemoryFeedback(store)

        created_ids = []

        def test_database_initialization():
            counts = store.get_memory_count()
            assert isinstance(counts, dict)
            assert counts["total"] == 0

        def test_repeated_content():
            ids = []

            for i in range(20):
                memory_id = store.add_memory(
                    content="Python supports object-oriented programming.",
                    memory_types=["semantic"],
                    source_session_id="duplicate-stress-session"
                )
                ids.append(memory_id)

            assert len(set(ids)) == 20
            assert store.get_memory_count()["total"] == 20

        def test_large_memory_volume():
            for i in range(250):
                session_number = i % 8

                memory_id = store.add_memory(
                    content=f"Stress test memory number {i}: learning record.",
                    memory_types=["episodic"],
                    importance=0.5,
                    confidence=0.8,
                    source_session_id=f"stress-session-{session_number}"
                )

                created_ids.append(memory_id)

            assert store.get_memory_count()["total"] == 270

        def test_session_tracking():
            cursor = store.connection.cursor()

            cursor.execute("""
                SELECT COUNT(DISTINCT source_session_id)
                FROM memories
                WHERE source_session_id LIKE 'stress-session-%'
            """)

            session_count = cursor.fetchone()[0]
            assert session_count == 8

        def test_active_memory_retrieval():
            active = store.get_active_memories()

            assert isinstance(active, list)
            assert len(active) == 270

        def test_feedback_stability():
            memory_id = created_ids[0]

            feedback.record_feedback(memory_id, "confirm")
            feedback.record_feedback(memory_id, "confirm")
            feedback.record_feedback(memory_id, "irrelevant")

            signal = feedback.get_adaptive_signal(memory_id)

            assert isinstance(signal, dict)
            assert signal["confirmation_count"] == 2
            assert signal["irrelevant_count"] == 1
            assert signal["feedback_score"] == 1.5

        def test_evidence_storage():
            memory_id = created_ids[1]

            store.add_evidence(
                memory_id,
                source_type="stress_test",
                source_reference="test_reference_001",
                evidence_content="Evidence added during reliability testing."
            )

            cursor = store.connection.cursor()
            cursor.execute(
                "SELECT COUNT(*) FROM memory_evidence WHERE memory_id = ?",
                (memory_id,)
            )

            assert cursor.fetchone()[0] == 1

        def test_relationship_storage():
            first_id = created_ids[2]
            second_id = created_ids[3]

            store.add_relationship(
                first_id,
                second_id,
                "related_to"
            )

            related = store.get_related_memories(first_id)
            assert len(related) >= 1

        def test_archive_and_status_update():
            memory_id = created_ids[4]

            store.update_memory(
                memory_id,
                status="archived"
            )

            memory = store.get_memory(memory_id)
            assert memory["status"] == "archived"

        def test_restart_persistence():
            expected_count = store.get_memory_count()["total"]

            store.close()

            reopened_store = LongTermMemory(database_path)
            actual_count = reopened_store.get_memory_count()["total"]

            assert actual_count == expected_count

            reopened_store.close()

        def test_sqlite_integrity():
            connection = sqlite3.connect(database_path)

            result = connection.execute(
                "PRAGMA integrity_check"
            ).fetchone()[0]

            connection.close()

            assert result == "ok"

        tests = [
            ("Temporary database initialization", test_database_initialization),
            ("Repeated content storage", test_repeated_content),
            ("Large memory volume (250 records)", test_large_memory_volume),
            ("Multiple session tracking", test_session_tracking),
            ("Active memory retrieval", test_active_memory_retrieval),
            ("Feedback scoring stability", test_feedback_stability),
            ("Evidence storage", test_evidence_storage),
            ("Memory relationship storage", test_relationship_storage),
            ("Memory archive and status update", test_archive_and_status_update),
            ("Database restart and persistence", test_restart_persistence),
            ("SQLite database integrity", test_sqlite_integrity),
        ]

        for name, function in tests:
            test(name, function)

        try:
            store.close()
        except Exception:
            pass

    print("\n" + "=" * 55)
    print("STRESS AND RELIABILITY EVALUATION")
    print("=" * 55)

    for name, status in results:
        print(f"{status:6} | {name}")

    total = passed + failed
    percentage = (passed / total * 100) if total else 0

    print("-" * 55)
    print(f"Total tests : {total}")
    print(f"Passed      : {passed}")
    print(f"Failed      : {failed}")
    print(f"Success rate: {percentage:.2f}%")
    print("=" * 55)

    if failed:
        print("RESULT: Some reliability tests need attention.")
    else:
        print("RESULT: ALL RELIABILITY TESTS PASSED.")


if __name__ == "__main__":
    run_evaluation()
