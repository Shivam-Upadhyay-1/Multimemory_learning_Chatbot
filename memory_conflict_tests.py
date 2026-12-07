
import os
import tempfile

from long_term_memory import LongTermMemory
from memory_conflict_resolution import MemoryConflictResolver


def create_memory(store, content):
    return store.add_memory(
        content=content,
        memory_types=["semantic"]
    )


def run_test(resolver, name, content_a, content_b, expected):
    memories = [
        {"memory_id": "memory_a", "content": content_a},
        {"memory_id": "memory_b", "content": content_b},
    ]

    response = {
        "conflicts": [{
            "memory_id_a": "memory_a",
            "memory_id_b": "memory_b",
            "category": expected,
            "older_memory_id": "memory_a",
            "newer_memory_id": "memory_b",
            "reason": "Automated test"
        }]
    }

    result = resolver.validate_conflicts(response, memories)

    actual = result[0]["category"] if result else "missing"
    passed = actual == expected

    print(
        f"{'PASS' if passed else 'FAIL'} | "
        f"{name} | Expected: {expected} | Actual: {actual}"
    )

    return passed


def main():
    temp_dir = tempfile.mkdtemp(prefix="memory_conflict_test_")
    db_path = os.path.join(temp_dir, "test.db")

    store = LongTermMemory(db_path)
    resolver = MemoryConflictResolver(store)

    tests = [
        (
            "Same fact, different wording",
            "User grows vegetables in small balcony pots.",
            "User cultivates vegetables in small pots on the balcony.",
            "duplicate",
        ),
        (
            "Habit versus learning",
            "User usually grows vegetables.",
            "User is currently learning gardening.",
            "compatible",
        ),
        (
            "Explicit location change",
            "User currently lives in Hyderabad.",
            "User now lives in Chennai.",
            "temporal_update",
        ),
        (
            "Contradictory preferences",
            "User prefers working remotely.",
            "User prefers working exclusively from the office.",
            "contradiction",
        ),
        (
            "Insufficient evidence",
            "User enjoys technology.",
            "User is interested in outdoor activities.",
            "uncertain",
        ),
    ]

    passed = 0

    print("\nMEMORY CONFLICT CLASSIFICATION TESTS\n")

    try:
        for test in tests:
            if run_test(resolver, *test):
                passed += 1

        print("\n" + "=" * 55)
        print(f"RESULT: {passed}/{len(tests)} tests passed")
        print("=" * 55)

    finally:
        store.close()

    if passed != len(tests):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
