
import json
import os
import tempfile

from long_term_memory import LongTermMemory
from memory_duplicate_verification import MemoryDuplicateVerifier


def main():

    temp_dir = tempfile.mkdtemp(prefix="duplicate_tests_")
    db_path = os.path.join(temp_dir, "test_memory.db")

    store = LongTermMemory(db_path)
    verifier = MemoryDuplicateVerifier(store)

    test_cases = [
        {
            "name": "Same fact, different wording",
            "a": "The user enjoys reading science books.",
            "b": "The user likes reading books about science.",
            "expected": True,
        },
        {
            "name": "Same gardening activity",
            "a": "The user grows vegetables in small pots on their balcony.",
            "b": "The user cultivates vegetables in small pots on the balcony.",
            "expected": True,
        },
        {
            "name": "Habit versus learning",
            "a": "The user usually grows vegetables.",
            "b": "The user is currently learning gardening.",
            "expected": False,
        },
        {
            "name": "Unrelated claims",
            "a": "Alex manages the household and takes care of the family.",
            "b": "The user is learning to grow vegetables.",
            "expected": False,
        },
        {
            "name": "Contradictory preferences",
            "a": "The user prefers working remotely.",
            "b": "The user prefers working exclusively from the office.",
            "expected": False,
        },
    ]

    passed = 0

    print("\nMEMORY DUPLICATE DETECTION TESTS")
    print("=" * 65)

    try:

        for index, test in enumerate(test_cases):

            memories = [
                {
                    "memory_id": f"test_memory_{index}_a",
                    "content": test["a"],
                },
                {
                    "memory_id": f"test_memory_{index}_b",
                    "content": test["b"],
                },
            ]

            print(f"\nTest {index + 1}: {test['name']}")

            # Actual LLM classification.
            response = verifier.identify_duplicates(memories)

            # Apply validation safeguards.
            verified = verifier.validate_duplicates(
                response,
                memories
            )

            actual = len(verified) > 0
            expected = test["expected"]

            success = actual == expected

            if success:
                passed += 1

            print(f"Expected duplicate: {expected}")
            print(f"Detected duplicate: {actual}")
            print(f"Result: {'PASS' if success else 'FAIL'}")

            if verified:
                print(
                    "Reason:",
                    verified[0]["reason"]
                )

    finally:
        store.close()

    print("\n" + "=" * 65)
    print(f"FINAL RESULT: {passed}/{len(test_cases)} tests passed")
    print("=" * 65)

    if passed != len(test_cases):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
