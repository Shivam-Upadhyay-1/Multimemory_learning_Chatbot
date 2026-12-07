
import json
from datetime import datetime, timezone

from long_term_memory import LongTermMemory


class MemoryRetention:

    def __init__(self, memory_store):
        self.memory_store = memory_store

    def evaluate_memory(self, memory):

        metadata = memory.get("metadata") or {}

        # Explicit user instructions override automatic retention.
        if metadata.get("retention") == "permanent":
            return "protected"

        # Explicit expiration takes priority.
        expires_at = metadata.get("expires_at")

        if expires_at:
            try:
                expiry = datetime.fromisoformat(
                    expires_at.replace("Z", "+00:00")
                )

                if expiry.tzinfo is None:
                    expiry = expiry.replace(tzinfo=timezone.utc)

                if datetime.now(timezone.utc) >= expiry:
                    return "expired"

            except ValueError:
                print(
                    f"Invalid expiration date for {memory['memory_id']}"
                )

        importance = memory.get("importance")

        # Do not guess importance when it is unavailable.
        if importance is None:
            return "retain"

        if importance < 0.25:
            return "archive"

        return "retain"

    def run(self, apply=False):

        memories = self.memory_store.get_active_memories()

        report = {
            "total_memories": len(memories),
            "protected": [],
            "retained": [],
            "archive_candidates": [],
            "expired_candidates": []
        }

        for memory in memories:

            decision = self.evaluate_memory(memory)
            memory_id = memory["memory_id"]

            if decision == "protected":
                report["protected"].append(memory_id)

            elif decision == "retain":
                report["retained"].append(memory_id)

            elif decision == "archive":
                report["archive_candidates"].append(memory_id)

            elif decision == "expired":
                report["expired_candidates"].append(memory_id)

        print("\nMEMORY RETENTION REPORT")
        print("=" * 45)

        for category, memory_ids in report.items():

            if category == "total_memories":
                continue

            print(f"\n{category}: {len(memory_ids)}")

            for memory_id in memory_ids:
                print(" ", memory_id)

        if apply:

            changed = 0

            for memory_id in report["archive_candidates"]:
                self.memory_store.update_memory(
                    memory_id,
                    status="archived"
                )
                changed += 1

            for memory_id in report["expired_candidates"]:
                self.memory_store.update_memory(
                    memory_id,
                    status="expired"
                )
                changed += 1

            print(f"\nUpdated {changed} memories.")

        else:
            print("\nDRY RUN: No database changes were made.")
            print("Use --apply to apply retention decisions.")

        return report


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply retention decisions"
    )

    args = parser.parse_args()

    memory_store = LongTermMemory()

    try:
        retention = MemoryRetention(memory_store)
        retention.run(apply=args.apply)

    finally:
        memory_store.close()
