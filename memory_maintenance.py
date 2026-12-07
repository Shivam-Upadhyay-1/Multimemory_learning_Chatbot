
import argparse
import json
import traceback
from datetime import datetime

from long_term_memory import LongTermMemory
from memory_duplicate_verification import MemoryDuplicateVerifier
from memory_conflict_resolution import MemoryConflictResolver
from memory_retention import MemoryRetention
from memory_consolidation import MemoryConsolidator
from memory_replay import MemoryReplay


class MemoryMaintenance:

    def __init__(self, database="long_term_memory.db"):

        self.database = database
        self.memory_store = LongTermMemory(database)

        self.duplicate_verifier = MemoryDuplicateVerifier(
            self.memory_store
        )

        self.conflict_resolver = MemoryConflictResolver(
            self.memory_store
        )

        self.retention = MemoryRetention(
            self.memory_store
        )

        self.consolidator = MemoryConsolidator(
            self.memory_store
        )

        self.replay = MemoryReplay(
            self.memory_store
        )

    def run_module(self, name, function):
        """Run an individual maintenance module safely."""

        print(f"\n{'=' * 65}")
        print(f"RUNNING: {name.upper()}")
        print("=" * 65)

        try:
            result = function()

            print(json.dumps(
                result,
                indent=4,
                ensure_ascii=False,
                default=str
            ))

            return {
                "status": "success",
                "results": result
            }

        except Exception as error:

            print(f"ERROR: {error}")
            traceback.print_exc()

            return {
                "status": "failed",
                "error": str(error)
            }

    def run(self):

        print("\n" + "=" * 65)
        print("COGNITIVE MEMORY MAINTENANCE")
        print("=" * 65)

        report = {
            "execution_time": datetime.now().isoformat(),
            "database": self.database,
            "mode": "PREVIEW",
            "modules": {}
        }

        # 1. Duplicate verification
        report["modules"]["duplicate_verification"] = (
            self.run_module(
                "Duplicate Verification",
                lambda: self.duplicate_verifier.verify(limit=50)
            )
        )

        # 2. Conflict resolution
        report["modules"]["conflict_resolution"] = (
            self.run_module(
                "Conflict Resolution",
                lambda: self.conflict_resolver.resolve(
                    apply=False,
                    limit=50
                )
            )
        )

        # 3. Memory retention
        report["modules"]["retention"] = (
            self.run_module(
                "Memory Retention",
                lambda: self.retention.run(apply=False)
            )
        )

        # 4. Memory consolidation
        report["modules"]["consolidation"] = (
            self.run_module(
                "Memory Consolidation",
                lambda: self.consolidator.consolidate(
                    apply=False
                )
            )
        )

        # 5. Memory replay
        report["modules"]["replay"] = (
            self.run_module(
                "Memory Replay",
                lambda: self.replay.replay(
                    apply=False
                )
            )
        )

        # 6. Final memory statistics
        report["modules"]["statistics"] = (
            self.run_module(
                "Memory Statistics",
                self.get_statistics
            )
        )

        # Save report
        filename = "memory_maintenance_report.json"

        with open(filename, "w", encoding="utf-8") as file:
            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False,
                default=str
            )

        print("\n" + "=" * 65)
        print("MEMORY MAINTENANCE COMPLETED")
        print("=" * 65)

        successful = sum(
            1
            for module in report["modules"].values()
            if module["status"] == "success"
        )

        total = len(report["modules"])

        print(f"Successful modules: {successful}/{total}")
        print(f"Report saved: {filename}")
        print("\nPREVIEW MODE: No maintenance changes were applied.")

        return report

    def get_statistics(self):

        active = self.memory_store.get_active_memories()

        counts = {}

        for memory in active:
            for memory_type in memory.get("memory_types", []):
                counts[memory_type] = (
                    counts.get(memory_type, 0) + 1
                )

        return {
            "active_memories": len(active),
            "memory_type_distribution": counts,
            "total_memory_count": self.memory_store.get_memory_count()
        }

    def close(self):
        self.memory_store.close()


def main():

    parser = argparse.ArgumentParser(
        description="Integrated Cognitive Memory Maintenance"
    )

    parser.add_argument(
        "--database",
        default="long_term_memory.db"
    )

    args = parser.parse_args()

    maintenance = MemoryMaintenance(args.database)

    try:
        maintenance.run()

    finally:
        maintenance.close()


if __name__ == "__main__":
    main()
