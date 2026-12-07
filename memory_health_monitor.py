
import argparse
import json
import sqlite3
import os

from datetime import datetime
from long_term_memory import LongTermMemory


class MemoryHealthMonitor:

    def __init__(
        self,
        database="long_term_memory.db",
        embedding_database="memory_embeddings.db"
    ):
        self.database = database
        self.embedding_database = embedding_database
        self.store = LongTermMemory(database)

    def table_exists(self, connection, table_name):
        result = connection.execute(
            """
            SELECT name FROM sqlite_master
            WHERE type='table' AND name=?
            """,
            (table_name,)
        ).fetchone()

        return result is not None

    def safe_count(self, connection, table, condition=None):
        if not self.table_exists(connection, table):
            return None

        query = f'SELECT COUNT(*) FROM "{table}"'

        if condition:
            query += f" WHERE {condition}"

        return connection.execute(query).fetchone()[0]

    def database_integrity(self):
        connection = self.store.connection

        integrity = connection.execute(
            "PRAGMA integrity_check"
        ).fetchall()

        foreign_keys = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        return {
            "integrity_check": (
                "passed"
                if integrity and integrity[0][0] == "ok"
                else "failed"
            ),
            "foreign_key_violations": len(foreign_keys),
            "integrity_details": [
                row[0] for row in integrity
            ]
        }

    def memory_statistics(self):
        memories = self.store.get_active_memories()

        counts = self.store.get_memory_count()

        type_distribution = {}

        for memory in memories:
            for memory_type in memory.get("memory_types", []):
                type_distribution[memory_type] = (
                    type_distribution.get(memory_type, 0) + 1
                )

        return {
            "total_memories": counts.get("total", 0),
            "active_memories": counts.get("active", 0),
            "archived_memories": counts.get("archived", 0),
            "active_type_distribution": type_distribution
        }

    def evidence_statistics(self):
        connection = self.store.connection

        total = self.safe_count(
            connection, "memories"
        )

        evidence_count = self.safe_count(
            connection, "memory_evidence"
        )

        memories_with_evidence = None

        if (
            self.table_exists(connection, "memory_evidence")
            and self.table_exists(connection, "memories")
        ):
            memories_with_evidence = connection.execute(
                """
                SELECT COUNT(DISTINCT m.memory_id)
                FROM memories m
                JOIN memory_evidence e
                ON m.memory_id = e.memory_id
                """
            ).fetchone()[0]

        coverage = None

        if total is not None and total > 0:
            coverage = round(
                (memories_with_evidence or 0) / total * 100,
                2
            )

        return {
            "total_evidence_records": evidence_count,
            "memories_with_evidence": memories_with_evidence,
            "evidence_coverage_percent": coverage
        }

    def relationship_statistics(self):
        connection = self.store.connection

        total_memories = self.safe_count(
            connection, "memories"
        )

        relationship_count = self.safe_count(
            connection, "memory_relationships"
        )

        connected_memories = None

        if self.table_exists(connection, "memory_relationships"):
            connected_memories = connection.execute(
                """
                SELECT COUNT(DISTINCT memory_id)
                FROM (
                    SELECT source_memory_id AS memory_id
                    FROM memory_relationships
                    UNION
                    SELECT target_memory_id AS memory_id
                    FROM memory_relationships
                )
                """
            ).fetchone()[0]

        coverage = None

        if total_memories and total_memories > 0:
            coverage = round(
                (connected_memories or 0) /
                total_memories * 100,
                2
            )

        return {
            "relationship_records": relationship_count,
            "connected_memories": connected_memories,
            "relationship_coverage_percent": coverage
        }

    def retrieval_statistics(self):
        if not os.path.exists(self.embedding_database):
            return {
                "index_available": False,
                "indexed_memories": None,
                "index_coverage_percent": None,
                "status": "Embedding database not found"
            }

        try:
            connection = sqlite3.connect(
                self.embedding_database
            )

            try:
                exists = connection.execute(
                    """
                    SELECT name FROM sqlite_master
                    WHERE type='table' AND name='embeddings'
                    """
                ).fetchone()

                if not exists:
                    return {
                        "index_available": False,
                        "indexed_memories": None,
                        "index_coverage_percent": None,
                        "status": "Embeddings table not found"
                    }

                indexed = connection.execute(
                    "SELECT COUNT(*) FROM embeddings"
                ).fetchone()[0]

                active = len(
                    self.store.get_active_memories()
                )

                coverage = None

                if active > 0:
                    coverage = round(
                        min(indexed, active) / active * 100,
                        2
                    )

                return {
                    "index_available": True,
                    "indexed_memories": indexed,
                    "active_memories": active,
                    "index_coverage_percent": coverage,
                    "status": "Available"
                }

            finally:
                connection.close()

        except sqlite3.Error as error:
            return {
                "index_available": False,
                "indexed_memories": None,
                "index_coverage_percent": None,
                "status": str(error)
            }

    def maintenance_statistics(self):
        filename = "memory_maintenance_report.json"

        if not os.path.exists(filename):
            return {
                "report_available": False,
                "status": "No maintenance report found"
            }

        try:
            with open(filename, "r", encoding="utf-8") as file:
                report = json.load(file)

            modules = report.get("modules", {})

            successful = sum(
                1 for module in modules.values()
                if module.get("status") == "success"
            )

            failed = sum(
                1 for module in modules.values()
                if module.get("status") == "failed"
            )

            return {
                "report_available": True,
                "successful_modules": successful,
                "failed_modules": failed,
                "total_modules": len(modules),
                "execution_time": report.get("execution_time")
            }

        except (OSError, json.JSONDecodeError) as error:
            return {
                "report_available": False,
                "status": str(error)
            }

    def duplicate_statistics(self):
        filename = "memory_duplicate_verification_results.json"

        if not os.path.exists(filename):
            return {
                "report_available": False
            }

        try:
            with open(filename, "r", encoding="utf-8") as file:
                report = json.load(file)

            return {
                "report_available": True,
                "analyzed_memories": report.get(
                    "analyzed_memories", 0
                ),
                "possible_pairs": report.get(
                    "possible_pairs", 0
                ),
                "verified_duplicates": len(
                    report.get("verified_duplicates", [])
                )
            }

        except (OSError, json.JSONDecodeError):
            return {
                "report_available": False
            }

    def conflict_statistics(self):
        filename = "memory_conflict_resolution_results.json"

        if not os.path.exists(filename):
            return {
                "report_available": False
            }

        try:
            with open(filename, "r", encoding="utf-8") as file:
                report = json.load(file)

            return {
                "report_available": True,
                "analyzed_memories": report.get(
                    "analyzed_memories", 0
                ),
                "detected_conflicts": len(
                    report.get("detected_conflicts", [])
                ),
                "applied_resolutions": len(
                    report.get("applied_resolutions", [])
                )
            }

        except (OSError, json.JSONDecodeError):
            return {
                "report_available": False
            }

    def calculate_health_score(self, results):
        """
        Transparent prototype health indicator.
        Unavailable metrics are excluded from the denominator.
        """

        components = {}
        weights = {}

        integrity = results["database_integrity"]

        components["database_integrity"] = (
            100 if integrity["integrity_check"] == "passed"
            and integrity["foreign_key_violations"] == 0
            else 0
        )
        weights["database_integrity"] = 25

        evidence = results["evidence"]

        if evidence["evidence_coverage_percent"] is not None:
            components["evidence_coverage"] = (
                evidence["evidence_coverage_percent"]
            )
            weights["evidence_coverage"] = 20

        relationships = results["relationships"]

        if relationships["relationship_coverage_percent"] is not None:
            components["relationship_coverage"] = (
                relationships["relationship_coverage_percent"]
            )
            weights["relationship_coverage"] = 10

        retrieval = results["retrieval"]

        if retrieval["index_coverage_percent"] is not None:
            components["retrieval_index_coverage"] = (
                retrieval["index_coverage_percent"]
            )
            weights["retrieval_index_coverage"] = 25

        maintenance = results["maintenance"]

        if maintenance.get("report_available"):
            total = maintenance.get("total_modules", 0)
            successful = maintenance.get("successful_modules", 0)

            if total > 0:
                components["maintenance_execution"] = (
                    successful / total * 100
                )
                weights["maintenance_execution"] = 20

        if not weights:
            return {
                "score": None,
                "components": components,
                "status": "Insufficient data"
            }

        weighted_score = sum(
            components[name] * weights[name]
            for name in weights
        ) / sum(weights.values())

        score = round(weighted_score, 2)

        if score >= 85:
            status = "Healthy"
        elif score >= 70:
            status = "Moderate"
        elif score >= 50:
            status = "Needs Attention"
        else:
            status = "Critical"

        return {
            "score": score,
            "status": status,
            "components": {
                key: round(value, 2)
                for key, value in components.items()
            },
            "weights": weights
        }

    def generate_warnings(self, results):

        warnings = []

        integrity = results["database_integrity"]

        if integrity["integrity_check"] != "passed":
            warnings.append("Database integrity check failed.")

        if integrity["foreign_key_violations"] > 0:
            warnings.append(
                "Database contains foreign-key violations."
            )

        evidence = results["evidence"]

        if (
            evidence["evidence_coverage_percent"] is not None
            and evidence["evidence_coverage_percent"] < 50
        ):
            warnings.append(
                "Less than 50% of memories have evidence records."
            )

        retrieval = results["retrieval"]

        if not retrieval["index_available"]:
            warnings.append(
                "Retrieval embedding index is unavailable."
            )

        maintenance = results["maintenance"]

        if maintenance.get("failed_modules", 0) > 0:
            warnings.append(
                "One or more maintenance modules failed."
            )

        duplicates = results["duplicates"]

        if duplicates.get("verified_duplicates", 0) > 0:
            warnings.append(
                "Potential duplicate memories require review."
            )

        conflicts = results["conflicts"]

        if conflicts.get("detected_conflicts", 0) > 0:
            warnings.append(
                "Detected memory conflicts require review."
            )

        if not warnings:
            warnings.append(
                "No issues detected by the available checks."
            )

        return warnings

    def run(self):

        print("\n" + "=" * 65)
        print("COGNITIVE MEMORY HEALTH MONITOR")
        print("=" * 65)

        results = {
            "execution_time": datetime.now().isoformat(),
            "database_integrity": self.database_integrity(),
            "memory_statistics": self.memory_statistics(),
            "evidence": self.evidence_statistics(),
            "relationships": self.relationship_statistics(),
            "retrieval": self.retrieval_statistics(),
            "maintenance": self.maintenance_statistics(),
            "duplicates": self.duplicate_statistics(),
            "conflicts": self.conflict_statistics()
        }

        results["health_assessment"] = (
            self.calculate_health_score(results)
        )

        results["warnings"] = self.generate_warnings(results)

        print("\nHEALTH MONITOR RESULTS\n")

        print(json.dumps(
            results,
            indent=4,
            ensure_ascii=False
        ))

        filename = "memory_health_report.json"

        with open(filename, "w", encoding="utf-8") as file:
            json.dump(
                results,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\n" + "=" * 65)
        print("MEMORY HEALTH MONITOR COMPLETED")
        print("=" * 65)

        print(
            "Health score:",
            results["health_assessment"]["score"]
        )

        print("Report saved:", filename)
        print("READ-ONLY MODE: No database changes were made.")

        return results

    def close(self):
        self.store.close()


def main():

    parser = argparse.ArgumentParser(
        description="Cognitive Memory Health Monitor"
    )

    parser.add_argument(
        "--database",
        default="long_term_memory.db"
    )

    parser.add_argument(
        "--embedding-database",
        default="memory_embeddings.db"
    )

    args = parser.parse_args()

    monitor = MemoryHealthMonitor(
        database=args.database,
        embedding_database=args.embedding_database
    )

    try:
        monitor.run()

    finally:
        monitor.close()


if __name__ == "__main__":
    main()
