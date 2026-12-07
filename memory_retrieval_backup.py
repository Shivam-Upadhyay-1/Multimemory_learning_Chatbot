
import json
import math
import hashlib
import sqlite3
import urllib.request

from long_term_memory import LongTermMemory


class MemoryRetrievalEngine:

    def __init__(
        self,
        memory_store,
        embedding_model="nomic-embed-text",
        index_database="memory_embeddings.db"
    ):
        self.memory_store = memory_store
        self.embedding_model = embedding_model
        self.url = "http://localhost:11434/api/embed"

        self.conn = sqlite3.connect(index_database)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS embeddings (
                memory_id TEXT PRIMARY KEY,
                content_hash TEXT NOT NULL,
                embedding TEXT NOT NULL
            )
        """)

        self.conn.commit()
    
    def get_related_memories(self, memory_id, limit=3):

        cursor = self.memory_store.connection.cursor()

        cursor.execute(
            """
            SELECT
                m.memory_id,
                m.content,
                GROUP_CONCAT(DISTINCT mt.memory_type),
                r.relationship_type,
                r.strength
            FROM memory_relationships r
            JOIN memories m
                ON m.memory_id = CASE
                    WHEN r.source_memory_id = ?
                    THEN r.target_memory_id
                    ELSE r.source_memory_id
                END
            LEFT JOIN memory_types mt
                ON mt.memory_id = m.memory_id
            WHERE
                (r.source_memory_id = ? OR r.target_memory_id = ?)
                AND m.status = 'active'
            GROUP BY
                m.memory_id,
                r.relationship_type,
                r.strength
            LIMIT ?
            """,
            (memory_id, memory_id, memory_id, limit)
        )

        related = []

        for row in cursor.fetchall():

            related.append({
                "memory_id": row[0],
                "content": row[1],
                "memory_types": row[2].split(",") if row[2] else [],
                "relationship_type": row[3],
                "relationship_strength": row[4]
            })

        return related

    def expand_relationships(self, results):

        for result in results:

            result["related_memories"] = (
                self.get_related_memories(
                    result["memory_id"]
                )
            )

        return results


    def generate_embedding(self, text, is_query=False):

        prefix = "search_query: " if is_query else "search_document: "
        text = prefix + text

        payload = {
            "model": self.embedding_model,
            "input": text
        }

        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.loads(response.read().decode("utf-8"))

            embedding = result["embeddings"][0]

            if not isinstance(embedding, list) or not embedding:
                raise ValueError("Invalid embedding returned.")

            return embedding

        except Exception as error:
            raise RuntimeError(
                f"Embedding generation failed: {error}"
            ) from error
    
    def apply_feedback_ranking(self, results):

        cursor = self.memory_store.connection.cursor()

        for result in results:

            memory_id = result["memory_id"]

            cursor.execute(
                """
                SELECT feedback_type, COUNT(*)
                FROM memory_feedback
                WHERE memory_id = ?
                GROUP BY feedback_type
                """,
                (memory_id,)
            )

            feedback_counts = dict(cursor.fetchall())

            confirmations = feedback_counts.get("confirm", 0)
            irrelevant = feedback_counts.get("irrelevant", 0)

            # Bounded adjustment to prevent feedback dominating similarity.
            confirmation_boost = min(confirmations, 3) * 0.02
            irrelevant_penalty = min(irrelevant, 3) * 0.05

            adjustment = confirmation_boost - irrelevant_penalty

            result["feedback_adjustment"] = adjustment
            result["adjusted_score"] = (
                result["similarity"] + adjustment
            )

        results.sort(
            key=lambda item: item["adjusted_score"],
            reverse=True
        )

        return results


    def sync_index(self):

        memories = self.memory_store.get_active_memories()

        active_ids = {
            memory["memory_id"] for memory in memories
        }

        cursor = self.conn.cursor()

        cursor.execute("SELECT memory_id FROM embeddings")

        indexed_ids = {
            row[0] for row in cursor.fetchall()
        }

        removed_ids = indexed_ids - active_ids

        for memory_id in removed_ids:
            cursor.execute(
                "DELETE FROM embeddings WHERE memory_id = ?",
                (memory_id,)
            )

        indexed_count = 0

        for memory in memories:

            memory_id = memory["memory_id"]
            content = memory["content"]

            content_hash = hashlib.sha256(
                content.encode("utf-8")
            ).hexdigest()

            cursor.execute("""
                SELECT content_hash
                FROM embeddings
                WHERE memory_id = ?
            """, (memory_id,))

            existing = cursor.fetchone()

            if existing and existing[0] == content_hash:
                continue

            embedding = self.generate_embedding(content)

            cursor.execute("""
                INSERT OR REPLACE INTO embeddings
                (memory_id, content_hash, embedding)
                VALUES (?, ?, ?)
            """, (
                memory_id,
                content_hash,
                json.dumps(embedding)
            ))

            indexed_count += 1

        self.conn.commit()

        return {
            "total_memories": len(memories),
            "new_or_updated_embeddings": indexed_count,
            "removed_embeddings": len(removed_ids)
        }

    @staticmethod
    def cosine_similarity(vector_a, vector_b):

        if len(vector_a) != len(vector_b):
            raise ValueError("Embedding dimensions do not match.")

        dot_product = sum(
            a * b for a, b in zip(vector_a, vector_b)
        )

        norm_a = math.sqrt(sum(a * a for a in vector_a))
        norm_b = math.sqrt(sum(b * b for b in vector_b))

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot_product / (norm_a * norm_b)

    def search(self, query, memory_type=None, top_k=5):

        if not isinstance(query, str) or not query.strip():
            return []

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        if memory_type is not None and memory_type not in {
            "episodic", "semantic", "procedural"
        }:
            raise ValueError("Invalid memory type.")

        self.sync_index()

        query_embedding = self.generate_embedding(
            query.strip(),
            is_query=True
        )

        memories = self.memory_store.get_active_memories()

        cursor = self.conn.cursor()

        cursor.execute("""
            SELECT memory_id, embedding
            FROM embeddings
        """)

        embedding_map = {
            row[0]: json.loads(row[1])
            for row in cursor.fetchall()
        }

        results = []

        for memory in memories:

            memory_id = memory["memory_id"]

            if memory_type and memory_type not in memory["memory_types"]:
                continue

            embedding = embedding_map.get(memory_id)

            if embedding is None:
                continue

            score = self.cosine_similarity(
                query_embedding,
                embedding
            )

            results.append({
                "memory_id": memory_id,
                "content": memory["content"],
                "memory_types": memory["memory_types"],
                "similarity": round(score, 4)
            })

        results.sort(
            key=lambda item: item["similarity"],
            reverse=True
        )

        results = self.apply_feedback_ranking(results)
        results = results[:top_k]

        return self.expand_relationships(results)

    def close(self):
        self.conn.close()


if __name__ == "__main__":

    memory = LongTermMemory("long_term_memory.db")

    retrieval = MemoryRetrievalEngine(memory)

    try:
        print("Memory Retrieval Engine")

        print("\nBuilding/updating embedding index...")

        print(json.dumps(
            retrieval.sync_index(),
            indent=4
        ))

        while True:

            query = input("\nSearch memories (EXIT to stop): ").strip()

            if query.upper() == "EXIT":
                break

            if not query:
                continue

            results = retrieval.search(query)

            print("\nRetrieved memories:")

            print(json.dumps(
                results,
                indent=4
            ))

    except Exception as error:
        print("\nERROR:", error)

    finally:
        retrieval.close()
        memory.close()
