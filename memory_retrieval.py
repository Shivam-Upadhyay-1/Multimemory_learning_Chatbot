
import json
import hashlib
import math
import sqlite3
import urllib.request
import urllib.error

from long_term_memory import LongTermMemory


class MemoryRetrievalEngine:

    def __init__(
        self,
        memory_store,
        embedding_model="nomic-embed-text",
        index_database="memory_embeddings.db",
        llm_model="qwen3.5:4b",
        ollama_url="http://localhost:11434"
    ):
        self.memory_store = memory_store
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.ollama_url = ollama_url.rstrip("/")

        self.conn = sqlite3.connect(index_database)
        self.conn.row_factory = sqlite3.Row

        self._create_index_table()

    # ---------------------------------------------------------
    # DATABASE
    # ---------------------------------------------------------

    def _create_index_table(self):

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS embeddings (
                memory_id TEXT PRIMARY KEY,
                content_hash TEXT NOT NULL,
                embedding TEXT NOT NULL
            )
        """)

        self.conn.commit()

    # ---------------------------------------------------------
    # EMBEDDINGS
    # ---------------------------------------------------------

    def generate_embedding(self, text, is_query=False):

        prefix = "search_query: " if is_query else "search_document: "

        payload = {
            "model": self.embedding_model,
            "input": prefix + text
        }

        request = urllib.request.Request(
            f"{self.ollama_url}/api/embed",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.loads(response.read().decode("utf-8"))

            embeddings = result.get("embeddings", [])

            if not embeddings:
                raise RuntimeError("Ollama returned no embeddings.")

            return embeddings[0]

        except Exception as error:
            raise RuntimeError(
                f"Embedding generation failed: {error}"
            ) from error

    def sync_index(self):

        memories = self.memory_store.get_active_memories()

        active_ids = {
            memory["memory_id"]
            for memory in memories
        }

        indexed_rows = self.conn.execute(
            "SELECT memory_id FROM embeddings"
        ).fetchall()

        indexed_ids = {
            row["memory_id"]
            for row in indexed_rows
        }

        # Remove embeddings for inactive or deleted memories.
        stale_ids = indexed_ids - active_ids

        for memory_id in stale_ids:
            self.conn.execute(
                "DELETE FROM embeddings WHERE memory_id = ?",
                (memory_id,)
            )

        # Add or update embeddings.
        for memory in memories:

            memory_id = memory["memory_id"]
            content = memory["content"]

            content_hash = hashlib.sha256(
                content.encode("utf-8")
            ).hexdigest()

            existing = self.conn.execute(
                """
                SELECT content_hash
                FROM embeddings
                WHERE memory_id = ?
                """,
                (memory_id,)
            ).fetchone()

            if existing and existing["content_hash"] == content_hash:
                continue

            embedding = self.generate_embedding(content)

            self.conn.execute(
                """
                INSERT OR REPLACE INTO embeddings
                (memory_id, content_hash, embedding)
                VALUES (?, ?, ?)
                """,
                (
                    memory_id,
                    content_hash,
                    json.dumps(embedding)
                )
            )

        self.conn.commit()

    # ---------------------------------------------------------
    # SIMILARITY
    # ---------------------------------------------------------

    @staticmethod
    def cosine_similarity(vector_a, vector_b):

        if not vector_a or not vector_b:
            return 0.0

        if len(vector_a) != len(vector_b):
            return 0.0

        dot_product = sum(
            a * b for a, b in zip(vector_a, vector_b)
        )

        norm_a = math.sqrt(sum(a * a for a in vector_a))
        norm_b = math.sqrt(sum(b * b for b in vector_b))

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot_product / (norm_a * norm_b)

    # ---------------------------------------------------------
    # FEEDBACK RANKING
    # ---------------------------------------------------------

    def apply_feedback_ranking(self, results):

        for item in results:

            feedback = self.memory_store.connection.execute(
                """
                SELECT feedback_type, COUNT(*) AS count
                FROM memory_feedback
                WHERE memory_id = ?
                GROUP BY feedback_type
                """,
                (item["memory_id"],)
            ).fetchall()

            feedback_counts = {
                row["feedback_type"]: row["count"]
                for row in feedback
            }

            confirmations = feedback_counts.get("confirm", 0)
            irrelevant = feedback_counts.get("irrelevant", 0)

            boost = min(confirmations, 3) * 0.02
            penalty = min(irrelevant, 3) * 0.05

            item["feedback_adjustment"] = boost - penalty
            item["adjusted_score"] = (
                item["similarity"] + item["feedback_adjustment"]
            )

        results.sort(
            key=lambda item: item["adjusted_score"],
            reverse=True
        )

        return results


    def filter_and_deduplicate(
        self,
        results,
        min_similarity=0.60
    ):

        filtered = []
        seen = set()

        for item in results:

            # Use raw similarity, not feedback-adjusted score.
            if item.get("similarity", 0) < min_similarity:
                continue

            normalized = " ".join(
                item.get("content", "").lower().split()
            )

            if normalized in seen:
                continue

            seen.add(normalized)
            filtered.append(item)

        return filtered

    # ---------------------------------------------------------
    # LLM ANSWERABILITY CHECK
    # ---------------------------------------------------------

    def _call_llm(self, prompt):

        payload = {
            "model": self.llm_model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False,
            "format": "json",
            "think": False,
            "options": {
                "temperature": 0,
                "num_predict": 256
            }
        }

        request = urllib.request.Request(
            f"{self.ollama_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        with urllib.request.urlopen(request, timeout=600) as response:
            result = json.loads(response.read().decode("utf-8"))

        content = result.get("message", {}).get("content", "")

        if not content:
            raise RuntimeError("LLM returned an empty response.")

        return json.loads(content)

    def answerability_filter(self, query, candidates):

        if not candidates:
            return []

        memory_data = [
            {
                "memory_id": item["memory_id"],
                "content": item["content"]
            }
            for item in candidates
        ]

        prompt = f"""
You are a relevance evaluator for a long-term memory system.

Determine which stored memories contain information useful
for answering the user's question.

USER QUESTION:
{query}

CANDIDATE MEMORIES:
{json.dumps(memory_data, ensure_ascii=False)}

IMPORTANT RULES:

1. Accept memories that contain relevant facts, explanations,
   definitions, or partial information useful for answering.

2. A memory does NOT need to answer the entire question by itself.

3. For example:
   Memory: "I am learning Rust programming. Rust uses ownership
   and borrowing to manage memory."
   Question: "Explain Rust ownership and borrowing."
   ACCEPT this memory because it contains relevant information.

4. Reject memories that only share a broad topic but contain
   no useful information for the question.

5. Do not invent facts or infer unsupported personal information.

6. Learning a programming language does not establish that it
   is someone's favourite programming language.

7. Growing vegetables does not establish someone's favourite
   vegetable.

8. Studying or conducting research does not establish which
   university someone attends.

9. Questions about personal preferences, identity, or history
   require explicit supporting evidence.

10. Accept multiple memories when they contribute useful
    information to the answer.

11. Never modify or rewrite the stored memories.

Return only valid JSON in this exact structure:

{{
    "accepted_memory_ids": ["memory_id_1"]
}}

If no memory contains useful information, return:

{{
    "accepted_memory_ids": []
}}
"""

        def lexical_fallback():

            stop_words = {
                "the", "a", "an", "is", "are", "was", "were",
                "what", "which", "who", "when", "where", "why",
                "how", "do", "does", "did", "my", "me", "i",
                "you", "your", "to", "of", "in", "on", "for",
                "and", "or", "it", "this", "that", "with",
                "can", "could", "would", "should", "please",
                "tell", "explain", "describe", "about"
            }

            def tokens(text):
                import re
                return set(re.findall(r"[a-z0-9_]+", text.lower())) - stop_words

            query_terms = tokens(query)

            if not query_terms:
                return []

            fallback_results = []

            for item in candidates:

                content_terms = tokens(item.get("content", ""))
                overlap = query_terms.intersection(content_terms)

                similarity = float(item.get("similarity", 0) or 0)

                required_overlap = min(2, len(query_terms))

                if (
                    similarity >= 0.80
                    and len(overlap) >= required_overlap
                ):
                    fallback_results.append(item)

            return fallback_results

        try:

            response = self._call_llm(prompt)

            accepted_ids = response.get(
                "accepted_memory_ids", []
            )

            if not isinstance(accepted_ids, list):
                raise ValueError("Invalid accepted_memory_ids format.")

            candidate_ids = {
                item["memory_id"] for item in candidates
            }

            accepted_ids = {
                memory_id
                for memory_id in accepted_ids
                if isinstance(memory_id, str)
                and memory_id in candidate_ids
            }

            filtered = [
                item
                for item in candidates
                if item["memory_id"] in accepted_ids
            ]

            if filtered:
                return filtered

            return lexical_fallback()

        except Exception as error:

            print(
                f"Answerability evaluation warning: {error}"
            )

            return lexical_fallback()

    def get_related_memories(self, memory_id, limit=3):

        rows = self.memory_store.connection.execute(
            """
            SELECT
                m.memory_id,
                m.content,
                mr.relationship_type,
                mr.strength
            FROM memory_relationships mr
            JOIN memories m
                ON (
                    m.memory_id = mr.target_memory_id
                    OR m.memory_id = mr.source_memory_id
                )
            WHERE
                (
                    mr.source_memory_id = ?
                    OR mr.target_memory_id = ?
                )
                AND m.memory_id != ?
                AND m.status = 'active'
            ORDER BY COALESCE(mr.strength, 0) DESC
            LIMIT ?
            """,
            (memory_id, memory_id, memory_id, limit)
        ).fetchall()

        return [dict(row) for row in rows]

    def expand_relationships(self, results):

        expanded = list(results)

        existing_ids = {
            item["memory_id"]
            for item in expanded
        }

        for item in results:

            related = self.get_related_memories(
                item["memory_id"]
            )

            for memory in related:

                memory_id = memory["memory_id"]

                if memory_id in existing_ids:
                    continue

                existing_ids.add(memory_id)

                expanded.append({
                    "memory_id": memory_id,
                    "content": memory["content"],
                    "similarity": None,
                    "adjusted_score": None,
                    "relationship_type": memory.get(
                        "relationship_type"
                    ),
                    "related_to": item["memory_id"]
                })

        return expanded

    # ---------------------------------------------------------
    # MAIN SEARCH
    # ---------------------------------------------------------

    def search(
        self,
        query,
        memory_type=None,
        top_k=5,
        min_similarity=0.60,
        use_answerability=True
    ):

        if not query or not query.strip():
            return []

        query_embedding = self.generate_embedding(
            query,
            is_query=True
        )

        self.sync_index()

        memories = self.memory_store.get_active_memories()

        results = []

        for memory in memories:

            if memory_type:

                memory_types = memory.get("memory_types", "")

                if isinstance(memory_types, str):
                    types = memory_types.split(",")
                elif isinstance(memory_types, list):
                    types = memory_types
                else:
                    types = []

                if memory_type not in types:
                    continue

            row = self.conn.execute(
                """
                SELECT embedding
                FROM embeddings
                WHERE memory_id = ?
                """,
                (memory["memory_id"],)
            ).fetchone()

            if not row:
                continue

            embedding = json.loads(row["embedding"])

            similarity = self.cosine_similarity(
                query_embedding,
                embedding
            )

            results.append({
                "memory_id": memory["memory_id"],
                "content": memory["content"],
                "similarity": similarity,
                "adjusted_score": similarity
            })

        # Initial similarity filtering.
        results = self.filter_and_deduplicate(
            results,
            min_similarity=min_similarity
        )

        # Apply user feedback ranking.
        results = self.apply_feedback_ranking(results)

        # Keep a larger candidate pool for answerability evaluation.
        candidates = results[:max(top_k * 3, 10)]

        # Check whether candidates actually answer the question.
        if use_answerability and candidates:

            candidates = self.answerability_filter(
                query,
                candidates
            )

        # Return the highest-ranked answerable memories.
        final_results = candidates[:top_k]

        # Expand explicitly stored relationships.
        final_results = self.expand_relationships(
            final_results
        )

        return final_results

    # ---------------------------------------------------------
    # CLOSE
    # ---------------------------------------------------------

    def close(self):

        if self.conn:
            self.conn.close()


# -------------------------------------------------------------
# TERMINAL TEST
# -------------------------------------------------------------

if __name__ == "__main__":

    memory_store = LongTermMemory()

    retrieval = MemoryRetrievalEngine(memory_store)

    try:

        print("\nANSWERABILITY-BASED MEMORY RETRIEVAL")
        print("Type EXIT to stop.\n")

        while True:

            query = input("Search memories: ").strip()

            if query.upper() == "EXIT":
                break

            if not query:
                continue

            results = retrieval.search(
                query,
                top_k=5
            )

            print("\nRetrieved memories:")

            if not results:
                print("No directly relevant memories found.")

            for index, item in enumerate(results, start=1):

                print(f"\n{index}. {item['content']}")

                if item.get("similarity") is not None:
                    print(
                        f"   Similarity: "
                        f"{item['similarity']:.4f}"
                    )

                    print(
                        f"   Adjusted score: "
                        f"{item['adjusted_score']:.4f}"
                    )

                if item.get("relationship_type"):
                    print(
                        f"   Relationship: "
                        f"{item['relationship_type']}"
                    )

            print()

    finally:

        retrieval.close()
        memory_store.close()
