
import argparse
import json
import requests

from itertools import combinations
from long_term_memory import LongTermMemory


MODEL = "qwen3.5:4b"
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"


class MemoryDuplicateVerifier:

    def __init__(
        self,
        memory_store,
        model=MODEL,
        ollama_url=OLLAMA_CHAT_URL
    ):
        self.memory_store = memory_store
        self.model = model
        self.ollama_url = ollama_url

    def get_memories(self, limit=30):
        """Retrieve active memories."""

        memories = self.memory_store.get_active_memories()

        return [
            {
                "memory_id": memory["memory_id"],
                "content": memory["content"],
                "created_at": memory.get("created_at")
            }
            for memory in memories[:limit]
        ]

    def identify_duplicates(self, memories):
        """
        Ask the LLM to identify memories expressing
        exactly the same underlying factual claim.
        """

        if len(memories) < 2:
            return {"duplicates": []}

        pairs = list(combinations(memories, 2))

        pair_text = []

        for index, (a, b) in enumerate(pairs, 1):
            pair_text.append({
                "pair_number": index,
                "memory_id_a": a["memory_id"],
                "memory_a": a["content"],
                "memory_id_b": b["memory_id"],
                "memory_b": b["content"]
            })

        prompt = f"""
You are a conservative memory duplicate verification system.

Your task is to identify pairs of memories that express
the SAME underlying factual claim.

MEMORY PAIRS:
{json.dumps(pair_text, indent=2)}

DUPLICATE RULES:

1. A duplicate must preserve the same core factual claim.
2. Different wording alone does not make memories different.
3. Related topics are NOT necessarily duplicates.
4. A habit and a learning activity are different claims.
5. A current activity and a historical activity may differ.
6. Different preferences must not be merged.
7. Negated and positive claims are not duplicates.
8. Different people, locations, dates, or circumstances
   may make two claims distinct.
9. Additional wording is acceptable only when it does
   not change the underlying factual meaning.
10. If uncertain, do not classify as duplicate.

IMPORTANT EXAMPLES:

Example 1:
"User grows vegetables in small balcony pots."
"User cultivates vegetables in balcony containers."
Result: DUPLICATE.

Example 2:
"User usually grows vegetables."
"User is currently learning gardening."
Result: NOT DUPLICATE.

Example 3:
"User prefers working remotely."
"User prefers working from the office."
Result: NOT DUPLICATE.

Example 4:
"User lives in Hyderabad."
"User previously lived in Hyderabad."
Result: NOT DUPLICATE.

Example 5:
"User enjoys reading science books."
"User likes reading books about science."
Result: DUPLICATE.

Return ONLY valid JSON in this format:

{{
    "duplicates": [
        {{
            "memory_id_a": "ID",
            "memory_id_b": "ID",
            "reason": "Why both claims have the same meaning"
        }}
    ]
}}

Return an empty duplicates array if no genuine duplicates exist.

Do not invent memory IDs.
Do not include compatible or contradictory memories.
"""

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "format": "json",
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0
            }
        }

        try:
            response = requests.post(
                self.ollama_url,
                json=payload,
                timeout=600
            )

            response.raise_for_status()

            result = response.json()
            content = result["message"]["content"]

            return json.loads(content)

        except (requests.RequestException, KeyError, ValueError) as error:
            print(f"LLM verification error: {error}")
            return {"duplicates": []}

    
    def validate_duplicates(self, response, memories):
        """Conservatively validate duplicate pairs."""

        import re

        if not isinstance(response, dict):
            return []

        duplicates = response.get("duplicates", [])

        if not isinstance(duplicates, list):
            return []

        valid_ids = {
            memory["memory_id"]
            for memory in memories
        }

        stopwords = {
            "the", "a", "an", "is", "are", "was", "were",
            "be", "been", "being", "to", "of", "in", "on",
            "at", "for", "and", "or", "but", "with", "by",
            "from", "as", "their", "they", "them", "this",
            "that", "these", "those", "it", "its", "user",
            "users", "usually", "currently", "specifically",
            "while", "who", "which", "what", "when", "where",
            "has", "have", "had", "does", "do", "did"
        }

        def meaningful_tokens(content):
            tokens = set(
                re.findall(r"[a-z]{3,}", content.lower())
            )
            return tokens - stopwords

        validated = []
        seen_pairs = set()

        memory_map = {
            memory["memory_id"]: memory
            for memory in memories
        }

        for item in duplicates:

            if not isinstance(item, dict):
                continue

            id_a = item.get("memory_id_a")
            id_b = item.get("memory_id_b")

            if id_a not in valid_ids or id_b not in valid_ids:
                continue

            if id_a == id_b:
                continue

            pair = tuple(sorted((id_a, id_b)))

            if pair in seen_pairs:
                continue

            seen_pairs.add(pair)

            content_a = memory_map[id_a].get("content", "")
            content_b = memory_map[id_b].get("content", "")

            
        # Reject different claim types: habit vs learning activity.
            learning_terms = (
                "learning",
                "studying",
                "exploring",
                "trying to learn",
            )

            a_is_learning = any(
                term in content_a.lower()
                for term in learning_terms
            )

            b_is_learning = any(
                term in content_b.lower()
                for term in learning_terms
            )

            if a_is_learning != b_is_learning:
                print(
                    f"Rejected different claim types: "
                    f"{id_a} <-> {id_b}"
                )
                continue


            tokens_a = meaningful_tokens(content_a)
            tokens_b = meaningful_tokens(content_b)

            if not tokens_a or not tokens_b:
                continue

            common_tokens = tokens_a.intersection(tokens_b)
            union_tokens = tokens_a.union(tokens_b)

            jaccard_similarity = (
                len(common_tokens) / len(union_tokens)
            )

            # Reject pairs with insufficient meaningful overlap.
            if len(common_tokens) < 2 or jaccard_similarity < 0.15:
                print(
                    f"Rejected potential false duplicate: "
                    f"{id_a} <-> {id_b}"
                )
                continue

            validated.append({
                "memory_id_a": id_a,
                "memory_id_b": id_b,
                "content_a": content_a,
                "content_b": content_b,
                "reason": str(item.get("reason", "")).strip(),
                "lexical_similarity": round(
                    jaccard_similarity, 3
                ),
                "shared_terms": sorted(common_tokens)
            })

        return validated


    def verify(self, limit=30):
        """Run duplicate verification without modifying memories."""

        memories = self.get_memories(limit)

        print(f"\nAnalyzing {len(memories)} active memories...")

        if len(memories) < 2:
            return {
                "analyzed_memories": len(memories),
                "possible_pairs": 0,
                "verified_duplicates": []
            }

        possible_pairs = len(list(combinations(memories, 2)))

        print(f"Comparing {possible_pairs} possible pairs...")

        response = self.identify_duplicates(memories)

        verified = self.validate_duplicates(
            response,
            memories
        )

        return {
            "analyzed_memories": len(memories),
            "possible_pairs": possible_pairs,
            "verified_duplicates": verified
        }


def main():

    parser = argparse.ArgumentParser(
        description="Conservative memory duplicate verification"
    )

    parser.add_argument(
        "--database",
        default="long_term_memory.db"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=30
    )

    args = parser.parse_args()

    store = LongTermMemory(args.database)

    try:
        verifier = MemoryDuplicateVerifier(store)

        results = verifier.verify(args.limit)

        print("\n" + "=" * 65)
        print("MEMORY DUPLICATE VERIFICATION RESULTS")
        print("=" * 65)

        print(json.dumps(results, indent=4))

        output_file = "memory_duplicate_verification_results.json"

        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=4, ensure_ascii=False)

        print(f"\nResults saved to: {output_file}")
        print("\nPREVIEW MODE: No memories were modified.")

    finally:
        store.close()


if __name__ == "__main__":
    main()
