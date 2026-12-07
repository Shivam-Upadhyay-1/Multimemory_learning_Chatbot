
import argparse
import json
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path

from long_term_memory import LongTermMemory


MODEL = "qwen3.5:4b"
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"


class MemoryConflictResolver:

    def __init__(
        self,
        memory_store,
        model=MODEL,
        ollama_url=OLLAMA_CHAT_URL,
    ):
        self.memory_store = memory_store
        self.model = model
        self.ollama_url = ollama_url

    # --------------------------------------------------
    # 1. GET ACTIVE MEMORIES
    # --------------------------------------------------

    def get_memories(self, limit=50):

        memories = self.memory_store.get_active_memories()

        valid_memories = []

        for memory in memories:
            if not isinstance(memory, dict):
                continue

            memory_id = memory.get("memory_id")
            content = memory.get("content")

            if not memory_id or not content:
                continue

            valid_memories.append({
                "memory_id": memory_id,
                "content": content,
                "created_at": memory.get("created_at"),
            })

        return valid_memories[:limit]

    # --------------------------------------------------
    # 2. CALL LOCAL LLM
    # --------------------------------------------------

    def call_llm(self, memories):

        prompt = f"""
You are a conservative memory conflict detection system.

Analyze the following stored memories.

MEMORIES:
{json.dumps(memories, indent=2)}

Identify pairs that concern the same underlying fact but may
contain conflicting or changing information.

Use exactly one category:

1. temporal_update
   A newer statement clearly updates or replaces an older fact.

2. contradiction
   Two claims conflict, but there is insufficient evidence
   to determine which one is correct.

3. duplicate
   Two memories express substantially the same information.

4. compatible
   Both memories can be true simultaneously.

5. uncertain
   There is insufficient information to classify the pair.

IMPORTANT RULES:

- Different but compatible facts must NOT be classified as conflicts.
- Learning an activity does not supersede an existing interest or habit.
- A general habit and a current learning activity can both be true.
- Only classify temporal_update when the newer claim clearly
  changes the same attribute or state described by the older claim.
- Example:
  "The user is learning Java" and
  "The user is learning Python"
  may be a change, but do not assume this without evidence.
- Example:
  "The user grows vegetables" and
  "The user is learning gardening"
  are compatible facts.

Return valid JSON only, using this structure:

{{
  "conflicts": [
    {{
      "memory_id_a": "exact_id",
      "memory_id_b": "exact_id",
      "category": "temporal_update",
      "older_memory_id": "exact_id_or_null",
      "newer_memory_id": "exact_id_or_null",
      "reason": "short explanation"
    }}
  ]
}}

If no relevant pairs exist, return:
{{"conflicts": []}}
"""

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "format": "json",
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0,
                "num_predict": 1500,
            },
        }

        request = urllib.request.Request(
            self.ollama_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=600,
            ) as response:

                result = json.loads(
                    response.read().decode("utf-8")
                )

            content = result["message"]["content"]
            return json.loads(content)

        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Ollama request failed: {error}"
            )

        except (KeyError, ValueError) as error:
            raise RuntimeError(
                f"Invalid LLM response: {error}"
            )

    # --------------------------------------------------
    # 3. VALIDATE LLM OUTPUT
    # --------------------------------------------------

    
    
    def validate_conflicts(self, response, memories):
        """
        Validate LLM-detected memory conflicts.
        Uses conservative safeguards to prevent incorrect merging,
        superseding, or classification of compatible memories.
        """

        if not isinstance(response, dict):
            return []

        conflicts = response.get("conflicts", [])

        if not isinstance(conflicts, list):
            return []

        memory_map = {
            memory["memory_id"]: memory
            for memory in memories
            if isinstance(memory, dict) and memory.get("memory_id")
        }

        valid_ids = set(memory_map.keys())
        validated = []
        seen_pairs = set()

        valid_categories = {
            "duplicate",
            "temporal_update",
            "contradiction",
            "compatible",
            "uncertain",
        }

        learning_terms = (
            "learning",
            "studying",
            "exploring",
            "trying to learn",
        )

        for item in conflicts:

            if not isinstance(item, dict):
                continue

            id_a = item.get("memory_id_a")
            id_b = item.get("memory_id_b")

            # Validate memory IDs.
            if id_a not in valid_ids or id_b not in valid_ids:
                continue

            # Reject self-conflicts.
            if id_a == id_b:
                continue

            # Prevent duplicate pair entries.
            pair = tuple(sorted((id_a, id_b)))

            if pair in seen_pairs:
                continue

            seen_pairs.add(pair)

            memory_a = memory_map[id_a]
            memory_b = memory_map[id_b]

            content_a = str(memory_a.get("content", "")).lower()
            content_b = str(memory_b.get("content", "")).lower()

            category = item.get("category", "uncertain")

            if category not in valid_categories:
                category = "uncertain"

            reason = str(item.get("reason", "")).strip()

            # Identify whether each memory describes a learning activity.
            a_is_learning = any(
                term in content_a for term in learning_terms
            )

            b_is_learning = any(
                term in content_b for term in learning_terms
            )

            # Learning an activity does not automatically supersede
            # an existing habit, interest, or activity.
            if a_is_learning != b_is_learning:
                category = "compatible"

                reason = (
                    "The memories describe related but distinct claims. "
                    "Learning an activity does not establish that an existing "
                    "habit or interest has changed. Both memories are preserved."
                )

            # Compatible memories must never be treated as duplicates
            # or temporal updates.
            if category == "compatible":
                if not reason:
                    reason = (
                        "The memories can coexist without contradiction. "
                        "Both memories are preserved."
                    )

            # Duplicate classification requires separate verification.
            # Do not automatically supersede either memory here.
            if category == "duplicate":
                if not reason:
                    reason = (
                        "Potential duplicate detected. "
                        "Further verification is required before merging."
                    )

            # Temporal updates require valid memory references.
            if category == "temporal_update":
                older_id = item.get("older_memory_id")
                newer_id = item.get("newer_memory_id")

                if (
                    older_id not in (id_a, id_b)
                    or newer_id not in (id_a, id_b)
                    or older_id == newer_id
                ):
                    category = "uncertain"
                    reason = (
                        "Temporal update could not be validated because "
                        "the older and newer memory references are invalid."
                    )

            validated.append({
                "memory_id_a": id_a,
                "memory_id_b": id_b,
                "category": category,
                "older_memory_id": item.get("older_memory_id"),
                "newer_memory_id": item.get("newer_memory_id"),
                "reason": reason,
            })

        return validated



    # --------------------------------------------------
    # 4. TIMESTAMP VALIDATION
    # --------------------------------------------------

    @staticmethod
    def parse_timestamp(value):

        if not value:
            return None

        try:
            parsed = datetime.fromisoformat(
                str(value).replace("Z", "+00:00")
            )

            if parsed.tzinfo is None:
                parsed = parsed.replace(
                    tzinfo=None
                )

            return parsed

        except (ValueError, TypeError):
            return None

    def timestamps_confirm_order(
        self,
        older_memory,
        newer_memory,
    ):

        older_time = self.parse_timestamp(
            older_memory.get("created_at")
        )

        newer_time = self.parse_timestamp(
            newer_memory.get("created_at")
        )

        if older_time is None or newer_time is None:
            return False

        try:
            return older_time < newer_time
        except TypeError:
            return False

    # --------------------------------------------------
    # 5. SAFE APPLICATION
    # --------------------------------------------------

    def apply_resolution(self, conflicts, memories):

        memory_lookup = {
            memory["memory_id"]: memory
            for memory in memories
        }

        applied = []
        skipped = []

        for conflict in conflicts:

            if conflict["category"] != "temporal_update":
                skipped.append({
                    **conflict,
                    "skip_reason": (
                        "Not a verified temporal update. "
                        "Both memories remain active."
                    ),
                })
                continue

            older_id = conflict["older_memory_id"]
            newer_id = conflict["newer_memory_id"]

            if not older_id or not newer_id:
                skipped.append({
                    **conflict,
                    "skip_reason": "Missing older/newer memory IDs.",
                })
                continue

            older_memory = memory_lookup.get(older_id)
            newer_memory = memory_lookup.get(newer_id)

            if not older_memory or not newer_memory:
                skipped.append({
                    **conflict,
                    "skip_reason": "Memory record not found.",
                })
                continue

            if not self.timestamps_confirm_order(
                older_memory,
                newer_memory,
            ):
                skipped.append({
                    **conflict,
                    "skip_reason": (
                        "Timestamps do not confirm that the "
                        "proposed newer memory is newer."
                    ),
                })
                continue

            # Create the relationship first.
            self.memory_store.add_relationship(
                source_memory_id=newer_id,
                target_memory_id=older_id,
                relationship_type="supersedes",
            )

            # Archive the older claim from active retrieval.
            self.memory_store.update_memory(
                older_id,
                status="superseded",
            )

            applied.append({
                **conflict,
                "action": "older_memory_superseded",
            })

        return applied, skipped

    # --------------------------------------------------
    # 6. COMPLETE EVALUATION
    # --------------------------------------------------

    def resolve(self, apply=False, limit=50):

        memories = self.get_memories(limit=limit)

        print(f"\nActive memories analyzed: {len(memories)}")

        if len(memories) < 2:
            return {
                "analyzed_memories": len(memories),
                "detected_conflicts": [],
                "applied_resolutions": [],
                "skipped_resolutions": [],
            }

        response = self.call_llm(memories)

        conflicts = self.validate_conflicts(
            response,
            memories,
        )

        applied = []
        skipped = []

        if apply:
            applied, skipped = self.apply_resolution(
                conflicts,
                memories,
            )
        else:
            skipped = conflicts

        return {
            "analyzed_memories": len(memories),
            "detected_conflicts": conflicts,
            "applied_resolutions": applied,
            "skipped_resolutions": skipped,
        }


# ------------------------------------------------------
# 7. COMMAND LINE INTERFACE
# ------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Conservative memory conflict resolution."
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply eligible temporal updates.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum number of active memories to analyze.",
    )

    parser.add_argument(
        "--database",
        default="long_term_memory.db",
        help="Memory database path.",
    )

    args = parser.parse_args()

    if args.limit < 2:
        parser.error("--limit must be at least 2.")

    store = LongTermMemory(args.database)

    try:

        resolver = MemoryConflictResolver(store)

        result = resolver.resolve(
            apply=args.apply,
            limit=args.limit,
        )

        print("\n" + "=" * 65)
        print("MEMORY CONFLICT RESOLUTION RESULTS")
        print("=" * 65)

        print(json.dumps(result, indent=4))

        output_path = Path(
            "memory_conflict_resolution_results.json"
        )

        with open(output_path, "w") as file:
            json.dump(result, file, indent=4)

        print(f"\nResults saved to: {output_path}")

        if not args.apply:
            print("\nPREVIEW MODE: No memories were modified.")
            print(
                "Review the results before running with --apply."
            )

    finally:
        store.close()


if __name__ == "__main__":
    main()
