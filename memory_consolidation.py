import json
import urllib.request
import urllib.error
import argparse

from long_term_memory import LongTermMemory


class MemoryConsolidator:

    def __init__(
        self,
        memory_store,
        model="qwen3.5:4b",
        ollama_url="http://localhost:11434/api/chat"
    ):
        self.memory_store = memory_store
        self.model = model
        self.ollama_url = ollama_url

    def identify_duplicates(self, memories):

        if len(memories) < 2:
            return {"duplicate_groups": []}

        memory_text = [
            {
                "memory_id": memory["memory_id"],
                "content": memory["content"],
                "memory_types": memory.get("memory_types", [])
            }
            for memory in memories
        ]

        prompt = f"""
You are a memory consolidation component.

Identify only memories that express the SAME underlying fact or experience.

Rules:
1. Identify genuine duplicates only.
2. Similar topics are NOT necessarily duplicates.
3. Do not merge complementary information.
4. Do not merge different events or time periods.
5. Do not invent memory IDs.
6. If uncertain, leave memories separate.
7. Select one canonical memory for each duplicate group.
8. Each memory ID can appear in only one group.

Return ONLY valid JSON in this exact structure:

{{
    "duplicate_groups": [
        {{
            "canonical_memory_id": "existing ID",
            "duplicate_memory_ids": ["existing ID"],
            "reason": "short explanation"
        }}
    ]
}}

If no duplicates exist, return:
{{"duplicate_groups": []}}

Memories:
{json.dumps(memory_text, ensure_ascii=False)}
"""

        errors = []

        # Retry with a larger output limit if JSON is incomplete.
        for attempt, token_limit in enumerate([1024, 2048], start=1):

            payload = {
                "model": self.model,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "stream": False,
                "format": "json",
                "think": False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": token_limit
                }
            }

            request = urllib.request.Request(
                self.ollama_url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST"
            )

            try:
                with urllib.request.urlopen(
                    request,
                    timeout=600
                ) as response:
                    result = json.loads(
                        response.read().decode("utf-8")
                    )

                content = result.get("message", {}).get("content", "")

                if not content.strip():
                    raise ValueError("Ollama returned empty content.")

                parsed = json.loads(content)

                if not isinstance(parsed, dict):
                    raise ValueError("Response must be a JSON object.")

                groups = parsed.get("duplicate_groups")

                if not isinstance(groups, list):
                    raise ValueError(
                        "Missing or invalid duplicate_groups list."
                    )

                # Validate the basic structure before returning.
                for group in groups:
                    if not isinstance(group, dict):
                        raise ValueError("Invalid duplicate group.")

                    if not isinstance(
                        group.get("duplicate_memory_ids", []),
                        list
                    ):
                        raise ValueError(
                            "Invalid duplicate_memory_ids."
                        )

                return parsed

            except (
                urllib.error.URLError,
                TimeoutError,
                KeyError,
                ValueError,
                json.JSONDecodeError
            ) as error:

                errors.append(
                    f"Attempt {attempt}: {error}"
                )

        raise RuntimeError(
            "Duplicate detection failed after two attempts. "
            "No consolidation was applied. Details: "
            + " | ".join(errors)
        )

    def validate_groups(self, groups, memories):

        if not isinstance(groups, dict):
            return []

        valid_ids = {
            memory["memory_id"]
            for memory in memories
        }

        used_ids = set()
        validated = []

        for group in groups.get("duplicate_groups", []):

            if not isinstance(group, dict):
                continue

            canonical_id = group.get("canonical_memory_id")
            duplicate_ids = group.get("duplicate_memory_ids", [])

            if canonical_id not in valid_ids:
                continue

            if not isinstance(duplicate_ids, list):
                continue

            if canonical_id in used_ids:
                continue

            accepted_duplicates = []

            for duplicate_id in duplicate_ids:

                if duplicate_id not in valid_ids:
                    continue

                if duplicate_id == canonical_id:
                    continue

                if duplicate_id in used_ids:
                    continue

                accepted_duplicates.append(duplicate_id)
                used_ids.add(duplicate_id)

            if accepted_duplicates:

                used_ids.add(canonical_id)

                validated.append({
                    "canonical_memory_id": canonical_id,
                    "duplicate_memory_ids": accepted_duplicates,
                    "reason": str(group.get("reason", ""))
                })

        return validated

    def consolidate(self, apply=False):

        memories = self.memory_store.get_active_memories()

        if len(memories) < 2:
            return {
                "total_memories": len(memories),
                "duplicate_groups": [],
                "applied": False
            }

        result = self.identify_duplicates(memories)

        groups = self.validate_groups(result, memories)

        print("\nDUPLICATE MEMORY REPORT")
        print("=" * 50)

        for index, group in enumerate(groups, start=1):

            print(f"\nGroup {index}")
            print("Canonical:", group["canonical_memory_id"])

            for duplicate_id in group["duplicate_memory_ids"]:
                print("Duplicate:", duplicate_id)

            print("Reason:", group["reason"])

        if not groups:
            print("\nNo duplicate memories identified.")

        if apply:

            applied_count = 0

            for group in groups:

                canonical_id = group["canonical_memory_id"]

                for duplicate_id in group["duplicate_memory_ids"]:

                    self.memory_store.add_relationship(
                        canonical_id,
                        duplicate_id,
                        "duplicate_of"
                    )

                    self.memory_store.update_memory(
                        duplicate_id,
                        status="superseded"
                    )

                    applied_count += 1

            print(
                f"\nConsolidation completed: {applied_count} duplicates."
            )

        else:
            print("\nDRY RUN: No database changes were made.")
            print("Use --apply to perform consolidation.")

        return {
            "total_memories": len(memories),
            "duplicate_groups": groups,
            "applied": apply
        }


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply duplicate consolidation"
    )

    args = parser.parse_args()

    memory_store = LongTermMemory()

    try:
        consolidator = MemoryConsolidator(memory_store)

        consolidator.consolidate(
            apply=args.apply
        )

    finally:
        memory_store.close()
