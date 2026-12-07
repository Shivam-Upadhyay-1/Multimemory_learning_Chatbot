
import json
import urllib.request
import urllib.error
import argparse

from long_term_memory import LongTermMemory


class MemoryReplay:

    def __init__(
        self,
        memory_store,
        model="qwen3.5:4b",
        ollama_url="http://localhost:11434/api/chat"
    ):
        self.memory_store = memory_store
        self.model = model
        self.ollama_url = ollama_url

    def get_episodic_memories(self):

        memories = self.memory_store.get_active_memories()

        episodic = []

        for memory in memories:

            types = memory.get("memory_types", [])

            if isinstance(types, str):
                types = types.split(",")

            if "episodic" in types:
                episodic.append(memory)

        return episodic

    def generate_knowledge_candidates(self, episodic_memories):

        if len(episodic_memories) < 2:
            return {"candidates": []}

        memory_data = [
            {
                "memory_id": memory["memory_id"],
                "content": memory["content"]
            }
            for memory in episodic_memories
        ]

        all_memories = self.memory_store.get_active_memories()

        existing_knowledge = [
            {
                "memory_id": memory["memory_id"],
                "content": memory["content"]
            }
            for memory in all_memories
            if "semantic" in (
                memory.get("memory_types", [])
                if isinstance(memory.get("memory_types", []), list)
                else memory.get("memory_types", "").split(",")
            )
        ]

        prompt = f"""
You are a cognitive memory replay and consolidation component.

Analyze the episodic experiences and identify recurring,
generalizable knowledge that could become semantic memories.

Rules:
1. A candidate must be supported by at least TWO distinct episodic memories.
2. Do not create general knowledge from one isolated event.
3. Preserve the meaning of the original experiences.
4. Do not invent facts or user characteristics.
5. Do not create duplicates of existing semantic memories.
6. Do not combine unrelated experiences.
7. Keep candidates concise and factual.
8. Include the source memory IDs supporting each candidate.
9. If there is no genuinely new knowledge, return an empty candidates list.

Return ONLY JSON in this format:

{{
  "candidates": [
    {{
      "content": "Generalizable semantic knowledge",
      "source_memory_ids": ["id1", "id2"],
      "reason": "Why these experiences support this knowledge"
    }}
  ]
}}

Episodic memories:
{json.dumps(memory_data, ensure_ascii=False)}

Existing semantic memories:
{json.dumps(existing_knowledge, ensure_ascii=False)}
"""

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
                "num_predict": 512
            }
        }

        request = urllib.request.Request(
            self.ollama_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                result = json.loads(response.read().decode("utf-8"))

            return json.loads(result["message"]["content"])

        except (
            urllib.error.URLError,
            TimeoutError,
            KeyError,
            ValueError
        ) as error:
            raise RuntimeError(
                f"Memory replay failed: {error}"
            ) from error

    def validate_candidates(self, result, episodic_memories):

        valid_ids = {
            memory["memory_id"]
            for memory in episodic_memories
        }

        validated = []
        seen_content = set()

        for candidate in result.get("candidates", []):

            content = candidate.get("content", "").strip()
            source_ids = candidate.get("source_memory_ids", [])

            if not content or not isinstance(source_ids, list):
                continue

            source_ids = list(set(
                memory_id
                for memory_id in source_ids
                if memory_id in valid_ids
            ))

            if len(source_ids) < 2:
                continue

            normalized = " ".join(content.lower().split())

            if normalized in seen_content:
                continue

            seen_content.add(normalized)

            validated.append({
                "content": content,
                "source_memory_ids": source_ids,
                "reason": candidate.get("reason", "")
            })

        return validated

    def replay(self, apply=False):

        episodic_memories = self.get_episodic_memories()

        print("\nMEMORY REPLAY")
        print("=" * 45)
        print("Episodic memories:", len(episodic_memories))

        result = self.generate_knowledge_candidates(
            episodic_memories
        )

        candidates = self.validate_candidates(
            result,
            episodic_memories
        )

        print("\nKNOWLEDGE CANDIDATES")
        print("=" * 45)

        for index, candidate in enumerate(candidates, start=1):

            print(f"\nCandidate {index}")
            print("Content:", candidate["content"])
            print("Sources:", candidate["source_memory_ids"])
            print("Reason:", candidate["reason"])

        if not candidates:
            print("\nNo new semantic knowledge identified.")

        added_count = 0

        if apply:

            for candidate in candidates:

                memory_id = self.memory_store.add_memory(
                    content=candidate["content"],
                    memory_types=["semantic"],
                    metadata={
                        "formation_method": "memory_replay",
                        "source_memory_ids": candidate["source_memory_ids"]
                    }
                )

                for source_id in candidate["source_memory_ids"]:

                    self.memory_store.add_evidence(
                        memory_id=memory_id,
                        source_type="memory_replay",
                        source_reference=source_id,
                        evidence_content=candidate["content"]
                    )

                    self.memory_store.add_relationship(
                        memory_id,
                        source_id,
                        "derived_from"
                    )

                added_count += 1

            print(f"\nNew semantic memories created: {added_count}")

        else:
            print("\nDRY RUN: No database changes were made.")
            print("Use --apply to store the candidates.")

        return {
            "episodic_memories": len(episodic_memories),
            "candidates": candidates,
            "added_count": added_count
        }


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Store generated semantic memories"
    )

    args = parser.parse_args()

    memory_store = LongTermMemory()

    try:

        replay_engine = MemoryReplay(memory_store)

        replay_engine.replay(
            apply=args.apply
        )

    finally:
        memory_store.close()
