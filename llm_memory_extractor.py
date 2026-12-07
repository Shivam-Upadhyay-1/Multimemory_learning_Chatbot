
import json
import uuid
import urllib.request
import urllib.error

from long_term_memory import LongTermMemory


class LLMMemoryExtractor:

    VALID_MEMORY_TYPES = {
        "episodic",
        "semantic",
        "procedural"
    }

    def __init__(
        self,
        memory_store,
        model="qwen3.5:4b",
        ollama_url="http://localhost:11434/api/chat"
    ):
        self.memory_store = memory_store
        self.model = model
        self.ollama_url = ollama_url

    # --------------------------------------------------
    # OLLAMA REQUEST
    # --------------------------------------------------

    def _call_llm(self, prompt, temperature=0.1, max_tokens=512):

        payload = {
            "model": self.model,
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
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }

        request = urllib.request.Request(
            self.ollama_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json"
            }
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=600
            ) as response:

                result = json.loads(
                    response.read().decode("utf-8")
                )

            content = result.get(
                "message", {}
            ).get("content", "")

            if not content:
                raise ValueError("Empty response from Ollama.")

            return json.loads(content)

        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Ollama connection failed: {error}"
            )

        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON returned by model: {error}"
            )

    # --------------------------------------------------
    # MEMORY EXTRACTION
    # --------------------------------------------------

    def extract(self, conversation):

        prompt = f"""
You are a memory extraction component in a cognitive AI system.

Extract useful information explicitly provided by the USER.

IMPORTANT RULES:

1. Extract information only from USER messages.
2. Ignore all ASSISTANT messages.
3. Never treat assistant-generated statements as user facts.
4. Never invent information.
5. Preserve the original subject and identity.
6. Do not assume that two people are the same person.
7. Do not replace "the user" with a name unless the user
   explicitly establishes that identity.
8. Do not infer habits from one-time events.
9. Do not extract greetings, trivial conversation or questions
   unless they contain useful personal information.
10. Preserve uncertainty and temporary circumstances.
11. Multiple memory types are allowed for one memory.
12. Do not create a memory from information that is merely
    suggested by the assistant.

MEMORY TYPES:

EPISODIC:
Specific events and experiences.

SEMANTIC:
Facts, identity, knowledge, interests and preferences.

PROCEDURAL:
Skills, methods, routines and instructions.

Return JSON in this exact structure:

{{
    "memories": [
        {{
            "content": "A concise factual memory",
            "memory_types": ["semantic"]
        }}
    ]
}}

If there is no useful information, return:

{{
    "memories": []
}}

USER CONVERSATION:

{conversation}
"""

        result = self._call_llm(
            prompt,
            temperature=0.1,
            max_tokens=512
        )

        memories = result.get("memories", [])

        if not isinstance(memories, list):
            raise ValueError("Invalid memories structure.")

        validated = []

        for memory in memories:

            if not isinstance(memory, dict):
                continue

            content = memory.get("content")

            memory_types = memory.get("memory_types")

            if not isinstance(content, str):
                continue

            content = content.strip()

            if not content:
                continue

            if not isinstance(memory_types, list):
                continue

            valid_types = [
                item for item in memory_types
                if isinstance(item, str)
                and item in self.VALID_MEMORY_TYPES
            ]

            if not valid_types:
                continue

            validated.append({
                "content": content,
                "memory_types": list(set(valid_types))
            })

        return validated

    # --------------------------------------------------
    # DUPLICATE DETECTION
    # --------------------------------------------------

    def resolve_duplicates(
        self,
        new_memories,
        existing_memories
    ):

        if not new_memories:
            return []

        if not existing_memories:
            return [
                {
                    "action": "ADD",
                    "existing_memory_id": None
                }
                for _ in new_memories
            ]

        existing_context = []

        for memory in existing_memories:

            existing_context.append({
                "memory_id": memory["memory_id"],
                "content": memory["content"]
            })

        prompt = f"""
You are a memory deduplication component.

Compare NEW MEMORIES with EXISTING MEMORIES.

For each new memory, choose exactly one action:

ADD:
The information is genuinely new.

DUPLICATE:
The information is already represented by an existing memory.

UPDATE:
Do not use this action. Automatic updates are prohibited.

RULES:

1. Never modify existing information.
2. Similar topics do not automatically mean duplicate.
3. Only identify duplicates when the underlying fact is
   substantially the same.
4. Preserve the identity and subject of each memory.
5. Do not merge facts about different people.
6. If uncertain, choose ADD.
7. Every new memory must receive exactly one decision.
8. For ADD, existing_memory_id must be null.
9. For DUPLICATE, provide the matching existing memory ID.

NEW MEMORIES:

{json.dumps(new_memories, ensure_ascii=False)}

EXISTING MEMORIES:

{json.dumps(existing_context, ensure_ascii=False)}

Return this JSON structure:

{{
    "decisions": [
        {{
            "new_memory_index": 0,
            "action": "ADD",
            "existing_memory_id": null
        }}
    ]
}}
"""

        result = self._call_llm(
            prompt,
            temperature=0.0,
            max_tokens=512
        )

        decisions = result.get("decisions", [])

        if not isinstance(decisions, list):
            raise ValueError("Invalid duplicate decisions.")

        valid_ids = {
            memory["memory_id"]
            for memory in existing_memories
        }

        validated = {}
        
        for decision in decisions:

            if not isinstance(decision, dict):
                continue

            index = decision.get("new_memory_index")
            action = decision.get("action")
            existing_id = decision.get("existing_memory_id")

            if not isinstance(index, int):
                continue

            if index < 0 or index >= len(new_memories):
                continue

            if index in validated:
                continue

            if action == "ADD":
                validated[index] = {
                    "action": "ADD",
                    "existing_memory_id": None
                }

            elif action == "DUPLICATE":
                if existing_id in valid_ids:
                    validated[index] = {
                        "action": "DUPLICATE",
                        "existing_memory_id": existing_id
                    }

            # UPDATE and unknown actions are rejected.

        # Missing or invalid decisions default to ADD.
        final_decisions = []

        for index in range(len(new_memories)):

            final_decisions.append(
                validated.get(
                    index,
                    {
                        "action": "ADD",
                        "existing_memory_id": None
                    }
                )
            )

        return final_decisions

    # --------------------------------------------------
    # PROCESS AND STORE MEMORIES
    # --------------------------------------------------

    def process_conversation(
        self,
        conversation,
        source_session_id=None,
        source_message_id=None
    ):

        extracted = self.extract(conversation)

        existing = self.memory_store.get_active_memories()

        decisions = self.resolve_duplicates(
            extracted,
            existing
        )

        added_ids = []
        duplicate_count = 0

        for memory, decision in zip(extracted, decisions):

            content = memory["content"]
            memory_types = memory["memory_types"]

            if decision["action"] == "DUPLICATE":

                duplicate_count += 1

                existing_id = decision["existing_memory_id"]

                self.memory_store.add_evidence(
                    memory_id=existing_id,
                    source_type="conversation",
                    source_reference=(
                        source_message_id or source_session_id
                    ),
                    evidence_content=content
                )

                continue

            # Only ADD is permitted.
            memory_id = self.memory_store.add_memory(
                content=content,
                memory_types=memory_types,
                source_session_id=source_session_id,
                source_message_id=source_message_id,
                metadata={
                    "formation_method": "llm",
                    "model": self.model
                }
            )

            self.memory_store.add_evidence(
                memory_id=memory_id,
                source_type="conversation",
                source_reference=(
                    source_message_id or source_session_id
                ),
                evidence_content=content
            )

            added_ids.append(memory_id)

        return {
            "extracted_count": len(extracted),
            "added_count": len(added_ids),
            "updated_count": 0,
            "duplicate_count": duplicate_count,
            "added_memory_ids": added_ids,
            "updated_memory_ids": []
        }


# --------------------------------------------------
# TERMINAL TEST
# --------------------------------------------------

if __name__ == "__main__":

    memory_store = LongTermMemory()

    extractor = LLMMemoryExtractor(
        memory_store
    )

    print("\nLLM MEMORY EXTRACTOR")
    print("=" * 50)
    print("Enter a user conversation.")
    print("Type EXIT to stop.")

    try:

        while True:

            conversation = input(
                "\nConversation: "
            ).strip()

            if conversation.upper() == "EXIT":
                break

            if not conversation:
                continue

            try:

                result = extractor.process_conversation(
                    conversation,
                    source_session_id=str(uuid.uuid4()),
                    source_message_id=str(uuid.uuid4())
                )

                print("\nMEMORY FORMATION RESULT")
                print(json.dumps(
                    result,
                    indent=4
                ))

            except Exception as error:

                print("\nExtraction error:", error)

    finally:

        memory_store.close()
