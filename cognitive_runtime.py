
import json
import uuid
import urllib.request
import urllib.error

from long_term_memory import LongTermMemory
from llm_memory_extractor import LLMMemoryExtractor
from memory_retrieval import MemoryRetrievalEngine
from memory_feedback import MemoryFeedback


class CognitiveRuntime:

    def __init__(self, model="qwen3.5:4b"):
        self.model = model
        self.session_id = str(uuid.uuid4())

        self.memory_store = LongTermMemory()

        self.memory_extractor = LLMMemoryExtractor(
            self.memory_store,
            model=model
        )

        self.retrieval = MemoryRetrievalEngine(
            self.memory_store
        )

        self.feedback = MemoryFeedback(
            self.memory_store
        )

    
    def retrieve_context(self, query, top_k=5):
        import re

        normalized = query.lower().strip()

        greetings = {
            "hi", "hello", "hey",
            "good morning", "good afternoon",
            "good evening", "how are you",
            "what's up"
        }

        if normalized in greetings:
            return []

        results = self.retrieval.search(
            query=query,
            top_k=top_k
        )

        context = []

        for memory in results:
            if memory.get(
                "adjusted_score",
                memory.get("similarity", 0)
            ) < 0.60:
                continue

            context.append({
                "memory_id": memory["memory_id"],
                "content": memory["content"],
                "memory_types": memory.get("memory_types", []),
                "similarity": memory.get(
                    "adjusted_score",
                    memory.get("similarity", 0)
                ),
                "retrieval_method": "semantic"
            })

        # Direct fallback for explicit identity questions.
        asks_name = bool(re.search(
            r"\b(my name|what is my name|who am i|tell me my name)\b",
            normalized
        ))

        if asks_name:
            existing_ids = {
                item["memory_id"] for item in context
            }

            active_memories = self.memory_store.get_active_memories()

            for memory in active_memories:
                content = memory["content"]

                explicitly_stores_name = bool(re.search(
                    r"\b(user's name is|the user's name is|my name is)\b",
                    content.lower()
                ))

                if (
                    explicitly_stores_name
                    and memory["memory_id"] not in existing_ids
                ):
                    context.append({
                        "memory_id": memory["memory_id"],
                        "content": content,
                        "memory_types": memory.get("memory_types", []),
                        "similarity": None,
                        "retrieval_method": "identity_fallback"
                    })

        return context[:top_k]

    def generate_response(self, user_input, memories):

        memory_context = "\n".join(
            f"- {memory['content']}"
            for memory in memories
        )

        if not memory_context:
            memory_context = "No relevant memories found."

        prompt = f"""
You are an AI assistant with a persistent cognitive memory system.

Use the retrieved memories when they are relevant.
Do not invent personal information.
If memories do not contain the answer, say so.
Treat retrieved memories as potentially outdated.

RETRIEVED MEMORIES:
{memory_context}

CURRENT USER MESSAGE:
{user_input}

Generate a helpful response.
"""

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.3,
                "num_predict": 512
            }
        }

        request = urllib.request.Request(
            "http://localhost:11434/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=600
            ) as response:
                result = json.loads(response.read().decode("utf-8"))

            return result["message"]["content"].strip()

        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Ollama connection failed: {error}"
            )

    def process_message(self, user_input):

        message_id = str(uuid.uuid4())

        memories = self.retrieve_context(user_input)

        response = self.generate_response(
            user_input,
            memories
        )

        # Only user-provided information can become a memory.
        # Assistant-generated content must never enter memory formation.
        conversation = f"User: {user_input}"

        formation_result = self.memory_extractor.process_conversation(
            conversation,
            source_session_id=self.session_id,
            source_message_id=message_id
        )

        return {
            "response": response,
            "retrieved_memories": memories,
            "formation_result": formation_result
        }

    def provide_feedback(
        self,
        memory_id,
        feedback_type,
        feedback_content=None
    ):
        return self.feedback.record_feedback(
            memory_id=memory_id,
            feedback_type=feedback_type,
            feedback_content=feedback_content
        )

    def close(self):
        self.retrieval.close()
        self.memory_store.close()


if __name__ == "__main__":

    runtime = CognitiveRuntime()

    print("\nCOGNITIVE AI RUNTIME")
    print("=" * 50)
    print("Type 'exit' to stop.")
    print("Feedback format:")
    print("/feedback MEMORY_ID confirm")
    print("/feedback MEMORY_ID irrelevant")
    print("/feedback MEMORY_ID forget")
    print("/feedback MEMORY_ID correct NEW_CONTENT")

    try:
        while True:

            user_input = input("\nYou: ").strip()

            if user_input.lower() in ["exit", "quit"]:
                break

            if not user_input:
                continue

            if user_input.startswith("/feedback "):
                parts = user_input.split(" ", 3)

                if len(parts) < 3:
                    print("Invalid feedback format.")
                    continue

                memory_id = parts[1]
                feedback_type = parts[2]
                feedback_content = (
                    parts[3] if len(parts) == 4 else None
                )

                try:
                    result = runtime.provide_feedback(
                        memory_id,
                        feedback_type,
                        feedback_content
                    )
                    print("Feedback recorded:", result)

                except Exception as error:
                    print("Feedback error:", error)

                continue

            try:
                result = runtime.process_message(user_input)

                print("\nAI:", result["response"])

                print("\nRetrieved memories:")
                for memory in result["retrieved_memories"]:
                    print(
                        f"- {memory['content']} "
                        f"(ID: {memory['memory_id']})"
                    )

                print("\nMemory formation:")
                print(result["formation_result"])

            except Exception as error:
                print("\nRuntime error:", error)

    finally:
        runtime.close()
        print("\nCognitive runtime stopped.")
