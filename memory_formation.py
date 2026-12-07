
import re


class MemoryFormationEngine:
    def __init__(self, memory_store, min_content_length=12):
        self.memory_store = memory_store
        self.min_content_length = min_content_length

        self.patterns = {
            "episodic": [
                r"\bi (learned|completed|attended|built|created|worked|"
                r"tried|experienced|finished|failed|passed|started|"
                r"visited|discussed|achieved|developed)\b",
                r"\b(today|yesterday|last week|last month)\b",
            ],
            "semantic": [
                r"\bis a\b",
                r"\bare\b",
                r"\bmeans\b",
                r"\bconsists of\b",
                r"\buses\b",
                r"\bsupports\b",
                r"\bcontains\b",
                r"\bmy project is\b",
                r"\bi study\b",
                r"\bi work as\b",
                r"\blearned that\b",
                r"\bi discovered that\b",
                r"\bthe fact is\b",
            ],
            "procedural": [
                r"\bi prefer\b",
                r"\bi usually\b",
                r"\bi always\b",
                r"\bi want you to\b",
                r"\bthe steps are\b",
                r"\bfirst\b.*\bthen\b",
                r"\bhow to\b",
                r"\bto solve\b",
                r"\bmy approach is\b",
                r"\bi follow\b",
            ],
        }

        self.rejected_messages = {
            "hi", "hello", "hey", "ok", "okay",
            "yes", "no", "thanks", "thank you",
            "good morning", "good night", "bye",
        }

    def analyze(self, text):
        if not isinstance(text, str) or not text.strip():
            return {
                "should_store": False,
                "memory_types": [],
                "reason": "Empty or invalid input."
            }

        text = text.strip()

        if text.lower().strip(" .!?") in self.rejected_messages:
            return {
                "should_store": False,
                "memory_types": [],
                "reason": "Generic conversation message."
            }

        if len(text) < self.min_content_length:
            return {
                "should_store": False,
                "memory_types": [],
                "reason": "Content is too short."
            }

        detected_types = []
        matched_rules = []

        for memory_type, patterns in self.patterns.items():
            for pattern in patterns:
                if re.search(pattern, text, re.IGNORECASE):
                    detected_types.append(memory_type)
                    matched_rules.append(
                        f"{memory_type}:{pattern}"
                    )
                    break

        if not detected_types:
            return {
                "should_store": False,
                "memory_types": [],
                "reason": "No classification rule matched.",
                "matched_rules": []
            }

        return {
            "should_store": True,
            "memory_types": detected_types,
            "reason": "Memory classification detected.",
            "matched_rules": matched_rules
        }

    def process_message(
        self,
        text,
        source_session_id=None,
        source_message_id=None,
        metadata=None
    ):
        decision = self.analyze(text)

        if not decision["should_store"]:
            return {**decision, "memory_id": None}

        combined_metadata = metadata.copy() if metadata else {}
        combined_metadata["formation_rules"] = decision["matched_rules"]
        combined_metadata["formation_method"] = "rule_based"

        memory_id = self.memory_store.add_memory(
            content=text,
            memory_types=decision["memory_types"],
            source_session_id=source_session_id,
            source_message_id=source_message_id,
            metadata=combined_metadata
        )

        self.memory_store.add_evidence(
            memory_id=memory_id,
            source_type=(
                "conversation_message"
                if source_message_id or source_session_id
                else "direct_input"
            ),
            source_reference=source_message_id or source_session_id,
            evidence_content=text
        )

        return {**decision, "memory_id": memory_id}
