
import json
import argparse
import uuid

from long_term_memory import LongTermMemory


class MemoryFeedback:

    VALID_FEEDBACK = {
        "confirm",
        "correct",
        "irrelevant",
        "forget"
    }

    def __init__(self, memory_store):
        self.memory_store = memory_store
    
    
    def get_adaptive_signal(self, memory_id):

        feedback = self.get_feedback(memory_id)

        confirmations = sum(
            item["feedback_type"] == "confirm"
            for item in feedback
        )

        corrections = sum(
            item["feedback_type"] == "correct"
            for item in feedback
        )

        irrelevant = sum(
            item["feedback_type"] == "irrelevant"
            for item in feedback
        )

        forget_requests = sum(
            item["feedback_type"] == "forget"
            for item in feedback
        )

        # Feedback signal, not a probability or confidence score.
        score = (
            confirmations * 1.0
            - corrections * 1.0
            - irrelevant * 0.5
            - forget_requests * 2.0
        )

        return {
            "memory_id": memory_id,
            "confirmation_count": confirmations,
            "correction_count": corrections,
            "irrelevant_count": irrelevant,
            "forget_count": forget_requests,
            "feedback_score": score
        }


    def record_feedback(
        self,
        memory_id,
        feedback_type,
        feedback_content=None
    ):

        if feedback_type not in self.VALID_FEEDBACK:
            raise ValueError("Invalid feedback type.")

        memory = self.memory_store.get_memory(memory_id)

        if not memory:
            raise ValueError("Memory not found.")
        if feedback_type == "correct":
            if not feedback_content or not feedback_content.strip():
                raise ValueError(
                    "Correct feedback requires corrected content."
                )

        cursor = self.memory_store.connection.cursor()

        cursor.execute(
            """
            INSERT INTO memory_feedback (
                feedback_id,
                memory_id,
                feedback_type,
                feedback_content,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                memory_id,
                feedback_type,
                feedback_content,
                self.memory_store._timestamp()
            )
        )

        self.memory_store.connection.commit()

        # Apply explicit feedback.
        if feedback_type == "correct":

            if not feedback_content or not feedback_content.strip():
                raise ValueError(
                    "Correct feedback requires corrected content."
                )

            self.memory_store.update_memory(
                memory_id,
                content=feedback_content.strip()
            )

        elif feedback_type == "forget":

            self.memory_store.update_memory(
                memory_id,
                status="archived"
            )

        return {
            "memory_id": memory_id,
            "feedback_type": feedback_type,
            "recorded": True
        }

    def get_feedback(self, memory_id):

        cursor = self.memory_store.connection.cursor()

        cursor.execute(
            """
            SELECT
                feedback_id,
                memory_id,
                feedback_type,
                feedback_content,
                created_at
            FROM memory_feedback
            WHERE memory_id = ?
            ORDER BY created_at DESC
            """,
            (memory_id,)
        )

        columns = [
            description[0]
            for description in cursor.description
        ]

        return [
            dict(zip(columns, row))
            for row in cursor.fetchall()
        ]


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--memory-id", required=True)

    parser.add_argument(
        "--feedback",
        required=True,
        choices=[
            "confirm",
            "correct",
            "irrelevant",
            "forget"
        ]
    )

    parser.add_argument("--content")

    args = parser.parse_args()

    memory_store = LongTermMemory()

    try:

        feedback_engine = MemoryFeedback(memory_store)

        result = feedback_engine.record_feedback(
            memory_id=args.memory_id,
            feedback_type=args.feedback,
            feedback_content=args.content
        )

        print(json.dumps(result, indent=4))

        print("\nFeedback history:")
        print(
            json.dumps(
                feedback_engine.get_feedback(args.memory_id),
                indent=4
            )
        )
        print("\nAdaptive feedback signal:")
        print(
            json.dumps(
                feedback_engine.get_adaptive_signal(args.memory_id),
                indent=4
            )
        )

    finally:
        memory_store.close()
