
from long_term_memory import LongTermMemory
from memory_formation import MemoryFormationEngine


memory = LongTermMemory("formation_test.db")
engine = MemoryFormationEngine(memory)

test_messages = [
    "I completed my Python assignment yesterday.",
    "Python is a programming language.",
    "I prefer practical examples when learning Python.",
    "I completed a Python assignment and learned that loops repeat instructions.",
    "ok",
    "The project uses SQLite to store long-term memories.",
]

for message in test_messages:
    result = engine.process_message(message)

    print("\nMessage:", message)
    print("Stored:", result["should_store"])
    print("Types:", result["memory_types"])
    print("Reason:", result["reason"])
    print("Memory ID:", result["memory_id"])

print("\nFinal memory count:")
print(memory.get_memory_count())

memory.close()
