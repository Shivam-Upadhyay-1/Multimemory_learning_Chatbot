
from long_term_memory import LongTermMemory
from memory_replay import MemoryReplay

memory_store = LongTermMemory()

try:
    test_memories = [
        "The user watered tomato plants on Monday.",
        "The user watered tomato plants on Wednesday.",
        "The user watered tomato plants on Friday."
    ]

    for content in test_memories:
        memory_store.add_memory(
            content=content,
            memory_types=["episodic"],
            metadata={"test_data": True}
        )

    replay = MemoryReplay(memory_store)
    replay.replay(apply=False)

finally:
    memory_store.connection.execute(
        """
        DELETE FROM memories
        WHERE metadata LIKE '%"test_data": true%'
        """
    )

    memory_store.connection.commit()
    memory_store.close()
