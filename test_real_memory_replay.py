
from long_term_memory import LongTermMemory
from memory_replay import MemoryReplay

memory_store = LongTermMemory()

try:
    replay = MemoryReplay(memory_store)
    result = replay.replay(apply=False)

    print("\nREAL MEMORY REPLAY TEST")
    print("Candidates:", len(result.get("candidates", [])))

finally:
    memory_store.close()
