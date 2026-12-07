
from long_term_memory import LongTermMemory


memory = LongTermMemory("test_memory.db")

# Create an episodic memory
episode_id = memory.add_memory(
    content="User learned Python loops on November 26.",
    memory_types=["episodic"],
    source_session_id="session_001"
)

# Create a semantic memory
fact_id = memory.add_memory(
    content="Python supports for loops and while loops.",
    memory_types=["semantic"]
)

# Create a procedural memory
procedure_id = memory.add_memory(
    content="Use practical examples when teaching Python loops.",
    memory_types=["procedural"]
)

# Connect the memories
memory.add_relationship(
    episode_id,
    fact_id,
    "demonstrates"
)

memory.add_relationship(
    episode_id,
    procedure_id,
    "supports_learning_strategy"
)

# Add evidence
memory.add_evidence(
    episode_id,
    source_type="conversation",
    source_reference="session_001",
    evidence_content="User explicitly discussed learning Python loops."
)

print("\nMEMORY COUNTS")
print(memory.get_memory_count())

print("\nSEARCH RESULTS")
for item in memory.search_memories("Python"):
    print(item)

print("\nRELATED MEMORIES")
for item in memory.get_related_memories(episode_id):
    print(item["content"], "->", item["relationship_type"])

memory.close()
