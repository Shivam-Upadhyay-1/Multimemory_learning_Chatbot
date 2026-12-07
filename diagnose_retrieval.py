import os
import tempfile

from long_term_memory import LongTermMemory
from memory_retrieval import MemoryRetrievalEngine


with tempfile.TemporaryDirectory(prefix="retrieval_debug_") as folder:

    db_path = os.path.join(folder, "test.db")
    index_path = os.path.join(folder, "embeddings.db")

    store = LongTermMemory(db_path)

    retrieval = MemoryRetrievalEngine(
        memory_store=store,
        embedding_model="nomic-embed-text",
        index_database=index_path,
        llm_model="qwen3.5:4b",
        ollama_url="http://localhost:11434"
    )

    try:
        memory_id = store.add_memory(
            content=(
                "I am learning Rust programming. "
                "Rust uses ownership and borrowing to manage memory."
            ),
            memory_types=["semantic"],
            importance=0.8,
            confidence=0.9
        )

        query = "Explain Rust ownership and borrowing."

        print("\nMEMORY STORED:")
        print(store.get_memory(memory_id))

        print("\nTEST 1: RETRIEVAL WITHOUT ANSWERABILITY FILTER")

        results_without = retrieval.search(
            query=query,
            top_k=10,
            min_similarity=0.0,
            use_answerability=False
        )

        for item in results_without:
            print({
                "content": item["content"],
                "similarity": item.get("similarity"),
                "adjusted_score": item.get("adjusted_score")
            })

        print("\nTEST 2: RETRIEVAL WITH ANSWERABILITY FILTER")

        results_with = retrieval.search(
            query=query,
            top_k=10,
            min_similarity=0.0,
            use_answerability=True
        )

        for item in results_with:
            print({
                "content": item["content"],
                "similarity": item.get("similarity"),
                "adjusted_score": item.get("adjusted_score")
            })

        print("\nTEST 3: RUNTIME SCORE THRESHOLD")

        for item in results_without:
            score = item.get(
                "adjusted_score",
                item.get("similarity", 0)
            )
            print(
                f"Score: {score:.4f} | "
                f"Passes 0.60: {score >= 0.60}"
            )

    finally:
        retrieval.close()
        store.close()
