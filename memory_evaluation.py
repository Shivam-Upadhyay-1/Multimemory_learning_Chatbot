
import json
from datetime import datetime

from long_term_memory import LongTermMemory
from memory_retrieval import MemoryRetrievalEngine


class MemoryEvaluator:

    def __init__(self):
        self.memory_store = LongTermMemory()
        self.retrieval = MemoryRetrievalEngine(self.memory_store)

        self.test_cases = [
            {
                "query": "What am I learning?",
                "expected": ["python"],
                "irrelevant": ["gardening"]
            },
            {
                "query": "What project am I building?",
                "expected": ["AI memory", "research project"],
                "irrelevant": ["gardening"]
            },
            {
                "query": "What do I know about gardening?",
                "expected": ["gardening", "vegetables"],
                "irrelevant": ["python"]
            },
            {
                "query": "What do I grow in small pots?",
                "expected": ["vegetables", "pots", "balcony"],
                "irrelevant": ["python"]
            },
            {
                "query": "Which programming language am I studying?",
                "expected": ["python"],
                "irrelevant": ["gardening"]
            },
            {
                "query": "Tell me about my current research work.",
                "expected": ["AI memory", "research project"],
                "irrelevant": ["gardening"]
            },
            {
                "query": "What plants or crops am I growing?",
                "expected": ["vegetables"],
                "irrelevant": ["python"]
            },
            {
                "query": "Where do I grow my vegetables?",
                "expected": ["balcony", "pots"],
                "irrelevant": ["python"]
            },
            {
                "query": "Am I learning Python?",
                "expected": ["python"],
                "irrelevant": ["gardening"]
            },
            {
                "query": "What is the main subject of my research project?",
                "expected": ["AI memory"],
                "irrelevant": ["gardening"]
            },
            {
                "query": "What kind of gardening am I learning?",
                "expected": ["gardening", "vegetables"],
                "irrelevant": ["python"]
            },
            {
                "query": "Do I grow vegetables in containers?",
                "expected": ["vegetables", "pots"],
                "irrelevant": ["python"]
            },
            {
                "query": "What activities am I currently learning?",
                "expected": ["python", "gardening"],
                "irrelevant": []
            },
            {
                "query": "Tell me about my interests in technology.",
                "expected": ["AI memory", "research project"],
                "irrelevant": ["gardening"]
            },
            {
                "query": "What is the capital of France?",
                "expected": [],
                "irrelevant": ["python", "gardening", "AI memory"]
            },
            {
                "query": "Explain how photosynthesis works.",
                "expected": [],
                "irrelevant": ["python", "AI memory"]
            },
            {
                "query": "What is my favourite programming language?",
                "expected": [],
                "irrelevant": []
            },
            {
                "query": "What is my favourite vegetable?",
                "expected": [],
                "irrelevant": []
            },
            {
                "query": "Which university do I attend?",
                "expected": [],
                "irrelevant": []
            },
            {
                "query": "What is my age?",
                "expected": [],
                "irrelevant": []
            }
        ]

    @staticmethod
    def contains_expected(content, expected):
        content = content.lower()
        return any(term.lower() in content for term in expected)

    @staticmethod
    def contains_irrelevant(content, irrelevant):
        content = content.lower()
        return any(term.lower() in content for term in irrelevant)

    def evaluate_retrieval(self, top_k=5):

        results = []
        total_recall = 0
        queries_with_expected = 0
        successful_queries = 0
        total_irrelevant_matches = 0

        for index, test_case in enumerate(self.test_cases, start=1):

            query = test_case["query"]
            expected = test_case["expected"]
            irrelevant = test_case["irrelevant"]

            retrieved = self.retrieval.search(
                query,
                top_k=top_k
            )

            retrieved_memories = []

            for item in retrieved:
                retrieved_memories.append({
                    "memory_id": item.get("memory_id"),
                    "content": item.get("content"),
                    "similarity": item.get("similarity"),
                    "adjusted_score": item.get("adjusted_score")
                })

            retrieved_content = [
                item["content"] or ""
                for item in retrieved_memories
            ]

            combined_content = " ".join(retrieved_content).lower()

            # Relevant-memory recall
            if expected:
                queries_with_expected += 1

                matched_terms = [
                    term for term in expected
                    if term.lower() in combined_content
                ]

                recall = len(matched_terms) / len(expected)
                total_recall += recall

                success = recall == 1.0

            else:
                matched_terms = []
                recall = None

                # Unsupported questions should not retrieve memories.
                success = len(retrieved_memories) == 0

            # Count explicitly identified irrelevant results.
            irrelevant_matches = [
                item["content"]
                for item in retrieved_memories
                if self.contains_irrelevant(
                    item["content"] or "",
                    irrelevant
                )
            ]

            total_irrelevant_matches += len(irrelevant_matches)

            # Any retrieval for an unsupported query is a false positive.
            false_positive = (
                len(retrieved_memories) > 0
                if not expected
                else False
            )

            if success:
                successful_queries += 1

            result = {
                "test_number": index,
                "query": query,
                "expected": expected,
                "matched_terms": matched_terms,
                "recall": recall,
                "retrieved_count": len(retrieved_memories),
                "retrieved_memories": retrieved_memories,
                "irrelevant_matches": irrelevant_matches,
                "false_positive": false_positive,
                "success": success
            }

            results.append(result)

            print("\n" + "=" * 70)
            print(f"TEST {index}: {query}")
            print("=" * 70)

            print("Expected:", expected)
            print("Matched:", matched_terms)
            print("Recall:", recall)
            print("Retrieved memories:", len(retrieved_memories))

            for memory in retrieved_memories:
                print(
                    f"  - {memory['content']}\n"
                    f"    Similarity: {memory['similarity']}\n"
                    f"    Adjusted score: {memory['adjusted_score']}"
                )

            print("Irrelevant matches:", len(irrelevant_matches))
            print("False positive:", false_positive)
            print("Success:", success)

        # Overall metrics
        unsupported_queries = [
            item for item in results
            if not item["expected"]
        ]

        false_positive_queries = sum(
            item["false_positive"]
            for item in unsupported_queries
        )

        metrics = {
            "evaluation_date": datetime.now().isoformat(),
            "total_test_cases": len(results),
            "queries_with_expected_memories": queries_with_expected,
            "unsupported_queries": len(unsupported_queries),
            "mean_keyword_recall": (
                total_recall / queries_with_expected
                if queries_with_expected else 0
            ),
            "average_irrelevant_matches": (
                total_irrelevant_matches / len(results)
                if results else 0
            ),
            "successful_queries": successful_queries,
            "success_rate": (
                successful_queries / len(results)
                if results else 0
            ),
            "false_positive_queries": false_positive_queries,
            "unsupported_query_accuracy": (
                (len(unsupported_queries) - false_positive_queries)
                / len(unsupported_queries)
                if unsupported_queries else 1.0
            ),
            "results": results
        }

        output_file = "memory_evaluation_expanded_results.json"

        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=4, ensure_ascii=False)

        print("\n" + "=" * 70)
        print("FINAL EVALUATION")
        print("=" * 70)

        print(f"Total test cases: {metrics['total_test_cases']}")
        print(
            "Queries with expected memories:",
            metrics["queries_with_expected_memories"]
        )
        print(
            "Unsupported queries:",
            metrics["unsupported_queries"]
        )
        print(
            f"Mean keyword recall: "
            f"{metrics['mean_keyword_recall']:.4f}"
        )
        print(
            f"Average irrelevant matches: "
            f"{metrics['average_irrelevant_matches']:.4f}"
        )
        print(
            f"Successful queries: "
            f"{metrics['successful_queries']}/"
            f"{metrics['total_test_cases']}"
        )
        print(
            f"Success rate: "
            f"{metrics['success_rate']:.2%}"
        )
        print(
            f"False-positive queries: "
            f"{metrics['false_positive_queries']}"
        )
        print(
            f"Unsupported-query accuracy: "
            f"{metrics['unsupported_query_accuracy']:.2%}"
        )

        print(f"\nDetailed results saved to: {output_file}")

        return metrics

    def close(self):
        self.retrieval.close()
        self.memory_store.close()


if __name__ == "__main__":

    evaluator = MemoryEvaluator()

    try:
        evaluator.evaluate_retrieval(top_k=5)

    finally:
        evaluator.close()
