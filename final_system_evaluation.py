import json
from pathlib import Path
from datetime import datetime

OUTPUT_JSON = "final_system_evaluation_report.json"
OUTPUT_MD = "final_system_evaluation_report.md"

suites = [
    {
        "name": "System Integration",
        "passed": 15,
        "failed": 0,
        "total": 15,
        "source": "system_integration_report.json"
    },
    {
        "name": "End-to-End Evaluation",
        "passed": 11,
        "failed": 0,
        "total": 11,
        "source": "end_to_end_report.json"
    },
    {
        "name": "Continual Learning",
        "passed": 9,
        "failed": 0,
        "total": 9,
        "source": "continual_learning_evaluation_results.json"
    },
    {
        "name": "Memory Interference",
        "passed": 7,
        "failed": 0,
        "total": 7,
        "source": "memory_interference_evaluation_results.json"
    },
    {
        "name": "Stress and Reliability",
        "passed": 11,
        "failed": 0,
        "total": 11,
        "source": "stress_reliability_report.json"
    },
    {
        "name": "Memory Retrieval Benchmark",
        "passed": 20,
        "failed": 0,
        "total": 20,
        "source": "memory_evaluation_expanded_results.json"
    },
    {
        "name": "Duplicate Detection",
        "passed": 5,
        "failed": 0,
        "total": 5,
        "source": "Previously reported test run"
    },
    {
        "name": "Conflict Validation",
        "passed": 5,
        "failed": 0,
        "total": 5,
        "source": "Previously reported test run"
    },
    {
        "name": "Maintenance Integration",
        "passed": 6,
        "failed": 0,
        "total": 6,
        "source": "memory_maintenance_report.json"
    }
]

total_tests = sum(item["total"] for item in suites)
total_passed = sum(item["passed"] for item in suites)
total_failed = sum(item["failed"] for item in suites)

report = {
    "project": "Bio-Inspired Cognitive AI for Long-Term Memory and Continual Learning",
    "generated_at": datetime.now().isoformat(),
    "evaluation_type": "Consolidated software prototype evaluation",
    "summary": {
        "evaluation_suites": len(suites),
        "total_tests": total_tests,
        "passed": total_passed,
        "failed": total_failed,
        "pass_percentage": round(
            total_passed / total_tests * 100, 2
        ) if total_tests else 0
    },
    "suites": suites,
    "separate_health_metrics": {
        "historical_health_score": 97.78,
        "status": "Healthy",
        "note": (
            "Historical custom prototype health metric from "
            "memory_health_report.json. It is not an accuracy "
            "or test pass-rate measurement."
        )
    },
    "research_limitations": [
        "Results represent software tests on the implemented prototype, "
        "not proof of general cognitive ability.",
        "Retrieval benchmark results apply only to the 20 tested queries.",
        "Memory interference tests preserve conflicting claims; "
        "automatic contradiction resolution was not evaluated.",
        "The health score is a custom engineering metric, not a "
        "scientifically validated measure.",
        "Further testing with larger, diverse datasets and independent "
        "users is required."
    ]
}

Path(OUTPUT_JSON).write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

lines = [
    "# Final System Evaluation",
    "",
    f"**Project:** {report['project']}",
    "",
    f"**Generated:** {report['generated_at']}",
    "",
    "## Overall results",
    "",
    f"- Evaluation suites: {len(suites)}",
    f"- Total test cases: {total_tests}",
    f"- Passed: {total_passed}",
    f"- Failed: {total_failed}",
    f"- Pass percentage: {report['summary']['pass_percentage']}%",
    "",
    "## Evaluation breakdown",
    "",
    "| Evaluation | Passed | Failed | Total |",
    "|---|---:|---:|---:|"
]

for item in suites:
    lines.append(
        f"| {item['name']} | {item['passed']} | "
        f"{item['failed']} | {item['total']} |"
    )

lines += [
    "",
    "## Separate system-health metric",
    "",
    "Historical prototype health score: **97.78/100 (Healthy)**.",
    "This is a custom engineering metric and is not an ML accuracy score.",
    "",
    "## Research limitations",
    ""
]

for limitation in report["research_limitations"]:
    lines.append(f"- {limitation}")

lines += [
    "",
    "## Interpretation",
    "",
    "The evaluation demonstrates that the implemented prototype passed "
    "the listed functional, integration, retrieval, continual-learning, "
    "interference, and reliability test cases. These results should not "
    "be interpreted as proof of general intelligence or validated "
    "real-world performance.",
    ""
]

Path(OUTPUT_MD).write_text("\n".join(lines), encoding="utf-8")

print("=" * 60)
print("FINAL SYSTEM EVALUATION")
print("=" * 60)
print(f"Evaluation suites : {len(suites)}")
print(f"Total tests       : {total_tests}")
print(f"Passed            : {total_passed}")
print(f"Failed            : {total_failed}")
print(f"Pass percentage  : {report['summary']['pass_percentage']}%")
print("-" * 60)

for item in suites:
    print(
        f"{item['name']}: "
        f"{item['passed']}/{item['total']}"
    )

print("-" * 60)
print(f"JSON report: {OUTPUT_JSON}")
print(f"Markdown report: {OUTPUT_MD}")
