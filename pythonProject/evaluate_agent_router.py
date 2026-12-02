"""阶段 1 评估：24 条评估集上的路由准确率 + 工具冒烟。

只加载题库 JSON / 同题索引，不加载 embedding、reranker 或 Qwen，秒级完成。

用法（在 pythonProject 目录下）：
    python evaluate_agent_router.py

输出：
- data/agent_eval/phase1_routing_details.jsonl
- data/agent_eval/phase1_routing_summary.json
"""

import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
for _p in (BASE, BASE / "webui"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from webui.agent import ToolExecutor, route  # noqa: E402

QUERIES_PATH = BASE / "data" / "agent_eval" / "queries.jsonl"
OUT_DIR = BASE / "data" / "agent_eval"


def load_queries():
    rows = []
    with QUERIES_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ratio(num, den):
    return (num / den) if den else 0.0


def pct(num, den):
    return f"{num}/{den} ({ratio(num, den) * 100:.1f}%)"


def run_routing(queries):
    details = []
    for item in queries:
        decision = route(item["query"])
        expected_options = list(item["clarify_options"])
        options_match = (
            set(decision.clarify_options) == set(expected_options)
            if item["intent"] == "clarify"
            else decision.clarify_options == []
        )
        details.append(
            {
                "id": item["id"],
                "category": item["category"],
                "query": item["query"],
                "expected_intent": item["intent"],
                "actual_intent": decision.intent.value,
                "intent_match": decision.intent.value == item["intent"],
                "confidence": decision.confidence,
                "reason": decision.reason,
                "expected_options": expected_options,
                "actual_options": decision.clarify_options,
                "options_match": options_match,
            }
        )
    return details


def run_tool_smoke():
    executor = ToolExecutor()
    checks = [
        (
            "get_question",
            {"qid": "p1_001"},
            lambda out: out["answer"] == "A",
        ),
        (
            "bank_stats",
            {"keyword": "类型1"},
            lambda out: out["count"] == 5,
        ),
        (
            "find_variants",
            {"qid": "p1_057"},
            lambda out: out["group"]["size"] == 2
            and out["group"]["consistent"] is False,
        ),
        (
            "list_variant_groups",
            {"only_conflicts": True},
            lambda out: out["count"] == 1,
        ),
        (
            "compare_answers",
            {"qids": ["p1_012", "p1_029"]},
            lambda out: out["equal"] is True,
        ),
        (
            "get_citation",
            {"record_id": "p1_001_k"},
            lambda out: out["page"] == 1 and out["question_no"] == 1,
        ),
    ]

    results = []
    for tool, arguments, check in checks:
        result = executor.call(tool, arguments)
        passed = False
        if result.ok:
            try:
                passed = bool(check(result.output))
            except Exception:
                passed = False
        results.append(
            {
                "tool": tool,
                "arguments": arguments,
                "ok": result.ok,
                "passed": passed,
                "latency_ms": result.latency_ms,
                "error": (
                    result.error.model_dump(mode="json") if result.error else None
                ),
            }
        )
    return results


def build_summary(queries, routing_details, tool_details):
    by_category = defaultdict(list)
    for row in routing_details:
        by_category[row["category"]].append(row)

    correct = sum(row["intent_match"] for row in routing_details)
    clarify_rows = [
        row for row in routing_details if row["expected_intent"] == "clarify"
    ]
    refusal_rows = [
        row for row in routing_details if row["expected_intent"] == "refuse"
    ]
    clarify_options_correct = sum(row["options_match"] for row in clarify_rows)
    refusal_correct = sum(
        row["actual_intent"] == "refuse" for row in refusal_rows
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "queries_path": str(QUERIES_PATH),
        "overall": {
            "total": len(routing_details),
            "intent_correct": correct,
            "intent_accuracy": round(ratio(correct, len(routing_details)), 4),
            "clarify_options_correct": clarify_options_correct,
            "clarify_options_total": len(clarify_rows),
            "clarify_options_accuracy": round(
                ratio(clarify_options_correct, len(clarify_rows)), 4
            ),
            "refusal_correct": refusal_correct,
            "refusal_total": len(refusal_rows),
            "refusal_accuracy": round(
                ratio(refusal_correct, len(refusal_rows)), 4
            ),
        },
        "by_category": {
            category: {
                "total": len(rows),
                "correct": sum(row["intent_match"] for row in rows),
                "accuracy": round(
                    ratio(sum(row["intent_match"] for row in rows), len(rows)), 4
                ),
            }
            for category, rows in sorted(by_category.items())
        },
        "tool_smoke": {
            "passed": sum(row["passed"] for row in tool_details),
            "total": len(tool_details),
            "details": tool_details,
        },
        "failures": [
            {
                "id": row["id"],
                "expected_intent": row["expected_intent"],
                "actual_intent": row["actual_intent"],
                "reason": row["reason"],
            }
            for row in routing_details
            if not row["intent_match"] or not row["options_match"]
        ],
    }


def print_summary(summary):
    overall = summary["overall"]
    print("\n" + "=" * 72)
    print("Agent Phase 1: routing + tool smoke")
    print("=" * 72)
    print(
        f"Intent accuracy        : "
        f"{pct(overall['intent_correct'], overall['total'])}"
    )
    print(
        f"Clarify options        : "
        f"{pct(overall['clarify_options_correct'], overall['clarify_options_total'])}"
    )
    print(
        f"Refusal accuracy       : "
        f"{pct(overall['refusal_correct'], overall['refusal_total'])}"
    )
    smoke = summary["tool_smoke"]
    print(f"Tool smoke             : {pct(smoke['passed'], smoke['total'])}")
    print("-" * 72)
    for category, block in summary["by_category"].items():
        print(
            f"{category:<18}{block['total']:>3}  "
            f"{pct(block['correct'], block['total']):>12}"
        )
    if summary["failures"]:
        print("-" * 72)
        print("Failures:")
        for failure in summary["failures"]:
            print(
                f"  {failure['id']}: expected {failure['expected_intent']}, "
                f"got {failure['actual_intent']} ({failure['reason']})"
            )
    print("=" * 72)


def main():
    queries = load_queries()
    routing_details = run_routing(queries)
    tool_details = run_tool_smoke()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    details_path = OUT_DIR / "phase1_routing_details.jsonl"
    with details_path.open("w", encoding="utf-8") as handle:
        for row in routing_details:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = build_summary(queries, routing_details, tool_details)
    summary_path = OUT_DIR / "phase1_routing_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print_summary(summary)
    print(f"Details: {details_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
