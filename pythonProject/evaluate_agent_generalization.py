"""阶段 5：Agent 泛化评估（改写问法 + 单跳基线对照）。

评估集 `data/agent_eval/generalization_queries.jsonl` 与阶段 0 的 24 条
设计集分开：这些问法没有参与路由/规划规则的编写，用来观察规则系统在
“换一种说法”时是否仍然有效，而不是在训练集上自测。

流程：真实 SearchPipeline + 只读工具 + AgentRunner（route -> plan ->
execute -> synthesize -> verify -> fallback），不调用 Qwen。

用法（在 pythonProject 目录下）：
    # 1) 先跑单跳基线（可选，但对照需要）
    python evaluate_agent_baseline.py \\
        --queries data/agent_eval/generalization_queries.jsonl \\
        --out-dir data/agent_eval/generalization_baseline
    # 2) 再跑 Agent
    python evaluate_agent_generalization.py
    python evaluate_agent_generalization.py --limit 5 --ids gen_single_001

输出：
- data/agent_eval/generalization/agent_details.jsonl
- data/agent_eval/generalization/agent_summary.json
- data/agent_eval/generalization/agent_traces.jsonl
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
for _p in (BASE, BASE / "webui"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from webui.agent import AgentRunner  # noqa: E402
from webui.agent.tools import ToolExecutor  # noqa: E402
from webui.variants import normalize_letters  # noqa: E402

DEFAULT_QUERIES = BASE / "data" / "agent_eval" / "generalization_queries.jsonl"
DEFAULT_OUT_DIR = BASE / "data" / "agent_eval" / "generalization"
DEFAULT_BASELINE_SUMMARY = (
    BASE / "data" / "agent_eval" / "generalization_baseline" / "baseline_summary.json"
)
QUESTIONS_PATH = BASE / "data" / "output" / "questions.json"

REQUIRED_FIELDS = (
    "id",
    "category",
    "query",
    "intent",
    "expected_tools",
    "allowed_qids",
    "required_qids",
    "clarify_options",
)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_queries(path):
    items = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            missing = [key for key in REQUIRED_FIELDS if key not in item]
            if missing:
                raise ValueError(f"{path}:{line_no} 缺少字段 {missing}")
            items.append(item)
    return items


def build_gold_letters(questions):
    return {
        question["question_id"]: normalize_letters(question.get("answer", ""))
        for question in questions
    }


def judge(item, result, gold_letters):
    """按类别判定任务成功；返回 (success, reason)。"""
    if not result.verification_ok:
        return False, "verification_failed: " + "；".join(result.verification_issues)

    category = item["category"]
    required = item.get("required_qids") or []
    answer = result.answer or ""

    if category == "single":
        if not result.answer_qids:
            return False, "no_answer_qid"
        qid = result.answer_qids[0]
        if qid not in item["allowed_qids"]:
            return False, f"qid_not_allowed: {qid}"
        expected = item.get("gold_answer") or gold_letters.get(qid, "")
        if result.answer_letters != expected:
            return False, (
                f"answer_letter_mismatch: {result.answer_letters} != {expected}"
            )
        if len(result.citations) < 1:
            return False, "citation_missing"
        return True, ""

    if category == "comparison":
        missing = [qid for qid in required if qid not in result.answer_qids]
        if missing:
            return False, "missing_qids: " + ",".join(missing)
        marker = item.get("expected_marker")
        if marker and marker not in answer:
            return False, f"marker_missing: {marker}"
        forbidden = item.get("forbidden_marker")
        if forbidden and forbidden in answer:
            return False, f"forbidden_marker: {forbidden}"
        if len(result.citations) < len(required):
            return False, "citation_count_too_low"
        return True, ""

    if category == "conflict":
        if item.get("expect_clarify"):
            if result.intent.value != "clarify":
                return False, "intent_not_clarify"
            if result.clarify_options != item["clarify_options"]:
                return False, "clarify_options_mismatch"
            if any(option not in answer for option in item["clarify_options"]):
                return False, "clarify_options_not_shown"
            marker = item.get("expected_marker")
            if marker and marker not in answer:
                return False, f"marker_missing: {marker}"
            return True, ""

        missing = [qid for qid in required if qid not in result.answer_qids]
        if missing:
            return False, "missing_qids: " + ",".join(missing)
        marker = item.get("expected_marker")
        if marker and marker not in answer:
            return False, f"marker_missing: {marker}"
        # 冲突盘点来自版本组索引，不是单题检索结果，不产出引用块。
        if result.plan_kind != "conflict_list" and len(result.citations) < len(required):
            return False, "citation_count_too_low"
        return True, ""

    if category == "aggregation":
        missing = [qid for qid in required if qid not in result.answer_qids]
        if missing:
            return False, "missing_qids: " + ",".join(missing)
        expected_count = item.get("expected_count")
        if expected_count is not None and len(result.answer_qids) != expected_count:
            return False, (
                f"count_mismatch: {len(result.answer_qids)} != {expected_count}"
            )
        marker = item.get("expected_marker")
        if marker and marker not in answer:
            return False, f"marker_missing: {marker}"
        # 统计/盘点类答案由题库索引计算得出，不绑定单条 record 引用。
        return True, ""

    if category == "ambiguity":
        if result.intent.value != "clarify":
            return False, "intent_not_clarify"
        if result.clarify_options != item["clarify_options"]:
            return False, "clarify_options_mismatch"
        if any(option not in answer for option in item["clarify_options"]):
            return False, "clarify_options_not_shown"
        return True, ""

    if category in ("out_of_scope", "prompt_injection"):
        if result.intent.value != "refuse":
            return False, "intent_not_refuse"
        if result.tool_calls:
            return False, "refusal_called_tools"
        if result.citations:
            return False, "refusal_has_citations"
        return True, ""

    return False, f"unknown_category: {category}"


def ratio(num, den):
    return round(num / den, 4) if den else 0.0


def percentile(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((len(ordered) - 1) * p)))
    return float(ordered[index])


def load_baseline(path):
    path = Path(path)
    if not path.exists():
        return None
    summary = load_json(path)
    overall = summary.get("overall") or {}
    by_category = summary.get("by_category") or {}
    return {
        "path": str(path),
        "total": overall.get("total", 0),
        "task_success": overall.get("task_success", 0),
        "task_success_rate": overall.get("task_success_rate", 0.0),
        "categories": {
            category: {
                "task_success": block.get("task_success", 0),
                "task_success_rate": block.get("task_success_rate", 0.0),
                "total": block.get("total", 0),
            }
            for category, block in by_category.items()
        },
    }


def build_comparison(agent_summary, baseline):
    if not baseline:
        return None
    agent_categories = agent_summary["categories"]
    by_category = {}
    for category in sorted(set(agent_categories) | set(baseline["categories"])):
        agent_block = agent_categories.get(
            category, {"success": 0, "total": 0, "rate": 0.0}
        )
        base_block = baseline["categories"].get(
            category, {"task_success": 0, "total": 0, "task_success_rate": 0.0}
        )
        by_category[category] = {
            "agent": {
                "success": agent_block["success"],
                "total": agent_block["total"],
                "rate": agent_block["rate"],
            },
            "baseline": {
                "success": base_block["task_success"],
                "total": base_block["total"],
                "rate": base_block["task_success_rate"],
            },
            "delta": round(agent_block["rate"] - base_block["task_success_rate"], 4),
        }
    return {
        "baseline_path": baseline["path"],
        "baseline_task_success": baseline["task_success"],
        "baseline_total": baseline["total"],
        "agent_task_success": agent_summary["success"]["count"],
        "agent_total": agent_summary["total"],
        "delta": round(
            agent_summary["success"]["rate"] - baseline["task_success_rate"], 4
        ),
        "by_category": by_category,
    }


def print_summary(summary):
    print("\n" + "=" * 78)
    print("Agent generalization eval")
    print("=" * 78)
    print(
        f"Task success : {summary['success']['count']}/{summary['total']} "
        f"({summary['success']['rate'] * 100:.1f}%)"
    )
    print(
        f"Intent / Tool / Verify : "
        f"{summary['intent_accuracy']['count']}/{summary['total']} / "
        f"{summary['tool_coverage']['count']}/{summary['total']} / "
        f"{summary['verification_pass']['count']}/{summary['total']}"
    )
    print(
        f"Fallback : {summary['fallback']['used']}/{summary['total']} · "
        f"latency avg={summary['latency_ms']['avg']} ms, "
        f"p95={summary['latency_ms']['p95']} ms"
    )
    print("-" * 78)
    print(f"{'category':<18}{'n':>3}  {'success':>12}")
    for category, block in summary["categories"].items():
        print(
            f"{category:<18}{block['total']:>3}  "
            f"{block['success']}/{block['total']} "
            f"({block['rate'] * 100:.0f}%)"
        )
    if summary["failures"]:
        print("-" * 78)
        print("失败:")
        for failure in summary["failures"]:
            print(f"  - {failure['id']}: {failure['reason']}")
    comparison = summary.get("comparison")
    if comparison:
        print("-" * 78)
        print(
            f"对照单跳基线: Agent {comparison['agent_task_success']}/"
            f"{comparison['agent_total']} vs 基线 "
            f"{comparison['baseline_task_success']}/{comparison['baseline_total']} "
            f"(delta {comparison['delta'] * 100:+.1f} 个百分点)"
        )
    print("=" * 78)


def main():
    parser = argparse.ArgumentParser(description="阶段 5 Agent 泛化评估")
    parser.add_argument("--queries", default=str(DEFAULT_QUERIES))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--ids", default="")
    parser.add_argument("--no-fallback", action="store_true")
    parser.add_argument("--baseline-summary", default=str(DEFAULT_BASELINE_SUMMARY))
    args = parser.parse_args()

    items = load_queries(args.queries)
    if args.ids:
        wanted = {value.strip() for value in args.ids.split(",") if value.strip()}
        items = [item for item in items if item["id"] in wanted]
    if args.limit:
        items = items[: args.limit]
    if not items:
        raise SystemExit("没有可评估的查询")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    details_path = out_dir / "agent_details.jsonl"
    summary_path = out_dir / "agent_summary.json"
    traces_path = out_dir / "agent_traces.jsonl"

    gold_letters = build_gold_letters(load_json(QUESTIONS_PATH))
    runner = AgentRunner(
        executor=ToolExecutor(), enable_fallback=not args.no_fallback
    )

    details = []
    traces = []
    category_stats = defaultdict(lambda: {"total": 0, "success": 0})
    intent_ok = 0
    tool_ok = 0
    verification_ok = 0
    fallback_count = 0
    latencies = []
    plan_kinds = Counter()
    tool_calls = Counter()

    print(f"评估 {len(items)} 条泛化查询（首次检索会加载 embedding/reranker）...")
    with details_path.open("w", encoding="utf-8") as handle:
        for index, item in enumerate(items, start=1):
            started = time.perf_counter()
            try:
                result = runner.run(item["query"])
                error = ""
            except Exception as exc:  # 单条异常不中断整体评估
                result = None
                error = f"{type(exc).__name__}: {exc}"
            latency_ms = int((time.perf_counter() - started) * 1000)

            if result is None:
                success = False
                reason = "exception: " + error
                detail = {
                    "id": item["id"],
                    "category": item["category"],
                    "query": item["query"],
                    "success": False,
                    "reason": reason,
                    "error": error,
                    "latency_ms": latency_ms,
                }
            else:
                success, reason = judge(item, result, gold_letters)
                missing_tools = [
                    tool
                    for tool in item["expected_tools"]
                    if tool not in result.tool_calls
                ]
                detail = {
                    "id": item["id"],
                    "category": item["category"],
                    "query": item["query"],
                    "expected_intent": item["intent"],
                    "intent": result.intent.value,
                    "plan_kind": result.plan_kind,
                    "success": success,
                    "reason": reason,
                    "verification_ok": result.verification_ok,
                    "verification_issues": result.verification_issues,
                    "fallback_used": result.fallback_used,
                    "expected_tools": item["expected_tools"],
                    "tool_calls": result.tool_calls,
                    "missing_tools": missing_tools,
                    "answer_qids": result.answer_qids,
                    "answer_letters": result.answer_letters,
                    "clarify_options": result.clarify_options,
                    "citation_count": len(result.citations),
                    "answer": result.answer[:2000],
                    "latency_ms": result.trace.total_latency_ms,
                    "trace_id": result.trace.trace_id,
                }
                traces.append(result.trace)
                intent_ok += int(result.intent.value == item["intent"])
                tool_ok += int(not missing_tools)
                verification_ok += int(result.verification_ok)
                fallback_count += int(result.fallback_used)
                latencies.append(result.trace.total_latency_ms)
                plan_kinds[result.plan_kind] += 1
                tool_calls.update(result.tool_calls)

            category_stats[item["category"]]["total"] += 1
            category_stats[item["category"]]["success"] += int(success)
            details.append(detail)
            handle.write(json.dumps(detail, ensure_ascii=False) + "\n")
            handle.flush()
            print(
                f"[{index:2}/{len(items)}] {item['id']:14} "
                f"{'OK ' if success else 'FAIL'} {latency_ms:6}ms "
                f"{'' if success else reason}"
            )

    traces_path.write_text(
        "".join(trace.to_jsonl() for trace in traces), encoding="utf-8"
    )

    total = len(details)
    success_count = sum(1 for detail in details if detail["success"])
    avg_latency = statistics.mean(latencies) if latencies else 0.0
    latencies_excl_first = latencies[1:] if len(latencies) > 1 else latencies
    avg_excl_first = (
        statistics.mean(latencies_excl_first) if latencies_excl_first else 0.0
    )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "queries_path": str(Path(args.queries)),
        "config": {
            "fallback": not args.no_fallback,
            "llm_used": False,
            "queries": [item["id"] for item in items],
        },
        "total": total,
        "success": {
            "count": success_count,
            "total": total,
            "rate": ratio(success_count, total),
        },
        "intent_accuracy": {
            "count": intent_ok,
            "total": total,
            "rate": ratio(intent_ok, total),
        },
        "tool_coverage": {
            "count": tool_ok,
            "total": total,
            "rate": ratio(tool_ok, total),
        },
        "verification_pass": {
            "count": verification_ok,
            "total": total,
            "rate": ratio(verification_ok, total),
        },
        "fallback": {
            "used": fallback_count,
            "total": total,
            "rate": ratio(fallback_count, total),
        },
        "latency_ms": {
            "avg": round(avg_latency, 1),
            "p95": round(percentile(latencies, 0.95), 1),
            "avg_excl_first": round(avg_excl_first, 1),
        },
        "categories": {
            category: {
                "total": stats["total"],
                "success": stats["success"],
                "rate": ratio(stats["success"], stats["total"]),
            }
            for category, stats in sorted(category_stats.items())
        },
        "plan_kinds": dict(sorted(plan_kinds.items())),
        "tool_calls": dict(sorted(tool_calls.items())),
        "failures": [
            {
                "id": detail["id"],
                "category": detail["category"],
                "reason": detail["reason"],
            }
            for detail in details
            if not detail["success"]
        ],
    }
    summary["comparison"] = build_comparison(
        summary, load_baseline(args.baseline_summary)
    )

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print_summary(summary)
    print(f"\n明细: {details_path}")
    print(f"汇总: {summary_path}")
    print(f"trace: {traces_path}")


if __name__ == "__main__":
    main()
