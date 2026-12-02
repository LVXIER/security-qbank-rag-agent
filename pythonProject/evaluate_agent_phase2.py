"""阶段 2：24 条 Agent 评估集的端到端评估。

流程：route -> plan -> execute（真实工具，direct/ambiguity 会懒加载检索管线）
-> synthesize -> verify -> fallback。不调用 Qwen，答案由题库事实确定性组织。

用法（在 pythonProject 目录下）：
    python evaluate_agent_phase2.py
    python evaluate_agent_phase2.py --limit 5
    python evaluate_agent_phase2.py --ids single_001,cmp_001

输出：
- data/agent_eval/phase2_agent_details.jsonl
- data/agent_eval/phase2_agent_summary.json
- data/agent_eval/phase2_traces.jsonl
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

DEFAULT_QUERIES = BASE / "data" / "agent_eval" / "queries.jsonl"
DEFAULT_OUT_DIR = BASE / "data" / "agent_eval"
QUESTIONS_PATH = BASE / "data" / "output" / "questions.json"

EXPECTED_COUNTS = {"agg_001": 98, "agg_002": 1, "agg_003": 5, "agg_005": 4}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_queries(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_gold_letters(questions):
    return {
        question["question_id"]: normalize_letters(question.get("answer", ""))
        for question in questions
    }


def judge(item, result, gold_letters):
    """按类别判定任务是否成功；返回 (success, reason)。"""
    if not result.verification_ok:
        return False, "verification_failed: " + "；".join(result.verification_issues)

    category = item["category"]

    if category == "single":
        if not result.answer_qids:
            return False, "no_answer_qid"
        qid = result.answer_qids[0]
        if qid not in item["allowed_qids"]:
            return False, f"qid_not_allowed: {qid}"
        if result.answer_letters != gold_letters.get(qid):
            return False, (
                f"answer_letter_mismatch: {result.answer_letters} "
                f"!= {gold_letters.get(qid)}"
            )
        return True, ""

    if category == "comparison":
        missing = [qid for qid in item["required_qids"] if qid not in result.answer_qids]
        if missing:
            return False, "missing_qids: " + ",".join(missing)
        if item["id"] in ("cmp_001", "cmp_002"):
            if "一致" not in result.answer or "不一致" in result.answer:
                return False, "equality_marker_missing"
        return True, ""

    if category == "aggregation":
        if item["id"] == "agg_004":
            expected = set(item["required_qids"])
            if set(result.answer_qids) != expected:
                return False, "variant_group_qids_mismatch"
            if "3 组" not in result.answer:
                return False, "group_count_missing"
            return True, ""

        expected_count = EXPECTED_COUNTS[item["id"]]
        if len(result.answer_qids) != expected_count:
            return False, (
                f"count_mismatch: {len(result.answer_qids)} != {expected_count}"
            )
        if str(expected_count) not in result.answer:
            return False, "count_not_in_answer"
        if item["required_qids"]:
            missing = [qid for qid in item["required_qids"] if qid not in result.answer_qids]
            if missing:
                return False, "missing_qids: " + ",".join(missing)
        return True, ""

    if category == "ambiguity":
        if result.intent.value != "clarify":
            return False, "intent_not_clarify"
        if result.clarify_options != item["clarify_options"]:
            return False, "clarify_options_mismatch"
        if any(option not in result.answer for option in item["clarify_options"]):
            return False, "clarify_options_not_shown"
        return True, ""

    if category == "conflict":
        if item["id"] == "conf_003":
            if result.clarify_options != item["clarify_options"]:
                return False, "clarify_options_mismatch"
            return True, ""
        missing = [qid for qid in item["required_qids"] if qid not in result.answer_qids]
        if missing:
            return False, "missing_qids: " + ",".join(missing)
        marker = "不一致" if item["id"] == "conf_001" else "冲突"
        if marker not in result.answer:
            return False, f"marker_missing: {marker}"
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


def percentile(values, ratio):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((len(ordered) - 1) * ratio)))
    return float(ordered[index])


def rate_block(value, total):
    return {
        "count": value,
        "total": total,
        "rate": round(value / total, 4) if total else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="阶段 2 Agent 端到端评估")
    parser.add_argument("--limit", type=int, default=0, help="最多评估多少条，0 为全部")
    parser.add_argument("--ids", type=str, default="", help="逗号分隔的评估 id")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument(
        "--no-fallback", action="store_true", help="关闭校验失败后的回退"
    )
    args = parser.parse_args()

    items = load_queries(DEFAULT_QUERIES)
    if args.ids:
        wanted = {value.strip() for value in args.ids.split(",") if value.strip()}
        items = [item for item in items if item["id"] in wanted]
    if args.limit:
        items = items[: args.limit]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    details_path = out_dir / "phase2_agent_details.jsonl"
    summary_path = out_dir / "phase2_agent_summary.json"
    traces_path = out_dir / "phase2_traces.jsonl"

    gold_letters = build_gold_letters(load_json(QUESTIONS_PATH))
    executor = ToolExecutor()
    runner = AgentRunner(
        executor=executor, enable_fallback=not args.no_fallback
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

    print(f"评估 {len(items)} 条查询（首次检索会加载 embedding/reranker）...")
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
                f"[{index:2}/{len(items)}] {item['id']:10} "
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
        "config": {
            "fallback": not args.no_fallback,
            "llm_used": False,
            "queries": [item["id"] for item in items],
        },
        "total": total,
        "success": rate_block(success_count, total),
        "intent_accuracy": rate_block(intent_ok, total),
        "tool_coverage": rate_block(tool_ok, total),
        "verification_pass": rate_block(verification_ok, total),
        "fallback": {
            "used": fallback_count,
            "total": total,
            "rate": round(fallback_count / total, 4) if total else 0.0,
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
                "rate": round(stats["success"] / stats["total"], 4)
                if stats["total"]
                else 0.0,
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
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print()
    print(
        f"成功率: {success_count}/{total} "
        f"({summary['success']['rate'] * 100:.1f}%)"
    )
    print(
        f"意图准确率: {intent_ok}/{total}；工具覆盖: {tool_ok}/{total}；"
        f"校验通过: {verification_ok}/{total}；回退: {fallback_count}"
    )
    print(
        f"延迟 avg={avg_latency:.0f}ms（去掉首条 {avg_excl_first:.0f}ms），"
        f"p95={percentile(latencies, 0.95):.0f}ms"
    )
    for category, stats in sorted(category_stats.items()):
        print(
            f"  {category:16} {stats['success']}/{stats['total']} "
            f"({stats['success'] / stats['total'] * 100:.0f}%)"
        )
    if summary["failures"]:
        print("失败:")
        for failure in summary["failures"]:
            print(f"  - {failure['id']}: {failure['reason']}")
    print(f"\n明细: {details_path}")
    print(f"汇总: {summary_path}")
    print(f"trace: {traces_path}")


if __name__ == "__main__":
    main()
