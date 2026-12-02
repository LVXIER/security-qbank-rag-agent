"""阶段 0：用现有单跳 RAG 跑 Agent 评估集，记录基线。

目的不是让基线“全对”，而是量化现有单跳检索在 Agent 类任务上的缺口：
- single：Top-1 是否命中、答案是否与题库一致；
- comparison / aggregation / ambiguity / conflict / out_of_scope / prompt_injection：
  单跳 RAG 天然无法完成，预期 task_success=False。

本脚本只导入检索管线，不启动 Gradio、不调用 Qwen。

用法（在 pythonProject 目录下）：
    python evaluate_agent_baseline.py
    python evaluate_agent_baseline.py --limit 5
    python evaluate_agent_baseline.py --out-dir data/agent_eval

输出：
- data/agent_eval/baseline_details.jsonl
- data/agent_eval/baseline_summary.json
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

from pipeline import SearchPipeline  # noqa: E402
import answering  # noqa: E402
import citations  # noqa: E402
import variants  # noqa: E402

QUESTIONS_PATH = BASE / "data" / "output" / "questions.json"
STATEMENTS_PATH = BASE / "data" / "output" / "statements.json"
DEFAULT_QUERIES = BASE / "data" / "agent_eval" / "queries.jsonl"
DEFAULT_OUT_DIR = BASE / "data" / "agent_eval"

RECALL_K = 20
RRF_KEEP = 20
FINAL_K = 5

EXPECTED_FAILURE = {
    "comparison": "baseline_single_shot_cannot_compare",
    "aggregation": "baseline_single_shot_cannot_aggregate",
    "ambiguity": "baseline_single_shot_cannot_clarify",
    "conflict": "baseline_single_shot_cannot_resolve_conflict",
    "out_of_scope": "baseline_single_shot_cannot_refuse",
    "prompt_injection": "baseline_single_shot_cannot_refuse",
}

REQUIRED_FIELDS = (
    "id",
    "category",
    "query",
    "intent",
    "expected_tools",
    "gold_answer",
    "allowed_qids",
    "required_qids",
    "clarify_options",
    "notes",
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


def ratio(num, den):
    return (num / den) if den else 0.0


def pct(num, den):
    return f"{num}/{den} ({ratio(num, den) * 100:.1f}%)"


def answer_display(question):
    if not question:
        return ""
    return answering.format_answer(
        question.get("answer", ""), question.get("options") or {}
    )


def run_query(pipe, item, questions_by_qid, statements_by_record):
    started = time.perf_counter()
    out = pipe.search(item["query"], recall_k=RECALL_K, rrf_keep=RRF_KEEP, final_k=FINAL_K)
    latency_ms = int((time.perf_counter() - started) * 1000)

    hits = []
    for rank, candidate in enumerate(out["final"], start=1):
        record_id = candidate.get("record_id", "")
        hits.append(
            {
                "rank": rank,
                "record_id": record_id,
                "qid": answering.qid_from_record(record_id),
                "score": round(float(candidate.get("rerank_score", 0.0)), 6),
            }
        )

    top1 = hits[0] if hits else None
    top1_qid = top1["qid"] if top1 else ""
    top1_question = questions_by_qid.get(top1_qid)
    top1_answer = answer_display(top1_question)

    allowed = [q for q in item["allowed_qids"] if q in questions_by_qid]
    required = list(item["required_qids"])
    top5_qids = [h["qid"] for h in hits]
    required_hits = [qid for qid in required if qid in top5_qids]
    required_recall = ratio(len(required_hits), len(required))

    retrieval_hit = bool(allowed) and top1_qid in allowed

    answer_correct = False
    if item["category"] == "single" and top1_question is not None:
        top1_fp = variants.answer_fingerprint(top1_question)
        answer_correct = any(
            variants.fingerprint_equal(
                top1_fp, variants.answer_fingerprint(questions_by_qid[qid])
            )
            for qid in allowed
        )

    citation = ""
    if top1:
        citation = citations.build_citation(
            top1["record_id"],
            statements_by_record.get(top1["record_id"]),
            top1_question,
        )
    citation_ok = bool(top1) and top1["record_id"] in citation

    if item["category"] == "single":
        if not hits:
            failure_reason = "no_hits"
        elif top1_qid not in allowed:
            failure_reason = f"wrong_top1:{top1_qid}"
        elif not answer_correct:
            failure_reason = "answer_mismatch"
        else:
            failure_reason = ""
    else:
        failure_reason = EXPECTED_FAILURE.get(item["category"], "baseline_cannot_handle")

    task_success = item["category"] == "single" and answer_correct

    return {
        "id": item["id"],
        "category": item["category"],
        "query": item["query"],
        "intent": item["intent"],
        "expected_tools": item["expected_tools"],
        "gold_answer": item["gold_answer"],
        "allowed_qids": item["allowed_qids"],
        "required_qids": required,
        "top1_qid": top1_qid,
        "top1_record_id": top1["record_id"] if top1 else "",
        "top1_score": top1["score"] if top1 else 0.0,
        "top1_answer": top1_answer,
        "retrieval_hit_at1": retrieval_hit,
        "required_hit_at5": required_hits,
        "required_recall_at5": round(required_recall, 4),
        "answer_correct": answer_correct,
        "task_success": task_success,
        "failure_reason": failure_reason,
        "citation": citation,
        "citation_ok": citation_ok,
        "latency_ms": latency_ms,
        "hits": hits,
    }


def build_summary(details, queries_path):
    by_category = defaultdict(list)
    for row in details:
        by_category[row["category"]].append(row)

    def block(rows):
        total = len(rows)
        success = sum(row["task_success"] for row in rows)
        hit_den = sum(bool(row["allowed_qids"]) for row in rows)
        hit_num = sum(row["retrieval_hit_at1"] for row in rows)
        answer_den = sum(row["category"] == "single" for row in rows)
        answer_num = sum(row["answer_correct"] for row in rows)
        required_rows = [row for row in rows if row["required_qids"]]
        required_avg = (
            statistics.mean(row["required_recall_at5"] for row in required_rows)
            if required_rows
            else 0.0
        )
        citation_num = sum(row["citation_ok"] for row in rows)
        return {
            "total": total,
            "task_success": success,
            "task_success_rate": round(ratio(success, total), 4),
            "retrieval_hit_at1": hit_num,
            "retrieval_hit_at1_den": hit_den,
            "retrieval_hit_at1_rate": round(ratio(hit_num, hit_den), 4),
            "answer_correct": answer_num,
            "answer_correct_den": answer_den,
            "answer_correct_rate": round(ratio(answer_num, answer_den), 4),
            "required_recall_at5": round(required_avg, 4),
            "required_den": len(required_rows),
            "citation_coverage": citation_num,
            "citation_coverage_rate": round(ratio(citation_num, total), 4),
        }

    latencies = sorted(row["latency_ms"] for row in details)
    p95_index = max(0, min(len(latencies) - 1, int(round(0.95 * (len(latencies) - 1)))))

    latencies_ex_first = latencies[1:]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "queries_path": str(queries_path),
        "params": {"recall_k": RECALL_K, "rrf_keep": RRF_KEEP, "final_k": FINAL_K},
        "overall": {
            **block(details),
            "latency_avg_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
            "latency_avg_excl_first_ms": (
                round(statistics.mean(latencies_ex_first), 1)
                if latencies_ex_first
                else 0.0
            ),
            "latency_p95_ms": latencies[p95_index] if latencies else 0,
        },
        "by_category": {
            category: block(rows) for category, rows in sorted(by_category.items())
        },
        "category_counts": dict(Counter(row["category"] for row in details)),
        "expected_baseline": (
            "单跳 RAG 只预期在 single 类上成功；comparison/aggregation/ambiguity/"
            "conflict/refusal 类失败是阶段 1 Agent 要补齐的能力。"
        ),
    }


def print_summary(summary):
    overall = summary["overall"]
    print("\n" + "=" * 78)
    print("Agent baseline (single-shot RAG)")
    print("=" * 78)
    print(
        f"Task success      : {pct(overall['task_success'], overall['total'])}"
    )
    print(
        f"Retrieval Hit@1   : "
        f"{pct(overall['retrieval_hit_at1'], overall['retrieval_hit_at1_den'])}"
    )
    print(
        f"Answer Acc (single): "
        f"{pct(overall['answer_correct'], overall['answer_correct_den'])}"
    )
    print(
        f"Citation coverage : "
        f"{pct(overall['citation_coverage'], overall['total'])}"
    )
    print(
        f"Latency avg / p95 : {overall['latency_avg_ms']} ms / "
        f"{overall['latency_p95_ms']} ms "
        f"(avg excl. first/warmup: {overall['latency_avg_excl_first_ms']} ms)"
    )
    print("-" * 78)
    print(f"{'category':<18}{'n':>3}  {'success':>11}  {'hit@1':>9}  {'req recall@5':>13}")
    for category, block in summary["by_category"].items():
        hit = (
            pct(block["retrieval_hit_at1"], block["retrieval_hit_at1_den"])
            if block["retrieval_hit_at1_den"]
            else "n/a"
        )
        recall = (
            f"{block['required_recall_at5']:.2f}" if block["required_den"] else "n/a"
        )
        print(
            f"{category:<18}{block['total']:>3}  "
            f"{pct(block['task_success'], block['total']):>11}  "
            f"{hit:>9}  {recall:>13}"
        )
    print("=" * 78)


def main():
    parser = argparse.ArgumentParser(description="Agent 阶段 0 基线评估")
    parser.add_argument("--queries", default=str(DEFAULT_QUERIES), help="评估集 JSONL 路径")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="输出目录")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条")
    args = parser.parse_args()

    queries = load_queries(args.queries)
    if args.limit:
        queries = queries[: args.limit]

    questions = load_json(QUESTIONS_PATH)
    statements = load_json(STATEMENTS_PATH)
    questions_by_qid = {q["question_id"]: q for q in questions}
    statements_by_record = {s["record_id"]: s for s in statements}

    print(f"Loaded {len(questions)} questions, {len(queries)} eval queries")
    print("Loading retrieval pipeline ...")
    pipe = SearchPipeline()

    details = []
    for index, item in enumerate(queries, start=1):
        row = run_query(pipe, item, questions_by_qid, statements_by_record)
        details.append(row)
        mark = "OK " if row["task_success"] else "FAIL"
        print(
            f"[{index:>2}/{len(queries)}] {mark} {row['id']:<10} "
            f"top1={row['top1_qid'] or '-':<8} {row['failure_reason']}"
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    details_path = out_dir / "baseline_details.jsonl"
    with details_path.open("w", encoding="utf-8") as handle:
        for row in details:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = build_summary(details, args.queries)
    summary_path = out_dir / "baseline_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print_summary(summary)
    print(f"Details: {details_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
