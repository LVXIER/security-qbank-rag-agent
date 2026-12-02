"""答案级评估：检索 Top-1 是否给出题库答案，以及 Qwen 实际输出是否正确。

与 evaluate.py 的区别：
- evaluate.py 只评估检索（Recall/MRR），用的是 ms-marco 重排；
- 本脚本走页面同款 pipeline.SearchPipeline（bge-reranker-v2-m3），
  比较“答案文本指纹”而不是 record_id，因此同题版本选项顺序不同也能判对。

用法（在 pythonProject 目录下）：
    python evaluate_answers.py                 # 98 题全量，含 Qwen 生成
    python evaluate_answers.py --no-llm        # 只评估检索→答案，不调用 Qwen
    python evaluate_answers.py --limit 10      # 只跑前 10 题
    python evaluate_answers.py --resume        # 跳过 details 里已完成的题

输出：
- eval_answers_details.json / eval_answers_details_no_llm.json
- eval_answers_summary.json / eval_answers_summary_no_llm.json
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import json
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
for _p in (BASE, BASE / "webui"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from pipeline import SearchPipeline  # noqa: E402
from llm_client import QwenClient  # noqa: E402
import answering  # noqa: E402
import citations  # noqa: E402
import prompts  # noqa: E402
import variants  # noqa: E402

QUESTIONS_PATH = BASE / "data" / "output" / "questions.json"
STATEMENTS_PATH = BASE / "data" / "output" / "statements.json"

RECALL_K = 20
RRF_KEEP = 20
SCORE_THRESHOLD = 0.5
LLM_MAX_TOKENS = 512


# ============ 工具 ============

def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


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


# ============ 单题评估 ============

def evaluate_one(question, pipeline, qwen, by_qid, questions_by_id, statements, args):
    start = time.time()
    gold_fp = variants.answer_fingerprint(question)
    detail = {
        "question_id": question["question_id"],
        "query": question.get("query", ""),
        "question_type": question.get("question_type", "unknown"),
        "gold_answer": answer_display(question),
        "gold_letters": question.get("answer", ""),
        "gold_data_issue": gold_fp[0] == "letter",
        "top1_record_id": None,
        "top1_qid": None,
        "top1_answer": "",
        "top1_score": None,
        "top_k_ids": [],
        "retrieval_hit1": False,
        "retrieval_hitk": False,
        "answer_correct1": False,
        "answer_correctk": False,
        "variant_rescue": False,
        "conflict": False,
        "group_qids": [],
        "action": "none",
        "skip_reason": "",
        "pred_letters": "",
        "llm_correct": None,
        "llm_matches_bank": None,
        "system_correct": False,
        "citation_ok": False,
        "llm_text": "",
        "llm_error": "",
        "error": "",
        "elapsed": 0.0,
    }

    out = pipeline.search(
        question.get("query", ""),
        recall_k=RECALL_K,
        rrf_keep=RRF_KEEP,
        final_k=args.top_k,
    )
    final = out.get("final") or []
    detail["top_k_ids"] = [c.get("record_id", "") for c in final]
    if not final:
        detail["error"] = "no_results"
        detail["elapsed"] = round(time.time() - start, 2)
        return detail

    top = final[0]
    top1_rid = top.get("record_id", "")
    top1_qid = answering.qid_from_record(top1_rid)
    top1_q = questions_by_id.get(top1_qid)
    top1_fp = variants.answer_fingerprint(top1_q) if top1_q else None

    detail.update(
        {
            "top1_record_id": top1_rid,
            "top1_qid": top1_qid,
            "top1_answer": answer_display(top1_q),
            "top1_score": float(top.get("rerank_score", 0.0)),
        }
    )

    gold_ids = set(question.get("gold_doc_ids") or [])
    detail["retrieval_hit1"] = top1_rid in gold_ids
    detail["retrieval_hitk"] = any(rid in gold_ids for rid in detail["top_k_ids"])

    detail["answer_correct1"] = bool(
        top1_fp and variants.fingerprint_equal(top1_fp, gold_fp)
    )
    detail["answer_correctk"] = detail["answer_correct1"]
    if not detail["answer_correctk"]:
        for c in final:
            cand = questions_by_id.get(answering.qid_from_record(c.get("record_id", "")))
            if cand and variants.fingerprint_equal(
                variants.answer_fingerprint(cand), gold_fp
            ):
                detail["answer_correctk"] = True
                break
    detail["variant_rescue"] = detail["answer_correct1"] and not detail["retrieval_hit1"]

    group = by_qid.get(top1_qid)
    detail["conflict"] = bool(group and not group.consistent)
    detail["group_qids"] = list(group.qids) if group else []

    action, reason = answering.decide_llm(
        detail["top1_score"], detail["conflict"], args.use_llm, SCORE_THRESHOLD
    )
    detail["action"] = action
    detail["skip_reason"] = reason

    system_fp = None
    if action == "llm" and top1_q is not None:
        reference = prompts.build_reference(top1_rid, top1_q)
        messages = [
            {"role": "system", "content": prompts.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": prompts.build_user_message(question.get("query", ""), reference),
            },
        ]
        try:
            llm_text = qwen.complete(
                messages,
                temperature=args.temperature,
                max_tokens=LLM_MAX_TOKENS,
            )
            detail["llm_text"] = (llm_text or "")[:500]
            if not (llm_text or "").strip():
                detail["llm_error"] = "empty"
                system_fp = top1_fp  # 页面在模型空返回时回退题库直出
            else:
                normalized = answering.enforce_bank_fields(llm_text, top1_q)
                pred_letters = answering.extract_answer(normalized)
                detail["pred_letters"] = pred_letters
                if pred_letters:
                    pred_q = {
                        "answer": pred_letters,
                        "options": top1_q.get("options") or {},
                    }
                    system_fp = variants.answer_fingerprint(pred_q)
                    detail["llm_correct"] = variants.fingerprint_equal(
                        system_fp, gold_fp
                    )
                    detail["llm_matches_bank"] = variants.fingerprint_equal(
                        system_fp, top1_fp
                    )
                else:
                    # 页面会原样展示模型文本，但无法解析答案，按错误处理
                    detail["llm_error"] = "unparseable"
                    system_fp = None
        except Exception as exc:
            detail["llm_error"] = f"{type(exc).__name__}: {exc}"
            system_fp = top1_fp  # 页面异常时回退题库直出
    else:
        # 未启用 Qwen / 低置信度 / 答案冲突 / 找不到题目：展示题库 Top-1
        system_fp = top1_fp

    detail["system_correct"] = bool(
        system_fp and variants.fingerprint_equal(system_fp, gold_fp)
    )

    citation = citations.build_citation(
        top1_rid, statements.get(top1_rid), top1_q
    )
    detail["citation_ok"] = "### 引用" in citation and top1_rid in citation
    detail["elapsed"] = round(time.time() - start, 2)
    return detail


# ============ 汇总 ============

def _metric(rows, key):
    values = [bool(d.get(key)) for d in rows]
    return {"count": sum(values), "n": len(values), "rate": ratio(sum(values), len(values))}


def summarize(details, args):
    attempted = [d for d in details if d.get("top1_record_id")]
    answer_eval = [d for d in attempted if not d.get("gold_data_issue")]

    llm_rows = [d for d in answer_eval if d.get("action") == "llm"]
    llm_answered = [d for d in llm_rows if d.get("pred_letters")]

    skips = Counter(
        d.get("skip_reason", "") for d in details if d.get("action") == "bank"
    )
    unparseable = sum(1 for d in llm_rows if d.get("llm_error") == "unparseable")

    overall = {
        "n_total": len(details),
        "n_attempted": len(attempted),
        "n_answer_eval": len(answer_eval),
        "n_gold_data_issues": sum(1 for d in details if d.get("gold_data_issue")),
        "retrieval_hit1": _metric(attempted, "retrieval_hit1"),
        "retrieval_hitk": _metric(attempted, "retrieval_hitk"),
        "answer_acc1": _metric(answer_eval, "answer_correct1"),
        "answer_acck": _metric(answer_eval, "answer_correctk"),
        "variant_rescue": sum(1 for d in answer_eval if d.get("variant_rescue")),
        "system_answer_acc": _metric(answer_eval, "system_correct"),
        "llm_answer_acc": _metric(llm_answered, "llm_correct"),
        "llm_matches_bank": _metric(llm_answered, "llm_matches_bank"),
        "llm_rows": len(llm_rows),
        "llm_answered": len(llm_answered),
        "llm_unparseable": unparseable,
        "citation_coverage": _metric(attempted, "citation_ok"),
        "skips": dict(skips),
    }

    per_type = {}
    for qtype in sorted({d.get("question_type", "unknown") for d in answer_eval}):
        rows = [d for d in answer_eval if d.get("question_type") == qtype]
        type_llm = [d for d in rows if d.get("action") == "llm" and d.get("pred_letters")]
        per_type[qtype] = {
            "n": len(rows),
            "answer_acc1": _metric(rows, "answer_correct1"),
            "system_answer_acc": _metric(rows, "system_correct"),
            "llm_answer_acc": _metric(type_llm, "llm_correct"),
            "n_llm": len(type_llm),
        }

    def compact(d, extra_keys=()):
        out = {
            "question_id": d.get("question_id"),
            "query": (d.get("query") or "")[:80],
            "gold_answer": d.get("gold_answer"),
            "top1_qid": d.get("top1_qid"),
            "top1_answer": d.get("top1_answer"),
            "top1_score": d.get("top1_score"),
            "action": d.get("action"),
            "pred_letters": d.get("pred_letters"),
            "llm_error": d.get("llm_error"),
        }
        for key in extra_keys:
            out[key] = d.get(key)
        return out

    failures = {
        "answer_acc1": [
            compact(d) for d in answer_eval if not d.get("answer_correct1")
        ],
        "system_answer": [
            compact(d) for d in answer_eval if not d.get("system_correct")
        ],
        "llm_answer": [
            compact(d) for d in llm_answered if not d.get("llm_correct")
        ],
        "llm_matches_bank": [
            compact(d) for d in llm_answered if not d.get("llm_matches_bank")
        ],
    }

    data_issues = [
        {
            "question_id": d.get("question_id"),
            "query": (d.get("query") or "")[:80],
            "answer": d.get("gold_letters"),
        }
        for d in details
        if d.get("gold_data_issue")
    ]

    return {
        "config": {
            "n_questions": len(details),
            "top_k": args.top_k,
            "use_llm": args.use_llm,
            "temperature": args.temperature,
            "score_threshold": SCORE_THRESHOLD,
            "retriever": "SearchPipeline (vector + BM25 + RRF + bge-reranker-v2-m3)",
            "note": "页面生成温度为 0.1；本评估使用 temperature=0 以保证可复现。",
        },
        "overall": overall,
        "per_type": per_type,
        "data_issues": data_issues,
        "failures": failures,
    }


def print_summary(summary, top_k):
    o = summary["overall"]
    print("\n" + "=" * 72)
    print("Answer-level evaluation")
    print("=" * 72)
    print(
        f"Processed: {o['n_attempted']}/{o['n_total']}  "
        f"answer-eval: {o['n_answer_eval']}  "
        f"gold data issues: {o['n_gold_data_issues']}"
    )
    print(f"Retrieval Hit@1:   {pct(o['retrieval_hit1']['count'], o['retrieval_hit1']['n'])}")
    print(f"Retrieval Hit@{top_k}:   {pct(o['retrieval_hitk']['count'], o['retrieval_hitk']['n'])}")
    print(f"Answer Acc@1:      {pct(o['answer_acc1']['count'], o['answer_acc1']['n'])}")
    print(f"Answer Acc@{top_k}:      {pct(o['answer_acck']['count'], o['answer_acck']['n'])}")
    print(f"Variant rescue:    {o['variant_rescue']}")
    print(f"System Answer Acc: {pct(o['system_answer_acc']['count'], o['system_answer_acc']['n'])}")
    if summary["config"]["use_llm"]:
        print(
            f"LLM Answer Acc:    {pct(o['llm_answer_acc']['count'], o['llm_answer_acc']['n'])}"
            f"  (rows={o['llm_rows']}, unparseable={o['llm_unparseable']})"
        )
        print(
            f"LLM matches bank:  "
            f"{pct(o['llm_matches_bank']['count'], o['llm_matches_bank']['n'])}"
        )
    print(
        f"Citations:         "
        f"{pct(o['citation_coverage']['count'], o['citation_coverage']['n'])}"
    )
    print(f"Skips:             {o['skips'] or '{}'}")

    if summary["data_issues"]:
        print("\nGold data issues (excluded from answer accuracy):")
        for item in summary["data_issues"]:
            print(f"  - {item['question_id']} answer={item['answer']} | {item['query']}")

    failures = summary["failures"]
    for name in ("answer_acc1", "system_answer", "llm_answer"):
        rows = failures.get(name) or []
        if not rows:
            continue
        print(f"\n[{name}] failures: {len(rows)}")
        for item in rows[:5]:
            print(
                f"  - {item['question_id']}: gold={item['gold_answer']} "
                f"top1={item['top1_qid']} pred={item['pred_letters'] or '-'}"
            )


# ============ 主流程 ============

def main():
    parser = argparse.ArgumentParser(description="题库问答答案级评估")
    parser.add_argument("--no-llm", action="store_true", help="只评估检索→答案，不调用 Qwen")
    parser.add_argument("--limit", type=int, default=0, help="本次最多处理多少题（0=全部）")
    parser.add_argument("--resume", action="store_true", help="跳过 details 中已完成的题")
    parser.add_argument("--temperature", type=float, default=0.0, help="LLM 评估温度，默认 0")
    parser.add_argument("--top-k", type=int, default=5, help="最终候选数，默认 5（与页面一致）")
    args = parser.parse_args()
    args.use_llm = not args.no_llm

    suffix = "" if args.use_llm else "_no_llm"
    details_path = BASE / f"eval_answers_details{suffix}.json"
    summary_path = BASE / f"eval_answers_summary{suffix}.json"

    questions = load_json(QUESTIONS_PATH)
    statements = {r["record_id"]: r for r in load_json(STATEMENTS_PATH)}
    questions_by_id = {q["question_id"]: q for q in questions}
    groups, by_qid = variants.build_variant_index(questions)
    print(
        f"Questions: {len(questions)} | statements: {len(statements)} | "
        f"variant groups: {sum(1 for g in groups if g.size > 1)}",
        flush=True,
    )

    details = []
    if args.resume and details_path.exists():
        details = load_json(details_path)
        print(f"Resume: {len(details)} rows loaded from {details_path.name}", flush=True)
    done = {d.get("question_id") for d in details}

    print("Loading retrieval models (first run may take ~20-30s) ...", flush=True)
    t0 = time.time()
    pipeline = SearchPipeline()
    print(f"Retrieval ready in {time.time() - t0:.1f}s", flush=True)

    qwen = None
    if args.use_llm:
        qwen = QwenClient()
        if not qwen.ping():
            print("ERROR: Ollama unreachable; use --no-llm or start ollama serve.", flush=True)
            return 1
        print(f"LLM ready: {qwen.model} (temperature={args.temperature})", flush=True)

    todo = [q for q in questions if q["question_id"] not in done]
    if args.limit > 0:
        todo = todo[: args.limit]
    print(f"To process: {len(todo)}", flush=True)

    for i, q in enumerate(todo, start=1):
        try:
            detail = evaluate_one(
                q, pipeline, qwen, by_qid, questions_by_id, statements, args
            )
        except Exception as exc:
            traceback.print_exc()
            detail = {
                "question_id": q["question_id"],
                "query": q.get("query", ""),
                "question_type": q.get("question_type", "unknown"),
                "error": f"{type(exc).__name__}: {exc}",
                "gold_data_issue": False,
                "action": "error",
                "system_correct": False,
                "answer_correct1": False,
                "answer_correctk": False,
                "retrieval_hit1": False,
                "retrieval_hitk": False,
                "citation_ok": False,
            }

        details.append(detail)
        save_json(details_path, details)

        if i % 10 == 0 or i == len(todo) or not detail.get("system_correct"):
            print(
                f"[{i}/{len(todo)}] {detail.get('question_id')} "
                f"top1={detail.get('top1_qid')} "
                f"ans={detail.get('answer_correct1')} "
                f"sys={detail.get('system_correct')} "
                f"llm={detail.get('llm_correct')} "
                f"({detail.get('elapsed', 0):.1f}s)",
                flush=True,
            )

    if not details:
        print("No details; nothing to summarize.", flush=True)
        return 0

    summary = summarize(details, args)
    save_json(summary_path, summary)
    print_summary(summary, args.top_k)
    print(f"\nDetails: {details_path}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
