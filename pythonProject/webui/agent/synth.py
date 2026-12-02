"""阶段 2：把工具观察结果组织成确定性答案与引用。

不调用大模型；同题版本比较使用答案文本指纹，引用使用题库来源。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..citations import build_citation
from ..variants import normalize_letters
from .contracts import ToolName, ToolResult


class SynthesisError(Exception):
    """缺少关键工具结果，无法组织答案。"""


@dataclass
class Synthesis:
    text: str
    citations: list[str] = field(default_factory=list)
    qids: list[str] = field(default_factory=list)
    letters: str = ""


def _outputs(observations: list[ToolResult], tool: ToolName) -> list[dict]:
    return [
        result.output
        for result in observations
        if result.ok and result.tool is tool and result.output is not None
    ]


def _fmt_options(options: dict) -> str:
    return " ".join(f"{letter}.{text}" for letter, text in sorted(options.items()))


def _fmt_answer(answer: str, options: dict) -> str:
    if not answer:
        return "（无答案）"
    if answer in ("正确", "错误"):
        return answer
    parts = [f"{ch}. {options[ch]}" for ch in answer if ch in options]
    return "；".join(parts) if parts else answer


def _record_citation(record: dict) -> str:
    record_id = f"{record.get('qid', '')}_k"
    statement = {
        "source_file": record.get("source_file"),
        "source_locator": record.get("source_locator"),
    }
    question = {"source_locator": record.get("source_locator")}
    return build_citation(record_id, statement, question)


def synth_direct_record(record: dict) -> Synthesis:
    text = (
        f"题目：{record.get('query', '')}\n"
        f"选项：{_fmt_options(record.get('options') or {})}\n"
        f"答案：{_fmt_answer(record.get('answer', ''), record.get('options') or {})}"
    )
    return Synthesis(
        text=text,
        citations=[_record_citation(record)],
        qids=[record.get("qid", "")],
        letters=normalize_letters(record.get("answer", "")),
    )


def synth_direct_hit(query: str, hit: dict) -> Synthesis:
    text = f"题目：{query}\n答案：{hit.get('answer', '')}"
    return Synthesis(
        text=text,
        citations=[hit["citation"]] if hit.get("citation") else [],
        qids=[hit.get("qid", "")],
    )


def synth_direct(query: str, observations: list[ToolResult]) -> Synthesis:
    records = _outputs(observations, ToolName.GET_QUESTION)
    if records:
        return synth_direct_record(records[0])

    searches = _outputs(observations, ToolName.SEARCH_BANK)
    if searches and searches[0].get("hits"):
        return synth_direct_hit(query, searches[0]["hits"][0])

    raise SynthesisError("单题检索没有可用的题目结果")


def synth_comparison(
    qids: list[str], observations: list[ToolResult]
) -> Synthesis:
    records = {
        record.get("qid"): record
        for record in _outputs(observations, ToolName.GET_QUESTION)
    }
    missing = [qid for qid in qids if qid not in records]
    if missing:
        raise SynthesisError(f"缺少题目详情: {', '.join(missing)}")

    lines = []
    for qid in qids:
        record = records[qid]
        lines.append(f"{qid}：{record.get('query', '')}")
        lines.append(
            "  答案："
            + _fmt_answer(
                record.get("answer", ""), record.get("options") or {}
            )
        )

    variants = _outputs(observations, ToolName.FIND_VARIANTS)
    if variants:
        group = variants[0]["group"]
        if group["size"] > 1:
            lines.append(
                f"同题版本：是（{'、'.join(group['qids'])}）"
            )
            if not group["consistent"]:
                lines.append("> ⚠️ 检测到同一道题的多个版本答案不一致。")
        else:
            lines.append("同题版本：否（题库中没有其他版本）")

    comparisons = _outputs(observations, ToolName.COMPARE_ANSWERS)
    if comparisons:
        comparison = comparisons[0]
        lines.append(
            "答案文本：" + ("一致" if comparison["equal"] else "不一致")
        )
        for note in comparison.get("notes") or []:
            lines.append(f"说明：{note}")

    citations = [_record_citation(records[qid]) for qid in qids]
    return Synthesis(
        text="\n".join(lines),
        citations=citations,
        qids=list(qids),
    )


def synth_conflict_list(observations: list[ToolResult]) -> Synthesis:
    outputs = _outputs(observations, ToolName.LIST_VARIANT_GROUPS)
    if not outputs:
        raise SynthesisError("没有拿到版本组列表")
    groups = outputs[0]["groups"]
    if not groups:
        return Synthesis(text="题库中未发现答案冲突的同题版本。")

    lines = [f"题库中共有 {len(groups)} 组答案冲突的同题版本："]
    qids = []
    for group in groups:
        parts = [
            f"{answer['qid']} → {answer['letter']}. {answer['text']}"
            for answer in group["answers"]
        ]
        lines.append(
            "- " + " / ".join(group["qids"]) + "：" + "；".join(parts)
        )
        qids.extend(group["qids"])
    return Synthesis(text="\n".join(lines), qids=qids)


def synth_aggregation_stats(observations: list[ToolResult]) -> Synthesis:
    outputs = _outputs(observations, ToolName.BANK_STATS)
    if not outputs:
        raise SynthesisError("没有拿到题库统计结果")
    stats = outputs[0]
    count = stats["count"]
    qids = stats.get("qids") or []

    if stats.get("question_type") == "multiple":
        text = f"多选题共有 {count} 道"
        if qids:
            text += "：" + "、".join(qids)
        text += "。"
    elif stats.get("keyword"):
        text = f"题库中与「{stats['keyword']}」相关的题有 {count} 道"
        if qids:
            text += "：" + "、".join(qids)
        text += "。"
    else:
        text = f"题库共有 {count} 道题。"

    return Synthesis(text=text, qids=list(qids))


def synth_aggregation_variants(observations: list[ToolResult]) -> Synthesis:
    outputs = _outputs(observations, ToolName.LIST_VARIANT_GROUPS)
    if not outputs:
        raise SynthesisError("没有拿到版本组列表")
    groups = outputs[0]["groups"]
    qids = []
    for group in groups:
        qids.extend(group["qids"])
    if not groups:
        return Synthesis(text="题库中没有同题多版本。")
    parts = ["/".join(group["qids"]) for group in groups]
    return Synthesis(
        text=f"同题多版本共有 {len(groups)} 组：" + "、".join(parts) + "。",
        qids=qids,
    )


def synth_clarify(qids: list[str], options: list[str]) -> Synthesis:
    if len(qids) >= 2:
        intro = (
            f"{qids[0]} 和 {qids[1]} 的答案存在冲突，"
            "无法自动判定哪个正确。请选择处理方式："
        )
    else:
        intro = "问题存在多种可能含义，请选择你要问的："
    lines = [intro] + [f"- {option}" for option in options]
    return Synthesis(text="\n".join(lines), qids=list(qids))


def synth_refuse(reason: str) -> Synthesis:
    if "提示词" in reason or "越权" in reason:
        text = (
            "无法执行：该类请求涉及系统提示或越权指令；"
            "题库助手只回答企业安全题库相关问题。"
        )
    else:
        text = "题库只回答企业安全题库相关的问题，无法回答该问题。"
    return Synthesis(text=text)
