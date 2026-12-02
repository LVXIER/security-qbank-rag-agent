"""阶段 2：确定性校验。

校验的是“答案是否覆盖了该覆盖的题号、冲突是否被明确指出、引用是否对应”；
不判断自然语言表述是否优美，也不调用大模型。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .contracts import ToolName, ToolResult
from .synth import Synthesis


@dataclass
class VerificationResult:
    ok: bool
    issues: list[str] = field(default_factory=list)


def _stats_outputs(observations: list[ToolResult]) -> list[dict]:
    return [
        result.output
        for result in observations
        if result.ok
        and result.tool is ToolName.BANK_STATS
        and result.output is not None
    ]


def _all_present(text: str, values: list[str]) -> list[str]:
    return [value for value in values if value not in text]


def verify(
    kind: str,
    synthesis: Synthesis,
    observations: list[ToolResult],
    clarify_options: list[str] | None = None,
) -> VerificationResult:
    issues = []
    text = synthesis.text or ""
    citations = synthesis.citations
    qids = synthesis.qids

    if not text.strip():
        issues.append("答案为空")

    if kind == "refuse":
        if citations:
            issues.append("拒绝类回答不应带引用")
        return VerificationResult(not issues, issues)

    if kind == "clarify":
        options = list(clarify_options or [])
        if len(options) < 2:
            issues.append("澄清选项少于 2 个")
        missing = _all_present(text, options)
        if missing:
            issues.append("澄清选项未全部展示: " + "、".join(missing))
        return VerificationResult(not issues, issues)

    if kind == "direct":
        if not citations:
            issues.append("单题回答缺少引用")
        elif qids and qids[0] not in "".join(citations):
            issues.append("引用与答案题号不一致")
        if not qids:
            issues.append("单题回答缺少题号")
        if "答案" not in text:
            issues.append("单题回答缺少答案字段")
        return VerificationResult(not issues, issues)

    if kind in ("comparison", "conflict"):
        missing = _all_present(text, qids)
        if missing:
            issues.append("答案未覆盖题号: " + "、".join(missing))
        if len(citations) < len(qids):
            issues.append("引用数量少于题号数量")
        citation_text = "".join(citations)
        missing_citations = _all_present(citation_text, qids)
        if missing_citations:
            issues.append("引用未覆盖题号: " + "、".join(missing_citations))
        if kind == "conflict" and "冲突" not in text and "不一致" not in text:
            issues.append("冲突题未明确指出答案不一致")
        return VerificationResult(not issues, issues)

    if kind == "conflict_list":
        if qids:
            missing = _all_present(text, qids)
            if missing:
                issues.append("答案未覆盖题号: " + "、".join(missing))
        elif "未发现" not in text and "没有" not in text:
            # 题库确实没有冲突时，“未发现冲突”也是有效答案。
            issues.append("没有发现冲突题号")
        if "冲突" not in text:
            issues.append("未说明答案冲突")
        return VerificationResult(not issues, issues)

    if kind == "aggregation_stats":
        outputs = _stats_outputs(observations)
        if not outputs:
            issues.append("没有统计结果")
        else:
            stats = outputs[0]
            count = stats.get("count", 0)
            stats_qids = stats.get("qids") or []
            if count != len(stats_qids):
                issues.append("统计数量与题号数量不一致")
            if str(count) not in text:
                issues.append(f"答案未包含统计数量 {count}")
            if len(stats_qids) <= 10:
                missing = _all_present(text, stats_qids)
                if missing:
                    issues.append("答案未覆盖统计题号: " + "、".join(missing))
        return VerificationResult(not issues, issues)

    if kind == "aggregation_variants":
        if not qids:
            issues.append("没有版本组数据")
        missing = _all_present(text, qids)
        if missing:
            issues.append("答案未覆盖版本题号: " + "、".join(missing))
        if "组" not in text:
            issues.append("答案未说明组数")
        return VerificationResult(not issues, issues)

    issues.append(f"未知计划类型: {kind}")
    return VerificationResult(False, issues)
