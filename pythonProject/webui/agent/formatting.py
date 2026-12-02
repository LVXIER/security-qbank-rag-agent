"""Agent 结果与 trace 的页面渲染工具（不依赖 Gradio）。"""

from __future__ import annotations

import json

from .runner import AgentRunResult
from .trace import AgentTrace

ACTION_LABELS = {
    "route": "路由",
    "tool_call": "工具",
    "verify": "校验",
    "synthesize": "综合",
    "fallback": "回退",
    "clarify": "澄清",
}


def _cell(value, limit=80) -> str:
    text = str(value or "").replace("|", "／").replace("\n", " ")
    if len(text) > limit:
        text = text[:limit] + "…"
    return text


def format_trace_markdown(trace: AgentTrace) -> str:
    """把 trace 渲染成可折叠区域的 Markdown 表格。"""
    lines = [
        "#### 执行轨迹",
        "",
        "| # | 动作 | 工具 | 摘要 | 参数 | 耗时 |",
        "|---|---|---|---|---|---|",
    ]
    for step in trace.steps:
        arguments = (
            json.dumps(step.arguments, ensure_ascii=False)
            if step.arguments
            else ""
        )
        lines.append(
            f"| {step.step_id} "
            f"| {ACTION_LABELS.get(step.action, step.action)} "
            f"| {step.tool.value if step.tool else '-'} "
            f"| {_cell(step.observation_summary, 100)} "
            f"| {_cell(arguments, 100)} "
            f"| {step.latency_ms} ms |"
        )
    lines.append("")
    status = "已触发回退" if trace.fallback_used else "未回退"
    lines.append(
        f"总耗时 **{trace.total_latency_ms} ms** · {status}"
    )
    return "\n".join(lines)


def format_agent_citations(citations: list[str]) -> str:
    """把多条引用块合并成一个“### 引用”段。"""
    bullets = []
    for block in citations:
        for line in (block or "").splitlines():
            line = line.strip()
            if line.startswith("- ") and line not in bullets:
                bullets.append(line)
    if not bullets:
        return ""
    return "### 引用\n" + "\n".join(bullets)


def format_agent_result(
    result: AgentRunResult,
    *,
    explanation: str = "",
    summary: str = "",
    note: str = "",
) -> str:
    """确定性答案 + 校验提示 + 引用 + 可选解读/解析。"""
    parts = []
    if note:
        parts.append(note.strip())
    if result.fallback_used or not result.verification_ok:
        issues = "；".join(result.verification_issues) or "未通过"
        parts.append(f"> ⚠️ Agent 校验未通过（{issues}），以下为回退结果。")
    parts.append(result.answer.strip())
    citations = format_agent_citations(result.citations)
    if citations:
        parts.append(citations)
    if summary:
        parts.append("解读（模型补充，仅供参考）：" + summary.strip())
    if explanation:
        parts.append("解析（模型补充，仅供参考）：" + explanation.strip())
    return "\n\n".join(part for part in parts if part)


def format_clarify_options(result: AgentRunResult) -> str:
    if not result.clarify_options:
        return ""
    return "请选择：" + " / ".join(result.clarify_options)
