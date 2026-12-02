"""阶段 2：把路由结果展开成 1~5 步只读工具计划。

Planner 只依赖 query + RouteDecision，不访问数据、不调用工具。
动态步骤（如单题检索后按 Top-1 题号取详情）由 runner 在执行期补充。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .contracts import AgentIntent, RouteDecision, ToolName
from .router import extract_qids


@dataclass
class PlannedStep:
    tool: ToolName
    arguments: dict
    purpose: str = ""


@dataclass
class AgentPlan:
    kind: str
    steps: list[PlannedStep] = field(default_factory=list)
    qids: list[str] = field(default_factory=list)
    clarify_options: list[str] = field(default_factory=list)
    reason: str = ""


_CONSISTENCY_RE = re.compile(r"一致|答案|比较|对比|冲突|同题|同一道题")
_CONFLICT_RE = re.compile(r"冲突|不一致|为什么.{0,6}答案")
_VERSION_RE = re.compile(r"版本|几组")
_MULTIPLE_RE = re.compile(r"多选")
_TOTAL_RE = re.compile(r"多少道|多少题|一共|总数")

# 聚合题的关键词：题库规模小，用受控词表比从自然语言里硬抽更稳。
_KEYWORDS = (
    "类型1",
    "行为基线",
    "工作空间",
    "剪切板",
    "公司软件",
    "SPA",
    "多因子",
    "监控模板",
    "POP3",
    "双向系列",
)

MAX_COMPARE_QIDS = 5


def _find_keyword(query: str) -> str | None:
    lowered = query.lower()
    for keyword in _KEYWORDS:
        if keyword.lower() in lowered:
            return keyword
    return None


def _clarify_plan(query: str, decision: RouteDecision) -> AgentPlan:
    qids = extract_qids(query)
    options = list(decision.clarify_options)
    steps = []

    if len(qids) >= 2:
        # 冲突取舍：先取证，再问用户；不替用户二选一。
        steps.append(
            PlannedStep(
                ToolName.FIND_VARIANTS,
                {"qid": qids[0]},
                "确认两个题号是否属于同题版本",
            )
        )
        question = (
            f"{qids[0]} 和 {qids[1]} 的答案存在冲突，请选择处理方式："
        )
    else:
        steps.append(
            PlannedStep(
                ToolName.SEARCH_BANK,
                {"query": query, "top_k": 5},
                "先看看题库里有哪些候选，帮助用户区分",
            )
        )
        question = f"「{query}」有多种可能含义，请选择你要问的："

    steps.append(
        PlannedStep(
            ToolName.ASK_USER,
            {"question": question, "options": options},
            "向用户澄清",
        )
    )
    return AgentPlan(
        kind="clarify",
        steps=steps,
        qids=qids,
        clarify_options=options,
        reason=decision.reason,
    )


def _comparison_plan(query: str, qids: list[str]) -> AgentPlan:
    qids = qids[:MAX_COMPARE_QIDS]
    steps = []
    is_conflict = bool(_CONFLICT_RE.search(query))

    if _CONSISTENCY_RE.search(query):
        steps.append(
            PlannedStep(
                ToolName.FIND_VARIANTS,
                {"qid": qids[0]},
                "查同题版本及一致性",
            )
        )

    for qid in qids:
        steps.append(
            PlannedStep(ToolName.GET_QUESTION, {"qid": qid}, f"读取 {qid}")
        )

    if len(qids) >= 2 and _CONSISTENCY_RE.search(query):
        steps.append(
            PlannedStep(
                ToolName.COMPARE_ANSWERS,
                {"qids": qids},
                "比较答案文本指纹",
            )
        )

    return AgentPlan(
        kind="conflict" if is_conflict else "comparison",
        steps=steps,
        qids=qids,
        reason="多题对比",
    )


def _aggregation_plan(query: str) -> AgentPlan:
    if _VERSION_RE.search(query):
        return AgentPlan(
            kind="aggregation_variants",
            steps=[
                PlannedStep(
                    ToolName.LIST_VARIANT_GROUPS,
                    {"only_conflicts": False},
                    "列出同题多版本组",
                )
            ],
            reason="统计同题版本",
        )

    if _MULTIPLE_RE.search(query):
        return AgentPlan(
            kind="aggregation_stats",
            steps=[
                PlannedStep(
                    ToolName.BANK_STATS,
                    {"question_type": "multiple"},
                    "按题型统计",
                )
            ],
            reason="统计多选题",
        )

    keyword = _find_keyword(query)
    if keyword:
        return AgentPlan(
            kind="aggregation_stats",
            steps=[
                PlannedStep(
                    ToolName.BANK_STATS,
                    {"keyword": keyword},
                    f"按关键词「{keyword}」统计",
                )
            ],
            reason="关键词统计",
        )

    return AgentPlan(
        kind="aggregation_stats",
        steps=[PlannedStep(ToolName.BANK_STATS, {}, "统计全库题量")],
        reason="全库统计",
    )


def build_plan(query: str, decision: RouteDecision) -> AgentPlan:
    """根据路由生成计划；不产生副作用。"""
    if decision.intent is AgentIntent.REFUSE:
        return AgentPlan(kind="refuse", reason=decision.reason)

    if decision.intent is AgentIntent.CLARIFY:
        return _clarify_plan(query, decision)

    qids = extract_qids(query)
    if len(qids) >= 2:
        return _comparison_plan(query, qids)

    if _CONFLICT_RE.search(query):
        return AgentPlan(
            kind="conflict_list",
            steps=[
                PlannedStep(
                    ToolName.LIST_VARIANT_GROUPS,
                    {"only_conflicts": True},
                    "列出答案冲突的同题版本",
                )
            ],
            reason="冲突盘点",
        )

    if decision.intent is AgentIntent.RESEARCH:
        return _aggregation_plan(query)

    return AgentPlan(
        kind="direct",
        steps=[
            PlannedStep(
                ToolName.SEARCH_BANK,
                {"query": query, "top_k": 5},
                "单题检索",
            )
        ],
        reason="单题检索",
    )
