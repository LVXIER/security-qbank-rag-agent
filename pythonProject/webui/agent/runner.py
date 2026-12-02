"""阶段 2：有界 Agent 循环。

route -> plan -> execute -> synthesize -> verify -> fallback，全程写 JSONL trace。
工具与路由均为只读；不调用大模型。
"""

from __future__ import annotations

import time

from pydantic import Field

from .contracts import (
    AgentIntent,
    ContractModel,
    RouteDecision,
    ToolCall,
    ToolErrorCode,
    ToolName,
    ToolResult,
)
from .planner import AgentPlan, PlannedStep, build_plan
from .router import extract_qids, route
from .synth import (
    Synthesis,
    SynthesisError,
    synth_aggregation_stats,
    synth_aggregation_variants,
    synth_clarify,
    synth_comparison,
    synth_conflict_list,
    synth_direct,
    synth_direct_hit,
    synth_direct_record,
    synth_refuse,
)
from .tools import ToolExecutor
from .trace import AgentTrace, new_trace
from .verifier import VerificationResult, verify

MAX_STEPS = 8

NO_KNOWLEDGE_ANSWER = (
    "题库中没有找到与这个问题匹配的题目，无法作答。"
    "请换一种问法、补充关键词，或直接提供题号（如 p1_001）。"
    "题库没有的内容不会编造。"
)


class AgentRunResult(ContractModel):
    query: str
    intent: AgentIntent
    plan_kind: str
    answer: str
    citations: list[str] = Field(default_factory=list)
    answer_qids: list[str] = Field(default_factory=list)
    answer_letters: str = ""
    clarify_options: list[str] = Field(default_factory=list)
    clarify_selection: str = ""
    fallback_used: bool = False
    verification_ok: bool
    verification_issues: list[str] = Field(default_factory=list)
    tool_calls: list[str] = Field(default_factory=list)
    trace: AgentTrace


class AgentRunner:
    """一次调用完成一次有界 Agent 执行。"""

    def __init__(
        self,
        executor: ToolExecutor | None = None,
        max_steps: int = MAX_STEPS,
        enable_fallback: bool = True,
    ):
        self.executor = executor or ToolExecutor()
        self.max_steps = max_steps
        self.enable_fallback = enable_fallback

    def run(self, query: str) -> AgentRunResult:
        started = time.perf_counter()
        decision = route(query)
        trace = new_trace(query, intent=decision.intent)
        trace.add_step(
            "route",
            decision.reason,
            arguments={"confidence": decision.confidence},
            latency_ms=0,
        )
        plan = build_plan(query, decision)
        return self._run_plan(query, decision, plan, trace, started)

    def resume(self, query: str, selection: str) -> AgentRunResult:
        """把澄清选项回填成一次新的直接执行。

        - 选项含题号（如“以 p1_057 为准”）→ 直接取该题；
        - 选项是语义分支（如“终端设备绑定”）→ 用选项文本重新检索。
        """
        selection = (selection or "").strip()
        if not selection:
            raise ValueError("澄清选择不能为空")

        started = time.perf_counter()
        qids = extract_qids(selection)
        if qids:
            qid = qids[0]
            plan = AgentPlan(
                kind="direct",
                steps=[
                    PlannedStep(
                        ToolName.GET_QUESTION, {"qid": qid}, "按澄清选择取题"
                    )
                ],
                qids=[qid],
                reason=f"澄清选择: {selection}",
            )
        else:
            plan = AgentPlan(
                kind="direct",
                steps=[
                    PlannedStep(
                        ToolName.SEARCH_BANK,
                        {"query": selection, "top_k": 5},
                        "按澄清选择检索",
                    )
                ],
                reason=f"澄清选择: {selection}",
            )

        decision = RouteDecision(
            intent=AgentIntent.DIRECT,
            confidence=1.0,
            reason=f"用户澄清选择: {selection}",
        )
        trace = new_trace(query, intent=decision.intent)
        trace.add_step(
            "route",
            decision.reason,
            arguments={"confidence": 1.0, "selection": selection},
            latency_ms=0,
        )
        trace.add_step(
            "clarify",
            f"用户选择: {selection}",
            arguments={"selection": selection},
            latency_ms=0,
        )
        return self._run_plan(
            query,
            decision,
            plan,
            trace,
            started,
            clarify_selection=selection,
        )

    def _run_plan(
        self,
        query: str,
        decision: RouteDecision,
        plan: AgentPlan,
        trace: AgentTrace,
        started: float,
        clarify_selection: str = "",
    ) -> AgentRunResult:
        observations: list[ToolResult] = []
        tool_calls: list[str] = []
        fallback_used = False
        synthesis = None
        synthesis_error = ""

        if plan.kind == "refuse":
            synthesis = synth_refuse(decision.reason)
            verification = verify("refuse", synthesis, observations)
        elif plan.kind == "clarify":
            self._execute_steps(plan, trace, observations, tool_calls)
            synthesis = synth_clarify(plan.qids, plan.clarify_options)
            trace.add_step(
                "clarify",
                f"提供 {len(plan.clarify_options)} 个选项",
                arguments={"options": plan.clarify_options},
                latency_ms=0,
            )
            verification = verify(
                "clarify", synthesis, observations, plan.clarify_options
            )
        else:
            self._execute_steps(plan, trace, observations, tool_calls)
            if plan.kind == "direct":
                self._ensure_direct_record(trace, observations, tool_calls)

            if plan.kind == "direct" and self._search_returned_nothing(observations):
                # 检索没有达到相关度阈值：题库没有这道题。直接给出
                # 确定性“未收录”提示，不回退到低分 Top-1，也不交给模型续写。
                plan.kind = "not_found"
                synthesis = Synthesis(text=NO_KNOWLEDGE_ANSWER)
                verification = VerificationResult(True, [])
            else:
                try:
                    synthesis = self._synthesize(plan, query, observations)
                except SynthesisError as exc:
                    synthesis_error = str(exc)

                if synthesis is None:
                    verification = VerificationResult(False, [synthesis_error])
                else:
                    verification = verify(
                        plan.kind,
                        synthesis,
                        observations,
                        plan.clarify_options,
                    )

                if not verification.ok and self.enable_fallback:
                    reason = synthesis_error or "校验未通过: " + "；".join(
                        verification.issues
                    )
                    synthesis, verification, fallback_used = self._fallback(
                        query, plan, trace, observations, tool_calls, reason
                    )

        if synthesis is None:  # 仅在关闭回退时出现：保留综合失败原因
            synthesis = Synthesis(text=f"未能生成答案：{synthesis_error}")
            if not verification.issues:
                verification = VerificationResult(False, ["synthesis missing"])

        trace.add_step(
            "verify",
            "校验通过" if verification.ok else "校验未通过",
            arguments={
                "ok": verification.ok,
                "issues": verification.issues,
            },
            latency_ms=0,
        )
        trace.add_step(
            "synthesize",
            (
                "题库无匹配，返回未收录提示"
                if plan.kind == "not_found"
                else f"生成 {len(synthesis.text)} 字答案"
            ),
            latency_ms=0,
        )

        total_latency_ms = int((time.perf_counter() - started) * 1000)
        trace.finish(
            synthesis.text,
            synthesis.citations,
            fallback_used=fallback_used,
            total_latency_ms=total_latency_ms,
        )

        return AgentRunResult(
            query=query,
            intent=decision.intent,
            plan_kind=plan.kind,
            answer=synthesis.text,
            citations=synthesis.citations,
            answer_qids=[qid for qid in synthesis.qids if qid],
            answer_letters=synthesis.letters,
            clarify_options=plan.clarify_options,
            clarify_selection=clarify_selection,
            fallback_used=fallback_used,
            verification_ok=verification.ok,
            verification_issues=verification.issues,
            tool_calls=tool_calls,
            trace=trace,
        )

    # ============ 执行 ============

    def _execute_steps(
        self,
        plan: AgentPlan,
        trace: AgentTrace,
        observations: list[ToolResult],
        tool_calls: list[str],
    ) -> None:
        for step in plan.steps[: self.max_steps]:
            if len(tool_calls) >= self.max_steps:
                break
            self._execute(step, trace, observations, tool_calls)

    def _execute(
        self,
        step: PlannedStep,
        trace: AgentTrace,
        observations: list[ToolResult],
        tool_calls: list[str],
    ) -> ToolResult:
        call_id = f"c{len(observations) + 1}"
        result = self.executor.execute(
            ToolCall(call_id=call_id, tool=step.tool, arguments=step.arguments)
        )
        trace.add_step(
            "tool_call",
            self._summarize(result),
            tool=step.tool,
            arguments=step.arguments,
            latency_ms=result.latency_ms,
            error=result.error,
        )
        observations.append(result)
        tool_calls.append(step.tool.value)
        return result

    def _summarize(self, result: ToolResult) -> str:
        if not result.ok:
            error = result.error
            return f"{error.code.value}: {error.message}"[:300] if error else "失败"

        output = result.output or {}
        if result.tool is ToolName.SEARCH_BANK:
            hits = output.get("hits") or []
            top = hits[0]["qid"] if hits else "-"
            return f"hits={len(hits)} top={top}"
        if result.tool is ToolName.GET_QUESTION:
            return f"{output.get('qid')} answer={output.get('answer')}"
        if result.tool is ToolName.FIND_VARIANTS:
            group = output.get("group") or {}
            return (
                f"group={'/'.join(group.get('qids') or [])} "
                f"consistent={group.get('consistent')}"
            )
        if result.tool is ToolName.COMPARE_ANSWERS:
            return f"equal={output.get('equal')}"
        if result.tool is ToolName.BANK_STATS:
            return f"count={output.get('count')}"
        if result.tool is ToolName.LIST_VARIANT_GROUPS:
            return f"groups={output.get('count')}"
        if result.tool is ToolName.ASK_USER:
            return f"selected={output.get('selected')}"
        return "ok"

    # ============ 综合 ============

    def _synthesize(
        self, plan: AgentPlan, query: str, observations: list[ToolResult]
    ) -> Synthesis:
        if plan.kind == "direct":
            return synth_direct(query, observations)
        if plan.kind in ("comparison", "conflict"):
            return synth_comparison(plan.qids, observations)
        if plan.kind == "conflict_list":
            return synth_conflict_list(observations)
        if plan.kind == "aggregation_stats":
            return synth_aggregation_stats(observations)
        if plan.kind == "aggregation_variants":
            return synth_aggregation_variants(observations)
        raise SynthesisError(f"未知计划类型: {plan.kind}")

    def _ensure_direct_record(
        self,
        trace: AgentTrace,
        observations: list[ToolResult],
        tool_calls: list[str],
    ) -> None:
        hits = self._first_hits(observations)
        if not hits:
            return
        qid = hits[0].get("qid")
        existing = {
            result.output.get("qid")
            for result in observations
            if result.ok
            and result.tool is ToolName.GET_QUESTION
            and result.output
        }
        if qid and qid not in existing:
            self._execute(
                PlannedStep(
                    ToolName.GET_QUESTION, {"qid": qid}, "读取 Top-1 题目详情"
                ),
                trace,
                observations,
                tool_calls,
            )

    # ============ 回退 ============

    def _fallback(
        self,
        query: str,
        plan: AgentPlan,
        trace: AgentTrace,
        observations: list[ToolResult],
        tool_calls: list[str],
        reason: str,
    ) -> tuple[Synthesis, VerificationResult, bool]:
        trace.add_step("fallback", reason[:500], latency_ms=0)

        synthesis = None
        if plan.qids:
            qid = plan.qids[0]
            record = self._find_record(observations, qid)
            if record is None:
                result = self._execute(
                    PlannedStep(ToolName.GET_QUESTION, {"qid": qid}, "回退取题"),
                    trace,
                    observations,
                    tool_calls,
                )
                record = result.output if result.ok else None
            if record:
                synthesis = synth_direct_record(record)

        if synthesis is None:
            hits = self._first_hits(observations)
            if not hits:
                result = self._execute(
                    PlannedStep(
                        ToolName.SEARCH_BANK,
                        {"query": query, "top_k": 5},
                        "回退单题检索",
                    ),
                    trace,
                    observations,
                    tool_calls,
                )
                hits = (
                    (result.output or {}).get("hits") or []
                    if result.ok
                    else []
                )
            if hits:
                hit = hits[0]
                qid = hit.get("qid")
                record = self._find_record(observations, qid)
                if record is None and qid:
                    result = self._execute(
                        PlannedStep(
                            ToolName.GET_QUESTION,
                            {"qid": qid},
                            "回退取 Top-1 详情",
                        ),
                        trace,
                        observations,
                        tool_calls,
                    )
                    record = result.output if result.ok else None
                synthesis = (
                    synth_direct_record(record)
                    if record
                    else synth_direct_hit(query, hit)
                )

        if synthesis is None:
            synthesis = Synthesis(text="未能完成检索：题库中没有找到可用结果。")

        if synthesis.citations:
            verification = verify("direct", synthesis, observations)
        else:
            verification = VerificationResult(
                False, ["回退未能生成带引用的答案"]
            )
        return synthesis, verification, True

    @staticmethod
    def _search_returned_nothing(observations: list[ToolResult]) -> bool:
        """检索工具因“无足够相关结果”失败；区别于网络/索引异常。"""
        return any(
            result.tool is ToolName.SEARCH_BANK
            and not result.ok
            and result.error is not None
            and result.error.code is ToolErrorCode.EMPTY_RESULT
            for result in observations
        )

    @staticmethod
    def _first_hits(observations: list[ToolResult]) -> list[dict]:
        for result in observations:
            if (
                result.ok
                and result.tool is ToolName.SEARCH_BANK
                and result.output
            ):
                return result.output.get("hits") or []
        return []

    @staticmethod
    def _find_record(
        observations: list[ToolResult], qid: str | None
    ) -> dict | None:
        if not qid:
            return None
        for result in observations:
            if (
                result.ok
                and result.tool is ToolName.GET_QUESTION
                and result.output
                and result.output.get("qid") == qid
            ):
                return result.output
        return None
