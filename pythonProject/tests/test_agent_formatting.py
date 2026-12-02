"""阶段 3/4 测试：trace 渲染、Agent 结果拼装、Qwen 解读校验。"""

from webui.agent import AgentIntent, AgentRunResult, new_trace
from webui.agent.formatting import (
    format_agent_citations,
    format_agent_result,
    format_trace_markdown,
)
from webui.agent.summary import (
    generate_summary,
    validate_summary,
)
from webui.agent.contracts import ToolName


def _result(**overrides):
    base = dict(
        query="p1_057 和 p1_075 为什么答案冲突？",
        intent=AgentIntent.RESEARCH,
        plan_kind="conflict",
        answer=(
            "p1_057：通过哪个topic可判断行为基线数据是否有积压?\n"
            "  答案：D. abnormalBaseFromSabre\n"
            "p1_075：通过哪个topic可判断行为基线数据是否有积压?\n"
            "  答案：B. gebAbnormalBase\n"
            "答案文本：不一致"
        ),
        citations=[
            "### 引用\n- [1] `p1_057_k` · 题库.docx · 第 1 页 · 第 57 题",
            "### 引用\n- [1] `p1_075_k` · 题库.docx · 第 1 页 · 第 75 题",
        ],
        answer_qids=["p1_057", "p1_075"],
        verification_ok=True,
        trace=new_trace(
            "p1_057 和 p1_075 为什么答案冲突？",
            intent=AgentIntent.RESEARCH,
        ),
    )
    base.update(overrides)
    return AgentRunResult(**base)


def test_trace_markdown_contains_actions_and_tools():
    result = _result()
    result.trace.add_step("route", "多题对比", arguments={"confidence": 0.9})
    result.trace.add_step(
        "tool_call",
        "hits=2",
        tool=ToolName.SEARCH_BANK,
        arguments={"query": "p1_057"},
        latency_ms=12,
    )
    result.trace.add_step("verify", "校验通过")
    text = format_trace_markdown(result.trace)
    assert "执行轨迹" in text
    assert "路由" in text
    assert "search_bank" in text
    assert "12 ms" in text
    assert "未回退" in text


def test_citations_are_merged_under_one_heading():
    text = format_agent_citations(_result().citations)
    assert text.count("### 引用") == 1
    assert "p1_057_k" in text
    assert "p1_075_k" in text


def test_agent_result_renders_note_summary_explanation_and_warning():
    result = _result(verification_ok=False, verification_issues=["引用不足"])
    text = format_agent_result(
        result,
        note="**Agent 模式**",
        summary="两个版本答案不一致。",
        explanation="需要人工核对源文件。",
    )
    assert "**Agent 模式**" in text
    assert "答案文本：不一致" in text
    assert "Agent 校验未通过" in text
    assert "解读（模型补充，仅供参考）" in text
    assert "解析（模型补充，仅供参考）" in text
    assert text.count("### 引用") == 1


def test_summary_validation_rejects_new_qids_numbers_and_rewrites():
    result = _result()
    assert validate_summary("p1_057 和 p1_075 的答案不一致。", result) == []

    assert validate_summary("p1_999 也是冲突题。", result)
    assert validate_summary("题库共有 3 组冲突。", result)
    assert validate_summary("正确答案应为 A。", result)


def test_generate_summary_accepts_valid_and_drops_invalid():
    result = _result()
    valid = "p1_057 与 p1_075 的答案文本不一致，需要人工核对题库源文件。"

    summary, error = generate_summary(
        result.query, result, lambda *a, **k: valid
    )
    assert summary == valid
    assert error == ""

    summary, error = generate_summary(
        result.query, result, lambda *a, **k: "p1_999 的答案才是对的。"
    )
    assert summary == ""
    assert "新题号" in error or "改选" in error


def test_generate_summary_handles_llm_exception():
    result = _result()

    def boom(*args, **kwargs):
        raise RuntimeError("offline")

    summary, error = generate_summary(result.query, result, boom)
    assert summary == ""
    assert "RuntimeError" in error
