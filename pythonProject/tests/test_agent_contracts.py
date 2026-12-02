"""阶段 0 契约测试：工具注册表、参数校验、错误一致性、route 决策、trace。"""

import pytest
from pydantic import ValidationError

from webui.agent import (
    AgentIntent,
    AgentTrace,
    ToolError,
    ToolErrorCode,
    ToolName,
    ToolResult,
    TOOL_SPECS,
    append_trace,
    load_traces,
    new_trace,
    parse_tool_arguments,
)
from webui.agent.contracts import (
    RouteDecision,
    UnknownToolError,
    VariantAnswer,
    VariantGroup,
    tool_names,
)


# ============ 工具注册表 ============


def test_registry_has_eight_read_only_tools():
    assert len(TOOL_SPECS) == 8
    assert set(TOOL_SPECS) == set(ToolName)
    assert len(tool_names()) == 8
    for spec in TOOL_SPECS.values():
        assert spec.read_only is True
        assert spec.max_latency_ms > 0
        assert spec.description


def test_unknown_tool_raises_lookup_error():
    with pytest.raises(UnknownToolError):
        parse_tool_arguments("delete_index", {})


def test_search_bank_arguments_are_validated():
    parsed = parse_tool_arguments("search_bank", {"query": "类型1 联动"})
    assert parsed.query == "类型1 联动"
    assert parsed.top_k == 5

    with pytest.raises(ValidationError):
        parse_tool_arguments("search_bank", {"query": "x", "top_k": 0})
    with pytest.raises(ValidationError):
        parse_tool_arguments("search_bank", {"query": "x", "surprise": 1})
    with pytest.raises(ValidationError):
        parse_tool_arguments("search_bank", {"query": ""})


def test_question_id_pattern_is_enforced():
    parsed = parse_tool_arguments("get_question", {"qid": "p1_001"})
    assert parsed.qid == "p1_001"
    with pytest.raises(ValidationError):
        parse_tool_arguments("get_question", {"qid": "001"})


def test_compare_answers_needs_two_unique_qids():
    parsed = parse_tool_arguments(
        "compare_answers", {"qids": ["p1_012", "p1_029"]}
    )
    assert parsed.qids == ["p1_012", "p1_029"]
    with pytest.raises(ValidationError):
        parse_tool_arguments("compare_answers", {"qids": ["p1_012"]})
    with pytest.raises(ValidationError):
        parse_tool_arguments(
            "compare_answers", {"qids": ["p1_012", "p1_012"]}
        )


def test_ask_user_needs_two_options():
    parsed = parse_tool_arguments(
        "ask_user", {"question": "你问的是哪种绑定？", "options": ["设备", "接口"]}
    )
    assert len(parsed.options) == 2
    with pytest.raises(ValidationError):
        parse_tool_arguments(
            "ask_user", {"question": "你问的是哪种绑定？", "options": ["设备"]}
        )


# ============ ToolResult 错误一致性 ============


def test_tool_result_success_and_failure_shapes():
    ok = ToolResult(
        call_id="c1",
        tool=ToolName.SEARCH_BANK,
        ok=True,
        output={"query": "x", "hits": []},
        latency_ms=12,
    )
    assert ok.error is None

    failed = ToolResult(
        call_id="c2",
        tool=ToolName.GET_QUESTION,
        ok=False,
        error=ToolError(code=ToolErrorCode.NOT_FOUND, message="未找到 p1_999"),
    )
    assert failed.output is None

    with pytest.raises(ValidationError):
        ToolResult(
            call_id="c3",
            tool=ToolName.GET_QUESTION,
            ok=True,
            error=ToolError(code=ToolErrorCode.NOT_FOUND, message="x"),
        )
    with pytest.raises(ValidationError):
        ToolResult(call_id="c4", tool=ToolName.GET_QUESTION, ok=False)
    with pytest.raises(ValidationError):
        ToolResult(
            call_id="c5",
            tool=ToolName.GET_QUESTION,
            ok=False,
            output={"qid": "p1_001"},
            error=ToolError(code=ToolErrorCode.NOT_FOUND, message="x"),
        )


# ============ RouteDecision ============


def test_route_clarify_requires_two_options():
    decision = RouteDecision(
        intent=AgentIntent.CLARIFY,
        confidence=0.7,
        reason="绑定存在歧义",
        clarify_options=["终端设备绑定", "接口/端口绑定"],
    )
    assert decision.intent is AgentIntent.CLARIFY

    with pytest.raises(ValidationError):
        RouteDecision(
            intent=AgentIntent.CLARIFY,
            confidence=0.7,
            clarify_options=["只有一个"],
        )
    with pytest.raises(ValidationError):
        RouteDecision(intent=AgentIntent.DIRECT, confidence=1.5)


# ============ VariantGroup 派生字段 ============


def test_variant_group_size_roundtrips():
    group = VariantGroup(
        qids=["p1_057", "p1_075"],
        consistent=False,
        answers=[
            VariantAnswer(qid="p1_057", letter="D", text="abnormalBaseFromSabre"),
            VariantAnswer(qid="p1_075", letter="B", text="gebAbnormalBase"),
        ],
    )
    assert group.size == 2

    dumped = group.model_dump()
    assert dumped["size"] == 2
    restored = VariantGroup.model_validate(dumped)
    assert restored.size == 2
    assert restored.qids == ["p1_057", "p1_075"]


# ============ Trace ============


def test_trace_step_tool_only_for_tool_call():
    trace = new_trace("p1_057 和 p1_075 冲突吗？", intent=AgentIntent.RESEARCH)
    step = trace.add_step(
        "tool_call",
        "找到 2 个版本",
        tool=ToolName.FIND_VARIANTS,
        arguments={"qid": "p1_057"},
        latency_ms=30,
    )
    assert step.step_id == 1

    with pytest.raises(ValidationError):
        trace.add_step("tool_call", "缺少工具")
    with pytest.raises(ValidationError):
        trace.add_step("route", "路由不应带工具", tool=ToolName.SEARCH_BANK)


def test_trace_finish_and_jsonl_roundtrip(tmp_path):
    trace = new_trace("题库中类型1有几道题？", intent=AgentIntent.RESEARCH)
    trace.add_step("route", "判定为聚合", latency_ms=1)
    trace.add_step(
        "tool_call",
        "命中 5 题",
        tool=ToolName.BANK_STATS,
        arguments={"keyword": "类型1"},
        latency_ms=20,
    )
    trace.finish("5 道", ["### 引用"], total_latency_ms=None)
    assert trace.total_latency_ms == 21

    path = tmp_path / "traces.jsonl"
    append_trace(path, trace)

    second = new_trace("第二问")
    second.add_step("route", "direct", latency_ms=2)
    second.finish("ok")
    append_trace(path, second)

    loaded = load_traces(path)
    assert [item.query for item in loaded] == ["题库中类型1有几道题？", "第二问"]
    assert loaded[0].steps[1].tool is ToolName.BANK_STATS
    assert loaded[0].total_latency_ms == 21
    assert loaded[1].total_latency_ms == 2


def test_load_traces_missing_file_returns_empty(tmp_path):
    assert load_traces(tmp_path / "nope.jsonl") == []


def test_trace_rejects_extra_fields():
    trace = new_trace("x")
    payload = trace.model_dump()
    payload["unexpected"] = True
    with pytest.raises(ValidationError):
        AgentTrace.model_validate(payload)
