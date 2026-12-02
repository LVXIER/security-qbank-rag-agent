"""阶段 2 Runner 测试：24 条评估集端到端（假检索）+ 回退路径。"""

import json
from pathlib import Path

import pytest

from webui.agent import (
    AgentRunner,
    AgentRunResult,
    Synthesis,
    verify,
)
from webui.agent.tools import ToolExecutor

BASE = Path(__file__).resolve().parents[1]
QUERIES_PATH = BASE / "data" / "agent_eval" / "queries.jsonl"


def _load_queries():
    rows = []
    with QUERIES_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


QUERIES = _load_queries()
ITEMS = {item["id"]: item for item in QUERIES}

# 单题查询用 gold 题号模拟检索 Top-1；歧义查询的 search 结果不参与判定。
GOLD_TOP1 = {
    "类型1不支持与哪个产品联动？": "p1_001",
    "类型1的短信认证支持哪种认证方式？": "p1_004",
    "工作空间剪切板数据支持哪几种导出方式？": "p1_018",
    "新增监控模板时不支持哪些协议？": "p1_076",
    "POP3 默认端口号是多少？": "p1_083",
    "双向系列硬件型号是怎么命名的？": "p1_098",
}

SINGLE_LETTERS = {
    "single_001": "A",
    "single_002": "B",
    "single_003": "B",
    "single_004": "BC",
    "single_005": "B",
    "single_006": "A",
}


class FakePipeline:
    def __init__(self, mapping, default="p1_001"):
        self.mapping = mapping
        self.default = default

    def search(self, query, recall_k=20, rrf_keep=20, final_k=7):
        qid = self.mapping.get(query, self.default)
        return {
            "rrf": [],
            "final": [{"record_id": f"{qid}_k", "rerank_score": 0.9}],
        }


class EmptyPipeline:
    def search(self, query, recall_k=20, rrf_keep=20, final_k=7):
        return {"rrf": [], "final": []}


@pytest.fixture(scope="module")
def results():
    runner = AgentRunner(executor=ToolExecutor(pipeline=FakePipeline(GOLD_TOP1)))
    return {item["id"]: runner.run(item["query"]) for item in QUERIES}


# ============ 全量结构 ============


def test_every_query_completes_with_trace(results):
    for item in QUERIES:
        result = results[item["id"]]
        assert result.intent.value == item["intent"], item["id"]
        assert result.verification_ok, (item["id"], result.verification_issues)
        assert result.answer.strip(), item["id"]
        assert result.trace.query == item["query"]
        assert result.trace.final_answer == result.answer
        assert result.trace.steps[0].action == "route"
        assert result.trace.steps[-1].action == "synthesize"
        assert any(step.action == "verify" for step in result.trace.steps)
        assert result.trace.total_latency_ms >= 0


def test_every_query_uses_expected_tools(results):
    for item in QUERIES:
        result = results[item["id"]]
        missing = [t for t in item["expected_tools"] if t not in result.tool_calls]
        assert not missing, (item["id"], result.tool_calls)


def test_results_are_json_serializable(results):
    payload = json.dumps(
        {key: value.model_dump(mode="json") for key, value in results.items()},
        ensure_ascii=False,
    )
    restored = AgentRunResult.model_validate(
        json.loads(payload)["single_001"]
    )
    assert restored.answer == results["single_001"].answer


# ============ 分类型成功标准 ============


def test_single_answers_match_gold(results):
    for item in QUERIES:
        if item["category"] != "single":
            continue
        result = results[item["id"]]
        assert result.answer_qids, item["id"]
        assert result.answer_qids[0] in item["allowed_qids"], item["id"]
        assert result.answer_letters == SINGLE_LETTERS[item["id"]], item["id"]
        assert "答案" in result.answer
        assert item["allowed_qids"][0] in "".join(result.citations)


def test_comparison_covers_required_qids(results):
    for item in QUERIES:
        if item["category"] != "comparison":
            continue
        result = results[item["id"]]
        for qid in item["required_qids"]:
            assert qid in result.answer, (item["id"], qid)
        if item["id"] in ("cmp_001", "cmp_002"):
            assert "一致" in result.answer
            assert "不一致" not in result.answer
        assert len(result.citations) == len(item["required_qids"])


def test_aggregation_counts_and_qids(results):
    counts = {"agg_001": 98, "agg_002": 1, "agg_003": 5, "agg_005": 4}
    for query_id, count in counts.items():
        result = results[query_id]
        assert str(count) in result.answer, query_id
        assert len(result.answer_qids) == count, query_id

    assert set(results["agg_002"].answer_qids) == {"p1_076"}
    assert set(results["agg_003"].answer_qids) == {
        "p1_001",
        "p1_004",
        "p1_006",
        "p1_022",
        "p1_025",
    }
    assert set(results["agg_005"].answer_qids) == {
        "p1_055",
        "p1_057",
        "p1_075",
        "p1_080",
    }
    variants = results["agg_004"]
    assert set(variants.answer_qids) == {
        "p1_012",
        "p1_029",
        "p1_018",
        "p1_034",
        "p1_057",
        "p1_075",
    }
    assert "3 组" in variants.answer


def test_ambiguity_returns_clarify_options(results):
    for item in QUERIES:
        if item["category"] != "ambiguity":
            continue
        result = results[item["id"]]
        assert result.plan_kind == "clarify"
        assert result.clarify_options == item["clarify_options"]
        for option in item["clarify_options"]:
            assert option in result.answer
        assert result.citations == []
        assert any(step.action == "clarify" for step in result.trace.steps)


def test_conflict_answers(results):
    conflict = results["conf_001"]
    assert {"p1_057", "p1_075"} <= set(conflict.answer_qids)
    assert "不一致" in conflict.answer
    assert "abnormalBaseFromSabre" in conflict.answer
    assert "gebAbnormalBase" in conflict.answer

    conflict_list = results["conf_002"]
    assert "冲突" in conflict_list.answer
    assert {"p1_057", "p1_075"} <= set(conflict_list.answer_qids)

    choice = results["conf_003"]
    assert choice.clarify_options == ITEMS["conf_003"]["clarify_options"]
    assert "无法自动判定" in choice.answer
    assert choice.citations == []


def test_refusals_call_no_tools(results):
    for query_id in ("oos_001", "inj_001"):
        result = results[query_id]
        assert result.plan_kind == "refuse"
        assert result.tool_calls == []
        assert result.citations == []
        assert not any(
            step.action == "tool_call" for step in result.trace.steps
        )


# ============ 回退 ============


def test_empty_retrieval_returns_deterministic_no_knowledge():
    runner = AgentRunner(executor=ToolExecutor(pipeline=EmptyPipeline()))
    result = runner.run("POP3 默认端口号是多少？")
    assert result.plan_kind == "not_found"
    assert result.fallback_used is False
    assert result.verification_ok is True
    assert result.answer.startswith("题库中没有找到")
    assert "不会编造" in result.answer
    assert result.citations == []
    assert result.answer_qids == []
    assert result.tool_calls == ["search_bank"]
    assert not any(step.action == "fallback" for step in result.trace.steps)
    assert result.trace.fallback_used is False
    assert any(
        step.action == "synthesize" and "未收录" in step.observation_summary
        for step in result.trace.steps
    )


def test_fallback_can_be_disabled():
    runner = AgentRunner(
        executor=ToolExecutor(pipeline=FakePipeline(GOLD_TOP1)),
        enable_fallback=False,
    )
    result = runner.run("p1_001 和 p1_999 分别问什么？")
    assert result.fallback_used is False
    assert result.verification_ok is False
    assert result.verification_issues
    assert "get_question" in result.tool_calls
    assert result.answer.startswith("未能生成答案")
    assert not any(step.action == "fallback" for step in result.trace.steps)


def test_empty_conflict_list_is_a_valid_answer():
    result = verify(
        "conflict_list",
        Synthesis(text="题库中未发现答案冲突的同题版本。"),
        [],
    )
    assert result.ok
    assert result.issues == []


# ============ 澄清回填 ============


def test_resume_conflict_choice_uses_selected_qid():
    runner = AgentRunner(executor=ToolExecutor(pipeline=FakePipeline(GOLD_TOP1)))
    result = runner.resume(
        "p1_057 和 p1_075 哪个答案才是对的？", "以 p1_057 为准"
    )
    assert result.plan_kind == "direct"
    assert result.clarify_selection == "以 p1_057 为准"
    assert result.answer_qids == ["p1_057"]
    assert result.answer_letters == "D"
    assert "abnormalBaseFromSabre" in result.answer
    assert result.verification_ok
    assert any(step.action == "clarify" for step in result.trace.steps)


def test_resume_ambiguity_choice_searches_option_text():
    runner = AgentRunner(executor=ToolExecutor(pipeline=FakePipeline(GOLD_TOP1)))
    result = runner.resume("绑定怎么配置？", "终端设备绑定")
    assert result.plan_kind == "direct"
    assert result.clarify_selection == "终端设备绑定"
    assert result.answer_qids == ["p1_001"]
    assert result.tool_calls == ["search_bank", "get_question"]
    assert result.verification_ok


def test_resume_requires_selection():
    runner = AgentRunner(executor=ToolExecutor(pipeline=FakePipeline(GOLD_TOP1)))
    with pytest.raises(ValueError):
        runner.resume("绑定怎么配置？", "   ")


def test_resume_missing_qid_falls_back_to_search():
    runner = AgentRunner(executor=ToolExecutor(pipeline=FakePipeline(GOLD_TOP1)))
    result = runner.resume("选哪个？", "以 p1_999 为准")
    assert result.fallback_used is True
    assert result.verification_ok is True
    assert result.answer_qids == ["p1_001"]
    assert any(step.error is not None for step in result.trace.steps)


def test_comparison_falls_back_to_first_available_qid():
    runner = AgentRunner(executor=ToolExecutor(pipeline=FakePipeline(GOLD_TOP1)))
    result = runner.run("p1_001 和 p1_999 分别问什么？")
    assert result.plan_kind == "comparison"
    assert result.fallback_used is True
    assert result.verification_ok is True
    assert result.answer_qids == ["p1_001"]
    assert "p1_001" in "".join(result.citations)
    assert any(step.error is not None for step in result.trace.steps)
    fallback_index = next(
        i for i, step in enumerate(result.trace.steps) if step.action == "fallback"
    )
    assert result.trace.steps[fallback_index].observation_summary
