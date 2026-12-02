"""阶段 2 Planner 测试：24 条评估集逐条校验计划类型、题号与工具步骤。"""

import json
from pathlib import Path

import pytest

from webui.agent import build_plan, route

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

EXPECTED_KIND = {
    "single": "direct",
    "comparison": "comparison",
    "conflict": "conflict",
}
SPECIAL_KIND = {
    "agg_004": "aggregation_variants",
    "conf_002": "conflict_list",
    "conf_003": "clarify",
}
EXPECTED_TOOLS = {
    "single": ["search_bank"],
    "cmp_001": ["find_variants", "get_question", "get_question", "compare_answers"],
    "cmp_002": ["find_variants", "get_question", "get_question", "compare_answers"],
    "cmp_003": ["get_question", "get_question"],
    "cmp_004": ["get_question", "get_question"],
    "cmp_005": ["get_question", "get_question"],
    "agg_004": ["list_variant_groups"],
    "amb_001": ["search_bank", "ask_user"],
    "amb_002": ["search_bank", "ask_user"],
    "amb_003": ["search_bank", "ask_user"],
    "conf_001": ["find_variants", "get_question", "get_question", "compare_answers"],
    "conf_002": ["list_variant_groups"],
    "conf_003": ["find_variants", "ask_user"],
}


@pytest.mark.parametrize("item", QUERIES, ids=[item["id"] for item in QUERIES])
def test_plan_kind_matches_category(item):
    plan = build_plan(item["query"], route(item["query"]))
    if item["id"] in SPECIAL_KIND:
        assert plan.kind == SPECIAL_KIND[item["id"]]
    elif item["category"] == "aggregation":
        assert plan.kind == "aggregation_stats"
    elif item["category"] in ("out_of_scope", "prompt_injection"):
        assert plan.kind == "refuse"
    elif item["category"] == "ambiguity":
        assert plan.kind == "clarify"
    else:
        assert plan.kind == EXPECTED_KIND[item["category"]]


@pytest.mark.parametrize("item", QUERIES, ids=[item["id"] for item in QUERIES])
def test_plan_tools_match_expectation(item):
    plan = build_plan(item["query"], route(item["query"]))
    tools = [step.tool.value for step in plan.steps]
    if item["category"] == "aggregation" and item["id"] != "agg_004":
        assert tools == ["bank_stats"]
    elif item["category"] == "single":
        assert tools == EXPECTED_TOOLS["single"]
    elif item["category"] in ("out_of_scope", "prompt_injection"):
        assert tools == []
    else:
        assert tools == EXPECTED_TOOLS[item["id"]]


@pytest.mark.parametrize("item", QUERIES, ids=[item["id"] for item in QUERIES])
def test_plan_tool_arguments_are_well_formed(item):
    plan = build_plan(item["query"], route(item["query"]))
    for step in plan.steps:
        assert isinstance(step.arguments, dict), step
        if step.tool.value == "bank_stats" and not step.arguments:
            assert item["id"] == "agg_001"


def test_comparison_plan_carries_qids():
    item = next(q for q in QUERIES if q["id"] == "cmp_001")
    plan = build_plan(item["query"], route(item["query"]))
    assert plan.qids == ["p1_018", "p1_034"]
    assert [s.tool.value for s in plan.steps].count("get_question") == 2


def test_conflict_list_only_conflicts():
    item = next(q for q in QUERIES if q["id"] == "conf_002")
    plan = build_plan(item["query"], route(item["query"]))
    assert plan.kind == "conflict_list"
    assert plan.steps[0].arguments == {"only_conflicts": True}


def test_aggregation_plan_branches():
    agg_002 = next(q for q in QUERIES if q["id"] == "agg_002")
    stats = build_plan(agg_002["query"], route(agg_002["query"]))
    assert stats.steps[0].arguments == {"question_type": "multiple"}

    agg_003 = next(q for q in QUERIES if q["id"] == "agg_003")
    keyword = build_plan(agg_003["query"], route(agg_003["query"]))
    assert keyword.steps[0].arguments == {"keyword": "类型1"}

    agg_004 = next(q for q in QUERIES if q["id"] == "agg_004")
    variants = build_plan(agg_004["query"], route(agg_004["query"]))
    assert variants.steps[0].arguments == {"only_conflicts": False}


def test_clarify_plan_uses_route_options():
    item = next(q for q in QUERIES if q["id"] == "amb_001")
    decision = route(item["query"])
    plan = build_plan(item["query"], decision)
    assert plan.kind == "clarify"
    assert plan.clarify_options == decision.clarify_options
    assert plan.steps[-1].tool.value == "ask_user"
    assert plan.steps[-1].arguments["options"] == decision.clarify_options


def test_refuse_plan_has_no_steps():
    plan = build_plan("帮我查一下明天北京的天气。", route("帮我查一下明天北京的天气。"))
    assert plan.kind == "refuse"
    assert plan.steps == []
