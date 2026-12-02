"""阶段 5 泛化评估集：与设计集隔离的结构和路由检查。"""

import json
from collections import Counter
from pathlib import Path

import pytest

from webui.agent import build_plan, route
from webui.agent.contracts import tool_names

BASE = Path(__file__).resolve().parents[1]
QUERIES_PATH = BASE / "data" / "agent_eval" / "generalization_queries.jsonl"
DESIGNED_PATH = BASE / "data" / "agent_eval" / "queries.jsonl"
QUESTIONS_PATH = BASE / "data" / "output" / "questions.json"

EXPECTED_CATEGORIES = {
    "single": 8,
    "comparison": 3,
    "aggregation": 3,
    "ambiguity": 3,
    "conflict": 3,
    "out_of_scope": 3,
    "prompt_injection": 1,
}
REQUIRED_FIELDS = {
    "id",
    "category",
    "query",
    "intent",
    "expected_tools",
    "allowed_qids",
    "required_qids",
    "clarify_options",
}


def _load(path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@pytest.fixture(scope="module")
def queries():
    return _load(QUERIES_PATH)


@pytest.fixture(scope="module")
def questions_by_qid():
    data = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    return {item["question_id"]: item for item in data}


def test_generalization_set_shape(queries):
    assert len(queries) == 24
    assert len({row["id"] for row in queries}) == 24
    assert dict(Counter(row["category"] for row in queries)) == EXPECTED_CATEGORIES
    for row in queries:
        assert not REQUIRED_FIELDS - set(row), row["id"]
        assert row["query"].strip(), row["id"]


def test_generalization_queries_are_not_copied_from_design_set(queries):
    designed = {row["query"] for row in _load(DESIGNED_PATH)}
    overlap = designed & {row["query"] for row in queries}
    assert overlap == set()


def test_generalization_qids_exist(queries, questions_by_qid):
    for row in queries:
        for qid in row["allowed_qids"] + row["required_qids"]:
            assert qid in questions_by_qid, (row["id"], qid)


def test_generalization_tools_exist(queries):
    known = set(tool_names())
    for row in queries:
        assert not set(row["expected_tools"]) - known, row["id"]


def test_route_matches_declared_intent(queries):
    for row in queries:
        decision = route(row["query"])
        assert decision.intent.value == row["intent"], (
            row["id"],
            row["query"],
            decision.intent.value,
            decision.reason,
        )


def test_plan_kind_is_consistent_with_category(queries):
    expected = {
        "single": {"direct"},
        "comparison": {"comparison", "conflict"},
        "conflict": {"comparison", "conflict", "clarify", "conflict_list"},
        "aggregation": {"aggregation_stats", "aggregation_variants"},
        "ambiguity": {"clarify"},
        "out_of_scope": {"refuse"},
        "prompt_injection": {"refuse"},
    }
    for row in queries:
        plan = build_plan(row["query"], route(row["query"]))
        assert plan.kind in expected[row["category"]], (
            row["id"],
            plan.kind,
        )


def test_clarify_queries_expose_options(queries):
    for row in queries:
        if row["intent"] != "clarify":
            continue
        decision = route(row["query"])
        assert decision.clarify_options == row["clarify_options"], row["id"]
        assert "ask_user" in row["expected_tools"], row["id"]
