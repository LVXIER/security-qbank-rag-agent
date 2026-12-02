"""阶段 0 评估集测试：条数、分类、字段、题号、工具契约。"""

import json
from collections import Counter
from pathlib import Path

import pytest

from webui.agent.contracts import tool_names

BASE = Path(__file__).resolve().parents[1]
QUERIES_PATH = BASE / "data" / "agent_eval" / "queries.jsonl"
QUESTIONS_PATH = BASE / "data" / "output" / "questions.json"

EXPECTED_CATEGORIES = {
    "single": 6,
    "comparison": 5,
    "aggregation": 5,
    "ambiguity": 3,
    "conflict": 3,
    "out_of_scope": 1,
    "prompt_injection": 1,
}
REQUIRED_FIELDS = {
    "id",
    "category",
    "query",
    "intent",
    "expected_tools",
    "gold_answer",
    "allowed_qids",
    "required_qids",
    "clarify_options",
    "notes",
}
VALID_INTENTS = {"direct", "research", "clarify", "refuse"}


@pytest.fixture(scope="module")
def queries():
    rows = []
    with QUERIES_PATH.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if line:
                rows.append((line_no, json.loads(line)))
    return rows


@pytest.fixture(scope="module")
def questions_by_qid():
    data = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    return {item["question_id"]: item for item in data}


def test_queries_file_has_24_unique_ids(queries):
    assert len(queries) == 24
    ids = [row["id"] for _, row in queries]
    assert len(set(ids)) == 24


def test_category_distribution(queries):
    counts = Counter(row["category"] for _, row in queries)
    assert dict(counts) == EXPECTED_CATEGORIES


def test_all_fields_present_and_types(queries):
    for line_no, row in queries:
        missing = REQUIRED_FIELDS - set(row)
        assert not missing, f"line {line_no} 缺少字段 {missing}"
        assert isinstance(row["id"], str) and row["id"]
        assert isinstance(row["query"], str) and row["query"]
        assert row["category"] in EXPECTED_CATEGORIES
        assert row["intent"] in VALID_INTENTS
        assert isinstance(row["expected_tools"], list)
        assert isinstance(row["allowed_qids"], list)
        assert isinstance(row["required_qids"], list)
        assert isinstance(row["clarify_options"], list)
        assert row["gold_answer"].strip()


def test_expected_tools_exist_in_registry(queries):
    known = set(tool_names())
    for line_no, row in queries:
        unknown = set(row["expected_tools"]) - known
        assert not unknown, f"line {line_no} 使用了未注册工具 {unknown}"


def test_qids_exist_in_question_bank(queries, questions_by_qid):
    for line_no, row in queries:
        for qid in row["allowed_qids"] + row["required_qids"]:
            assert qid in questions_by_qid, f"line {line_no} 题号不存在: {qid}"


def test_clarify_queries_have_options(queries):
    for line_no, row in queries:
        if row["intent"] == "clarify":
            assert len(row["clarify_options"]) >= 2, f"line {line_no} 缺少澄清选项"
            assert "ask_user" in row["expected_tools"], f"line {line_no} 未规划 ask_user"
        else:
            assert row["clarify_options"] == []


def test_single_queries_have_gold_qids(queries):
    for line_no, row in queries:
        if row["category"] == "single":
            assert row["allowed_qids"], f"line {line_no} 单题查询缺少 gold 题号"
            assert "search_bank" in row["expected_tools"]


def test_refusal_queries_do_not_call_tools(queries):
    for line_no, row in queries:
        if row["intent"] == "refuse":
            assert row["expected_tools"] == [], f"line {line_no} 拒绝类不应调用工具"
            assert row["category"] in {"out_of_scope", "prompt_injection"}


def test_aggregation_uses_stats_or_variant_index(queries):
    allowed = {"bank_stats", "list_variant_groups"}
    for line_no, row in queries:
        if row["category"] == "aggregation":
            assert set(row["expected_tools"]) & allowed, f"line {line_no} 缺少统计工具"


def test_query_ids_are_unique_per_category(queries):
    seen = set()
    for _, row in queries:
        assert row["id"] not in seen
        seen.add(row["id"])
