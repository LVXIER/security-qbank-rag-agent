"""阶段 1 工具执行器测试：真实题库数据 + 注入假检索管线。"""

import json

import pytest

from webui.agent import ToolExecutor
from webui.agent.contracts import ToolErrorCode


class FakePipeline:
    """不加载 embedding/reranker 的假检索管线。"""

    def __init__(self, final):
        self.final = final
        self.calls = []

    def search(self, query, recall_k=20, rrf_keep=20, final_k=5):
        self.calls.append(
            {
                "query": query,
                "recall_k": recall_k,
                "rrf_keep": rrf_keep,
                "final_k": final_k,
            }
        )
        if isinstance(self.final, Exception):
            raise self.final
        return {"final": self.final}


@pytest.fixture(scope="module")
def executor():
    return ToolExecutor()


# ============ 题库读取 ============


def test_get_question(executor):
    result = executor.call("get_question", {"qid": "p1_001"})
    assert result.ok is True
    assert result.output["qid"] == "p1_001"
    assert result.output["answer"] == "A"
    assert result.output["options"]["A"] == "VPN"
    assert result.output["source_file"] == "100题的测试集.docx"
    assert result.output["source_locator"] == "page:1,q:1"


def test_get_question_not_found(executor):
    result = executor.call("get_question", {"qid": "p1_999"})
    assert result.ok is False
    assert result.error.code is ToolErrorCode.NOT_FOUND
    assert result.output is None


def test_bank_stats_keyword_and_type(executor):
    type1 = executor.call("bank_stats", {"keyword": "类型1"})
    assert type1.ok is True
    assert type1.output["count"] == 5
    assert type1.output["qids"] == [
        "p1_001",
        "p1_004",
        "p1_006",
        "p1_022",
        "p1_025",
    ]

    upper = executor.call("bank_stats", {"keyword": "TAC"})
    lower = executor.call("bank_stats", {"keyword": "tac"})
    assert lower.output["qids"] == upper.output["qids"]
    assert upper.output["count"] == 3

    baseline = executor.call("bank_stats", {"keyword": "行为基线"})
    assert baseline.output["qids"] == ["p1_055", "p1_057", "p1_075", "p1_080"]

    multiple = executor.call("bank_stats", {"question_type": "multiple"})
    assert multiple.output["count"] == 1
    assert multiple.output["qids"] == ["p1_076"]

    total = executor.call("bank_stats", {})
    assert total.output["count"] == 98


# ============ 同题版本与答案比较 ============


def test_find_variants_conflict_group(executor):
    result = executor.call("find_variants", {"qid": "p1_057"})
    assert result.ok is True
    group = result.output["group"]
    assert group["qids"] == ["p1_057", "p1_075"]
    assert group["size"] == 2
    assert group["consistent"] is False
    assert {(a["qid"], a["letter"]) for a in group["answers"]} == {
        ("p1_057", "D"),
        ("p1_075", "B"),
    }


def test_find_variants_single_question(executor):
    result = executor.call("find_variants", {"qid": "p1_001"})
    assert result.ok is True
    assert result.output["group"]["size"] == 1
    assert result.output["group"]["consistent"] is True


def test_list_variant_groups(executor):
    all_groups = executor.call("list_variant_groups", {})
    assert all_groups.ok is True
    assert all_groups.output["count"] == 3
    assert sorted(g["size"] for g in all_groups.output["groups"]) == [2, 2, 2]

    conflicts = executor.call("list_variant_groups", {"only_conflicts": True})
    assert conflicts.output["count"] == 1
    assert conflicts.output["groups"][0]["qids"] == ["p1_057", "p1_075"]


def test_compare_answers_text_fingerprint(executor):
    same = executor.call("compare_answers", {"qids": ["p1_012", "p1_029"]})
    assert same.ok is True
    assert same.output["equal"] is True
    assert {item["letters"] for item in same.output["items"]} == {"A", "C"}

    conflict = executor.call("compare_answers", {"qids": ["p1_057", "p1_075"]})
    assert conflict.ok is True
    assert conflict.output["equal"] is False
    assert "不一致" in conflict.output["notes"][0]


def test_compare_answers_not_found(executor):
    result = executor.call(
        "compare_answers", {"qids": ["p1_001", "p1_999"]}
    )
    assert result.ok is False
    assert result.error.code is ToolErrorCode.NOT_FOUND


# ============ 引用 ============


def test_get_citation(executor):
    result = executor.call("get_citation", {"record_id": "p1_001_k"})
    assert result.ok is True
    output = result.output
    assert output["record_id"] == "p1_001_k"
    assert output["page"] == 1
    assert output["question_no"] == 1
    assert output["source_file"] == "100题的测试集.docx"
    assert "第 1 页" in output["citation"]
    assert "第 1 题" in output["citation"]


def test_get_citation_not_found(executor):
    result = executor.call("get_citation", {"record_id": "p1_999_k"})
    assert result.ok is False
    assert result.error.code is ToolErrorCode.NOT_FOUND


# ============ 检索（假管线） ============


def test_search_bank_success():
    pipeline = FakePipeline(
        [{"record_id": "p1_001_k", "rerank_score": 0.88}]
    )
    executor = ToolExecutor(pipeline=pipeline)
    result = executor.call("search_bank", {"query": "类型1 联动", "top_k": 3})

    assert result.ok is True
    hit = result.output["hits"][0]
    assert hit["qid"] == "p1_001"
    assert hit["answer"] == "A. VPN"
    assert "p1_001_k" in hit["citation"]
    assert pipeline.calls[0]["final_k"] == 3


def test_search_bank_empty_result():
    executor = ToolExecutor(pipeline=FakePipeline([]))
    result = executor.call("search_bank", {"query": "不存在的问题"})
    assert result.ok is False
    assert result.error.code is ToolErrorCode.EMPTY_RESULT
    assert result.error.retryable is False


def test_search_bank_filters_low_relevance_hits():
    pipeline = FakePipeline(
        [
            {"record_id": "p1_001_k", "rerank_score": 0.91},
            {"record_id": "p1_002_k", "rerank_score": 0.12},
        ]
    )
    executor = ToolExecutor(pipeline=pipeline)
    result = executor.call("search_bank", {"query": "类型1 联动"})
    assert result.ok is True
    assert [hit["qid"] for hit in result.output["hits"]] == ["p1_001"]


def test_search_bank_low_score_is_no_knowledge():
    executor = ToolExecutor(
        pipeline=FakePipeline(
            [{"record_id": "p1_001_k", "rerank_score": 0.02}]
        )
    )
    result = executor.call("search_bank", {"query": "今天天气怎么样"})
    assert result.ok is False
    assert result.error.code is ToolErrorCode.EMPTY_RESULT
    assert "足够相关" in result.error.message


def test_search_bank_threshold_is_configurable():
    executor = ToolExecutor(
        pipeline=FakePipeline(
            [{"record_id": "p1_001_k", "rerank_score": 0.03}]
        ),
        min_search_score=0.0,
    )
    result = executor.call("search_bank", {"query": "今天天气怎么样"})
    assert result.ok is True
    assert result.output["hits"][0]["qid"] == "p1_001"


def test_search_bank_upstream_error():
    executor = ToolExecutor(pipeline=FakePipeline(RuntimeError("boom")))
    result = executor.call("search_bank", {"query": "类型1"})
    assert result.ok is False
    assert result.error.code is ToolErrorCode.UPSTREAM_ERROR
    assert result.error.retryable is True


# ============ 参数与澄清 ============


def test_invalid_arguments_are_mapped(executor):
    result = executor.call("search_bank", {"query": "x", "top_k": 0})
    assert result.ok is False
    assert result.error.code is ToolErrorCode.INVALID_ARGUMENT

    extra = executor.call("get_question", {"qid": "p1_001", "extra": 1})
    assert extra.ok is False
    assert extra.error.code is ToolErrorCode.INVALID_ARGUMENT


def test_unknown_tool_raises(executor):
    with pytest.raises(ValueError):
        executor.call("delete_index", {})


def test_ask_user_without_handler(executor):
    result = executor.call(
        "ask_user",
        {"question": "你问的是哪种绑定？", "options": ["设备", "接口"]},
    )
    assert result.ok is True
    assert result.output == {"selected": None, "cancelled": False}


def test_ask_user_with_handler():
    executor = ToolExecutor(ask_user_handler=lambda _q, options: options[0])
    result = executor.call(
        "ask_user",
        {"question": "你问的是哪种绑定？", "options": ["设备", "接口"]},
    )
    assert result.output == {"selected": "设备", "cancelled": False}

    cancelled = ToolExecutor(ask_user_handler=lambda _q, _o: None).call(
        "ask_user",
        {"question": "请选择", "options": ["A", "B"]},
    )
    assert cancelled.output == {"selected": None, "cancelled": True}

    invalid = ToolExecutor(ask_user_handler=lambda _q, _o: "不存在").call(
        "ask_user",
        {"question": "请选择", "options": ["A", "B"]},
    )
    assert invalid.ok is False
    assert invalid.error.code is ToolErrorCode.INVALID_ARGUMENT


def test_result_is_json_serializable(executor):
    result = executor.call("bank_stats", {"keyword": "类型1"})
    payload = json.dumps(result.model_dump(mode="json"), ensure_ascii=False)
    assert "p1_001" in payload
    assert result.latency_ms >= 0
