"""阶段 5 泛化评估判定口径测试。"""

from webui.agent import AgentIntent, AgentRunResult, new_trace

from evaluate_agent_generalization import judge

GOLD = {"p1_052": "D", "p1_057": "D", "p1_075": "B"}


def _result(**overrides):
    base = dict(
        query="q",
        intent=AgentIntent.DIRECT,
        plan_kind="direct",
        answer="答案：D",
        answer_qids=["p1_052"],
        answer_letters="D",
        verification_ok=True,
        trace=new_trace("q", intent=AgentIntent.DIRECT),
    )
    base.update(overrides)
    return AgentRunResult(**base)


def test_single_requires_allowed_qid_and_letter():
    item = {
        "category": "single",
        "allowed_qids": ["p1_052"],
        "required_qids": [],
    }
    result = _result(citations=["### 引用\n- [1] `p1_052_k`"])
    assert judge(item, result, GOLD)[0]

    assert not judge(item, _result(answer_letters="A", citations=["x"]), GOLD)[0]
    wrong_qid = _result(
        answer_qids=["p1_075"], answer_letters="B", citations=["x"]
    )
    assert not judge(item, wrong_qid, GOLD)[0]


def test_aggregation_accepts_index_based_answer_without_citations():
    item = {
        "category": "aggregation",
        "required_qids": [],
        "allowed_qids": [],
        "expected_count": 98,
        "expected_marker": "98",
    }
    result = _result(
        plan_kind="aggregation_stats",
        answer="题库共有 98 道题。",
        answer_qids=[f"p1_{i:03d}" for i in range(1, 99)],
    )
    assert judge(item, result, GOLD)[0]


def test_conflict_list_does_not_require_record_citations():
    item = {
        "category": "conflict",
        "required_qids": ["p1_057", "p1_075"],
        "allowed_qids": [],
        "expected_marker": "冲突",
    }
    result = _result(
        plan_kind="conflict_list",
        answer="题库中共有 1 组答案冲突的同题版本。",
        answer_qids=["p1_057", "p1_075"],
    )
    assert judge(item, result, GOLD)[0]


def test_conflict_choice_requires_matching_clarify_options():
    item = {
        "category": "conflict",
        "required_qids": [],
        "clarify_options": ["以 p1_057 为准", "以 p1_075 为准"],
        "expect_clarify": True,
        "expected_marker": "无法自动判定",
    }
    result = _result(
        intent=AgentIntent.CLARIFY,
        plan_kind="clarify",
        answer="无法自动判定哪个正确。\n- 以 p1_057 为准\n- 以 p1_075 为准",
        clarify_options=["以 p1_057 为准", "以 p1_075 为准"],
        answer_qids=[],
        answer_letters="",
    )
    assert judge(item, result, GOLD)[0]

    mismatched = result.model_copy(
        update={"clarify_options": ["以 p1_057 为准"]}
    )
    assert not judge(item, mismatched, GOLD)[0]
