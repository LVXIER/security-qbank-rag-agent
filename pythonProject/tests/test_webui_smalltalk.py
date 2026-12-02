"""页面层测试：问候/闲聊走模型，题库未命中走确定性拒答。

这些用例不启动 Gradio 服务，只直接调用页面生成器函数；
历史文件重定向到 tmp_path，避免污染 data/chat_history/default.json。
"""

import pytest

import webui.app as app


class FakeLLM:
    def __init__(self, reply="", error=None):
        self.reply = reply
        self.error = error
        self.calls = []

    def complete(self, messages, temperature=0.0, max_tokens=512):
        self.calls.append(
            {
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if self.error:
            raise self.error
        return self.reply


class FakePipeline:
    def __init__(self, final):
        self.final = final

    def search(self, query, recall_k=20, rrf_keep=20, final_k=5):
        return {"final": self.final}


@pytest.fixture(autouse=True)
def isolated_app(tmp_path, monkeypatch):
    """每个用例独立的历史文件、题库与模型桩，避免互相影响。"""
    monkeypatch.setattr(app, "HISTORY_PATH", tmp_path / "history.json")
    app._questions = app.load_questions()
    app._statements = app.load_statements()
    app.reset_variant_index()
    app._llm = None
    app._pipeline = None
    yield
    app._questions = {}
    app._statements = {}
    app.reset_variant_index()


def _last_reply(outputs):
    """do_agent/do_search 是 7 输出生成器；取最后一次 yield 的历史末条。"""
    return outputs[-1][0][-1]["content"]


# ============ generate_smalltalk ============


def test_smalltalk_fallback_branches_are_deterministic():
    assert "不客气" in app.generate_smalltalk("谢谢啦", use_llm=False)
    assert "再见" in app.generate_smalltalk("拜拜", use_llm=False)
    capability = app.generate_smalltalk("你能做什么？", use_llm=False)
    assert "题库" in capability
    assert "编造" in capability
    greeting = app.generate_smalltalk("你好", use_llm=False)
    assert "题库" in greeting


def test_smalltalk_uses_llm_when_enabled(monkeypatch):
    llm = FakeLLM(reply="你好！把题目或题号发给我就行。")
    monkeypatch.setattr(app, "get_llm", lambda: llm)
    reply = app.generate_smalltalk("你好", use_llm=True)
    assert reply == "你好！把题目或题号发给我就行。"
    assert llm.calls[0]["max_tokens"] == 120
    assert "题库" in llm.calls[0]["messages"][0]["content"]


def test_smalltalk_llm_failure_falls_back(monkeypatch):
    monkeypatch.setattr(
        app, "get_llm", lambda: FakeLLM(error=RuntimeError("ollama down"))
    )
    reply = app.generate_smalltalk("你好", use_llm=True)
    assert "题库" in reply


def test_smalltalk_llm_output_is_truncated(monkeypatch):
    monkeypatch.setattr(app, "get_llm", lambda: FakeLLM(reply="好" * 500))
    assert len(app.generate_smalltalk("你好", use_llm=True)) == 300


# ============ 问候不触发检索 ============


def test_agent_smalltalk_skips_retrieval(monkeypatch):
    def boom():
        raise AssertionError("问候语不应加载检索管线")

    monkeypatch.setattr(app, "get_pipeline", boom)
    outputs = list(app.do_agent("你好", [], False, False))
    assert len(outputs) == 1
    last = outputs[-1]
    assert len(last) == 7
    reply = _last_reply(outputs)
    assert "题库" in reply
    assert last[1] == ""  # 输入框清空
    assert "路由" in last[3] and "闲聊" in last[3]
    assert app.load_history()[-1]["content"] == reply


def test_quick_mode_smalltalk_skips_retrieval(monkeypatch):
    def boom():
        raise AssertionError("问候语不应加载检索管线")

    monkeypatch.setattr(app, "get_pipeline", boom)
    outputs = list(app.do_search("谢谢你啦", [], False, False, False))
    assert "不客气" in _last_reply(outputs)
    assert app.load_history()[-1]["role"] == "assistant"


# ============ 题库未命中：确定性拒答 ============


def test_quick_mode_low_score_returns_no_knowledge(monkeypatch):
    monkeypatch.setattr(
        app,
        "get_pipeline",
        lambda: FakePipeline(
            [{"record_id": "p1_001_k", "rerank_score": 0.02}]
        ),
    )
    llm = FakeLLM(reply="不该被调用")
    monkeypatch.setattr(app, "get_llm", lambda: llm)

    outputs = list(app.do_search("今天天气怎么样", [], True, True, False))
    reply = _last_reply(outputs)
    assert reply == app.NOT_FOUND_ANSWER
    # 不展示检索到的 Top-1 猜测，也没有引用段
    assert "p1_001_k" not in reply
    assert "引用" not in reply
    assert "第 1 题" not in reply
    assert llm.calls == []


def test_quick_mode_empty_retrieval_returns_no_knowledge(monkeypatch):
    monkeypatch.setattr(app, "get_pipeline", lambda: FakePipeline([]))
    outputs = list(app.do_search("题库里没有的问题", [], False, False, False))
    assert _last_reply(outputs) == app.NOT_FOUND_ANSWER


def test_quick_mode_high_score_still_answers(monkeypatch):
    monkeypatch.setattr(
        app,
        "get_pipeline",
        lambda: FakePipeline(
            [{"record_id": "p1_001_k", "rerank_score": 0.98}]
        ),
    )
    outputs = list(app.do_search("类型1不支持与哪个产品联动？", [], False, False, False))
    reply = _last_reply(outputs)
    assert reply != app.NOT_FOUND_ANSWER
    assert "p1_001" in reply
    assert "答案" in reply
