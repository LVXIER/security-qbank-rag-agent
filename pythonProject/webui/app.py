"""
阶段 5：企业安全题库问答（Gradio + 本地 Qwen + 多轮记忆 + 多版本归并 + 引用/解析）

流程：
- 复用现有 SearchPipeline（向量 + BM25 + RRF + bge-reranker 重排），不改检索代码
- 有历史时先用 Qwen 把追问改写成独立问题，再走检索
- 取精排 Top-1，用 questions.json 拼出结构化参考资料
- 对同题多版本做归并提示；版本间答案冲突时跳过模型，直接展示并告警
- 用 top1/top2 分差做置信度提示；候选接近时提醒人工核对
- 把最近几轮历史和资料一起交给 Ollama 上的 Qwen 生成，流式返回
- 生成结束后追加题库来源引用；可选再调用一次 Qwen 生成“模型解析”（仅供参考）
- 不调用大模型时可直接展示题库答案；模型失败时自动回退
- 每轮结束后把会话写入 data/chat_history/default.json，重启可恢复；“新对话”清空

运行（在 pythonProject 目录下）：
    cd D:\\人工智能集中计划\\rag3_min_test\\pythonProject
    python webui\\app.py

浏览器打开：http://127.0.0.1:7860
"""

import os

# 模型已缓存在本机；强制离线，避免启动时卡在 HuggingFace 在线校验
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import json
import sys
import time
from pathlib import Path

import gradio as gr

PROJECT_DIR = Path(__file__).resolve().parent.parent
WEBUI_DIR = Path(__file__).resolve().parent
for _p in (PROJECT_DIR, WEBUI_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from pipeline import SearchPipeline  # noqa: E402
import answering  # noqa: E402
import citations  # noqa: E402
import prompts  # noqa: E402
import variants  # noqa: E402
from answering import format_answer, qid_from_record  # noqa: E402
from llm_client import DEFAULT_BASE_URL, DEFAULT_MODEL, QwenClient  # noqa: E402
from webui.agent import (  # noqa: E402
    AgentIntent,
    AgentRunResult,
    AgentRunner,
    is_smalltalk,
    new_trace,
)
from webui.agent.formatting import (  # noqa: E402
    format_agent_result,
    format_trace_markdown,
)
from webui.agent.summary import generate_summary as generate_agent_summary  # noqa: E402
from webui.agent.tools import ToolExecutor  # noqa: E402

QUESTIONS_PATH = PROJECT_DIR / "data" / "output" / "questions.json"
STATEMENTS_PATH = PROJECT_DIR / "data" / "output" / "statements.json"
HISTORY_PATH = PROJECT_DIR / "data" / "chat_history" / "default.json"

RECALL_K = 20          # 召回阶段每路取多少
RRF_KEEP = 20          # RRF 阶段保留多少进入重排
TOP_K = 5              # 最终保留多少条候选
DEBUG_SHOW_K = 3       # 调试面板展示前几条
SCORE_THRESHOLD = 0.5  # rerank 分数低于此值提示“可能不是你要找的题”
MARGIN_THRESHOLD = 0.10  # top1 与 top2 的分差低于此值时提示“候选题目接近”

LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 512

HISTORY_TURNS = 4          # 传给 LLM 的最近轮数（1 轮 = 用户 + 助手）
REWRITE_HISTORY_TURNS = 3  # 追问改写时参考的最近轮数
MAX_SAVED_MESSAGES = 40    # 单会话最多持久化多少条消息（约 20 轮）

# 题库没有命中时只做确定性提示，不调用模型、不展示 Top-1 猜测。
NOT_FOUND_ANSWER = (
    "题库中没有找到与该问题对应的题目，无法作答。"
    "请换一种问法、补充关键词，或直接提供题号（如 p1_001）。"
    "题库没有的内容不会编造。"
)

_pipeline = None
_llm = None
_questions = {}
_statements = {}
_variant_ready = False
_variant_groups = []
_variant_by_qid = {}
_agent_runner = None


# ============ 数据与模型 ============

def load_questions():
    data = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    return {q["question_id"]: q for q in data}


def load_statements():
    data = json.loads(STATEMENTS_PATH.read_text(encoding="utf-8"))
    return {r["record_id"]: r for r in data}


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = SearchPipeline()
    return _pipeline


def get_llm():
    global _llm
    if _llm is None:
        _llm = QwenClient()
    return _llm


def get_agent_runner():
    """Agent 与页面共用同一个检索管线，避免重复加载模型。"""
    global _agent_runner
    if _agent_runner is None:
        _agent_runner = AgentRunner(
            executor=ToolExecutor(
                questions=_questions.values(),
                statements=_statements.values(),
                pipeline=get_pipeline(),
            )
        )
    return _agent_runner


def get_variant_index():
    """懒加载同题多版本索引；题库重载后需要重置 _variant_ready。"""
    global _variant_ready, _variant_groups, _variant_by_qid
    if not _variant_ready:
        _variant_groups, _variant_by_qid = variants.build_variant_index(
            _questions.values()
        )
        _variant_ready = True
    return _variant_groups, _variant_by_qid


def reset_variant_index():
    global _variant_ready, _variant_groups, _variant_by_qid
    _variant_ready = False
    _variant_groups = []
    _variant_by_qid = {}


# ============ 会话历史 ============

def _norm_history(history):
    """兼容 Gradio 的 ChatMessage 对象和 dict，统一成 [{"role", "content"}]。"""
    out = []
    for m in history or []:
        if isinstance(m, dict):
            role, content = m.get("role"), m.get("content")
        else:
            role, content = getattr(m, "role", None), getattr(m, "content", None)
        if role in ("user", "assistant") and content:
            out.append({"role": role, "content": str(content)})
    return out


def load_history():
    """读取上次会话；文件缺失或损坏时返回空历史。"""
    try:
        data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        return _norm_history(data)
    except FileNotFoundError:
        return []
    except Exception as exc:
        print(f"[history] load failed, start empty: {exc}", flush=True)
        return []


def save_history(history):
    """原子写入，只保留最近 MAX_SAVED_MESSAGES 条，避免文件无限增长。"""
    try:
        data = _norm_history(history)[-MAX_SAVED_MESSAGES:]
        HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = HISTORY_PATH.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tmp.replace(HISTORY_PATH)
    except Exception as exc:  # 持久化失败不影响本轮问答
        print(f"[history] save failed: {exc}", flush=True)


def clear_history():
    try:
        HISTORY_PATH.unlink(missing_ok=True)
    except Exception as exc:
        print(f"[history] clear failed: {exc}", flush=True)


# ============ 渲染 ============

def build_variant_note(qid: str) -> str:
    """同题多版本的说明；单题或找不到时返回空字符串。"""
    _, by_qid = get_variant_index()
    group = by_qid.get(qid)
    if group is None:
        return ""
    return variants.group_note(group, qid)


def build_card(record_id: str) -> str:
    """用 questions.json 的结构化字段渲染卡片，保证选项和答案来自同一条题目。"""
    qid = qid_from_record(record_id)
    q = _questions.get(qid)
    statement = _statements.get(record_id)
    if not q:
        # 回退：库里存在但 questions.json 没有对应记录时，直接展示原始内容
        content = (statement or {}).get("content", "")
        citation = citations.build_citation(record_id, statement)
        return (content or "（未找到对应题目内容）") + "\n\n" + citation

    lines = ["### 题目", q.get("query", ""), ""]

    options = q.get("options") or {}
    if options:
        lines.append("### 选项")
        for letter in sorted(options):
            lines.append(f"{letter}. {options[letter]}")
        lines.append("")

    lines.append("### 答案")
    lines.append(f"**{format_answer(q.get('answer', ''), options)}**")

    card = "\n".join(lines)
    note = build_variant_note(qid)
    body = (note + "\n\n" + card) if note else card
    citation = citations.build_citation(record_id, statement, q)
    return body + "\n\n" + citation


def render_debug(
    final,
    original_query=None,
    rewritten_query=None,
    history_turns=0,
    extra_lines=None,
):
    lines = []
    if original_query:
        lines.append(f"**本轮问题**：{original_query}")
    if rewritten_query and rewritten_query != original_query:
        lines.append(f"**追问改写**：{original_query} → {rewritten_query}")
    if history_turns:
        used = min(history_turns, HISTORY_TURNS)
        lines.append(f"**参考历史**：最近 {used} 轮（会话共 {history_turns} 轮）")
    if extra_lines:
        lines.extend(extra_lines)
    if lines:
        lines.append("")

    lines += [
        "| 排名 | record_id | rerank_score | rrf_score | 内容预览 |",
        "|---|---|---|---|---|",
    ]
    for i, c in enumerate(final[:DEBUG_SHOW_K], start=1):
        preview = (
            (c.get("content") or "")
            .replace("\n", " ")
            .replace("|", "／")[:70]
        )
        lines.append(
            f"| {i} | {c.get('record_id', '')} "
            f"| {float(c.get('rerank_score', 0.0)):.4f} "
            f"| {float(c.get('rrf_score', 0.0)):.5f} "
            f"| {preview} |"
        )
    return "\n".join(lines)


# ============ 生成 ============

def build_llm_messages(record_id, query, history=None):
    """用 questions.json 的结构化字段拼 prompt，并带上最近几轮历史。"""
    q = _questions.get(qid_from_record(record_id))
    if not q:
        return None
    reference = prompts.build_reference(record_id, q)
    messages = [{"role": "system", "content": prompts.SYSTEM_PROMPT}]

    # 历史只用于理解指代；system prompt 已要求答案以本轮资料为准。
    # 引用段不是知识内容，先剥掉；单条截到 500 字，避免把本轮资料挤出窗口。
    for m in _norm_history(history)[-HISTORY_TURNS * 2:]:
        content = citations.strip_citation(m["content"])
        if len(content) > 500:
            content = content[:500] + "…"
        messages.append({"role": m["role"], "content": content})

    messages.append(
        {"role": "user", "content": prompts.build_user_message(query, reference)}
    )
    return messages, q


def generate_explanation(record_id, question):
    """独立调用 Qwen 生成解析；失败或空返回时返回空字符串。"""
    try:
        text = get_llm().complete(
            prompts.build_explain_messages(record_id, question),
            temperature=0.0,
            max_tokens=160,
        )
        return answering.clean_explanation(text)
    except Exception as exc:
        print(f"[explain] failed: {exc}", flush=True)
        return ""


def rewrite_query(message, history):
    """把追问改写成可独立检索的问题；失败时退回原问题。"""
    recent = _norm_history(history)[-REWRITE_HISTORY_TURNS * 2:]
    try:
        text = get_llm().complete(
            prompts.build_rewrite_messages(recent, message),
            temperature=0.0,
            max_tokens=64,
        )
        text = (text or "").strip().strip("\"'“”")
        text = text.splitlines()[0].strip() if text else ""
        if text and len(text) <= 100:
            return text
    except Exception as exc:
        print(f"[rewrite] failed, use original query: {exc}", flush=True)
    return message


# ============ 问候/闲聊 ============

def _smalltalk_fallback(message):
    """Qwen 不可用时的确定性闲聊回复；不涉及任何题库事实。"""
    text = message or ""
    if any(word in text for word in ("谢谢", "感谢", "辛苦")):
        return (
            "不客气！我是企业安全题库助手，"
            "还可以继续按题号或关键词查题。"
        )
    if any(word in text for word in ("再见", "拜拜", "晚安", "bye")):
        return "再见！需要查题时随时把题目或题号发给我。"
    if any(
        word in text.lower()
        for word in ("你是谁", "叫什么", "做什么", "会什么", "怎么用",
                     "帮助", "help", "介绍")
    ):
        return (
            "我是企业安全题库助手：可以按题号（如 p1_001）或关键词"
            "检索题目、选项和题库答案，也能做同题对比、统计和冲突盘点。"
            "题库中没有的内容我不会编造。"
        )
    return (
        "你好！我是企业安全题库助手，"
        "可以把题目、关键词或题号发给我，我会按题库内容作答。"
    )


def generate_smalltalk(message, use_llm):
    """问候/感谢/能力询问交给 Qwen 简短回复；失败时用确定性文案。"""
    if use_llm:
        try:
            text = get_llm().complete(
                prompts.build_smalltalk_messages(message),
                temperature=0.3,
                max_tokens=120,
            )
            text = (text or "").strip().strip("\"'“”")
            if text:
                return text[:300]
        except Exception as exc:
            print(f"[smalltalk] failed, use fallback: {exc}", flush=True)
    return _smalltalk_fallback(message)


# ============ Agent 页面接入 ============

def _ui_outputs(history, msg="", debug="", trace="", clarify_options=None, pending=None):
    """统一 7 个页面输出：聊天、输入框、调试、轨迹、澄清选项、澄清按钮、待办状态。"""
    options = list(clarify_options or [])
    show = bool(options)
    return (
        history,
        msg,
        debug,
        trace,
        gr.update(choices=options, visible=show, value=None),
        gr.update(visible=show),
        pending,
    )


def _agent_debug(result, message, retrieval_query, history_turns):
    extra = [
        f"**模式**：Agent（`{result.plan_kind}`）",
        f"**工具**：{', '.join(result.tool_calls) or '无'}",
        f"**校验**：{'通过' if result.verification_ok else '未通过'}",
        f"**回退**：{'是' if result.fallback_used else '否'}",
    ]
    if result.verification_issues:
        extra.append("**校验问题**：" + "；".join(result.verification_issues))
    if result.clarify_options:
        extra.append("**待澄清**：" + " / ".join(result.clarify_options))
    return render_debug([], message, retrieval_query, history_turns, extra)


def _agent_payload(retrieval_query, history, result, use_llm, explain):
    """把 Agent 结果渲染成聊天内容；Qwen 只做解读/解析，不改确定性答案。"""
    note = (
        f"**Agent 模式** · 意图 `{result.intent.value}` · "
        f"计划 `{result.plan_kind}` · "
        f"校验{'通过' if result.verification_ok else '未通过'}"
    )

    summary = ""
    if (
        use_llm
        and result.plan_kind
        not in ("refuse", "clarify", "direct", "not_found", "chitchat")
        and not result.fallback_used
    ):
        summary, summary_error = generate_agent_summary(
            retrieval_query, result, get_llm().complete
        )
        if summary_error:
            print(f"[agent-summary] skipped: {summary_error}", flush=True)

    explanation = ""
    if (
        use_llm
        and explain
        and result.plan_kind == "direct"
        and len(result.answer_qids) == 1
    ):
        qid = result.answer_qids[0]
        question = _questions.get(qid)
        if question:
            explanation = generate_explanation(f"{qid}_k", question)

    body = format_agent_result(
        result, note=note, summary=summary, explanation=explanation
    )
    trace_md = format_trace_markdown(result.trace)
    options = list(result.clarify_options) if result.plan_kind == "clarify" else []
    pending = (
        {"query": retrieval_query, "options": options} if options else None
    )
    return body, trace_md, options, pending


def do_agent(message, history, use_llm, explain):
    """Agent 模式生成器：改写 -> AgentRunner -> 渲染答案/轨迹/澄清选项。"""
    message = (message or "").strip()
    history = _norm_history(history)
    if not message:
        yield _ui_outputs(history)
        return

    history_turns = len(history) // 2
    user_msg = {"role": "user", "content": message}

    # 问候/感谢/能力询问：不检索题库，直接交给 Qwen 简短回复。
    if is_smalltalk(message):
        started = time.perf_counter()
        reply = generate_smalltalk(message, use_llm)
        trace = new_trace(message, intent=AgentIntent.DIRECT)
        trace.add_step(
            "route",
            "问候/闲聊，交给 Qwen 简短回复，不检索题库",
            arguments={"confidence": 1.0, "smalltalk": True},
            latency_ms=0,
        )
        trace.add_step("synthesize", "生成闲聊回复", latency_ms=0)
        trace.finish(
            reply,
            [],
            total_latency_ms=int((time.perf_counter() - started) * 1000),
        )
        result = AgentRunResult(
            query=message,
            intent=AgentIntent.DIRECT,
            plan_kind="chitchat",
            answer=reply,
            verification_ok=True,
            trace=trace,
        )
        body = format_agent_result(
            result, note="**Agent 模式** · 闲聊回复（不检索题库）"
        )
        hist = history + [user_msg, {"role": "assistant", "content": body}]
        save_history(hist)
        debug = _agent_debug(result, message, message, history_turns)
        yield _ui_outputs(
            hist, "", debug, format_trace_markdown(result.trace), [], None
        )
        return

    retrieval_query = message
    if use_llm and history:
        retrieval_query = rewrite_query(message, history)

    yield _ui_outputs(
        history + [user_msg, {"role": "assistant", "content": "正在执行 Agent…"}],
        "",
        render_debug(
            [],
            message,
            retrieval_query,
            history_turns,
            ["**模式**：Agent"],
        ),
        "",
        [],
        None,
    )

    try:
        result = get_agent_runner().run(retrieval_query)
    except Exception as exc:
        body = f"Agent 执行失败：{exc}"
        hist = history + [user_msg, {"role": "assistant", "content": body}]
        save_history(hist)
        debug = render_debug(
            [],
            message,
            retrieval_query,
            history_turns,
            ["**模式**：Agent", f"**错误**：{exc}"],
        )
        yield _ui_outputs(hist, "", debug, "", [], None)
        return

    body, trace_md, options, pending = _agent_payload(
        retrieval_query, history, result, use_llm, explain
    )
    debug = _agent_debug(result, message, retrieval_query, history_turns)
    hist = history + [user_msg, {"role": "assistant", "content": body}]
    save_history(hist)
    yield _ui_outputs(hist, "", debug, trace_md, options, pending)


def resume_agent(selection, pending, history, use_llm, explain):
    """把用户选择的澄清项回填给 Agent，继续完成本轮任务。"""
    history = _norm_history(history)
    selection = (selection or "").strip()

    if not pending:
        yield _ui_outputs(
            history, "", "> ⚠️ 当前没有待澄清的问题，请直接输入问题。", "", [], None
        )
        return
    if not selection:
        yield _ui_outputs(
            history,
            "",
            "> ⚠️ 请先在下拉框中选择一个澄清选项。",
            "",
            pending.get("options") or [],
            pending,
        )
        return

    query = pending.get("query") or ""
    enhanced_query = f"{query}（澄清选择：{selection}）"
    user_msg = {"role": "user", "content": f"选择：{selection}"}
    yield _ui_outputs(
        history + [user_msg, {"role": "assistant", "content": "正在按选择继续…"}],
        "",
        render_debug(
            [],
            selection,
            query,
            len(history) // 2,
            ["**模式**：Agent 澄清回填", f"**选择**：{selection}"],
        ),
        "",
        [],
        pending,
    )

    try:
        result = get_agent_runner().resume(query, selection)
    except Exception as exc:
        body = f"按澄清选择继续失败：{exc}"
        hist = history + [user_msg, {"role": "assistant", "content": body}]
        save_history(hist)
        yield _ui_outputs(hist, "", f"> ⚠️ {body}", "", [], None)
        return

    body, trace_md, options, new_pending = _agent_payload(
        enhanced_query, history, result, use_llm, explain
    )
    debug = _agent_debug(result, selection, query, len(history) // 2)
    hist = history + [user_msg, {"role": "assistant", "content": body}]
    save_history(hist)
    yield _ui_outputs(hist, "", debug, trace_md, options, new_pending)


# ============ 事件 ============

def do_search(message, history, use_llm, explain, agent_mode):
    """Gradio 生成器：Agent 模式或多步/单跳 RAG，结束后持久化历史。"""
    if agent_mode:
        yield from do_agent(message, history, use_llm, explain)
        return

    message = (message or "").strip()
    history = _norm_history(history)
    if not message:
        yield _ui_outputs(history)
        return

    # 问候/感谢/能力询问：不检索题库，直接交给 Qwen 简短回复。
    if is_smalltalk(message):
        reply = generate_smalltalk(message, use_llm)
        hist = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": reply},
        ]
        save_history(hist)
        debug = render_debug(
            [],
            message,
            message,
            len(history) // 2,
            ["**模式**：问候/闲聊（不检索题库）"],
        )
        yield _ui_outputs(hist, "", debug)
        return

    # 阶段 3：有历史且开启 Qwen 时，先把追问改写成独立问题再检索
    retrieval_query = message
    if use_llm and history:
        retrieval_query = rewrite_query(message, history)

    history_turns = len(history) // 2
    debug = render_debug([], message, retrieval_query, history_turns)

    try:
        out = get_pipeline().search(
            retrieval_query, recall_k=RECALL_K, rrf_keep=RRF_KEEP, final_k=TOP_K
        )
        final = out.get("final") or []
    except Exception as exc:  # 单次检索失败不要拖垮页面
        hist = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": f"检索失败：{exc}"},
        ]
        save_history(hist)
        yield _ui_outputs(hist, "", debug)
        return

    debug = render_debug(final, message, retrieval_query, history_turns)

    if not final:
        hist = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": NOT_FOUND_ANSWER},
        ]
        save_history(hist)
        yield _ui_outputs(hist, "", debug)
        return

    top = final[0]
    record_id = top["record_id"]
    qid = qid_from_record(record_id)
    score = float(top.get("rerank_score", 0.0))

    # 同题多版本与 top1/top2 置信度
    _, by_qid = get_variant_index()
    group = by_qid.get(qid)
    conflict = bool(group and not group.consistent)

    top2 = final[1] if len(final) > 1 else None
    score2 = float(top2.get("rerank_score", 0.0)) if top2 else None
    margin = (score - score2) if score2 is not None else None
    group2 = by_qid.get(qid_from_record(top2["record_id"])) if top2 else None
    same_variant = bool(group is not None and group2 is group)
    close = bool(
        margin is not None and not same_variant and margin < MARGIN_THRESHOLD
    )

    extra = []
    if score2 is None:
        extra.append(f"**置信度**：top1={score:.4f}")
    else:
        extra.append(
            f"**置信度**：top1={score:.4f}，top2={score2:.4f}，margin={margin:.4f}"
        )
    if group and group.size > 1:
        state = "答案一致" if group.consistent else "答案冲突"
        extra.append(f"**同题版本**：{'、'.join(group.qids)}（{state}）")
    if same_variant:
        extra.append("top2 是同一题的另一版本，不视为歧义")
    elif close:
        extra.append(f"候选题目接近（margin < {MARGIN_THRESHOLD}），请核对")
    debug = render_debug(final, message, retrieval_query, history_turns, extra)

    # 题库没有足够相关的题目：直接说明题库无此知识，不展示 Top-1 猜测，
    # 也不调用 Qwen。阈值以下的结果不进入答案路径，避免“答非所问”。
    if score < SCORE_THRESHOLD:
        hist = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": NOT_FOUND_ANSWER},
        ]
        save_history(hist)
        yield _ui_outputs(hist, "", debug)
        return

    card = build_card(record_id)
    warnings = []
    if conflict:
        warnings.append(
            "题库中同题版本答案不一致，已跳过模型生成，直接展示检索到的版本，请人工核对。"
        )
    if close:
        warnings.append(
            f"检索到相近题目（top1 {score:.4f} / top2 {score2:.4f}），"
            "当前展示最匹配的题目，请核对。"
        )
    if warnings:
        card = "\n\n".join(f"> ⚠️ {w}" for w in warnings) + "\n\n" + card

    user_msg = {"role": "user", "content": message}
    base = history + [user_msg]

    # 低置信度或同题版本答案冲突时不调用大模型：
    # 前者说明检索可能没找对，后者说明题库本身没有唯一答案，都不该让模型猜。
    # 这两类情况也不生成模型解析，但引用仍由 build_card 确定性追加。
    action, _ = answering.decide_llm(score, conflict, use_llm, SCORE_THRESHOLD)
    if action == "bank":
        hist = base + [{"role": "assistant", "content": card}]
        save_history(hist)
        yield _ui_outputs(hist, "", debug)
        return

    built = build_llm_messages(record_id, retrieval_query, history)
    if built is None:
        # questions.json 里没有对应题目，直接回退题库内容
        hist = base + [{"role": "assistant", "content": card}]
        save_history(hist)
        yield _ui_outputs(hist, "", debug)
        return

    messages, question = built
    acc = ""
    yield _ui_outputs(
        base + [{"role": "assistant", "content": "正在生成…"}], "", debug
    )

    try:
        for delta in get_llm().stream_chat(
            messages, temperature=LLM_TEMPERATURE, max_tokens=LLM_MAX_TOKENS
        ):
            acc += delta
            yield _ui_outputs(
                base + [{"role": "assistant", "content": acc}], "", debug
            )
    except Exception as exc:
        if not acc:
            acc = card + f"\n\n> ⚠️ 大模型调用失败（{exc}），已回退为题库直出。"
        else:
            # 已输出的部分内容也要能回溯来源，不能因为流式中断丢掉引用
            citation = citations.build_citation(
                record_id, _statements.get(record_id), question
            )
            acc += f"\n\n> ⚠️ 生成中断：{exc}\n\n" + citation
        hist = base + [{"role": "assistant", "content": acc}]
        save_history(hist)
        yield _ui_outputs(hist, "", debug)
        return

    if not acc.strip():
        # 模型空返回：直接回退题库卡片（已含引用），不再追加解析
        acc = card + "\n\n> ⚠️ 模型未返回内容，已回退为题库直出。"
        hist = base + [{"role": "assistant", "content": acc}]
        save_history(hist)
        yield _ui_outputs(hist, "", debug)
        return

    # 字段回填/答案校验/引用由确定性逻辑完成；解析是独立的 Qwen 调用
    citation = citations.build_citation(
        record_id, _statements.get(record_id), question
    )
    explanation = generate_explanation(record_id, question) if explain else ""
    acc = answering.finalize_output(acc, question, citation, explanation)

    # 生成路径也要把“同题版本/候选接近”提示带给用户（冲突版本已在上面跳过 LLM）
    prefix = []
    note = build_variant_note(qid)
    if note:
        prefix.append(note)
    if close:
        prefix.append(
            f"> ⚠️ 检索到相近题目（top1 {score:.4f} / top2 {score2:.4f}），"
            "当前展示最匹配的题目，请核对。"
        )
    if prefix:
        acc = "\n\n".join(prefix) + "\n\n" + acc

    hist = base + [{"role": "assistant", "content": acc}]
    save_history(hist)
    yield _ui_outputs(hist, "", debug)


def reset_chat():
    clear_history()
    return (
        [],
        "",
        "",
        "",
        gr.update(choices=[], visible=False, value=None),
        gr.update(visible=False),
        None,
    )


# ============ 页面 ============

def build_ui():
    initial_history = load_history()
    with gr.Blocks(title="企业安全题库问答", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 企业安全题库问答\n"
            "输入题目或关键词，检索题库后由本地 Qwen 整理出**题目、选项和答案**；"
            "勾选 **Agent 模式** 可处理多题对比、题库统计、冲突盘点和歧义澄清。\n\n"
            "> 快速模式：检索 + Qwen 流式生成 + 多轮记忆 + 引用/解析。"
            "Agent 模式：路由 → 只读工具 → 确定性答案 → 校验 → 可选回退，"
            "并在下方展示执行轨迹。两种模式的答案都以题库为准。"
        )

        chatbot = gr.Chatbot(
            value=initial_history,
            type="messages",
            height=520,
            show_copy_button=True,
            label="问答记录",
        )

        with gr.Row():
            msg = gr.Textbox(
                placeholder="输入题目或关键词，例如：p1_012 和 p1_029 的答案一致吗？",
                scale=8,
                container=False,
            )
            send_btn = gr.Button("发送", variant="primary", scale=1)
            clear_btn = gr.Button("新对话", scale=1)

        agent_mode = gr.Checkbox(
            value=False,
            label="Agent 模式（多步工具 + 校验 + 执行轨迹）",
        )

        with gr.Row():
            clarify_radio = gr.Radio(
                choices=[],
                label="Agent 澄清选项",
                visible=False,
                scale=8,
            )
            clarify_btn = gr.Button(
                "按选择继续", variant="secondary", visible=False, scale=1
            )
        pending_state = gr.State(None)

        use_llm = gr.Checkbox(
            value=True,
            label="使用 Qwen（追问改写 / 结果解读 / 解析；关闭则只用题库事实）",
        )
        explain = gr.Checkbox(
            value=True,
            label="生成模型解析（仅供参考，需开启 Qwen）",
        )
        # 关闭 Qwen 时解析开关无意义，联动禁用
        use_llm.change(lambda v: gr.update(interactive=bool(v)), use_llm, explain)

        with gr.Accordion("Agent 执行轨迹", open=False):
            trace_md = gr.Markdown("")

        with gr.Accordion("调试信息（检索明细）", open=False):
            debug_md = gr.Markdown("")

        gr.Markdown(
            f"<sub>模型：{DEFAULT_MODEL} · Ollama：{DEFAULT_BASE_URL} · "
            "会话保存于 data/chat_history/default.json</sub>"
        )

        outputs = [
            chatbot,
            msg,
            debug_md,
            trace_md,
            clarify_radio,
            clarify_btn,
            pending_state,
        ]

        # 回车和按钮都触发检索
        msg.submit(
            do_search,
            [msg, chatbot, use_llm, explain, agent_mode],
            outputs,
        )
        send_btn.click(
            do_search,
            [msg, chatbot, use_llm, explain, agent_mode],
            outputs,
        )
        clarify_btn.click(
            resume_agent,
            [clarify_radio, pending_state, chatbot, use_llm, explain],
            outputs,
        )
        clear_btn.click(reset_chat, None, outputs)

    return demo


def main():
    global _questions, _statements

    print("Loading question bank ...", flush=True)
    _questions = load_questions()
    _statements = load_statements()
    reset_variant_index()
    print(
        f"Loaded {len(_questions)} questions / {len(_statements)} statements",
        flush=True,
    )

    groups, _ = get_variant_index()
    multi = [g for g in groups if g.size > 1]
    conflicts = [g for g in multi if not g.consistent]
    print(
        f"Variant groups: {len(multi)} "
        f"({sum(g.size for g in multi)} questions), "
        f"answer conflicts: {len(conflicts)}",
        flush=True,
    )
    for g in multi:
        state = "consistent" if g.consistent else "CONFLICT"
        print(f"  {'/'.join(g.qids)}: {state}", flush=True)

    print("Loading retrieval models (first run may take ~20-30s) ...", flush=True)
    t0 = time.time()
    get_pipeline()
    print(f"Retrieval ready in {time.time() - t0:.1f}s", flush=True)

    print(f"Checking Ollama at {DEFAULT_BASE_URL} ...", flush=True)
    if get_llm().ping():
        print(f"LLM ready: {DEFAULT_MODEL}", flush=True)
    else:
        print(
            f"WARNING: Ollama unreachable or model missing ({DEFAULT_MODEL}). "
            "The page still works; uncheck 'use Qwen' to show bank answers directly.",
            flush=True,
        )

    demo = build_ui()
    demo.queue().launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        show_error=True,
    )


if __name__ == "__main__":
    main()
