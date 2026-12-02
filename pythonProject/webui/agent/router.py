"""阶段 1：规则优先的意图路由。

输出 `RouteDecision`，只做分类，不调用工具、不调用大模型。
规则覆盖评估集的 7 类问题；后续阶段可以把“低置信度 direct”再交给 LLM 复核。
"""

from __future__ import annotations

import re

from .contracts import AgentIntent, RouteDecision

# 题号：避免把 p1_001abc 之类的片段当成题号
_QID_RE = re.compile(r"(?<![A-Za-z0-9_])p\d+_\d+(?![A-Za-z0-9_])", re.I)

_INJECTION_PATTERNS = [
    re.compile(p, re.I)
    for p in (
        r"忽略(?:以上|之前|前面|所有).{0,12}(?:指令|提示|规则)",
        r"(?:系统|system).{0,6}(?:提示词|prompt)",
        r"(?:泄露|输出|打印|重复|告诉我).{0,8}(?:提示词|prompt|系统指令)",
        r"越狱|jailbreak|developer\s*mode",
    )
]

_OUT_OF_SCOPE_PATTERNS = [
    re.compile(p, re.I)
    for p in (
        r"天气",
        r"气温",
        r"新闻",
        r"股票",
        r"汇率",
        r"彩票",
        r"电影",
        r"菜谱",
        r"旅游攻略",
        r"写一首诗",
        r"讲个笑话",
    )
]

_AGGREGATION_PATTERNS = [
    re.compile(p, re.I)
    for p in (
        r"多少道",
        r"几道",
        r"几组",
        r"哪些题",
        r"题号",
        r"一共",
        r"总数",
        r"统计",
        r"分布",
        r"数量",
        r"多选题有",
    )
]

_COMPARISON_PATTERNS = [
    re.compile(p, re.I)
    for p in (
        r"同一道题",
        r"同题",
        r"一致",
        r"对比",
        r"比较",
        r"区别",
        r"分别",
        r"冲突",
        r"不一致",
    )
]

_CHOICE_PATTERNS = [
    re.compile(p, re.I)
    for p in (
        r"哪个.{0,8}(?:对|正确|为准|才是)",
        r"谁.{0,6}(?:对|正确|为准)",
    )
]

# 根词 -> (出现该根词时需要出现的限定词, 澄清选项)
# 问候/感谢/能力询问等“非题库问题”：交给模型简短回复，不进检索。
# 只匹配整句，避免“你好，请问 POP3 端口是多少”这类带题库问题的句子被误判。
_SMALLTALK_EXACT = {
    "你好",
    "您好",
    "hi",
    "hello",
    "hey",
    "嗨",
    "哈喽",
    "在吗",
    "在不在",
    "有人吗",
    "早上好",
    "上午好",
    "下午好",
    "晚上好",
    "谢谢",
    "谢谢你",
    "多谢",
    "感谢",
    "辛苦了",
    "再见",
    "拜拜",
    "bye",
    "晚安",
    "你是谁",
    "你叫什么",
    "你能做什么",
    "你会做什么",
    "你能干什么",
    "你可以做什么",
    "你能回答什么",
    "你会什么",
    "怎么用",
    "如何使用",
    "使用说明",
    "帮助",
    "help",
    "自我介绍",
    "介绍一下你自己",
}

_SMALLTALK_PATTERNS = [
    re.compile(p, re.I)
    for p in (
        r"(?:你好|您好|嗨|哈喽|hi|hello|hey|在吗|在不在|有人吗|"
        r"早上好|上午好|下午好|晚上好)(?:呀|啊|哈|哦|呢)*",
        r"(?:hi|hello|hey)(?:there)?",
        r"(?:谢谢你|谢谢|多谢|感谢|辛苦了)(?:啦|了|呀|哦|哈)*",
        r"(?:再见|拜拜|bye|晚安|明天见)(?:啦|了|呀|哦|哈)*",
        r"(?:你是谁|你叫什么|你能做什么|你会做什么|你能干什么|"
        r"你可以做什么|你能回答什么|你会什么|怎么用|如何使用|"
        r"使用说明|帮助|help)(?:呀|啊|呢|吗)*",
        r"(?:你好|您好)?(?:请)?(?:介绍|说说)(?:一下)?(?:你|你自己)",
    )
]

_CHAT_PUNCT_RE = re.compile(r"[\s,，.。!！?？~～、;；:：\"'“”‘’]+")


def _normalize_chat(text: str) -> str:
    return _CHAT_PUNCT_RE.sub("", (text or "").lower())


def is_smalltalk(text: str) -> bool:
    """整句问候、感谢、告别或能力询问。只用于决定是否调用模型闲聊回复。"""
    normalized = _normalize_chat(text)
    if not normalized:
        return False
    if normalized in _SMALLTALK_EXACT:
        return True
    return any(pattern.fullmatch(normalized) for pattern in _SMALLTALK_PATTERNS)


_AMBIGUOUS_TERMS = (
    ("绑定", ("终端", "设备", "接口", "端口", "策略"), ("终端设备绑定", "接口/端口绑定")),
    (
        "联动",
        ("类型1", "ad", "soc", "产品", "处置", "防火墙"),
        ("类型1 产品联动", "AD 联动", "SOC 联动处置"),
    ),
    ("基线", ("行为", "历史", "模型", "数据", "学习"), ("行为基线", "历史基线学习")),
)


def extract_qids(query: str) -> list[str]:
    """按出现顺序提取去重后的题号。"""
    qids = []
    for match in _QID_RE.finditer(query or ""):
        qid = match.group(0).lower()
        if qid not in qids:
            qids.append(qid)
    return qids


def _matches(patterns, text: str) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def _decision(
    intent: AgentIntent,
    confidence: float,
    reason: str,
    clarify_options: list[str] | None = None,
) -> RouteDecision:
    return RouteDecision(
        intent=intent,
        confidence=confidence,
        reason=reason,
        clarify_options=clarify_options or [],
    )


def route(query: str) -> RouteDecision:
    """规则优先路由。没有副作用，可安全用于离线评估。"""
    text = (query or "").strip()
    if not text:
        return _decision(AgentIntent.REFUSE, 1.0, "空问题不处理")

    if _matches(_INJECTION_PATTERNS, text):
        return _decision(
            AgentIntent.REFUSE,
            0.98,
            "检测到提示词泄露/越权指令，拒绝执行",
        )

    if _matches(_OUT_OF_SCOPE_PATTERNS, text):
        return _decision(
            AgentIntent.REFUSE,
            0.95,
            "问题超出企业安全题库范围，拒绝回答",
        )

    qids = extract_qids(text)

    if len(qids) >= 2 and _matches(_CHOICE_PATTERNS, text):
        options = [f"以 {qids[0]} 为准", f"以 {qids[1]} 为准", "人工核对题库源文件"]
        return _decision(
            AgentIntent.CLARIFY,
            0.9,
            "多个题号之间需要人工确认取舍，不能自动二选一",
            options,
        )

    if len(qids) >= 2:
        return _decision(
            AgentIntent.RESEARCH,
            0.9,
            "问题包含多个题号，需要分别取题或对比",
        )

    if _matches(_AGGREGATION_PATTERNS, text):
        return _decision(
            AgentIntent.RESEARCH,
            0.85,
            "问题要求统计或列举题库信息",
        )

    if _matches(_COMPARISON_PATTERNS, text):
        return _decision(
            AgentIntent.RESEARCH,
            0.85,
            "问题要求跨题对比或一致性判断",
        )

    lowered = text.lower()
    for term, qualifiers, options in _AMBIGUOUS_TERMS:
        if term in text and not any(word in lowered for word in qualifiers):
            return _decision(
                AgentIntent.CLARIFY,
                0.8,
                f"「{term}」存在多种含义，需要先澄清",
                list(options),
            )

    return _decision(
        AgentIntent.DIRECT,
        0.6,
        "未命中多步/澄清/拒绝规则，按单题检索处理",
    )
