"""题库来源引用：确定性生成，不依赖大模型。"""

import re

_LOCATOR_RE = re.compile(r"page\s*[:：]\s*(\d+)\s*,\s*q\s*[:：]\s*(\d+)", re.I)
_CITATION_RE = re.compile(r"\n*###\s*引用\s*\n(?:[ \t]*-[^\n]*\n?)*", re.M)


def build_citation(record_id: str, statement: dict = None, question: dict = None) -> str:
    """生成题目的来源引用；metadata 缺失时至少保留 record_id。"""
    statement = statement or {}
    question = question or {}

    source_file = statement.get("source_file") or "题库"
    locator = statement.get("source_locator") or question.get("source_locator") or ""

    bits = [f"`{record_id}`", source_file]
    m = _LOCATOR_RE.search(locator or "")
    if m:
        bits.append(f"第 {int(m.group(1))} 页")
        bits.append(f"第 {int(m.group(2))} 题")
    elif locator:
        bits.append(f"`{locator}`")

    return "### 引用\n- [1] " + " · ".join(bits)


def strip_citation(text: str) -> str:
    """从历史消息中移除引用段，避免污染后续 prompt。"""
    return _CITATION_RE.sub("\n", text or "").strip()
