"""阶段 4：让 Qwen 解读 Agent 结果，但不让它改答案。

确定性答案仍然是主体；Qwen 只生成 1~3 句“解读”。生成后做轻量校验：
- 不得出现事实里没有的题号；
- 不得出现事实里没有的数字；
- 不得使用“正确答案应为/应选”之类改选措辞。
校验不通过就丢弃解读，不影响确定性答案。
"""

from __future__ import annotations

import re

from .runner import AgentRunResult
from .router import extract_qids

SUMMARY_SYSTEM_PROMPT = """你是题库结果解读助手。你会收到【用户问题】和【已校验的事实】。

规则：
1. 只依据【已校验的事实】用 1~3 句中文解释结果，不要重复完整答案列表。
2. 不得新增事实中不存在的题号、数字、选项或产品名。
3. 不得改选、质疑或给出“正确答案应为/应选”之类的新答案。
4. 如果事实不足以解释，只输出“题库未提供足够信息”。
5. 不要输出“解读：”之类的前缀。
"""

_NUMBER_RE = re.compile(r"\d+")
_FORBIDDEN_RE = re.compile(r"正确答案(?:应|应该)?(?:是|为)|应选|应该选")


def build_summary_messages(query: str, result: AgentRunResult) -> list:
    facts = (result.answer or "")[:3000]
    return [
        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"【用户问题】\n{query}\n\n"
                f"【已校验的事实】\n{facts}\n\n"
                "请只解读上述事实，不要新增题号、数字或答案。"
            ),
        },
    ]


def validate_summary(summary: str, result: AgentRunResult) -> list[str]:
    issues = []
    known_qids = set(result.answer_qids)
    new_qids = [qid for qid in extract_qids(summary) if qid not in known_qids]
    if new_qids:
        issues.append("解读引入了新题号: " + "、".join(new_qids))

    known_numbers = set(_NUMBER_RE.findall(result.answer or ""))
    new_numbers = [
        number
        for number in _NUMBER_RE.findall(summary)
        if number not in known_numbers
    ]
    if new_numbers:
        issues.append("解读引入了新数字: " + "、".join(new_numbers))

    if _FORBIDDEN_RE.search(summary):
        issues.append("解读包含改选措辞")
    return issues


def generate_summary(query: str, result: AgentRunResult, complete) -> tuple[str, str]:
    """返回 (summary, error)；失败或校验不通过时 summary 为空。"""
    try:
        text = complete(
            build_summary_messages(query, result),
            temperature=0.0,
            max_tokens=180,
        )
    except Exception as exc:
        return "", f"{type(exc).__name__}: {exc}"

    text = (text or "").strip().strip("\"'“”")
    text = re.sub(r"^\s*解读(?:（[^）]*）)?\s*[：:]\s*", "", text).strip()
    if not text:
        return "", "empty summary"
    issues = validate_summary(text, result)
    if issues:
        return "", "；".join(issues)
    return text, ""
