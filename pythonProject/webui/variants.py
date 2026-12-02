"""同题多版本识别与答案指纹：按题干归并、比较各版本的正确选项文本。

只做数据分析和展示文案，不参与检索、不改索引。
"""

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

# 题干相似度阈值（精确归一化后仍不完全相同的，用模糊匹配兜底）
STEM_SIMILARITY_THRESHOLD = 0.90
# 模糊匹配时，选项集合的 Jaccard 相似度下限，避免把“题干像但内容不同”的题合并
OPTION_JACCARD_THRESHOLD = 0.75


def normalize_text(text: str) -> str:
    """去掉空白和常见标点，统一小写，用于比较。"""
    text = (text or "").lower()
    text = re.sub(r"[\s　]+", "", text)
    text = re.sub(r"[()（）?？。，,、；;：:！!]+", "", text)
    return text


def normalize_stem(text: str) -> str:
    """题干归一化：去掉题号后再做文本归一化。"""
    text = re.sub(r"^\s*\d+[\.、]\s*", "", text or "")
    return normalize_text(text)


def normalize_letters(value: str) -> str:
    """答案字母归一化：大写、去重、排序；判断题保留“正确/错误”。"""
    value = (value or "").strip()
    if value in ("正确", "错误"):
        return value
    letters = {ch.upper() for ch in value if ch.upper() in "ABCD"}
    return "".join(sorted(letters))


def answer_text_parts(question: dict) -> list:
    """正确答案对应的归一化选项文本；任一答案字母缺失时返回空列表。"""
    answer = (question.get("answer") or "").strip()
    if answer in ("正确", "错误"):
        return []
    letters = normalize_letters(answer)
    options = question.get("options") or {}
    if not letters:
        return []
    parts = []
    for letter in letters:
        text = options.get(letter)
        if not text:
            return []
        parts.append(normalize_text(text))
    return parts


def answer_fingerprint(question: dict) -> tuple:
    """答案指纹：选项文本可比较时用文本集合，数据缺陷题回退到字母。"""
    parts = answer_text_parts(question)
    if parts:
        return ("text", tuple(sorted(set(parts))))
    return ("letter", normalize_letters(question.get("answer") or ""))


def fingerprint_equal(a: tuple, b: tuple) -> bool:
    """只有同一类型的指纹才可比较，避免文本指纹和字母指纹误判相等。"""
    return bool(a and b and a[0] == b[0] and a[1] == b[1])


def _option_set(question: dict) -> set:
    options = question.get("options") or {}
    return {normalize_text(v) for v in options.values() if v}


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def answer_info(question: dict) -> dict:
    """返回某题的正确选项原文/归一化文本，用于跨版本比较和展示。"""
    letter = normalize_letters(question.get("answer") or "")
    options = question.get("options") or {}
    texts = []
    if letter not in ("正确", "错误"):
        texts = [options[ch] for ch in letter if ch in options]
    raw = "；".join(texts) if texts and len(texts) == len(letter) else letter
    return {
        "qid": question.get("question_id", ""),
        "letter": letter,
        "text": raw,
        "norm": normalize_text(raw),
    }


@dataclass
class VariantGroup:
    key: str
    questions: list = field(default_factory=list)
    consistent: bool = True
    answers: list = field(default_factory=list)

    @property
    def qids(self):
        return [q.get("question_id", "") for q in self.questions]

    @property
    def size(self):
        return len(self.questions)


def build_variant_index(questions):
    """对题目分组。

    返回 (groups, by_qid)：
    - groups: 所有组（单题也成组），按首个 question_id 排序
    - by_qid: question_id -> VariantGroup
    """
    items = list(questions)
    n = len(items)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    stems = [normalize_stem(q.get("query", "")) for q in items]
    option_sets = [_option_set(q) for q in items]

    for i in range(n):
        if not stems[i]:
            continue
        for j in range(i + 1, n):
            if not stems[j]:
                continue
            if stems[i] == stems[j]:
                union(i, j)
                continue
            sim = SequenceMatcher(None, stems[i], stems[j]).ratio()
            if sim >= STEM_SIMILARITY_THRESHOLD and _jaccard(
                option_sets[i], option_sets[j]
            ) >= OPTION_JACCARD_THRESHOLD:
                union(i, j)

    buckets = {}
    for i, q in enumerate(items):
        buckets.setdefault(find(i), []).append(q)

    groups = []
    by_qid = {}
    for bucket in buckets.values():
        answers = [answer_info(q) for q in bucket]
        fingerprints = {answer_fingerprint(q) for q in bucket}
        consistent = len(fingerprints) <= 1
        group = VariantGroup(
            key=normalize_stem(bucket[0].get("query", "")),
            questions=bucket,
            consistent=consistent,
            answers=answers,
        )
        groups.append(group)
        for q in bucket:
            by_qid[q.get("question_id", "")] = group

    groups.sort(key=lambda g: g.qids[0] if g.qids else "")
    return groups, by_qid


def _short(text: str, limit: int = 60) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit] + "…"


def group_note(group: VariantGroup, primary_qid: str) -> str:
    """生成给用户看的同题多版本说明；单题返回空字符串。"""
    if group is None or group.size <= 1:
        return ""

    qids = "、".join(group.qids)
    if group.consistent:
        return (
            f"> ℹ️ 本题在题库中有 {group.size} 个同题版本（{qids}），"
            "选项顺序可能不同，但正确答案文本一致；"
            f"当前展示 {primary_qid} 版本。"
        )

    parts = [
        f"{a['qid']} → {_short(a['text'] or a['letter'])}" for a in group.answers
    ]
    return (
        f"> ⚠️ 本题在题库中有 {group.size} 个版本且答案不一致："
        f"{'；'.join(parts)}。当前展示最匹配的 {primary_qid} 版本，请人工核对。"
    )
