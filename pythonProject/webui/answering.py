"""答案抽取、题库字段回填、生成决策等纯函数。

不依赖 Gradio，页面和答案级评估脚本共用，避免两边逻辑漂移。
"""

import re

from variants import answer_fingerprint, fingerprint_equal, normalize_letters  # noqa: F401


def qid_from_record(record_id: str) -> str:
    """statement 的 record_id 形如 p1_001_k，对应 question_id p1_001。"""
    return record_id[:-2] if record_id.endswith("_k") else record_id


def format_answer(answer: str, options: dict) -> str:
    if not answer:
        return "（无答案）"
    if answer in ("正确", "错误"):
        return answer
    if options:
        parts = [f"{ch}. {options[ch]}" for ch in answer if ch in options]
        if parts:
            return "；".join(parts)
    return answer


# 允许 “BC / B、C / B,C / B C / B和C” 这类多选写法
_LETTERS = r"[A-Da-d]+(?:[ \t]*(?:[、,，/和及与][ \t]*)?[A-Da-d]+)*"
_ANSWER_LINE = re.compile(
    r'^[ \t]*\**[ \t]*答案[ \t]*\**[ \t]*[：:][ \t]*\**[ \t]*(.*)$',
    re.M,
)
_ANSWER_ANY = re.compile(r'答案\s*[：:]\s*\**(.*)$', re.M)
_OPTION_MARKER = re.compile(r'(?:^|[；;、，,/])\s*([A-Da-d])\s*[.．]')


def _parse_answer_body(body: str) -> str:
    body = (body or "").strip().lstrip("*").strip()
    if body.startswith("正确"):
        return "正确"
    if body.startswith("错误"):
        return "错误"

    # 选项原文格式：B. FTP；C. TFTP（“、”只当多选分隔符，不当选项点）
    if re.match(r'^[A-Da-d]\s*[.．]', body):
        letters = _OPTION_MARKER.findall(body)
        if letters:
            return normalize_letters("".join(letters))

    # 纯字母格式：BC / B、C / B,C / B C / B和C
    m = re.match(r'^(' + _LETTERS + r')', body)
    return normalize_letters(m.group(1)) if m else ""


def _merge_answers(first: str, second: str) -> str:
    if first in ("正确", "错误") or second in ("正确", "错误"):
        return first or second
    return normalize_letters(first + second)


def collapse_answer_lines(text: str) -> str:
    """合并连续的“答案：”行。

    多选答案可能被模型拆成多行（答案：B / 答案：C）。若不合并，
    抽取和回填都只会看到第一个字母。只合并相邻的答案行（允许中间空行），
    遇到其他行立即停止，避免把解析正文里后出现的“答案：”也并进来。
    """
    lines = (text or "").splitlines()
    out = []
    i = 0
    while i < len(lines):
        m = _ANSWER_LINE.match(lines[i])
        value = _parse_answer_body(m.group(1)) if m else ""
        if not value:
            out.append(lines[i])
            i += 1
            continue

        j = i + 1
        while j < len(lines):
            k = j
            while k < len(lines) and not lines[k].strip():
                k += 1
            if k >= len(lines):
                break
            m2 = _ANSWER_LINE.match(lines[k])
            value2 = _parse_answer_body(m2.group(1)) if m2 else ""
            if not value2:
                break
            value = _merge_answers(value, value2)
            j = k + 1

        out.append(lines[i][: m.start(1)] + value)
        i = j
    return "\n".join(out)


def extract_answer(text: str) -> str:
    """从模型输出里抽取答案字母，用于和题库答案做一致性校验。

    优先匹配行首“答案：”，避免把解析正文里出现的“答案”当成最终答案；
    连续的多行“答案：”会先合并；同时支持 “BC / B、C / B. FTP；C. TFTP” 等多选写法。
    """
    text = collapse_answer_lines(text)
    for pat in (_ANSWER_LINE, _ANSWER_ANY):
        m = pat.search(text)
        if m:
            value = _parse_answer_body(m.group(1))
            if value:
                return value
    return ""


def enrich_answer_line(text: str, question: dict) -> str:
    """模型只输出答案字母时，补上题库里的选项文本（选项顺序以题库为准）。"""
    text = collapse_answer_lines(text)
    options = question.get("options") or {}
    if not options:
        return text

    def _repl(m):
        letters = normalize_letters(m.group(1))
        parts = [f"{ch}. {options[ch]}" for ch in letters if ch in options]
        if not parts:
            return m.group(0)
        return "答案：**" + "；".join(parts) + "**"

    return re.sub(
        r'^[ \t]*\**[ \t]*答案[ \t]*\**[ \t]*[：:][ \t]*\**[ \t]*('
        + _LETTERS
        + r')[ \t]*[。.]?[ \t]*\**[ \t]*$',
        _repl,
        text,
        flags=re.M,
    )


def enforce_bank_fields(text: str, question: dict) -> str:
    """把模型输出的“题目/选项”行替换为题库原文，避免多轮历史导致题干串味。"""
    stem = (question.get("query") or "").strip()
    if not stem:
        return text

    text = re.sub(
        r'^[ \t]*\**[ \t]*题目[ \t]*\**[ \t]*[：:][ \t]*.*$',
        lambda _m: f"题目：{stem}",
        text,
        count=1,
        flags=re.M,
    )

    options = question.get("options") or {}
    if options:
        option_line = "选项：" + " ".join(
            f"{letter}.{options[letter]}" for letter in sorted(options)
        )
        text = re.sub(
            r'^[ \t]*\**[ \t]*选项[ \t]*\**[ \t]*[：:][ \t]*.*$',
            lambda _m: option_line,
            text,
            count=1,
            flags=re.M,
        )
    return text


def decide_llm(score: float, conflict: bool, use_llm: bool, threshold: float = 0.5):
    """决定是否调用生成模型，返回 (action, reason)。

    action: "llm" 或 "bank"；bank 时 reason 说明跳过原因。
    close/margin 只提示、不跳过，规则与页面一致。
    """
    if not use_llm:
        return "bank", "llm_disabled"
    if score < threshold:
        return "bank", "low_score"
    if conflict:
        return "bank", "conflict"
    return "llm", ""


def clean_explanation(text: str) -> str:
    """去掉模型可能自带的“解析：”前缀和引号。"""
    text = (text or "").strip().strip("\"'“”")
    text = re.sub(r"^\s*解析(?:（[^）]*）)?\s*[：:]\s*", "", text)
    return text.strip()


def finalize_output(text: str, question: dict, citation: str = "", explanation: str = "") -> str:
    """生成结束后的确定性处理：字段回填、答案校验、追加引用和模型解析。"""
    # 必须在回填选项文本前抽取答案：否则多选答案会被扩成“B. FTP；C. TFTP”，
    # 再抽取时只能看到第一个字母。
    expected = normalize_letters(question.get("answer") or "")
    got = extract_answer(text)

    text = enrich_answer_line(text, question)
    text = enforce_bank_fields(text, question)

    if expected and got and got != expected:
        text = (
            f"> ⚠️ 模型答案（{got}）与题库答案（{expected}）不一致，"
            "以下内容仅供参考。\n\n" + text
        )

    parts = [text.strip()]
    if citation:
        parts.append(citation.strip())
    if explanation:
        parts.append("解析（模型补充，仅供参考）：" + explanation.strip())
    return "\n\n".join(p for p in parts if p)
