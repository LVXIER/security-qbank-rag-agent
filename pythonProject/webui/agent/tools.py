"""阶段 1：只读工具执行器。

职责：
- 按契约校验参数；
- 调用题库数据 / 同题索引 / 检索管线；
- 把异常映射为统一的 ToolError；
- 返回可 JSON 序列化的 ToolResult。

不包含 Planner / 多步循环 / 页面逻辑；`search_bank` 之外的工具有数据就能跑。
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Callable, Optional, Sequence
from uuid import uuid4

from pydantic import ValidationError

from .. import variants as variant_lib
from ..citations import build_citation
from .contracts import (
    AnswerFingerprint,
    AskUserInput,
    AskUserOutput,
    BankStatsInput,
    BankStatsOutput,
    CitationOutput,
    CompareAnswersInput,
    CompareAnswersOutput,
    ComparisonItem,
    FindVariantsInput,
    FindVariantsOutput,
    GetCitationInput,
    GetQuestionInput,
    ListVariantGroupsInput,
    ListVariantGroupsOutput,
    QuestionRecord,
    SearchBankInput,
    SearchBankOutput,
    SearchHit,
    ToolCall,
    ToolError,
    ToolErrorCode,
    ToolName,
    ToolResult,
    UnknownToolError,
    VariantAnswer,
    VariantGroup,
    parse_tool_arguments,
)

BASE = Path(__file__).resolve().parents[2]
DEFAULT_QUESTIONS_PATH = BASE / "data" / "output" / "questions.json"
DEFAULT_STATEMENTS_PATH = BASE / "data" / "output" / "statements.json"

RECALL_K = 20
RRF_KEEP = 20
# 低于该 rerank 分数的候选视为“题库没有这道题”，不进入答案路径。
# 题库内问题的实测分数 >0.98，题库外问题 <0.02，阈值取中间。
MIN_SEARCH_SCORE = 0.5

_LOCATOR_RE = re.compile(r"page\s*[:：]\s*(\d+)\s*,\s*q\s*[:：]\s*(\d+)", re.I)


class ToolExecutionError(Exception):
    """工具内部失败，携带已经归类好的 ToolError。"""

    def __init__(
        self,
        code: ToolErrorCode,
        message: str,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.error = ToolError(code=code, message=message, retryable=retryable)


def _load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _qid_from_record(record_id: str) -> str:
    return record_id[:-2] if record_id.endswith("_k") else record_id


def _format_answer(answer: str, options: dict) -> str:
    """把答案字母展开成选项原文，如 BC -> “B. FTP；C. TFTP”。"""
    if not answer:
        return ""
    if answer in ("正确", "错误"):
        return answer
    parts = [f"{ch}. {options[ch]}" for ch in answer if ch in options]
    return "；".join(parts) if parts else answer


def _to_contract_group(group) -> VariantGroup:
    answers = [
        VariantAnswer(qid=a["qid"], letter=a["letter"], text=a["text"])
        for a in group.answers
    ]
    return VariantGroup(
        qids=list(group.qids),
        consistent=bool(group.consistent),
        answers=answers,
    )


def _validation_message(exc: ValidationError) -> str:
    lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
    message = "参数校验失败: " + " ".join(lines[:3])
    return message[:500]


class ToolExecutor:
    """只读工具执行器。

    questions / statements 可注入，默认读取 `data/output/*.json`；
    pipeline 可注入假实现，测试和评估无需加载 embedding/reranker。
    """

    def __init__(
        self,
        questions: Optional[Sequence[dict]] = None,
        statements: Optional[Sequence[dict]] = None,
        pipeline=None,
        ask_user_handler: Optional[Callable[[str, list[str]], Optional[str]]] = None,
        min_search_score: float = MIN_SEARCH_SCORE,
    ):
        self.questions = (
            list(questions)
            if questions is not None
            else _load_json(DEFAULT_QUESTIONS_PATH)
        )
        self.statements = (
            list(statements)
            if statements is not None
            else _load_json(DEFAULT_STATEMENTS_PATH)
        )
        self.questions_by_qid = {
            q.get("question_id", ""): q for q in self.questions
        }
        self.statements_by_record = {
            s.get("record_id", ""): s for s in self.statements
        }
        self.pipeline = pipeline
        self.ask_user_handler = ask_user_handler
        self.min_search_score = float(min_search_score)

        self._variant_groups, self._variant_by_qid = (
            variant_lib.build_variant_index(self.questions)
        )

    # ============ 对外入口 ============

    def execute(self, call: ToolCall) -> ToolResult:
        started = time.perf_counter()
        try:
            arguments = parse_tool_arguments(call.tool, call.arguments)
            output = self._dispatch(call.tool, arguments)
        except ToolExecutionError as exc:
            return self._failure(call, exc.error, started)
        except ValidationError as exc:
            return self._failure(
                call,
                ToolError(
                    code=ToolErrorCode.INVALID_ARGUMENT,
                    message=_validation_message(exc),
                ),
                started,
            )
        except UnknownToolError as exc:
            return self._failure(
                call,
                ToolError(
                    code=ToolErrorCode.INVALID_ARGUMENT,
                    message=f"未知工具: {exc}",
                ),
                started,
            )
        except TimeoutError as exc:
            return self._failure(
                call,
                ToolError(
                    code=ToolErrorCode.TIMEOUT,
                    message=f"工具执行超时: {exc}",
                    retryable=True,
                ),
                started,
            )
        except Exception as exc:  # 兜底：数据损坏、检索异常等
            return self._failure(
                call,
                ToolError(
                    code=ToolErrorCode.UPSTREAM_ERROR,
                    message=f"工具执行失败: {exc}",
                    retryable=True,
                ),
                started,
            )

        return ToolResult(
            call_id=call.call_id,
            tool=call.tool,
            ok=True,
            output=output.model_dump(mode="json"),
            latency_ms=self._elapsed_ms(started),
        )

    def call(self, tool, arguments: dict, call_id: Optional[str] = None) -> ToolResult:
        """便捷调用：字符串工具名 + 参数字典。"""
        name = tool if isinstance(tool, ToolName) else ToolName(tool)
        return self.execute(
            ToolCall(
                call_id=call_id or uuid4().hex[:8],
                tool=name,
                arguments=arguments,
            )
        )

    # ============ 内部 ============

    @staticmethod
    def _elapsed_ms(started: float) -> int:
        return int((time.perf_counter() - started) * 1000)

    def _failure(
        self, call: ToolCall, error: ToolError, started: float
    ) -> ToolResult:
        return ToolResult(
            call_id=call.call_id,
            tool=call.tool,
            ok=False,
            error=error,
            latency_ms=self._elapsed_ms(started),
        )

    def _dispatch(self, tool: ToolName, args):
        if tool is ToolName.SEARCH_BANK:
            return self._search_bank(args)
        if tool is ToolName.GET_QUESTION:
            return self._get_question(args)
        if tool is ToolName.FIND_VARIANTS:
            return self._find_variants(args)
        if tool is ToolName.COMPARE_ANSWERS:
            return self._compare_answers(args)
        if tool is ToolName.GET_CITATION:
            return self._get_citation(args)
        if tool is ToolName.BANK_STATS:
            return self._bank_stats(args)
        if tool is ToolName.LIST_VARIANT_GROUPS:
            return self._list_variant_groups(args)
        if tool is ToolName.ASK_USER:
            return self._ask_user(args)
        raise ToolExecutionError(
            ToolErrorCode.INVALID_ARGUMENT, f"未实现的工具: {tool.value}"
        )

    def _get_pipeline(self):
        if self.pipeline is None:
            from pipeline import SearchPipeline  # 项目根目录需在 sys.path

            self.pipeline = SearchPipeline()
        return self.pipeline

    # ---------- 检索 ----------

    def _search_bank(self, args: SearchBankInput) -> SearchBankOutput:
        try:
            result = self._get_pipeline().search(
                args.query,
                recall_k=RECALL_K,
                rrf_keep=RRF_KEEP,
                final_k=args.top_k,
            )
        except TimeoutError:
            raise
        except Exception as exc:
            raise ToolExecutionError(
                ToolErrorCode.UPSTREAM_ERROR,
                f"检索失败: {exc}",
                retryable=True,
            ) from exc

        hits = []
        for candidate in result.get("final") or []:
            score = float(candidate.get("rerank_score", 0.0))
            if score < self.min_search_score:
                continue
            record_id = candidate.get("record_id", "")
            qid = _qid_from_record(record_id)
            question = self.questions_by_qid.get(qid, {})
            statement = self.statements_by_record.get(record_id)
            hits.append(
                SearchHit(
                    record_id=record_id,
                    qid=qid,
                    rerank_score=score,
                    answer=_format_answer(
                        question.get("answer", ""), question.get("options") or {}
                    ),
                    citation=(
                        build_citation(record_id, statement, question)
                        if record_id
                        else ""
                    ),
                )
            )

        if not hits:
            raise ToolExecutionError(
                ToolErrorCode.EMPTY_RESULT,
                f"题库中没有找到与「{args.query}」足够相关的题目",
                retryable=False,
            )
        return SearchBankOutput(query=args.query, hits=hits)

    # ---------- 题库读取 ----------

    def _get_question(self, args: GetQuestionInput) -> QuestionRecord:
        question = self.questions_by_qid.get(args.qid)
        if question is None:
            raise ToolExecutionError(
                ToolErrorCode.NOT_FOUND, f"题号不存在: {args.qid}"
            )

        record_id = f"{args.qid}_k"
        statement = self.statements_by_record.get(record_id, {})
        return QuestionRecord(
            qid=args.qid,
            query=question.get("query", ""),
            options=question.get("options") or {},
            answer=question.get("answer", ""),
            question_type=question.get("question_type", "single"),
            source_file=statement.get("source_file"),
            source_locator=(
                question.get("source_locator") or statement.get("source_locator")
            ),
        )

    def _find_variants(self, args: FindVariantsInput) -> FindVariantsOutput:
        group = self._variant_by_qid.get(args.qid)
        if group is None:
            raise ToolExecutionError(
                ToolErrorCode.NOT_FOUND, f"题号不存在: {args.qid}"
            )
        return FindVariantsOutput(qid=args.qid, group=_to_contract_group(group))

    def _compare_answers(self, args: CompareAnswersInput) -> CompareAnswersOutput:
        items = []
        fingerprints = []
        missing_option_qids = []

        for qid in args.qids:
            question = self.questions_by_qid.get(qid)
            if question is None:
                raise ToolExecutionError(
                    ToolErrorCode.NOT_FOUND, f"题号不存在: {qid}"
                )
            info = variant_lib.answer_info(question)
            fingerprint = variant_lib.answer_fingerprint(question)
            if fingerprint[0] == "letter":
                missing_option_qids.append(qid)
            values = (
                list(fingerprint[1])
                if isinstance(fingerprint[1], tuple)
                else [fingerprint[1]]
            )
            items.append(
                ComparisonItem(
                    qid=qid,
                    letters=info["letter"],
                    text=info["text"],
                    fingerprint=AnswerFingerprint(
                        kind=fingerprint[0], values=values
                    ),
                )
            )
            fingerprints.append(fingerprint)

        equal = len(set(fingerprints)) == 1
        notes = ["答案指纹一致" if equal else "答案指纹不一致"]
        if missing_option_qids:
            notes.append(
                "以下题目答案字母缺失于选项，使用字母指纹: "
                + "、".join(missing_option_qids)
            )
        group_keys = {
            self._variant_by_qid[qid].key
            for qid in args.qids
            if qid in self._variant_by_qid
        }
        if len(group_keys) > 1:
            notes.append("这些题目不属于同一个同题版本组")

        return CompareAnswersOutput(equal=equal, items=items, notes=notes)

    def _get_citation(self, args: GetCitationInput) -> CitationOutput:
        statement = self.statements_by_record.get(args.record_id)
        if statement is None:
            raise ToolExecutionError(
                ToolErrorCode.NOT_FOUND,
                f"record_id 不存在: {args.record_id}",
            )
        qid = _qid_from_record(args.record_id)
        question = self.questions_by_qid.get(qid, {})
        citation = build_citation(args.record_id, statement, question)

        page = None
        question_no = None
        locator = statement.get("source_locator") or question.get("source_locator")
        match = _LOCATOR_RE.search(locator or "")
        if match:
            page_value = int(match.group(1))
            question_value = int(match.group(2))
            page = page_value if page_value >= 1 else None
            question_no = question_value if question_value >= 1 else None

        return CitationOutput(
            record_id=args.record_id,
            citation=citation,
            source_file=statement.get("source_file"),
            page=page,
            question_no=question_no,
        )

    def _bank_stats(self, args: BankStatsInput) -> BankStatsOutput:
        keyword = args.keyword.lower() if args.keyword else None
        qids = []
        for question in self.questions:
            if args.question_type and (
                question.get("question_type") != args.question_type
            ):
                continue
            if keyword:
                text = question.get("query", "") + " " + " ".join(
                    str(value)
                    for value in (question.get("options") or {}).values()
                )
                if keyword not in text.lower():
                    continue
            qids.append(question.get("question_id", ""))
        return BankStatsOutput(
            count=len(qids),
            qids=qids,
            keyword=args.keyword,
            question_type=args.question_type,
        )

    def _list_variant_groups(
        self, args: ListVariantGroupsInput
    ) -> ListVariantGroupsOutput:
        groups = []
        for group in self._variant_groups:
            if group.size <= 1:
                continue
            if args.only_conflicts and group.consistent:
                continue
            groups.append(_to_contract_group(group))
        return ListVariantGroupsOutput(count=len(groups), groups=groups)

    # ---------- 澄清 ----------

    def _ask_user(self, args: AskUserInput) -> AskUserOutput:
        if self.ask_user_handler is None:
            # 没有交互端时只表示“待用户回答”，由上层决定如何展示。
            return AskUserOutput(selected=None, cancelled=False)

        selected = self.ask_user_handler(args.question, list(args.options))
        if selected is None:
            return AskUserOutput(selected=None, cancelled=True)
        if selected not in args.options:
            raise ToolExecutionError(
                ToolErrorCode.INVALID_ARGUMENT,
                f"用户选择不在候选项中: {selected}",
            )
        return AskUserOutput(selected=selected, cancelled=False)
