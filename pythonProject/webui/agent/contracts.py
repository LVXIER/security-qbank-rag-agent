"""阶段 0：Agent 工具契约。

这里只定义 schema，不实现工具、不调用检索、不依赖 Gradio。
阶段 1 的工具执行器会根据这些模型做参数校验、错误映射和输出序列化。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, Optional, Type

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ContractModel(BaseModel):
    """所有契约模型的基类：禁止多余字段，字符串统一去首尾空白。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ============ 枚举 ============


class AgentIntent(str, Enum):
    DIRECT = "direct"
    RESEARCH = "research"
    CLARIFY = "clarify"
    REFUSE = "refuse"


class ToolName(str, Enum):
    SEARCH_BANK = "search_bank"
    GET_QUESTION = "get_question"
    FIND_VARIANTS = "find_variants"
    COMPARE_ANSWERS = "compare_answers"
    GET_CITATION = "get_citation"
    BANK_STATS = "bank_stats"
    LIST_VARIANT_GROUPS = "list_variant_groups"
    ASK_USER = "ask_user"


class ToolErrorCode(str, Enum):
    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    NOT_FOUND = "NOT_FOUND"
    EMPTY_RESULT = "EMPTY_RESULT"
    TIMEOUT = "TIMEOUT"
    UPSTREAM_ERROR = "UPSTREAM_ERROR"


# ============ 工具输入 ============


class SearchBankInput(ContractModel):
    query: str = Field(min_length=1, max_length=500, description="检索问题")
    top_k: int = Field(default=5, ge=1, le=20, description="返回候选数")


class GetQuestionInput(ContractModel):
    qid: str = Field(pattern=r"^p\d+_\d+$", description="题库 question_id，如 p1_001")


class FindVariantsInput(ContractModel):
    qid: str = Field(pattern=r"^p\d+_\d+$", description="要查询同题版本的 question_id")


class CompareAnswersInput(ContractModel):
    qids: list[str] = Field(
        min_length=2, max_length=5, description="要比较答案的 question_id 列表"
    )

    @field_validator("qids")
    @classmethod
    def _validate_qids(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("qids 不能重复")
        for qid in value:
            if not qid or not qid.startswith("p") or "_" not in qid:
                raise ValueError(f"非法 question_id: {qid!r}")
        return value


class GetCitationInput(ContractModel):
    record_id: str = Field(
        min_length=3, max_length=100, description="statement record_id，如 p1_001_k"
    )


class BankStatsInput(ContractModel):
    keyword: Optional[str] = Field(
        default=None,
        max_length=100,
        description="在题干和选项文本中做大小写不敏感的子串匹配",
    )
    question_type: Optional[Literal["single", "multiple", "judge"]] = Field(
        default=None, description="按题型过滤"
    )

    @field_validator("keyword")
    @classmethod
    def _empty_keyword_to_none(cls, value: Optional[str]) -> Optional[str]:
        return value or None


class ListVariantGroupsInput(ContractModel):
    only_conflicts: bool = Field(default=False, description="只返回答案冲突的组")


class AskUserInput(ContractModel):
    question: str = Field(min_length=1, max_length=300, description="向用户澄清的问题")
    options: list[str] = Field(
        min_length=2, max_length=6, description="供用户选择的候选项"
    )

    @field_validator("options")
    @classmethod
    def _validate_options(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("澄清选项不能重复")
        if any(not item for item in value):
            raise ValueError("澄清选项不能为空")
        return value


# ============ 工具输出 ============


class ToolError(ContractModel):
    code: ToolErrorCode
    message: str = Field(min_length=1)
    retryable: bool = False


class SearchHit(ContractModel):
    record_id: str
    qid: str
    rerank_score: float
    answer: str = ""
    citation: str = ""


class SearchBankOutput(ContractModel):
    query: str
    hits: list[SearchHit] = Field(default_factory=list)


class QuestionRecord(ContractModel):
    qid: str
    query: str
    options: dict[str, str] = Field(default_factory=dict)
    answer: str
    question_type: Literal["single", "multiple", "judge"] = "single"
    source_file: Optional[str] = None
    source_locator: Optional[str] = None


class VariantAnswer(ContractModel):
    qid: str
    letter: str
    text: str


class VariantGroup(ContractModel):
    qids: list[str] = Field(min_length=1)
    consistent: bool
    answers: list[VariantAnswer] = Field(default_factory=list)
    size: int = Field(default=0, ge=0, description="组内题数，由 qids 推导")

    @model_validator(mode="after")
    def _sync_size(self):
        # size 是派生字段：允许直接构造，序列化后再校验也能通过（extra=forbid）。
        self.size = len(self.qids)
        return self


class FindVariantsOutput(ContractModel):
    qid: str
    group: VariantGroup


class ListVariantGroupsOutput(ContractModel):
    count: int = Field(ge=0)
    groups: list[VariantGroup] = Field(default_factory=list)


class AnswerFingerprint(ContractModel):
    kind: Literal["text", "letter"]
    values: list[str] = Field(default_factory=list)


class ComparisonItem(ContractModel):
    qid: str
    letters: str
    text: str
    fingerprint: AnswerFingerprint


class CompareAnswersOutput(ContractModel):
    equal: bool
    items: list[ComparisonItem] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class CitationOutput(ContractModel):
    record_id: str
    citation: str
    source_file: Optional[str] = None
    page: Optional[int] = Field(default=None, ge=1)
    question_no: Optional[int] = Field(default=None, ge=1)


class BankStatsOutput(ContractModel):
    count: int = Field(ge=0)
    qids: list[str] = Field(default_factory=list)
    keyword: Optional[str] = None
    question_type: Optional[str] = None


class AskUserOutput(ContractModel):
    selected: Optional[str] = None
    cancelled: bool = False


# ============ 路由与工具调用封装 ============


class RouteDecision(ContractModel):
    intent: AgentIntent
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""
    clarify_options: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _clarify_needs_options(self):
        if self.intent is AgentIntent.CLARIFY and len(self.clarify_options) < 2:
            raise ValueError("clarify 意图至少需要 2 个澄清选项")
        return self


class ToolCall(ContractModel):
    call_id: str = Field(min_length=1)
    tool: ToolName
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(ContractModel):
    call_id: str
    tool: ToolName
    ok: bool
    output: Optional[dict[str, Any]] = None
    error: Optional[ToolError] = None
    latency_ms: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _ok_error_consistency(self):
        if self.ok and self.error is not None:
            raise ValueError("ok=True 时不能携带 error")
        if not self.ok and self.error is None:
            raise ValueError("ok=False 时必须携带 error")
        if not self.ok and self.output is not None:
            raise ValueError("ok=False 时不能携带 output")
        return self


# ============ 工具注册表 ============


@dataclass(frozen=True)
class ToolSpec:
    name: ToolName
    description: str
    input_model: Type[BaseModel]
    output_model: Type[BaseModel]
    read_only: bool = True
    max_latency_ms: int = 8000


TOOL_SPECS: dict[ToolName, ToolSpec] = {
    ToolName.SEARCH_BANK: ToolSpec(
        name=ToolName.SEARCH_BANK,
        description="混合检索题库，返回候选题目、分数和引用。",
        input_model=SearchBankInput,
        output_model=SearchBankOutput,
        max_latency_ms=8000,
    ),
    ToolName.GET_QUESTION: ToolSpec(
        name=ToolName.GET_QUESTION,
        description="按 question_id 精确读取题目、选项、答案和来源。",
        input_model=GetQuestionInput,
        output_model=QuestionRecord,
        max_latency_ms=500,
    ),
    ToolName.FIND_VARIANTS: ToolSpec(
        name=ToolName.FIND_VARIANTS,
        description="查询某题所属的同题多版本组及版本间答案是否一致。",
        input_model=FindVariantsInput,
        output_model=FindVariantsOutput,
        max_latency_ms=500,
    ),
    ToolName.COMPARE_ANSWERS: ToolSpec(
        name=ToolName.COMPARE_ANSWERS,
        description="用答案文本指纹比较 2~5 道题的正确答案。",
        input_model=CompareAnswersInput,
        output_model=CompareAnswersOutput,
        max_latency_ms=500,
    ),
    ToolName.GET_CITATION: ToolSpec(
        name=ToolName.GET_CITATION,
        description="根据 record_id 生成确定性题库引用。",
        input_model=GetCitationInput,
        output_model=CitationOutput,
        max_latency_ms=500,
    ),
    ToolName.BANK_STATS: ToolSpec(
        name=ToolName.BANK_STATS,
        description="按关键词或题型统计题库，返回数量和题号。",
        input_model=BankStatsInput,
        output_model=BankStatsOutput,
        max_latency_ms=1000,
    ),
    ToolName.LIST_VARIANT_GROUPS: ToolSpec(
        name=ToolName.LIST_VARIANT_GROUPS,
        description="列出所有同题多版本组，可选只看答案冲突组。",
        input_model=ListVariantGroupsInput,
        output_model=ListVariantGroupsOutput,
        max_latency_ms=1000,
    ),
    ToolName.ASK_USER: ToolSpec(
        name=ToolName.ASK_USER,
        description="信息不足或存在歧义时向用户发起澄清，不自动执行。",
        input_model=AskUserInput,
        output_model=AskUserOutput,
        read_only=True,
        max_latency_ms=60000,
    ),
}


class UnknownToolError(LookupError):
    """工具名不在注册表中。"""


def get_tool_spec(tool_name: str | ToolName) -> ToolSpec:
    try:
        name = tool_name if isinstance(tool_name, ToolName) else ToolName(tool_name)
    except ValueError as exc:
        raise UnknownToolError(f"未知工具: {tool_name!r}") from exc
    return TOOL_SPECS[name]


def parse_tool_arguments(tool_name: str | ToolName, arguments: dict[str, Any]) -> BaseModel:
    """按工具契约校验参数；未知工具抛 UnknownToolError，参数错误抛 pydantic ValidationError。"""
    spec = get_tool_spec(tool_name)
    return spec.input_model.model_validate(arguments)


def invalid_argument_error(exc: Exception) -> ToolError:
    return ToolError(
        code=ToolErrorCode.INVALID_ARGUMENT,
        message=str(exc),
        retryable=False,
    )


def tool_names() -> list[str]:
    return [spec.name.value for spec in TOOL_SPECS.values()]
