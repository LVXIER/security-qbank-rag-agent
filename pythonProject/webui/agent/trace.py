"""阶段 0：Agent 执行 trace 契约。

trace 是后续评估、调试和页面对话过程展示的共同数据源。
每行一个 JSON 对象（JSONL），便于追加写入和离线分析。
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .contracts import AgentIntent, ToolError, ToolName

TraceAction = Literal[
    "route",
    "tool_call",
    "verify",
    "synthesize",
    "fallback",
    "clarify",
]


class TraceModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class TraceStep(TraceModel):
    step_id: int = Field(ge=1)
    action: TraceAction
    tool: Optional[ToolName] = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    observation_summary: str = Field(default="", max_length=1000)
    latency_ms: int = Field(default=0, ge=0)
    error: Optional[ToolError] = None

    @model_validator(mode="after")
    def _tool_only_for_tool_call(self):
        if self.action == "tool_call" and self.tool is None:
            raise ValueError("tool_call 步骤必须指定 tool")
        if self.action != "tool_call" and self.tool is not None:
            raise ValueError("只有 tool_call 步骤可以指定 tool")
        return self


class AgentTrace(TraceModel):
    trace_id: str = Field(default_factory=lambda: uuid4().hex)
    query: str = Field(min_length=1)
    intent: AgentIntent = AgentIntent.DIRECT
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    steps: list[TraceStep] = Field(default_factory=list)
    final_answer: str = ""
    citations: list[str] = Field(default_factory=list)
    fallback_used: bool = False
    total_latency_ms: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def add_step(
        self,
        action: TraceAction,
        observation_summary: str = "",
        *,
        tool: Optional[ToolName] = None,
        arguments: Optional[dict[str, Any]] = None,
        latency_ms: int = 0,
        error: Optional[ToolError] = None,
    ) -> TraceStep:
        step = TraceStep(
            step_id=len(self.steps) + 1,
            action=action,
            tool=tool,
            arguments=arguments or {},
            observation_summary=observation_summary,
            latency_ms=latency_ms,
            error=error,
        )
        self.steps.append(step)
        return step

    def finish(
        self,
        final_answer: str,
        citations: Optional[list[str]] = None,
        *,
        fallback_used: bool = False,
        total_latency_ms: Optional[int] = None,
    ) -> "AgentTrace":
        self.final_answer = final_answer
        if citations is not None:
            self.citations = citations
        self.fallback_used = fallback_used
        if total_latency_ms is not None:
            self.total_latency_ms = total_latency_ms
        else:
            self.total_latency_ms = sum(step.latency_ms for step in self.steps)
        return self

    def to_jsonl(self) -> str:
        return self.model_dump_json() + "\n"


def new_trace(query: str, *, intent: AgentIntent = AgentIntent.DIRECT) -> AgentTrace:
    return AgentTrace(query=query, intent=intent)


def append_trace(path: str | Path, trace: AgentTrace) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(trace.to_jsonl())


def load_traces(path: str | Path) -> list[AgentTrace]:
    path = Path(path)
    if not path.exists():
        return []
    traces = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                traces.append(AgentTrace.model_validate_json(line))
    return traces
