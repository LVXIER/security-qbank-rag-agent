"""Agent 契约、只读工具、规则路由与阶段 2 有界循环。

- contracts/trace：阶段 0 的 schema；
- tools：8 个只读工具的执行器；
- router：规则优先的意图路由；
- planner/synth/verifier/runner：阶段 2 的计划、确定性综合、校验与回退。
"""

from .contracts import (
    AgentIntent,
    ToolError,
    ToolErrorCode,
    ToolName,
    ToolResult,
    TOOL_SPECS,
    parse_tool_arguments,
)
from .trace import AgentTrace, TraceStep, append_trace, load_traces, new_trace
from .router import extract_qids, is_smalltalk, route
from .tools import ToolExecutionError, ToolExecutor
from .planner import AgentPlan, PlannedStep, build_plan
from .synth import Synthesis, SynthesisError
from .verifier import VerificationResult, verify
from .runner import AgentRunner, AgentRunResult

__all__ = [
    "AgentIntent",
    "AgentPlan",
    "AgentRunResult",
    "AgentRunner",
    "AgentTrace",
    "PlannedStep",
    "Synthesis",
    "SynthesisError",
    "ToolError",
    "ToolErrorCode",
    "ToolExecutionError",
    "ToolExecutor",
    "ToolName",
    "ToolResult",
    "TraceStep",
    "TOOL_SPECS",
    "VerificationResult",
    "append_trace",
    "build_plan",
    "extract_qids",
    "is_smalltalk",
    "load_traces",
    "new_trace",
    "parse_tool_arguments",
    "route",
    "verify",
]
