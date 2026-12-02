# Agent Trace Schema（阶段 0）

Trace 记录一次 Agent 请求的决策与工具调用，是调试、评估和页面对话过程展示的共同数据源。格式为 JSONL：每行一个完整 trace 对象，便于追加写入和离线分析。

## 文件

| 文件 | 作用 |
|---|---|
| `pythonProject/webui/agent/trace.py` | `AgentTrace` / `TraceStep` 模型、JSONL 读写 |
| `pythonProject/tests/test_agent_contracts.py` | trace 校验与 roundtrip 测试 |

## AgentTrace 字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `trace_id` | str | 默认 `uuid4().hex` |
| `query` | str | 用户原始问题，不能为空 |
| `intent` | `direct/research/clarify/refuse` | 路由结果 |
| `started_at` | datetime | 默认 UTC 当前时间 |
| `steps` | list[TraceStep] | 按执行顺序追加 |
| `final_answer` | str | 最终展示给用户的答案 |
| `citations` | list[str] | 引用块或引用标识 |
| `fallback_used` | bool | 是否回退到现有单跳 RAG |
| `total_latency_ms` | int | 未显式提供时由各 step 延迟求和 |
| `metadata` | dict | 模型名、检索参数、版本等扩展信息 |

## TraceStep 字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `step_id` | int >= 1 | 由 `add_step` 自动递增 |
| `action` | `route/tool_call/verify/synthesize/fallback/clarify` | 步骤类型 |
| `tool` | ToolName? | 仅 `tool_call` 可以设置 |
| `arguments` | dict | 工具参数快照 |
| `observation_summary` | str，<=1000 字符 | 观察结果摘要，不存完整 prompt/大段原文 |
| `latency_ms` | int >= 0 | 该步骤耗时 |
| `error` | ToolError? | 工具错误，结构与契约层一致 |

动作语义：

| action | 含义 |
|---|---|
| `route` | 判定意图、是否需要澄清/拒绝 |
| `tool_call` | 调用一个只读工具 |
| `verify` | 校验答案与题库/引用是否一致 |
| `synthesize` | 汇总工具结果生成最终回答 |
| `fallback` | 回退到现有单跳 RAG |
| `clarify` | 向用户发起澄清 |

校验规则：

- `action="tool_call"` 必须带 `tool`；
- 其他 action 不能带 `tool`；
- 所有模型 `extra="forbid"`。

## 示例

```json
{
  "trace_id": "0f2c...",
  "query": "题库中类型1有几道题？",
  "intent": "research",
  "started_at": "2026-11-28T08:00:00Z",
  "steps": [
    {
      "step_id": 1,
      "action": "route",
      "arguments": {},
      "observation_summary": "聚合类问题，需要 bank_stats",
      "latency_ms": 1,
      "error": null
    },
    {
      "step_id": 2,
      "action": "tool_call",
      "tool": "bank_stats",
      "arguments": {"keyword": "类型1"},
      "observation_summary": "命中 5 题：p1_001、p1_004、p1_006、p1_022、p1_025",
      "latency_ms": 18,
      "error": null
    },
    {
      "step_id": 3,
      "action": "synthesize",
      "arguments": {},
      "observation_summary": "输出题号列表",
      "latency_ms": 0,
      "error": null
    }
  ],
  "final_answer": "5 道：p1_001、p1_004、p1_006、p1_022、p1_025。",
  "citations": [],
  "fallback_used": false,
  "total_latency_ms": 19,
  "metadata": {}
}
```

## 使用

```python
from webui.agent import new_trace, append_trace, load_traces, ToolName

trace = new_trace("题库中类型1有几道题？", intent="research")
trace.add_step("route", "聚合类问题", latency_ms=1)
trace.add_step(
    "tool_call",
    "命中 5 题",
    tool=ToolName.BANK_STATS,
    arguments={"keyword": "类型1"},
    latency_ms=18,
)
trace.finish("5 道……", total_latency_ms=None)

append_trace("data/agent_eval/traces.jsonl", trace)
traces = load_traces("data/agent_eval/traces.jsonl")
```

`finish()` 不传 `total_latency_ms` 时自动累加各步骤延迟；`load_traces()` 对不存在的文件返回空列表。

## 隐私与体积

- `observation_summary` 限长 1000 字符，只放结论，不放完整题干/用户输入/系统提示词；
- `arguments` 只记录工具参数，不记录模型完整 prompt；
- trace 文件默认不入库（评估产物目录），需要时再按次清理。
