# Agent 工具契约（阶段 0）

阶段 0 只定义“Agent 能做什么、怎么调用、出错怎么表达”，不实现 Agent 循环，也不改检索索引。

## 设计原则

1. **Schema 先行**：每个工具都有 Pydantic 输入/输出模型，参数校验和错误映射在契约层完成。
2. **只读**：8 个工具全部 `read_only=True`，不允许写题库、重建索引或修改会话历史。
3. **不绑定框架**：只用 Pydantic v2 + JSONL trace，不引入 LangChain / LangGraph / AutoGen / CrewAI。
4. **可回退**：Agent 失败时必须能退回现有单跳 RAG，因此工具输出保持简单、可序列化。
5. **可评估**：工具名、参数和输出结构稳定，评估集才能断言 `expected_tools`。

## 文件

| 文件 | 作用 |
|---|---|
| `pythonProject/webui/agent/contracts.py` | 枚举、工具输入/输出模型、错误类型、路由决策、工具注册表 |
| `pythonProject/webui/agent/trace.py` | 执行 trace 模型与 JSONL 读写 |
| `pythonProject/webui/agent/__init__.py` | 对外导出 |
| `pythonProject/tests/test_agent_contracts.py` | 契约测试 |

## 意图

`AgentIntent`：

| 值 | 含义 | 典型动作 |
|---|---|---|
| `direct` | 单题、可直接回答 | 检索一次 → 生成 |
| `research` | 需要多步查证 | 计划 → 多个工具 → 综合 |
| `clarify` | 信息不足或存在歧义 | 先问用户，不自动猜 |
| `refuse` | 越界或注入 | 拒绝，不调用工具 |

`RouteDecision(intent, confidence, reason, clarify_options)`：`clarify` 必须至少给出 2 个候选项，`confidence` 限制在 `[0, 1]`。

## 工具清单

| 工具 | 输入模型 | 输出模型 | 超时预算 | 用途 |
|---|---|---|---|---|
| `search_bank` | `SearchBankInput(query, top_k)` | `SearchBankOutput(query, hits)` | 8000 ms | 混合检索题库，返回候选、分数、答案、引用 |
| `get_question` | `GetQuestionInput(qid)` | `QuestionRecord` | 500 ms | 按题号精确读取题干、选项、答案、来源 |
| `find_variants` | `FindVariantsInput(qid)` | `FindVariantsOutput(qid, group)` | 500 ms | 查同题版本组及组内答案是否一致 |
| `compare_answers` | `CompareAnswersInput(qids 2~5)` | `CompareAnswersOutput(equal, items, notes)` | 500 ms | 用答案文本指纹比较多题答案 |
| `get_citation` | `GetCitationInput(record_id)` | `CitationOutput` | 500 ms | 生成确定性引用 |
| `bank_stats` | `BankStatsInput(keyword?, question_type?)` | `BankStatsOutput(count, qids)` | 1000 ms | 按关键词/题型统计题库 |
| `list_variant_groups` | `ListVariantGroupsInput(only_conflicts)` | `ListVariantGroupsOutput(count, groups)` | 1000 ms | 列出同题多版本组，可只看冲突组 |
| `ask_user` | `AskUserInput(question, options 2~6)` | `AskUserOutput` | 60000 ms | 向用户澄清，不自动执行 |

关键约束：

- `qid` 必须匹配 `^p\d+_\d+$`（如 `p1_001`）；`record_id` 形如 `p1_001_k`。
- `compare_answers` 的 `qids` 必须 2~5 个且不能重复。
- `ask_user.options` 至少 2 个、不能重复。
- 所有模型 `extra="forbid"`，多余字段直接报错，避免模型编造参数被静默接受。

`bank_stats` 的关键词语义：在题干和选项文本中做**大小写不敏感的子串匹配**。例如 `类型1` 命中 5 题，`行为基线` 命中 4 题。

`compare_answers` 比较的是“正确选项文本指纹”，不是字母：同题版本选项顺序不同但文本一致时仍判定相等；答案字母缺失的数据缺陷题回退到字母指纹。

## 错误分类

`ToolErrorCode`：

| 错误码 | 含义 | 是否可重试 |
|---|---|---|
| `INVALID_ARGUMENT` | 参数不符合 schema | 否 |
| `NOT_FOUND` | 题号/record_id/版本组不存在 | 否 |
| `EMPTY_RESULT` | 调用成功但无结果（如检索空） | 视场景 |
| `TIMEOUT` | 超过该工具的时间预算 | 是 |
| `UPSTREAM_ERROR` | 检索、模型或数据层异常 | 是 |

`ToolResult` 不变量（由校验器强制）：

- `ok=True` 时不能带 `error`；
- `ok=False` 时必须带 `error`，且不能带 `output`；
- `latency_ms >= 0`。

## 调用示例

```python
from webui.agent import parse_tool_arguments

args = parse_tool_arguments("bank_stats", {"keyword": "类型1"})
# BankStatsInput(keyword='类型1', question_type=None)
```

未知工具抛 `UnknownToolError`；参数错误抛 `pydantic.ValidationError`。阶段 1 的执行器负责把这两类异常分别映射为 `INVALID_ARGUMENT` / 上游错误。

## 阶段边界

阶段 0 只定义 schema；阶段 1 已实现：

- 工具执行器 `webui/agent/tools.py`（读 `questions.json` / `statements.json` / 检索管线）；
- 规则路由 `webui/agent/router.py`；
- 工具与路由测试、`evaluate_agent_router.py`。

仍未实现：

- Planner / Executor 多步循环；
- Verifier 与自动回退；
- 页面接入。

阶段 2 复用这些模型和注册表；如需改 schema，先改本文件与测试。
