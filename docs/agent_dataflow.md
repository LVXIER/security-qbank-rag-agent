# Agent 层数据链路：输入、内部流转与输出

> 对应代码：`webui/agent/` + `webui/app.py` 的 Agent 模式接入。
>
> 一句话：**页面负责会话与渲染，AgentRunner 负责单轮执行，ToolExecutor 负责只读取数，Synth/Verifier 负责确定性答案与校验，Qwen 只做旁路解读。**

---

## 1. 总览数据流

```text
页面输入
  message, history, use_llm, explain
        │
        ▼
webui/app.py::do_agent
  ├ 规范化 history
  ├ 空输入检查
  ├ 问候/闲聊？ → generate_smalltalk → 合成 chitchat 结果 → 格式化
  ├ 有历史且 use_llm → rewrite_query()
  └ get_agent_runner().run(retrieval_query)
        │
        ▼
AgentRunner.run(query)
  ├ route(query)                    → RouteDecision
  ├ build_plan(query, decision)     → AgentPlan
  ├ _execute_steps()                → observations[]
  │     └ ToolExecutor.execute()    → ToolResult
  ├ 动态补 get_question            → observations[]
  ├ _synthesize()                   → Synthesis
  ├ verify()                        → VerificationResult
  ├ _fallback()（可选）             → Synthesis / VerificationResult
  └ trace.finish()                  → AgentTrace
        │
        ▼
AgentRunResult
  ├ answer / citations / qids / letters
  ├ plan_kind / intent / tool_calls
  ├ verification_ok / issues / fallback_used
  └ trace（完整执行轨迹）
        │
        ▼
webui/app.py::_agent_payload
  ├ format_agent_result()          → Markdown 答案
  ├ format_trace_markdown()        → 轨迹表格
  ├ 可选 generate_agent_summary()  → Qwen 解读
  ├ 可选 generate_explanation()    → Qwen 解析
  └ 返回 body / trace_md / options / pending
        │
        ▼
_ui_outputs() → 7 个 Gradio 输出
  chatbot / 输入框 / 调试面板 / 轨迹 / 澄清下拉 / 继续按钮 / pending 状态
```

关键边界：

- `AgentRunner` **不接收 history、use_llm、explain**；
- history 只在页面层用于追问改写，改写后的 `retrieval_query` 才进入 Agent；
- `AgentRunner` **不调用 Qwen**；
- Qwen 解读/解析发生在 Runner 返回之后，由页面层完成；
- Agent 的答案是 `Synthesis` 的确定性输出，不是模型生成。

---

## 2. 输入契约

### 2.1 页面 → Agent

```python
result = get_agent_runner().run(retrieval_query)
```

| 输入 | 类型 | 说明 |
|---|---|---|
| `retrieval_query` | `str` | 原始问题，或经 Qwen 追问改写后的独立问题 |

澄清回填：

```python
result = get_agent_runner().resume(query, selection)
```

| 输入 | 类型 | 说明 |
|---|---|---|
| `query` | `str` | 原始问题，用于 trace |
| `selection` | `str` | 用户选择的澄清项，如 `以 p1_057 为准` / `终端设备绑定` |

### 2.2 AgentRunner 的依赖

```python
AgentRunner(
    executor=ToolExecutor(
        questions=...,
        statements=...,
        pipeline=...,
        ask_user_handler=...,
        min_search_score=0.5,
    ),
    max_steps=8,
    enable_fallback=True,
)
```

| 依赖 | 作用 |
|---|---|
| `questions` | 结构化题目 |
| `statements` | 检索陈述 / 引用元数据 |
| `pipeline` | 真实 `SearchPipeline`，测试可注入假管线 |
| `ask_user_handler` | 页面交互；离线评估时为 None |
| `min_search_score` | 检索相关度阈值，默认 0.5 |
| `max_steps` | 单轮最多工具调用步数，默认 8 |
| `enable_fallback` | 校验失败时是否允许一次有界回退 |

### 2.3 页面层的输入

`do_agent(message, history, use_llm, explain)`：

| 输入 | 用途 |
|---|---|
| `message` | 用户本轮问题 |
| `history` | 多轮会话；用于追问改写和页面渲染 |
| `use_llm` | 是否启用 Qwen 改写/解读/解析 |
| `explain` | 是否生成“模型解析” |

`resume_agent(selection, pending, history, use_llm, explain)`：

- `pending` 是上一轮澄清状态：`{"query": ..., "options": [...]}`；
- `selection` 是用户选中的选项；
- 页面把 `pending["query"]` 和 `selection` 交给 `runner.resume()`。

---

## 3. 核心数据结构

### 3.1 RouteDecision：路由输出

```python
RouteDecision(
    intent=AgentIntent.RESEARCH,
    confidence=0.9,
    reason="问题包含多个题号，需要分别取题或对比",
    clarify_options=[],
)
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `intent` | `direct / research / clarify / refuse` | 意图 |
| `confidence` | `float 0~1` | 规则置信度 |
| `reason` | `str` | 可解释原因，写入 trace |
| `clarify_options` | `list[str]` | 仅 clarify 使用 |

### 3.2 AgentPlan：计划输出

```python
AgentPlan(
    kind="comparison",
    steps=[
        PlannedStep(ToolName.FIND_VARIANTS, {"qid": "p1_057"}, "查同题版本"),
        PlannedStep(ToolName.GET_QUESTION, {"qid": "p1_057"}, "读取 p1_057"),
        PlannedStep(ToolName.GET_QUESTION, {"qid": "p1_075"}, "读取 p1_075"),
        PlannedStep(ToolName.COMPARE_ANSWERS, {"qids": ["p1_057", "p1_075"]}, "比较答案"),
    ],
    qids=["p1_057", "p1_075"],
    clarify_options=[],
    reason="多题对比",
)
```

| 字段 | 说明 |
|---|---|
| `kind` | 计划类型，决定用哪个 `synth` |
| `steps` | 待执行的工具步骤 |
| `qids` | 计划涉及的题号 |
| `clarify_options` | 澄清选项 |
| `reason` | 计划原因 |

### 3.3 ToolCall / ToolResult：工具调用与结果

```python
ToolCall(
    call_id="c1",
    tool=ToolName.SEARCH_BANK,
    arguments={"query": "POP3 默认端口号是多少？", "top_k": 5},
)
```

```python
ToolResult(
    call_id="c1",
    tool=ToolName.SEARCH_BANK,
    ok=True,
    output={
        "query": "POP3 默认端口号是多少？",
        "hits": [
            {
                "record_id": "p1_083_k",
                "qid": "p1_083",
                "rerank_score": 0.99,
                "answer": "B. 110",
                "citation": "### 引用\n- [1] p1_083_k · ...",
            }
        ],
    },
    latency_ms=42,
)
```

失败：

```python
ToolResult(
    call_id="c1",
    tool=ToolName.SEARCH_BANK,
    ok=False,
    error=ToolError(
        code=ToolErrorCode.EMPTY_RESULT,
        message="题库中没有找到与「...」足够相关的题目",
        retryable=False,
    ),
    latency_ms=35,
)
```

约束：

- `ok=True` 时不能带 `error`；
- `ok=False` 时必须带 `error`，且不能带 `output`；
- `output` 必须可 JSON 序列化；
- 所有 `ToolResult` 进入 `observations`，并写入 trace。

### 3.4 Synthesis：确定性综合结果

```python
Synthesis(
    text="题目：...\n选项：...\n答案：B. 110",
    citations=["### 引用\n- [1] p1_083_k · ..."],
    qids=["p1_083"],
    letters="B",
)
```

| 字段 | 说明 |
|---|---|
| `text` | 最终答案正文 |
| `citations` | 确定性引用块 |
| `qids` | 答案涉及的题号 |
| `letters` | 答案字母，用于校验 |

### 3.5 VerificationResult：校验结果

```python
VerificationResult(
    ok=True,
    issues=[],
)
```

失败示例：

```python
VerificationResult(
    ok=False,
    issues=["答案中缺少题号 p1_075", "引用了不存在的题号 p1_999"],
)
```

校验维度：

- 答案是否包含应有题号；
- 答案字母是否与题库一致；
- 引用是否对应真实记录；
- 冲突/统计/澄清等分支的结构要求；
- 是否出现不允许的额外题号。

### 3.6 AgentRunResult：Agent → 页面/评估的统一输出

```python
AgentRunResult(
    query="POP3 默认端口号是多少？",
    intent=AgentIntent.DIRECT,
    plan_kind="direct",
    answer="题目：...\n选项：...\n答案：B. 110",
    citations=["### 引用\n- [1] p1_083_k · ..."],
    answer_qids=["p1_083"],
    answer_letters="B",
    clarify_options=[],
    clarify_selection="",
    fallback_used=False,
    verification_ok=True,
    verification_issues=[],
    tool_calls=["search_bank", "get_question"],
    trace=AgentTrace(...),
)
```

| 字段 | 说明 |
|---|---|
| `query` | 本轮输入 |
| `intent` | 路由意图 |
| `plan_kind` | 实际计划类型，含 `not_found` / `chitchat` |
| `answer` | 答案 Markdown |
| `citations` | 引用块列表 |
| `answer_qids` | 答案涉及的题号 |
| `answer_letters` | 答案字母 |
| `clarify_options` | 待澄清选项 |
| `clarify_selection` | 本轮澄清选择 |
| `fallback_used` | 是否触发回退 |
| `verification_ok` | 校验是否通过 |
| `verification_issues` | 校验问题 |
| `tool_calls` | 本轮工具调用顺序 |
| `trace` | 完整执行轨迹 |

这是整个 Agent 层最重要的数据契约：页面、评估脚本、trace 工具都消费它。

### 3.7 AgentTrace：可观测性输出

```python
AgentTrace(
    trace_id="...",
    query="POP3 默认端口号是多少？",
    intent=AgentIntent.DIRECT,
    steps=[
        TraceStep(step_id=1, action="route", observation_summary="未命中多步/澄清/拒绝规则", ...),
        TraceStep(step_id=2, action="tool_call", tool="search_bank", ...),
        TraceStep(step_id=3, action="tool_call", tool="get_question", ...),
        TraceStep(step_id=4, action="verify", observation_summary="校验通过", ...),
        TraceStep(step_id=5, action="synthesize", observation_summary="生成 45 字答案", ...),
    ],
    final_answer="...",
    citations=[...],
    fallback_used=False,
    total_latency_ms=118,
)
```

Trace action：

```text
route / tool_call / verify / synthesize / fallback / clarify
```

用途：

- 页面执行轨迹表格；
- 评估脚本写入 JSONL；
- `show_agent_trace.py` 离线查看；
- 面试时解释“每一步为什么发生”。

---

## 4. 内部执行链路

### 4.1 `run(query)` 主流程

```text
1. route(query)
   → RouteDecision
   → trace.add_step("route", ...)

2. build_plan(query, decision)
   → AgentPlan(kind, steps, qids, clarify_options)

3. _run_plan()
   ├ plan.kind == "refuse"
   │    → synth_refuse()
   │    → verify("refuse")
   │
   ├ plan.kind == "clarify"
   │    → 执行 search_bank / find_variants
   │    → ask_user（页面模式下产生选项）
   │    → synth_clarify()
   │    → trace.add_step("clarify")
   │    → verify("clarify")
   │
   └ 其他计划
        → _execute_steps(plan)
        → direct 时动态补 get_question(Top-1)
        → 如果 search_bank 返回 EMPTY_RESULT
             → plan.kind = "not_found"
             → Synthesis(NO_KNOWLEDGE_ANSWER)
        → 否则 _synthesize()
        → verify()
        → 校验失败且 enable_fallback
             → _fallback()

4. trace.add_step("verify")
5. trace.add_step("synthesize")
6. trace.finish()
7. return AgentRunResult
```

### 4.2 工具执行

```text
PlannedStep
  → ToolCall(call_id, tool, arguments)
  → ToolExecutor.execute()
      ├ parse_tool_arguments(tool, arguments)
      ├ _dispatch(tool, parsed_args)
      ├ 成功 → output Pydantic 模型
      └ 失败 → ToolError
  → ToolResult
  → observations.append(result)
  → tool_calls.append(tool.value)
  → trace.add_step("tool_call", ...)
```

### 4.3 动态补 `get_question`

`direct` 计划只写 `search_bank`，执行后 Top-1 是 `p1_083`，Runner 再补一步：

```text
search_bank(query, top_k=5)
  → hits[0].qid = p1_083
  → get_question("p1_083")
```

原因：

- `search_bank` 只返回轻量命中：题号、分数、答案、引用；
- `get_question` 返回完整题目：题干、选项、答案、题型、来源。

### 4.4 回退链路

触发条件：

- `SynthesisError`；
- `verify()` 不通过；
- `enable_fallback=True`。

回退策略：

```text
1. 如果 plan.qids 有题号 → get_question(qid) → synth_direct_record()
2. 否则用已有 search_bank hits 的 Top-1
3. 如果没有 hits → 再执行一次 search_bank → get_question(Top-1)
4. 仍失败 → "未能完成检索：题库中没有找到可用结果。"
5. 回退结果必须带引用，否则校验仍失败
```

回退只用于“结构上还能救”的情况；`search_bank` 的 `EMPTY_RESULT` 不走回退，而是直接 `not_found`。

---

## 5. 分支数据链路

### 5.1 `direct`：单题问答

```text
query
 → RouteDecision(direct)
 → AgentPlan(kind="direct", steps=[search_bank])
 → ToolResult(search_bank)
 → 动态 get_question(Top-1)
 → Synthesis(text/citations/qids/letters)
 → verify("direct")
 → AgentRunResult
```

示例：

```text
输入：POP3 默认端口号是多少？
工具：search_bank → get_question(p1_083)
输出：题目 / 选项 / 答案 B. 110 / 引用
```

### 5.2 `comparison` / `conflict`：多题对比

```text
query 含多个题号
 → RouteDecision(research)
 → AgentPlan(kind="comparison" 或 "conflict")
 → find_variants(qid1)（问一致性时）
 → get_question(qid1) + get_question(qid2)
 → compare_answers([qid1, qid2])（问一致性时）
 → Synthesis(对比结果 + 引用)
 → verify
 → AgentRunResult
```

### 5.3 `aggregation_stats`：统计

```text
query 含“多少道 / 几道 / 数量 / 总数”
 → AgentPlan(kind="aggregation_stats")
 → bank_stats(keyword 或 question_type 或空)
 → Synthesis(count + qids)
 → verify
 → AgentRunResult
```

### 5.4 `aggregation_variants`：同题版本盘点

```text
query 含“版本 / 几组”
 → AgentPlan(kind="aggregation_variants")
 → list_variant_groups(only_conflicts=False)
 → Synthesis(组数 + 各组题号)
 → verify
 → AgentRunResult
```

### 5.5 `conflict_list`：冲突盘点

```text
query 含“冲突 / 不一致”
 → AgentPlan(kind="conflict_list")
 → list_variant_groups(only_conflicts=True)
 → Synthesis(冲突组)
 → verify
 → AgentRunResult
```

### 5.6 `clarify`：歧义

```text
query 有歧义
 → RouteDecision(clarify, clarify_options)
 → AgentPlan(kind="clarify")
 → search_bank / find_variants（先取证）
 → ask_user(question, options)
 → synth_clarify()
 → AgentRunResult(clarify_options=[...])
 → 页面展示下拉框 + “按选择继续”
 → 用户选择 → resume(query, selection)
      ├ selection 含题号 → get_question(qid)
      └ selection 是语义分支 → search_bank(selection)
 → 新的 AgentRunResult
```

### 5.7 `refuse`：拒答

```text
空问题 / 提示词注入 / 超范围
 → RouteDecision(refuse)
 → AgentPlan(kind="refuse", steps=[])
 → 不调用工具
 → synth_refuse(reason)
 → verify("refuse")
 → AgentRunResult
```

### 5.8 `not_found`：题库未命中

```text
direct 检索
 → search_bank 过滤掉 < 0.5 的候选
 → 没有候选
 → ToolError(EMPTY_RESULT, retryable=False)
 → plan.kind = "not_found"
 → Synthesis(NO_KNOWLEDGE_ANSWER)
 → verify 直接通过
 → AgentRunResult
```

输出不包含 Top-1、不调用 Qwen、不生成引用。

### 5.9 `chitchat`：问候/闲聊（页面层）

这条分支**不走 AgentRunner**，在 `app.do_agent` 里提前处理：

```text
is_smalltalk(message)
 → generate_smalltalk(message, use_llm)
 → 合成 AgentTrace(route + synthesize)
 → AgentRunResult(plan_kind="chitchat")
 → format_agent_result()
 → 保存历史
```

Qwen 不可用时使用确定性文案，不涉及题库事实。

---

## 6. 页面输出链路

### 6.1 `_agent_payload()` 的输入

```python
_agent_payload(retrieval_query, history, result, use_llm, explain)
```

| 输入 | 用途 |
|---|---|
| `retrieval_query` | 解读/解析时的用户问题 |
| `history` | 页面上下文（当前实现中不直接进入 summary） |
| `result` | `AgentRunResult` |
| `use_llm` | 是否生成 Qwen 解读/解析 |
| `explain` | 是否生成单题解析 |

### 6.2 Qwen 旁路数据

Qwen 解读：

```text
条件：
  use_llm
  and plan_kind not in (refuse, clarify, direct, not_found, chitchat)
  and not fallback_used

输入：
  query
  result.answer[:3000]   # 已经校验过的确定性答案

输出：
  summary（1~3 句）
  → validate_summary()
      - 不得新增题号
      - 不得新增数字
      - 不得出现“正确答案应为/应选”
  → 校验失败则丢弃
```

Qwen 解析：

```text
条件：
  use_llm and explain
  and plan_kind == "direct"
  and len(answer_qids) == 1

输入：
  qid 对应的题库题目（题干/选项/标准答案）

输出：
  explanation（1~3 句）
  → 标注“解析（模型补充，仅供参考）”
```

### 6.3 最终渲染

```python
body = format_agent_result(
    result,
    note="**Agent 模式** · 意图 ... · 计划 ... · 校验...",
    summary=summary,
    explanation=explanation,
)
trace_md = format_trace_markdown(result.trace)
options = result.clarify_options if result.plan_kind == "clarify" else []
pending = {"query": retrieval_query, "options": options} if options else None
```

### 6.4 7 个页面输出

`_ui_outputs()` 返回：

```text
(
  history,        # 聊天记录，含本轮 user + assistant
  "",             # 清空输入框
  debug,          # 调试面板：模式/工具/校验/回退
  trace_md,       # 执行轨迹
  gr.update(choices=options, visible=bool(options), value=None),
  gr.update(visible=bool(options)),
  pending,        # 澄清状态
)
```

### 6.5 历史持久化

```text
history + [
  {"role": "user", "content": message},
  {"role": "assistant", "content": body},
]
 → save_history()
 → 原子写入 data/chat_history/default.json
 → 最多保留 40 条
```

---

## 7. 一次完整示例

### 7.1 单题

输入：

```text
POP3 默认端口号是多少？
```

数据流转：

```text
AgentRunner.run(query)
├ route
│   intent=direct, confidence=0.6
├ plan
│   kind=direct
│   steps=[search_bank(query, top_k=5)]
├ tool_call c1
│   tool=search_bank
│   output.hits[0] = {qid: p1_083, rerank_score: 0.99, ...}
├ tool_call c2（动态补）
│   tool=get_question(p1_083)
│   output = {query, options, answer: B, source...}
├ synthesize
│   text = 题目/选项/答案
│   citations = [p1_083_k 引用]
│   qids = [p1_083]
│   letters = B
├ verify
│   ok=true
└ return AgentRunResult
```

页面输出：

```text
**Agent 模式** · 意图 direct · 计划 direct · 校验通过

题目：POP3默认端口号多少？
选项：A.25 B.110 C.995 D.465
答案：B. 110

### 引用
- [1] p1_083_k · 100题的测试集.docx · 第 1 页 · 第 83 题
```

### 7.2 歧义澄清

输入：

```text
绑定怎么配置？
```

数据流转：

```text
route
  intent=clarify
  clarify_options=[终端设备绑定, 接口/端口绑定]

plan
  kind=clarify
  steps=[search_bank(query), ask_user(...)]

tools
  search_bank → 候选
  ask_user → selected=None（页面模式由下拉框接管）

synth
  text=请选择...
  clarify_options=[...]

页面
  展示下拉框 + “按选择继续”
  pending={"query":"绑定怎么配置？","options":[...]}

用户选择“终端设备绑定”
  → resume(query, selection)
  → plan: get_question 或 search_bank(selection)
  → 新的 AgentRunResult
```

### 7.3 题库未命中

输入：

```text
Python 怎么读取文件？
```

数据流转：

```text
route → direct
plan → search_bank
tool_call → EMPTY_RESULT（所有候选 < 0.5）
plan.kind → not_found
synth → NO_KNOWLEDGE_ANSWER
verify → ok=true
return AgentRunResult(
  plan_kind="not_found",
  answer="题库中没有找到与这个问题匹配的题目...",
  citations=[],
  answer_qids=[],
  tool_calls=["search_bank"],
)
```

不调用 `get_question`，不调用 Qwen，不生成引用。

---

## 8. 数据所有权与不变量

| 数据 | 所有者 | 说明 |
|---|---|---|
| 会话历史 | `app.py` | JSON 持久化；不进入 Runner |
| 改写后问题 | `app.py` → `AgentRunner` | 唯一进入 Agent 的 query |
| 路由结果 | `router.py` | 只分类，不取数 |
| 计划 | `planner.py` | 只描述步骤，不执行 |
| 工具结果 | `ToolExecutor` | 只读事实，统一错误 |
| 答案 | `synth.py` | 确定性组织，不调用模型 |
| 校验 | `verifier.py` | 答案/题号/引用/结构 |
| trace | `trace.py` | 每步可观测 |
| Qwen 解读/解析 | `app.py` + `summary.py` | 旁路生成，校验后附加 |
| 页面渲染 | `formatting.py` + `app.py` | 不改变答案事实 |

核心不变量：

1. **Runner 不调用 Qwen**；
2. **工具只读**；
3. **答案只来自 `observations` + 题库数据**；
4. **先 verify，再返回**；
5. **引用来自真实 record_id**；
6. **题库未命中 → not_found，不展示 Top-1 猜测**；
7. **Qwen 解读不得新增题号/数字/改选措辞**；
8. **AgentRunResult 可 JSON 序列化**，页面、评估、trace 共用。

---

## 9. 面试速记

> Agent 层的数据链路是：页面传入 query，Router 产出 RouteDecision，Planner 产出 AgentPlan，ToolExecutor 按计划执行只读工具并返回 ToolResult，Synth 把 observations 确定性组织成 Synthesis，Verifier 校验答案/题号/引用，失败时有界回退一次，最后封装成 AgentRunResult + AgentTrace。  
>
> 页面拿到 AgentRunResult 后只做渲染：格式化答案、轨迹、澄清选项；可选让 Qwen 生成解读/解析，但解读还要再校验，不能新增题号、数字或改选措辞。  
>
> 关键边界是：history 只用于页面层追问改写，Qwen 不进入 Runner，答案事实全部来自工具结果和题库数据。
