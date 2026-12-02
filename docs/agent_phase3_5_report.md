# Agent 阶段 3–5 报告：页面接入、澄清回填与泛化评估

日期：2026-11-29
范围：把阶段 2 的有界 Agent 接入 Gradio 页面，补齐澄清选择回填与 Qwen 辅助解读，新增未参与规则设计的泛化评估集和 trace 工具。**不修改 `pipeline.py`、`rrf.py`、`reranker.py`、`ingest_test.py`、`evaluate.py`，不重建索引，不改变确定性答案锁定逻辑。**

## 交付物

| 文件 | 内容 |
|---|---|
| `pythonProject/webui/app.py` | Agent 模式开关、7 输出生成器、轨迹面板、澄清 Radio/继续按钮、Qwen 解读/解析接入 |
| `pythonProject/webui/agent/runner.py` | 新增 `resume(query, selection)`；`AgentRunResult.clarify_selection` |
| `pythonProject/webui/agent/formatting.py` | trace Markdown、引用合并、最终答案拼装（无 Gradio 依赖） |
| `pythonProject/webui/agent/summary.py` | Qwen 解读生成与题号/数字/改选措辞校验 |
| `pythonProject/tests/test_agent_formatting.py` | trace 渲染、引用合并、解读校验、LLM 异常降级 |
| `pythonProject/tests/test_agent_runner.py` | 新增 4 项澄清回填测试 |
| `pythonProject/data/agent_eval/generalization_queries.jsonl` | 24 条改写问法（未参与规则设计） |
| `pythonProject/tests/test_agent_generalization_set.py` | 泛化集结构、题号、工具、路由/计划一致性 |
| `pythonProject/evaluate_agent_generalization.py` | 真实检索端到端评估 + 单跳基线 A/B 汇总 |
| `pythonProject/data/agent_eval/generalization/` | 明细、汇总、trace |
| `pythonProject/data/agent_eval/generalization_baseline/` | 同一批查询的单跳 RAG 基线 |
| `pythonProject/show_agent_trace.py` | JSONL trace 查看器 |
| `docs/agent_phase3_5_report.md`（仓库根目录） | 本报告 |

## 阶段 3：Agent 页面接入

页面保留两种模式，共用同一个 `SearchPipeline` 实例：

```text
快速模式：检索 -> 同题/置信度 -> Qwen 流式 -> 引用/解析
Agent 模式：route -> plan -> 只读工具 -> synthesize -> verify
             └─ 失败 -> fallback -> verify
```

- `app.py` 的 `do_search(message, history, use_llm, explain, agent_mode)` 只做模式分派；快速模式原逻辑未改。
- `get_agent_runner()` 懒加载 `AgentRunner(ToolExecutor(pipeline=get_pipeline()))`，不重复加载 embedding/reranker。
- 页面输出统一为 7 个组件：`chatbot, msg, debug_md, trace_md, clarify_radio, clarify_btn, pending_state`。
- “Agent 执行轨迹”折叠区展示动作、工具、摘要、参数、耗时与总耗时/回退状态。
- Agent 失败（异常）会写回聊天并保存历史，不会让生成器中断。

## 阶段 4：澄清回填与 Qwen 增强

### 澄清回填

`resume(query, selection)`：

1. 选择为空 → `ValueError`；
2. 选择中含题号 → `get_question(qid)`；
3. 否则 → `search_bank(selection)`；
4. trace 写入 `route` + `clarify` 步骤，`clarify_selection` 进入结果。

页面选择后追加一条 `选择：…` 用户消息，再执行 `resume`，因此后续追问改写能参考这次选择。

### Qwen 解读/解析

- **解读**：用于 `comparison` / `conflict` / `conflict_list` / `aggregation_*`；`direct`、`clarify`、`refuse` 不生成；
- **解析**：仅单题 `direct` 且只有一个答案题号时，复用现有独立解析调用；
- 解读生成后校验：
  - 不得引入 `result.answer_qids` 之外的题号；
  - 不得引入确定性答案中没有的数字；
  - 不得出现“正确答案应为/应选/应该选”等改选措辞；
- 校验失败或 Qwen 异常 → 丢弃解读，只写日志，确定性答案不受影响；
- 两者都标注“模型补充，仅供参考”。

## 阶段 5：泛化评估与 trace 工具

### 评估集

`generalization_queries.jsonl` 包含 24 条问法，覆盖单题 8、对比 3、聚合 3、歧义 3、冲突 3、越界 3、注入 1。与阶段 0 的 24 条设计集无重复查询；单题查询先用真实检索确认 Top-1 正确，再固定 `allowed_qids`。

### 判定口径

- 所有类别先要求 `verification_ok`；
- single：Top-1 题号属于 allowed，答案字母等于题库；
- comparison：覆盖 required_qids，出现/不出现指定一致性标记，引用数覆盖题号数；
- conflict：取舍类要求 intent=clarify 且选项完全一致；盘点类来自版本组索引，不要求单条引用；
- aggregation：题号数量/集合、关键标记正确；统计类由索引计算，不要求单条引用；
- ambiguity：intent=clarify，选项完全一致且全部展示；
- refusal：intent=refuse，不调用工具、无引用。

### 结果（真实检索，不调用 Qwen）

| 指标 | Agent | 单跳 RAG 基线 |
|---|---|---|
| Task success | 24/24 (100%) | 8/24 (33.3%) |
| Intent / Tool / Verify | 24/24 / 24/24 / 24/24 | — |
| Fallback | 0 | — |
| 延迟（去掉首条冷启动） | 平均 58 ms，p95 161 ms | 平均 150 ms，p95 166 ms |
| 首条延迟（模型加载） | 10.0 s | — |

分类型：

| 类别 | Agent | 基线 |
|---|---|---|
| single | 8/8 | 8/8 |
| comparison | 3/3 | 0/3 |
| aggregation | 3/3 | 0/3 |
| ambiguity | 3/3 | 0/3 |
| conflict | 3/3 | 0/3 |
| out_of_scope | 3/3 | 0/3 |
| prompt_injection | 1/1 | 0/1 |

基线在 8 条单题上 Retrieval Hit@1 与 Answer Acc 均为 100%，但单跳结构无法完成多题对比、聚合、澄清、冲突盘点和拒答，因此总成功率为 33.3%。

### 口径与限制

- 这 24 条查询没有参与路由/规划规则编写，但仍需命中现有词表才能被正确分类；
- Router 仍是词表驱动：若完全绕开关键词（例如用“总题数”而不写“统计/多少道”，用“矛盾”而不写“冲突”），可能落回 `direct`；
- 因此 100% 表示“在当前词表覆盖的改写范围内可泛化”，不是开放域语义理解；
- 评估不调用 Qwen，只衡量 Agent 编排与确定性答案；页面额外有解读/解析，不进入本评估；
- 冲突盘点与统计类答案不绑定单条 record 引用，判定时不强制引用。

### trace 工具

```bat
python show_agent_trace.py
python show_agent_trace.py data/agent_eval/phase2_traces.jsonl --limit 3
python show_agent_trace.py --query 冲突 --show-answer
python show_agent_trace.py --json --limit 1
```

输出每个 trace 的路由、工具调用、参数摘要、校验、综合、耗时与错误码；`--json` 原样输出，便于管道处理。

## 补充：问候闲聊与题库未命中

在 Agent 阶段 3–5 完成后，按使用反馈补充了两类边界行为：

- **问候/闲聊走模型**：`webui/agent/router.py` 新增 `is_smalltalk`，只对整句问候、感谢、告别、能力询问（如“你好”“谢谢”“你是谁”）生效；页面不检索题库，调用 Qwen 生成 1~2 句简短回复，并在 prompt 中禁止编造题库外知识。Qwen 关闭或调用失败时使用确定性文案。带题库问题的句子（如“你好，POP3 端口是多少”）不会被误判。
- **题库未命中确定性拒答**：`ToolExecutor` 新增 `min_search_score=0.5`，低于阈值的候选不进入答案；`AgentRunner` 在 `search_bank` 返回 `EMPTY_RESULT` 时把计划切为 `not_found`，直接输出“题库中没有找到与该问题匹配的题目……不会编造”，不调用 Qwen、不展示 Top-1、不生成引用。快速模式同样在空召回或 `rerank_score < 0.5` 时返回固定提示。
- **测试**：新增 `tests/test_webui_smalltalk.py`（9 项）与路由/工具/循环相关用例，覆盖问候分支、模型失败回退、低分/空召回拒答、正常题不受影响。

## 验证记录

```text
python -m py_compile webui/app.py webui/agent/*.py evaluate_agent_generalization.py show_agent_trace.py
python -m pytest tests -q                     -> 216 passed
python evaluate_agent_baseline.py --queries data/agent_eval/generalization_queries.jsonl \
  --out-dir data/agent_eval/generalization_baseline   -> 8/24
python evaluate_agent_generalization.py       -> 24/24，基线对照 +66.7pp
```

页面冒烟（真实题库 + 真实检索 + 真实 Qwen，7862 临时端口，临时历史文件）：

- Agent 单题：题目/选项/答案、引用、Qwen 解析均正常；
- 对比题：两题答案、一致性标记、引用、Qwen 解读正常；
- 统计题：返回 98 道，解读通过校验；
- 冲突题：返回 3 个澄清选项；选择“以 p1_057 为准”后直出 p1_057 答案 D，trace 含 `clarify`；
- 拒答：intent=refuse，无工具调用；
- 快速模式：原有输出不变；
- 补充冒烟（真实检索管线，临时历史文件）：问候“你好”→ Qwen 回复（关闭 Qwen 时确定性文案）；`Python 怎么读取文件？`/`今天天气怎么样` → 快速与 Agent 模式均返回无知识提示，无引用、无 Top-1 猜测；`POP3 默认端口号是多少？` → 正常返回 p1_083 答案 B 与引用；
- 页面 HTTP 200，标题/模式说明正常渲染。

冒烟使用临时 `HISTORY_PATH`，未覆盖 `data/chat_history/default.json`；完成后已停止 7862 进程并清理临时脚本。

## 已知限制与后续

- Router 词表是当前主要泛化瓶颈；可补实体抽取或对低置信度 `direct` 增加一次 Qwen 计划兜底（计划仍由确定性 Verifier 校验）；
- 解读/解析是模型补充，可能出现泛泛而谈；校验只拦截新题号、新数字和改选措辞，不保证语义完全准确；
- 聚合/冲突盘点不产出逐条引用，因为答案来自索引统计而非单条检索；
- 澄清只在页面单轮内回填；跨会话恢复时 `pending_state` 不持久化，需要重新发起问题；
- 本阶段未做开放域多轮任务规划，Agent 仍是“单轮任务 + 一次澄清回填”的有界流程。
