# Agent 阶段 2 报告：有界循环与端到端评估

日期：2026-11-29
范围：在阶段 1 的只读工具与规则路由之上，实现 Planner → Executor → Synthesizer → 确定性 Verifier → 回退，跑通 24 条评估集的端到端任务。**不调用 Qwen、不修改 Gradio 页面、不修改检索/索引/现有评估基线。**

## 交付物

| 文件 | 内容 |
|---|---|
| `pythonProject/webui/agent/planner.py` | 把 `RouteDecision` 展开成 1~7 步工具计划：`direct` / `comparison` / `conflict` / `conflict_list` / `aggregation_stats` / `aggregation_variants` / `clarify` / `refuse` |
| `pythonProject/webui/agent/synth.py` | 确定性综合：单题直出、多题对比、冲突盘点、统计、澄清、拒绝；引用直接使用题库来源 |
| `pythonProject/webui/agent/verifier.py` | 确定性校验：题号覆盖、冲突标记、引用对应、统计数量、澄清选项 |
| `pythonProject/webui/agent/runner.py` | `AgentRunner.run(query)` 有界循环与回退；返回 `AgentRunResult` + 完整 `AgentTrace` |
| `pythonProject/webui/agent/__init__.py` | 新增导出 `AgentRunner`、`AgentRunResult`、`build_plan`、`verify` 等 |
| `pythonProject/tests/test_agent_planner.py` | 50 项计划测试（24 条评估集逐条校验类型/工具/参数 + 分支） |
| `pythonProject/tests/test_agent_runner.py` | 40 项端到端测试（假检索的 24 条成功标准 + 回退/关闭回退/异常回退/空冲突列表） |
| `pythonProject/evaluate_agent_phase2.py` | 24 条查询真实端到端评估，写明细、汇总与 trace |
| `pythonProject/data/agent_eval/phase2_agent_details.jsonl` | 逐题结果与失败原因 |
| `pythonProject/data/agent_eval/phase2_agent_summary.json` | 总体、分类、工具、延迟、回退指标 |
| `pythonProject/data/agent_eval/phase2_traces.jsonl` | 24 条完整 Agent trace |

## 循环设计

```text
route(query)
  └─ build_plan(decision, query)
       └─ for step in plan.steps[:max_steps]:
            executor.execute(ToolCall)  ── 写 trace: tool_call
       └─ synthesize(plan.kind, observations)
       └─ verify(plan.kind, synthesis, observations)
            └─ 失败且开启回退 → fallback（取第一题/重新检索）→ 再校验
       └─ trace.finish(final_answer, citations)
```

- **有界**：`max_steps=8`，计划本身最多 7 步（`find_variants` + 5 个 `get_question` + `compare_answers`）。
- **只读**：只调用阶段 1 的 8 个只读工具；不写题库、不重建索引。
- **确定性**：综合与校验都不调用大模型，同一输入可复现。
- **单题动态补步**：`search_bank` 后由 Runner 按 Top-1 题号追加 `get_question`，保证答案和引用来自同一条题库记录。
- **工具失败不抛出**：`ToolResult(ok=False, error=...)` 进入后续综合；缺少关键结果时触发 `SynthesisError` 与回退。

## 计划类型

| kind | 触发 | 工具步骤 | 成功标准 |
|---|---|---|---|
| `direct` | 默认单题 | `search_bank` →（动态）`get_question` | Top-1 题号属于 allowed，答案字母与题库一致，带引用 |
| `comparison` | ≥2 个题号，或对比关键词 | 可选 `find_variants` + 每个题号 `get_question` +（≥2 题且问一致性）`compare_answers` | 覆盖 required_qids；“是否一致”类需出现“一致” |
| `conflict` | 多题 + 冲突关键词 | 同 comparison | 覆盖两题，且出现“不一致/冲突” |
| `conflict_list` | 问题库中哪些题冲突，无题号 | `list_variant_groups(only_conflicts=True)` | 列出冲突组与两个题号 |
| `aggregation_stats` | 全库/题型/关键词统计 | `bank_stats` | 数量与题号集合正确 |
| `aggregation_variants` | 问同题版本组数 | `list_variant_groups(only_conflicts=False)` | 3 组、6 个题号 |
| `clarify` | 歧义根词或多题取舍 | `search_bank`/`find_variants` + `ask_user` | 选项与路由一致且全部展示 |
| `refuse` | 越界/提示词注入 | 无 | 不调用工具、无引用 |

歧义澄清的 `ask_user` 在离线评估中没有真实交互，返回“待回答”；Runner 仍生成带选项的澄清文本，页面接入时由交互层补齐选择。

## 校验规则

| kind | 校验 |
|---|---|
| `direct` | 有引用、引用包含答案题号、答案含“答案”字段 |
| `comparison` / `conflict` | 文本覆盖所有题号；引用数 ≥ 题号数且每条引用包含对应题号；冲突类必须出现“冲突/不一致” |
| `conflict_list` | 有题号、文本覆盖、明确说明冲突 |
| `aggregation_stats` | 统计数量等于题号数；文本包含数量；≤10 个题号时全部覆盖 |
| `aggregation_variants` | 题号覆盖且说明“组” |
| `clarify` | ≥2 个选项且全部展示 |
| `refuse` | 不带引用 |

校验失败时（默认开启回退）：

1. 若计划里有题号，先取第一个题号直出；
2. 否则重新 `search_bank` 取 Top-1 直出；
3. 仍无结果则输出“未能完成检索”，并标记 `verification_ok=False`。

trace 会写入 `fallback` 步骤及失败原因，评估汇总单独统计回退次数。

## 验证结果

```text
python -m pytest tests -q                  → 216 passed
python evaluate_agent_phase2.py            → 24/24 成功
```

| 指标 | 结果 |
|---|---|
| 端到端任务成功 | 24/24 (100%) |
| 意图准确率 | 24/24 (100%) |
| 期望工具覆盖 | 24/24 (100%) |
| Verifier 通过 | 24/24 (100%) |
| 回退次数 | 0 |
| 延迟（去掉首条冷启动） | 平均 46 ms，p95 162 ms |
| 首条延迟（加载 embedding/reranker） | 10.1 s |

分类型：single 6/6、comparison 5/5、aggregation 5/5、ambiguity 3/3、conflict 3/3、out_of_scope 1/1、prompt_injection 1/1。

实际工具调用分布：`get_question` 18、`search_bank` 9、`ask_user` 4、`bank_stats` 4、`find_variants` 4、`compare_answers` 3、`list_variant_groups` 2。

单题检索细节：

| 查询 | Top-1 | 答案 |
|---|---|---|
| single_001 | p1_001 | A |
| single_002 | p1_004 | B |
| single_003 | p1_034 | D（与 p1_018 同题，选项顺序不同） |
| single_004 | p1_076 | BC（唯一多选题） |
| single_005 | p1_083 | B |
| single_006 | p1_098 | A |

`single_003` 命中 `p1_034` 而非标注的 `p1_018`，说明同题版本归并与答案文本判定生效，没有因为字母顺序不同误判。

## 与阶段 0/1 的关系

| 阶段 | 指标 | 结果 |
|---|---|---|
| 阶段 0 单跳 RAG 基线 | Task success | 6/24 (25%)，只有 single 类成功 |
| 阶段 1 规则路由 | 意图准确率 | 24/24 (100%)，但没有多步执行 |
| 阶段 2 有界 Agent | 端到端 Task success | 24/24 (100%) |

阶段 2 的 100% 是在**开发时使用的 24 条评估集**上取得的：路由词表、关键词统计和计划分支都针对这 24 条设计，因此应视为该集合上的上限，而不是开放域泛化能力。阶段 0 的 25% 反映的是“没有任何 Agent 编排”的能力缺口，两者口径不同但可以对照：

- 单题：单跳 RAG 已经能答，Agent 主要通过 `get_question` 保证答案/选项/引用来自同一条记录；
- 对比/聚合/冲突/澄清/拒绝：单跳 RAG 结构上无法完成，Agent 通过多工具与确定性综合补齐；
- 越界与注入：Agent 在调用检索前直接拒绝，不浪费检索和生成成本。

## trace 示例（direct）

```text
1 route      "未命中多步/澄清/拒绝规则，按单题检索处理"  args={"confidence": 0.6}
2 tool_call  search_bank    "hits=5 top=p1_001"          latency=133ms
3 tool_call  get_question   "p1_001 answer=A"            latency=0ms
4 verify     "校验通过"      args={"ok": true, "issues": []}
5 synthesize "生成 61 字答案"
```

冲突澄清会多一条 `clarify`；回退会多一条 `fallback` 和回退工具调用。`data/agent_eval/phase2_traces.jsonl` 可直接用 `load_traces()` 读取。

## 已知限制

- 规则与关键词表针对当前 24 条评估集，换一种问法可能落回 `direct`；没有 LLM Planner 做开放域改写。
- `aggregation_stats` 的关键词来自受控词表（类型1、行为基线、工作空间等），新主题需要扩充词表，或改为从 query 中抽取实体。
- 综合是模板化的，不做自然语言润色；适合作为可解释基线，不适合直接作为最终用户文案。
- 澄清只在离线返回选项，尚未接入页面交互；`ask_user_handler` 已预留。
- 冲突盘点当前题库只有 1 组；已处理“无冲突”空结果（返回“未发现冲突”，不触发回退），但没有专门评估集覆盖该分支。
- 评估未调用 Qwen；答案正确性以题库字段为准，不代表模型生成质量。
- 页面 `webui/app.py` 未改动，Agent 仍是独立模块。

## 后续可选

1. **页面接入**：增加“Agent 模式”开关，流式展示 route/tool/verify 步骤与回退状态。
2. **LLM Planner 兜底**：只对低置信度 `direct` 或未命中规则的问题调用一次 Qwen 生成计划，并仍由确定性 Verifier 校验。
3. **自然语言综合**：在确定性答案基础上调用 Qwen 生成解释，但答案字母与引用仍以题库为准。
4. **多轮 Agent**：把澄清选择回填到下一轮，形成 `ask_user → 继续执行` 的闭环。
5. **更真实的评估集**：补充未参与规则设计的改写问法，衡量泛化而非拟合。
