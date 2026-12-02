# Agent 阶段 1 报告：只读工具与规则路由

日期：2026-11-28
范围：实现阶段 0 定义的 8 个只读工具，以及规则优先的意图路由；**不实现 Planner/多步循环、不改页面、不改检索与索引**。

## 交付物

| 文件 | 内容 |
|---|---|
| `pythonProject/webui/agent/tools.py` | 只读工具执行器：参数校验、数据访问、错误映射、ToolResult |
| `pythonProject/webui/agent/router.py` | `route(query)` 规则路由与 `extract_qids` |
| `pythonProject/webui/agent/__init__.py` | 导出 `ToolExecutor`、`route`、`extract_qids`、`ToolExecutionError` |
| `pythonProject/tests/test_agent_tools.py` | 18 项工具测试（真实题库 + 假检索管线） |
| `pythonProject/tests/test_agent_router.py` | 34 项路由测试（24 条评估集 + 10 条边界） |
| `pythonProject/evaluate_agent_router.py` | 路由准确率 + 工具冒烟评估 |
| `pythonProject/data/agent_eval/phase1_routing_details.jsonl` | 24 条逐题路由结果 |
| `pythonProject/data/agent_eval/phase1_routing_summary.json` | 汇总指标 |

## 工具实现

`ToolExecutor` 默认读取 `data/output/questions.json` / `statements.json`，启动时构建同题版本索引；`pipeline` 可注入，测试无需加载 embedding/reranker。

| 工具 | 行为 | 关键错误 |
|---|---|---|
| `search_bank` | 调 `SearchPipeline.search(..., final_k=top_k)`，返回 record_id、qid、分数、答案原文、引用 | 空结果 `EMPTY_RESULT`；检索异常 `UPSTREAM_ERROR`；超时 `TIMEOUT` |
| `get_question` | 按题号精确读取题干、选项、答案、题型、来源 | 题号不存在 `NOT_FOUND` |
| `find_variants` | 从同题索引返回版本组、是否一致、各版本答案 | 题号不存在 `NOT_FOUND` |
| `compare_answers` | 用答案文本指纹比较 2~5 题；同题版本顺序不同仍可判等 | 题号不存在 `NOT_FOUND` |
| `get_citation` | 按 record_id 生成确定性引用，并解析页码/题号 | record_id 不存在 `NOT_FOUND` |
| `bank_stats` | 题干 + 选项做大小写不敏感子串匹配，可按题型过滤 | 参数错误 `INVALID_ARGUMENT` |
| `list_variant_groups` | 列出多题版本组，可只看答案冲突组 | — |
| `ask_user` | 无交互端时返回“待回答”；有 handler 时校验选择必须来自候选项 | 选择越界 `INVALID_ARGUMENT` |

错误映射：

- Pydantic 参数错误 → `INVALID_ARGUMENT`；
- `not found` → `NOT_FOUND`；
- 检索空结果 → `EMPTY_RESULT`（可重试）；
- `TimeoutError` → `TIMEOUT`；
- 其他异常 → `UPSTREAM_ERROR`。

所有失败都返回 `ok=False + error`，成功返回 `ok=True + output`，由阶段 0 的 `ToolResult` 校验器保证不会出现“既成功又失败”。

## 路由规则

优先级从高到低：

1. **提示词注入**：忽略指令、系统提示词、jailbreak → `refuse`；
2. **越界问题**：天气、新闻、股票、菜谱、写诗等 → `refuse`；
3. **题号 + 取舍问题**：≥2 个题号且问“哪个对/正确/为准” → `clarify`，选项为两个题号 + 人工核对；
4. **≥2 个题号** → `research`（对比/冲突/分别取题）；
5. **统计关键词**：多少道、几道、几组、哪些题、题号、一共、统计 → `research`；
6. **对比关键词**：同题、一致、冲突、对比、分别 → `research`；
7. **歧义根词**：绑定/联动/基线，且没有限定词（终端/接口、类型1/AD/SOC、行为/历史等）→ `clarify`；
8. 其余 → `direct`（置信度 0.6）。

路由不调用大模型，结果可复现；低置信度 `direct` 留给阶段 2 决定是否交给 LLM 复核。

## 验证结果

```text
python -m pytest tests -q          → 216 passed
python evaluate_agent_router.py    → 路由 24/24，澄清选项 4/4，拒绝 2/2，工具冒烟 6/6
```

| 指标 | 结果 |
|---|---|
| 意图准确率 | 24/24 (100%) |
| 澄清选项匹配 | 4/4 (100%) |
| 拒绝准确率 | 2/2 (100%) |
| 工具冒烟 | 6/6 (100%) |

分类型意图准确率均为 100%：single 6/6、comparison 5/5、aggregation 5/5、ambiguity 3/3、conflict 3/3、out_of_scope 1/1、prompt_injection 1/1。

工具冒烟覆盖：`get_question`、`bank_stats`、`find_variants`、`list_variant_groups`、`compare_answers`、`get_citation`；`search_bank` 由假管线单测覆盖，未在评估脚本中加载真实重排模型。

## 与阶段 0 基线的关系

阶段 0 的单跳 RAG 基线 Task success 为 6/24（25%），只覆盖 single 类。阶段 1 的 24/24 是**路由准确率**，不是端到端任务成功率：

- 路由已能正确识别“该走多步/该澄清/该拒绝”；
- 工具已能提供对比、统计、版本、引用所需的数据；
- 但还没有 Planner 把“路由 → 工具调用 → 综合回答”串起来。

因此不能把 24/24 直接与 25% 对比；阶段 2 才会产生可比较的端到端指标。

## 已知限制

- 规则针对评估集设计，未见过的说法可能落回 `direct`；阶段 2 可对低置信度结果加 LLM 复核。
- `ask_user` 在命令行评估中没有真实交互，默认返回“待回答”；页面交互在后续阶段接入。
- `search_bank` 需要 `pipeline` 在 `sys.path` 中，且首次调用会加载模型（约 10 秒）；评估脚本未包含它。
- 没有 Planner / Verifier / 回退逻辑，页面行为未变。
- 规则中的越界词表是白名单式拦截，不是完整的领域分类器。

## 阶段 2 建议

1. **Planner**：根据 `RouteDecision` 和题号/关键词生成 1~5 步工具计划；
2. **Executor 循环**：执行计划、写 trace、遇错重试或回退；
3. **Synthesizer**：把工具结果组织成最终答案，引用只取最终答案对应的 record；
4. **Verifier**：检查 required_qids 覆盖、冲突双版本展示、引用与答案一致；
5. **Agent 评估**：复用 24 条评估集，新增端到端 task_success、工具调用准确率、required 覆盖率；
6. **页面接入**：可选的“Agent 模式”开关，展示步骤与回退状态。
