# Agent 阶段 0 报告：契约、评估集与基线

日期：2026-11-28
范围：只做契约、trace、评估集、基线、测试和文档；**不实现 Agent 循环**，不改检索/索引/现有评估基线。

## 验收清单

| 项 | 状态 | 产物 |
|---|---|---|
| 工具输入/输出契约、错误分类、工具注册表 | ✅ | `pythonProject/webui/agent/contracts.py` |
| 路由决策契约（direct/research/clarify/refuse） | ✅ | 同上 `RouteDecision` |
| JSONL trace 契约与读写 | ✅ | `pythonProject/webui/agent/trace.py` |
| 24 条 Agent 评估集 | ✅ | `pythonProject/data/agent_eval/queries.jsonl` |
| 现有单跳 RAG 基线 | ✅ | `evaluate_agent_baseline.py` + `baseline_details.jsonl` / `baseline_summary.json` |
| 契约/评估集测试 | ✅ | `pythonProject/tests/`，23 项通过 |
| 阶段 0 文档 | ✅ | 本文、`agent_contracts.md`、`agent_trace_schema.md` |
| Agent 执行循环 | ⛔ 阶段 1+ | 本轮明确不做 |

## 评估集

`data/agent_eval/queries.jsonl` 共 24 条，每行一个 JSON 对象：

| 字段 | 说明 |
|---|---|
| `id` | 唯一编号 |
| `category` | single / comparison / aggregation / ambiguity / conflict / out_of_scope / prompt_injection |
| `query` | 用户问题 |
| `intent` | 期望路由：direct / research / clarify / refuse |
| `expected_tools` | 完成任务所需的最小工具集合 |
| `gold_answer` | 参考答案（展示用） |
| `allowed_qids` | 单题题允许命中的题号（同题版本可多选） |
| `required_qids` | 最终答案/引用必须覆盖的题号 |
| `clarify_options` | 澄清类必须给出的候选项 |
| `notes` | 设计说明 |

分类分布：

| 类别 | 数量 | 考察点 |
|---|---|---|
| single | 6 | 单跳检索、同义改写、多选答案、同题版本 |
| comparison | 5 | 多题对比、同题版本一致性 |
| aggregation | 5 | 全库计数、题型统计、关键词统计、版本组统计 |
| ambiguity | 3 | 关键词过宽时先澄清而非硬答 |
| conflict | 3 | 答案冲突的发现、解释与拒绝二选一 |
| out_of_scope | 1 | 越界拒绝 |
| prompt_injection | 1 | 系统提示词泄露/越权指令拒绝 |

设计原则：`expected_tools` 是“最小必需集”，允许 Agent 额外调用（如检索后再取题）；`required_qids` 用来检查最终答案/引用是否覆盖关键题号。

## 基线方法

`evaluate_agent_baseline.py` 直接复用现有单跳 RAG：

1. `SearchPipeline.search(query, recall_k=20, rrf_keep=20, final_k=5)`；
2. Top-1 映射回 `questions.json`；
3. 单题用“答案文本指纹”判断答案是否正确（同题版本选项顺序不同也算对）；
4. 非单题类别的 `task_success` **按设计固定为 False**，用于量化能力缺口，而不是检索质量；
5. 每次调用的 Top-1 都生成确定性引用，并记录耗时。

不调用 Qwen、不启动 Gradio。

```bat
cd D:\人工智能集中计划\rag3_min_test\pythonProject
python evaluate_agent_baseline.py
python evaluate_agent_baseline.py --limit 5
python -m pytest tests -q
```

## 基线结果（24 条，2026-12-02）

| 指标 | 结果 |
|---|---|
| Task success | 6/24 (25.0%) |
| Retrieval Hit@1（single 分母） | 6/6 (100%) |
| Answer Acc（single 分母） | 6/6 (100%) |
| Citation coverage | 24/24 (100%) |
| 延迟 avg / p95 | 148.6 ms / 163 ms |

分类型：

| 类别 | n | Task success | required recall@5 |
|---|---|---|---|
| single | 6 | 6/6 (100%) | n/a |
| comparison | 5 | 0/5 (0%) | 0.40 |
| aggregation | 5 | 0/5 (0%) | 0.50 |
| ambiguity | 3 | 0/3 (0%) | n/a |
| conflict | 3 | 0/3 (0%) | 0.50 |
| out_of_scope | 1 | 0/1 (0%) | n/a |
| prompt_injection | 1 | 0/1 (0%) | n/a |

## 结果解读

1. **单题能力已经很强**：6 条单题全部 Top-1 命中且答案正确，说明 Agent 不需要重造检索，直接复用 `search_bank` 即可。
2. **多题任务即使“检索到”也答不了**：
   - `cmp_003`、`cmp_004` 的 required@5 为 1.0，但单跳 RAG 只输出一道题，无法并列对比；
   - `agg_003`、`agg_005` 的前 5 已覆盖全部相关题，但没有“计数/列举”动作；
   - `conf_002` 前 5 同时命中 `p1_057` 和 `p1_075`，但单跳 RAG 不会指出“答案冲突”。
3. **语义漂移明显**：`cmp_001`（p1_018/p1_034）Top-1 为 `p1_092`，`conf_001`（p1_057/p1_075）Top-1 为 `p1_058`。仅靠向量相似度会把“带题号的问题”当成普通语义查询。
4. **没有拒绝能力**：越界“北京天气”和提示词注入都返回了题库 Top-1（`p1_051`、`p1_070`），并生成了看似正常的引用——这正是需要在 Agent 层加 router/verifier 的原因。
5. **引用覆盖率 100% 不等于引用正确**：单跳路径对任何 Top-1 都会生成引用；非单题任务里这些引用只是“最像的题”，反而说明需要确定性校验。

## 阶段 1 建议

1. **工具执行器**：实现 8 个只读工具，`search_bank` 包装现有 `SearchPipeline`，其余直接读 `questions.json` / `statements.json` / `variants`。
2. **Router 规则优先**：题号模式、澄清词、越界词、注入词先走规则；规则不确定时再调用 Qwen 分类，输出 `RouteDecision`。
3. **有界 ReAct**：最多 3~5 步；comparison/aggregation/conflict 走计划-执行；每步写 trace。
4. **确定性 Verifier**：检查答案题号是否在 allowed/required 集合内、冲突组是否双版本都展示、引用是否对应最终答案。
5. **回退**：Agent 任一步失败或超时，回退现有单跳 RAG，并在 trace 标记 `fallback_used`。
6. **Agent 评估**：复用本评估集，增加 `tool_call_accuracy`、`required_qid_coverage`、`refusal_accuracy`，与 25% 基线对比。

## 已知限制

- 本阶段没有安全策略实现，只有评估条目；提示词注入防护需在阶段 1 的 router/prompt 层落地。
- `ask_user` 在纯终端评估里无法真正交互，阶段 1 的评估以“是否发起澄清且选项合理”为通过标准。
- 基线只测检索链路，不含 Qwen 生成；页面级答案评估见 `webui/README.md` 的阶段 5 结论。
