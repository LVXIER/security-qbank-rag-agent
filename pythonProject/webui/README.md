# 题库问答前端（阶段 5 + Agent 阶段 5 完整接入）

Gradio 单页应用：输入问题 →（有历史时先做追问改写）→ 现有检索链路（召回 + RRF 粗排 + bge-reranker 精排）→ 取 Top-1 → 同题多版本归并 / 置信度判断 → 拼 prompt（带最近几轮历史）→ 本地 Qwen 流式生成“题目 / 选项 / 答案” → 确定性追加引用；可选再独立调用 Qwen 生成解析。会话按轮保存到本地 JSON，重启后恢复。

页面支持两种模式：

- **快速模式**（默认）：原有单跳检索 + Qwen 流式生成；
- **Agent 模式**：路由 → 只读工具 → 确定性答案 → 校验 → 可选回退，页面展示执行轨迹；歧义/冲突时给出澄清选项，选择后继续执行。Agent 的答案始终由题库事实确定性组织，Qwen 只负责追问改写、结果解读和解析，且解读会被校验，不允许引入新题号/数字或改选。

## 运行

前置条件：

- Ollama 已启动（默认 `http://127.0.0.1:11434`）
- 已安装 `qwen2.5-7b-instruct-q4_k_m`（`ollama list` 可看到）

```bat
cd D:\人工智能集中计划\rag3_min_test\pythonProject
python webui\app.py
```

浏览器会自动打开 `http://127.0.0.1:7860`。首次启动加载检索模型约 20~30 秒。

## 已实现范围

- 复用 `pipeline.SearchPipeline`（向量 + BM25 + RRF + bge-reranker），检索代码零改动；
- 用 `questions.json` 的结构化字段拼参考资料，保证选项和答案来自同一条题目，避免不同版本选项顺序不同导致错位；
- 通过 Ollama 的 OpenAI 兼容接口调用 Qwen，流式输出；
- prompt 中强制以题库【标准答案】为准：必须原样输出该答案，禁止模型自行判断或改选；不得改写题干，答案必须与所给选项顺序一致；
- 模型只输出答案字母时，自动补全选项文本（以题库为准）；
- 生成结束后把“题目/选项”行回填为题库原文（避免多轮历史让模型把题干改泛），并校验答案字母，与题库答案不一致时给出警告；
- 题库没有足够相关的题目（rerank 分数 `< 0.5` 或召回为空）时不调用 LLM、不展示 Top-1 猜测，直接说明“题库中没有该问题”，不编造内容；
- **问候/闲聊**：整句问候、感谢、告别、能力询问（如“你好”“谢谢”“你是谁”）判定为非题库问题，不检索题库，改为调用 Qwen 简短回复；Qwen 不可用或关闭时使用确定性文案；带题库问题的句子（如“你好，POP3 端口是多少”）不会被误判；
- 模型不可用、超时或返回空内容时，自动回退为题库直出；
- 页面可勾选/取消“使用 Qwen 整理回答 + 追问改写”，方便对比生成结果和检索原文；
- 调试面板展示 Top-3 的 `record_id`、`rerank_score`、`rrf_score` 和内容预览；
- **追问改写**：有历史且开启 Qwen 时，先用 `temperature=0` 把“它 / 这个 / 上面那种”等追问改写成独立问题，再用于检索；改写失败自动退回原问题；
- **历史窗口**：把最近 4 轮对话带进 Qwen prompt，历史只用于理解指代，答案仍以本轮题库资料为准；
- **JSON 持久化**：每轮结束原子写入 `data/chat_history/default.json`（最多保留 40 条消息），启动时自动载入；点击“新对话”清空页面和文件；
- 调试面板额外展示本轮原问题、改写后问题和参考历史轮数；
- **同题多版本归并**：按题干归一化 + 模糊相似度（≥ 0.90）与选项集合 Jaccard（≥ 0.75）归并同题，展示时仍保留 Top-1 版本的选项和答案字母，避免不同版本选项顺序不同导致错位；
- **答案一致性检查**：同题版本间比较“正确选项文本指纹”（而不是硬编码字母），选项顺序不同的版本也能正确判同；多选题 `BC` 会展开为两条选项文本；
- **冲突保护**：同题版本答案冲突时跳过 Qwen，直接展示检索到的版本并提示人工核对，避免模型在无唯一答案时猜测；
- **置信度边际**：比较 top1/top2 的 rerank 分数，分差小于 `MARGIN_THRESHOLD` 时提示“检索到相近题目”；若 top2 是同一题的另一版本，则不算歧义；
- **引用**：所有回答路径都追加确定性引用（record_id · 来源文件 · 页码 · 题号），引用不经过模型生成；
- **解析**：题库没有解析字段，勾选后由 Qwen **独立调用**生成 1~3 句解析，明确标注“解析（模型补充，仅供参考）”；解析失败或关闭开关不影响答案展示；
- **答案级评估**：新增根目录 `evaluate_answers.py`，98 题走真实检索链路并实际调用 Qwen，统计检索命中、答案正确率、模型是否遵守题库答案等指标；
- **Agent 模式**：勾选后走 `webui/agent` 的只读工具链，答案由题库确定性组织；页面展示“Agent 执行轨迹”表格（路由/工具/校验/综合/回退及耗时）；
- **Agent 澄清回填**：歧义或多题取舍时显示澄清单选项和“按选择继续”按钮；选择含题号则直接取该题，否则按选项文本重新检索；
- **Agent 增强**：对比/统计/冲突类结果可由 Qwen 生成 1~3 句“解读”，单题直出可生成“解析”；解读经过题号/数字/改选措辞校验，不通过则丢弃，不影响确定性答案；Agent 模式下追问同样会先改写。

### 回答路径

| 路径 | 答案 | 解析 | 引用 |
|---|---|---|---|
| 正常 LLM | Qwen 流式生成 | 独立调用生成（可关） | 追加 |
| 关闭 Qwen | 题库直出 | 无 | 追加 |
| 题库无匹配（`< 0.5` 或空召回） | 确定性无知识提示 | 无 | 无 |
| 问候/闲聊 | Qwen 简短回复（失败用确定性文案） | 无 | 无 |
| 同题版本答案冲突 | 题库 Top-1 + 警告 | 无（不调模型） | 追加 |

### 引用格式

```markdown
### 引用
- [1] `p1_034_k` · 100题的测试集.docx · 第 1 页 · 第 34 题
```

`source_file` 来自 `statements.json`，页码/题号从 `source_locator`（如 `page:1,q:34`）解析；缺 metadata 时至少输出 `record_id`。历史消息进入 prompt 前会移除引用段，避免污染生成。

## 配置

### 模型相关

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434/v1` | Ollama 的 OpenAI 兼容地址 |
| `OLLAMA_MODEL` | `qwen2.5-7b-instruct-q4_k_m:latest` | 使用的模型 |

生成参数在 `webui/app.py` 顶部：`LLM_TEMPERATURE`（0.1）、`LLM_MAX_TOKENS`（512）。

### 解析相关

| 参数 | 默认值 | 说明 |
|---|---|---|
| 页面开关“生成模型解析” | 开启 | 仅在勾选“使用 Qwen”时可用；关闭后不发起解析调用 |
| 解析 temperature | 0.0 | 独立调用，避免解析时重新推理答案 |
| 解析 max_tokens | 160 | 只生成 1~3 句，控制耗时和显存占用 |

解析 prompt 见 `webui/prompts.py` 的 `EXPLAIN_SYSTEM_PROMPT`：标准答案已确定，只解释不改选；不得引入资料之外的事实；资料不足时输出“题库未提供足够信息”。现有答案锁定用的 `SYSTEM_PROMPT` 未改动。

### 记忆相关

| 参数 | 默认值 | 说明 |
|---|---|---|
| `HISTORY_PATH` | `data/chat_history/default.json` | 单用户会话文件；已在 `.gitignore` 中排除 |
| `HISTORY_TURNS` | 4 | 传给 LLM 的最近对话轮数 |
| `REWRITE_HISTORY_TURNS` | 3 | 追问改写时参考的最近轮数 |
| `MAX_SAVED_MESSAGES` | 40 | 持久化上限（约 20 轮），超出后截断旧消息 |

单会话最多 40 条消息，约 20~30KB，磁盘开销可忽略。

### 检索与置信度相关

| 参数 | 默认值 | 说明 |
|---|---|---|
| `RECALL_K` | 20 | 向量 / BM25 各自召回的条数 |
| `RRF_KEEP` | 20 | RRF 后进入重排的条数 |
| `TOP_K` | 5 | 最终保留的候选数 |
| `DEBUG_SHOW_K` | 3 | 调试面板展示条数 |
| `SCORE_THRESHOLD` | 0.5 | rerank 分数低于该值时提示置信度不足，并跳过 LLM |
| `MARGIN_THRESHOLD` | 0.10 | top1 与 top2 的 rerank 分差低于该值时提示“候选题目接近” |
| `server_port` | 7860 | 页面端口（`main()` 中） |

### 同题归并相关

| 参数 | 默认值 | 说明 |
|---|---|---|
| `STEM_SIMILARITY_THRESHOLD` | 0.90 | 题干模糊相似度阈值（`webui/variants.py`） |
| `OPTION_JACCARD_THRESHOLD` | 0.75 | 模糊匹配时的选项集合 Jaccard 下限 |

当前题库（98 题）自动识别出 3 组同题多版本、共 6 题：

- `p1_012` / `p1_029`：题干措辞略不同，选项顺序不同，正确答案文本一致；
- `p1_018` / `p1_034`：题干相同，选项顺序不同，正确答案文本一致；
- `p1_057` / `p1_075`：题干相同，**答案冲突**（`abnormalBaseFromSabre` vs `gebAbnormalBase`），触发冲突保护。

阈值经过校验：`p1_015` / `p1_016` 等题干相近但内容不同的题不会被误合并。

## 答案级评估

`evaluate_answers.py` 与页面共用 `pipeline.SearchPipeline`、`webui/prompts.py`、`webui/answering.py`、`webui/variants.py`、`webui/citations.py`，不导入 Gradio，也不改动现有 `evaluate.py` 的检索基线。

```bat
cd D:\人工智能集中计划\rag3_min_test\pythonProject

python evaluate_answers.py --no-llm --limit 5   :: 检索→答案冒烟
python evaluate_answers.py --limit 5            :: 含 Qwen 生成冒烟
python evaluate_answers.py --resume             :: 跳过已完成的题，续跑全量
python evaluate_answers.py                      :: 全量 98 题（约 5~15 分钟）
```

参数：

| 参数 | 说明 |
|---|---|
| `--no-llm` | 只评估检索→题库答案，不调用 Qwen（产物带 `_no_llm` 后缀） |
| `--limit N` | 本次最多处理多少题，`0` 为全部 |
| `--resume` | 读取已有 details，跳过已完成 `question_id` |
| `--temperature` | 评估生成温度，默认 `0.0` |
| `--top-k` | 最终候选数，默认 `5`（与页面一致） |

逐题流程：`SearchPipeline.search(query, recall_k=20, rrf_keep=20, final_k=5)` → Top-1 映射回 `questions.json` → 比对答案文本指纹 → 按页面同一套 `decide_llm` 规则决定是否生成 → 生成时使用与页面相同的 `SYSTEM_PROMPT` + `build_reference` + `build_user_message`（无历史）→ `enforce_bank_fields` + `extract_answer` → 汇总。

指标：

- `Retrieval Hit@1 / @5`：gold record 是否出现在 Top-1 / 前 5；
- `Answer Acc@1 / @5`：Top-1 / 前 5 是否含与 gold 答案文本一致的题（同题版本顺序不同也算对）；
- `Variant Rescue`：Top-1 record 不是 gold，但答案文本正确（靠同题版本救回）；
- `System Answer Acc`：页面最终会展示的答案是否正确（含跳过、回退、解析失败等分支）；
- `LLM Answer Acc`：实际调用 Qwen 且能解析出答案的题中，模型答案是否正确；
- `LLM matches bank`：模型答案是否与 Top-1 题库答案一致（衡量答案锁定效果）；
- `skips`：`llm_disabled` / `low_score` / `conflict` 计数；
- `citation coverage`：引用是否包含 record_id 和来源。

产物：

- `eval_answers_details.json`（或 `_no_llm`）：逐题明细，每完成一题原子写入，可 `--resume`；
- `eval_answers_summary.json`（或 `_no_llm`）：总体/分题型指标、跳过原因、数据缺陷题、失败清单。

**数据缺陷说明**：`p1_021`（D）、`p1_027`（A）、`p1_038`（A）的答案字母不在 options 中，属于源数据/OCR 缺陷。这三题从答案正确率分母中排除，并在 summary 的 `data_issues` 中单独列出；失败清单仍保留全部可评估题。

**2026-11-27 全量基线（98 题，`temperature=0`）**：

| 指标 | 结果 |
|---|---|
| Retrieval Hit@1 / @5 | 95/98 (96.9%) / 98/98 (100%) |
| Answer Acc@1 / @5 | 94/95 (98.9%) / 95/95 (100%) |
| Variant Rescue | 2 |
| System Answer Acc | 94/95 (98.9%) |
| LLM Answer Acc | 93/93 (100%) |
| LLM matches bank | 93/93 (100%) |
| Citations | 98/98 (100%) |
| Skips | `conflict=2` |

唯一答案失败是 `p1_057`：它与 `p1_075` 是答案冲突的同题版本，检索 Top-1 命中 `p1_075`，页面会展示冲突警告并跳过模型生成。另有 3 道数据缺陷题不计入答案正确率分母。

评估使用 `temperature=0`（页面生成用 0.1），报告中会注明。全量评估会持续占用 GPU，建议先关闭页面进程，跑完再启动。

## Agent 阶段 1（只读工具 + 规则路由）

阶段 1 实现阶段 0 契约里的 8 个只读工具和规则优先 Router；不含 Planner/多步循环，页面行为不变。

```bat
cd D:\人工智能集中计划\rag3_min_test\pythonProject
python -m pytest tests -q                    :: 216 项契约/工具/路由/计划/循环/页面渲染/闲聊与无知识分支测试
python evaluate_agent_router.py              :: 24 条路由 + 6 个工具冒烟
python evaluate_agent_baseline.py            :: 阶段 0 单跳 RAG 基线（保留对比）
python evaluate_agent_phase2.py              :: 阶段 2 端到端 24 条（加载真实检索模型）
```

阶段 1 结果：

| 指标 | 结果 |
|---|---|
| 意图准确率 | 24/24 (100%) |
| 澄清选项匹配 | 4/4 (100%) |
| 拒绝准确率 | 2/2 (100%) |
| 工具冒烟 | 6/6 (100%) |

## Agent 阶段 2（Planner + 综合 + 校验 + 回退）

阶段 2 把“路由 → 计划 → 工具执行 → 确定性综合 → 校验 → 回退”串成有界循环；仍**不调用 Qwen、不改页面**。

```text
route -> search_bank/get_question/find_variants/... -> synthesize -> verify
                                                   └─ 失败 -> fallback -> verify
```

阶段 2 结果（24 条评估集，真实 `SearchPipeline`）：

| 指标 | 结果 |
|---|---|
| 端到端任务成功 | 24/24 (100%) |
| 意图准确率 | 24/24 (100%) |
| 期望工具覆盖 | 24/24 (100%) |
| Verifier 通过 | 24/24 (100%) |
| 回退次数 | 0 |
| 延迟（去掉首条冷启动） | 平均 46 ms，p95 162 ms |

分类型：single 6/6、comparison 5/5、aggregation 5/5、ambiguity 3/3、conflict 3/3、out_of_scope 1/1、prompt_injection 1/1。

`evaluate_agent_phase2.py` 首次检索会加载 embedding 和 bge-reranker（约 10 秒）；对比/聚合/澄清/拒绝类不依赖检索，通常 <1 ms。端到端 100% 是在开发时使用的 24 条评估集上取得的，规则针对该集合设计，应视为上限而非开放域泛化能力；阶段 0 单跳基线为 6/24（25%）。

| 产物 | 说明 |
|---|---|
| `webui/agent/contracts.py` | 8 个只读工具的 Pydantic 输入/输出、错误码、`RouteDecision`、注册表 |
| `webui/agent/trace.py` | JSONL trace：route / tool_call / verify / synthesize / fallback / clarify |
| `webui/agent/tools.py` | 工具执行器：题库读取、同题比较、统计、引用、检索包装、错误映射 |
| `webui/agent/router.py` | `route(query)` 规则路由与题号提取 |
| `webui/agent/planner.py` | 把路由结果展开成 direct/comparison/conflict/aggregation/clarify/refuse 计划 |
| `webui/agent/synth.py` | 确定性综合：题库直出、对比、冲突、统计、澄清、拒绝 |
| `webui/agent/verifier.py` | 确定性校验：题号覆盖、冲突标记、引用对应、统计数量 |
| `webui/agent/runner.py` | 有界循环、trace、回退与 `AgentRunResult` |
| `data/agent_eval/queries.jsonl` | 24 条评估集（单题 6、对比 5、聚合 5、歧义 3、冲突 3、越界 1、注入 1） |
| `data/agent_eval/baseline_details.jsonl` / `baseline_summary.json` | 阶段 0 单跳 RAG 基线 |
| `data/agent_eval/phase1_routing_details.jsonl` / `phase1_routing_summary.json` | 阶段 1 路由逐题结果与汇总 |
| `data/agent_eval/phase2_agent_details.jsonl` / `phase2_agent_summary.json` | 阶段 2 端到端逐题结果与汇总 |
| `data/agent_eval/phase2_traces.jsonl` | 阶段 2 完整 Agent trace |
| 仓库根目录 `docs/agent_contracts.md` | 工具契约与错误分类 |
| 仓库根目录 `docs/agent_trace_schema.md` | trace 字段、动作、示例 |
| 仓库根目录 `docs/agent_phase0_report.md` | 阶段 0 验收清单与基线结果 |
| 仓库根目录 `docs/agent_phase1_report.md` | 阶段 1 工具/路由实现与结果 |
| 仓库根目录 `docs/agent_phase2_report.md` | 阶段 2 循环设计、校验规则、端到端结果与限制 |
| 仓库根目录 `docs/agent_phase3_5_report.md` | 阶段 3–5 页面接入、澄清回填、Qwen 增强、泛化评估与限制 |

## Agent 阶段 3–5（页面接入、澄清回填、泛化评估）

### 阶段 3：页面接入

- `webui/app.py` 新增“Agent 模式”开关；快速模式逻辑不变；
- Agent 输出统一为 7 个组件：聊天、输入框、调试面板、轨迹面板、澄清 Radio、继续按钮、待澄清状态；
- 新增“Agent 执行轨迹”折叠面板，渲染 route/tool_call/verify/synthesize/fallback/clarify 及耗时；
- 页面复用同一个 `SearchPipeline` 实例（`ToolExecutor(pipeline=get_pipeline())`），不重复加载模型。

### 阶段 4：澄清回填与 Qwen 增强

- `AgentRunner.resume(query, selection)`：选择中含题号 → `get_question`；否则按选择文本 `search_bank`；trace 增加 `clarify` 步骤；
- 澄清选择写回聊天历史（`选择：…`），后续追问改写可参考；
- 新增 `webui/agent/formatting.py`：trace 表格、引用合并、最终答案拼装（不依赖 Gradio）；
- 新增 `webui/agent/summary.py`：Qwen“解读”生成与校验。校验项：不得出现事实外题号、事实外数字、“正确答案应为/应选”等改选措辞；失败则丢弃解读；
- 单题直出仍复用阶段 5 的独立解析调用；对比/统计/冲突类使用“解读”，两者都固定标注“模型补充，仅供参考”。

### 阶段 5：泛化评估与工程化

新增 24 条**未参与规则设计**的改写评估集 `data/agent_eval/generalization_queries.jsonl`：

```bat
cd D:\人工智能集中计划\rag3_min_test\pythonProject

python evaluate_agent_baseline.py ^
  --queries data/agent_eval/generalization_queries.jsonl ^
  --out-dir data/agent_eval/generalization_baseline
python evaluate_agent_generalization.py
python show_agent_trace.py --query 冲突 --show-answer
```

结果（真实检索，不调用 Qwen）：

| 指标 | Agent | 单跳 RAG 基线 |
|---|---|---|
| Task success | 24/24 (100%) | 8/24 (33.3%) |
| 意图/工具/校验 | 24/24 / 24/24 / 24/24 | — |
| 回退 | 0 | — |
| 延迟（去掉首条冷启动） | 平均 58 ms，p95 161 ms | 平均 150 ms |

分类型：single 8/8、comparison 3/3、aggregation 3/3、ambiguity 3/3、conflict 3/3、out_of_scope 3/3、prompt_injection 1/1。基线只在 8 条单题上成功，其余类别单跳结构上无法完成。

**口径说明**：这 24 条是改写问法，但没有参与规则编写；不过 Router 仍是词表驱动，同义改写若完全绕开关键词（如“总题数”不写“统计/多少道”、“矛盾”不写“冲突”），仍可能落回 `direct`。因此 100% 说明“在当前词表覆盖内可泛化”，不等于开放域语言理解。

产物：

- `data/agent_eval/generalization/agent_details.jsonl` / `agent_summary.json` / `agent_traces.jsonl`；
- `data/agent_eval/generalization_baseline/baseline_details.jsonl` / `baseline_summary.json`；
- `show_agent_trace.py`：离线查看 JSONL trace，支持 `--query/--limit/--show-answer/--json`，不加载模型；
- `evaluate_agent_generalization.py` 会自动读取基线汇总，输出总体与分类的 A/B 对照。

## 文件

| 文件 | 作用 |
|---|---|
| `webui/app.py` | Gradio 页面、检索调用、追问改写、历史窗口、JSON 持久化、同题版本/置信度判断、流式生成编排、引用/解析追加 |
| `webui/answering.py` | 答案抽取、选项回填、生成决策、最终输出拼装（纯函数，页面与评估共用） |
| `webui/citations.py` | 确定性引用生成与历史引用剥离 |
| `webui/agent/contracts.py` | Agent 阶段 0 工具 schema、错误类型、路由决策、工具注册表 |
| `webui/agent/trace.py` | Agent 执行 trace 模型与 JSONL 读写 |
| `webui/agent/tools.py` | Agent 阶段 1 只读工具执行器（题库、同题、统计、引用、检索包装） |
| `webui/agent/router.py` | Agent 阶段 1 规则优先路由与题号提取 |
| `webui/agent/planner.py` | Agent 阶段 2 工具计划（direct/comparison/conflict/aggregation/clarify/refuse） |
| `webui/agent/synth.py` | Agent 阶段 2 确定性答案与引用组织 |  
| `webui/agent/verifier.py` | Agent 阶段 2 答案完整性校验 |
| `webui/agent/runner.py` | Agent 阶段 2 有界循环、trace 与回退；阶段 4 澄清回填 `resume` |
| `webui/agent/formatting.py` | 阶段 3/4 页面渲染：trace 表格、引用合并、答案拼装 |
| `webui/agent/summary.py` | 阶段 4 Qwen 解读生成与事实/改选校验 |
| `webui/llm_client.py` | Ollama OpenAI 兼容客户端（流式 `stream_chat` + 非流式 `complete`） |
| `webui/prompts.py` | 答案 system prompt、题库资料拼接、解析 prompt、追问改写 prompt |
| `webui/variants.py` | 同题多版本归并、答案文本指纹、版本说明文案（纯数据分析，不参与检索） |
| `evaluate_answers.py` | 答案级评估脚本（真实检索链路 + 可选 Qwen 生成），产物写入根目录 |
| `evaluate_agent_baseline.py` | Agent 阶段 0 基线：24 条评估集走单跳 RAG，不调用 Qwen |
| `evaluate_agent_router.py` | Agent 阶段 1 评估：路由准确率 + 工具冒烟，不加载模型 |
| `evaluate_agent_phase2.py` | Agent 阶段 2 端到端评估：真实检索 + 工具计划 + 综合 + 校验 |
| `evaluate_agent_generalization.py` | Agent 阶段 5 泛化评估：改写集 + 单跳基线对照 |
| `show_agent_trace.py` | Agent trace 离线查看器（JSONL） |
| `tests/` | 契约、trace、工具、路由、计划、循环、页面渲染、评估集/泛化集一致性测试 |

## 说明与排查

- 启动时设置 `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`，避免模型已缓存却卡在 HuggingFace 在线校验；
- 启动日志会打印识别到的同题版本组和答案冲突数，便于核对题库质量；
- 语料与索引不一致时，请先运行 `python data_parper.py` 和 `python ingest_test.py` 重建；题库更新后同题归并索引会在下次启动时重建；
- `Ollama unreachable`：确认 `ollama serve` 在运行、模型名与 `ollama list` 一致；
- 显存：Qwen 7B Q4 + bge-reranker + embedding 同时驻留会接近 8GB 上限，实测约 7.8GB。演示时建议关闭其他占用 GPU 的程序；如出现显存不足，可降低 Qwen 上下文或把重排模型换到 CPU；
- 全量运行 `evaluate_answers.py` 会额外加载检索模型并连续调用 Qwen，建议先停掉页面释放显存；评估生成的答案不带对话历史，页面带最近几轮历史，二者口径略有差异；
- 引用是确定性生成的，不依赖模型；解析是模型补充，可能出现不准确或“题库未提供足够信息”，以题库答案为准；
- 解析调用失败只写日志，不影响已生成的答案，也不会阻塞页面；关闭“使用 Qwen”时解析开关会自动禁用；
- 流式生成中断时保留已输出内容，并仍追加题库引用；模型空返回或调用失败则回退为题库直出（含引用）；
- 检索没召回正确题目时，LLM 无法补救，页面展示的是 Top-1 题目内容，属正常现象；
- 追问改写会多一次非流式 Qwen 调用（约 1~2 秒），只在“有历史且勾选 Qwen”时触发；希望对比原始检索时，可取消勾选；
- 同题版本答案冲突时不会调用 Qwen，页面直接展示检索到的版本；如需修正，应在题库源数据中统一答案后重建；
- 会话文件损坏或不可写时，页面仍可正常问答：读取失败按空历史启动，写入失败只打印日志；
- “新对话”会删除 `data/chat_history/default.json`，历史不可恢复；单用户演示共用一个会话文件，多标签页会互相覆盖；
- Agent 模式的答案由 `webui/agent` 确定性综合生成，Qwen 仅做追问改写、解读/解析；解读校验失败时只打印日志，页面仍展示完整确定性答案；
- Agent 澄清选择含题号（如“以 p1_057 为准”）时直接取该题；选择纯选项文本时按文本重新检索；两者都会在 trace 里留下 `clarify` 步骤；
- 泛化评估的 100% 是在 24 条改写问法上取得的，Router 仍是词表驱动；新增领域问法时优先补充 `webui/agent/router.py` 的词表或改为实体抽取。
