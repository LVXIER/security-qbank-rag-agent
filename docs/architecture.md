# 企业安全题库 RAG 问答系统：整体架构

> 用途：项目文档 + 面试讲解速记。
>
> 定位：本地部署的企业安全题库 RAG 问答系统。离线把 docx 题库结构化并建索引；在线用“向量 + BM25 + RRF + CrossEncoder 精排”检索；答案由题库确定性组织，Qwen 只做追问改写、结果解读和闲聊；题库没有的内容直接拒答。

## 1. 一句话架构

```text
离线：docx → 结构化题目/陈述 → Chroma 向量索引 + BM25 索引
在线：问题 → 混合召回 → RRF → 精排 → Top-1 → 题库答案锁定 → Qwen 组织/解读
      → 字段回填 → 答案校验 → 确定性引用 → 历史持久化
```

核心原则：

- **事实由题库决定，模型只负责表达**；
- **检索负责选题，LLM 不选题、不改答案**；
- **题库没有就拒答，不猜、不编**；
- **所有路径可追溯：引用、trace、评估产物**。

---

## 2. 整体架构图

```text
┌──────────────────────────── Gradio 页面（webui/app.py） ────────────────────────────┐
│                                                                                     │
│  快速模式                                          Agent 模式                         │
│  追问改写 → SearchPipeline                         route → plan → tools → synth       │
│                                                    → verify → fallback → trace      │
└───────────────┬──────────────────────────────────────────────┬──────────────────────┘
                │                                              │
        ┌───────▼─────────┐                          ┌─────────▼──────────┐
        │ 检索层           │                          │ Agent 层            │
        │ Vector + BM25    │◄──── SearchPipeline ─────│ ToolExecutor        │
        │ RRF → Reranker   │       （共用同一管线）      │ 8 个只读工具        │
        └───────┬─────────┘                          └─────────┬──────────┘
                │                                              │
        ┌───────▼─────────┐                          ┌─────────▼──────────┐
        │ 生成层           │                          │ 确定性综合/校验      │
        │ Prompt + Qwen    │                          │ Synth + Verifier    │
        │ 字段回填/校验/引用│                          │ Trace / Format / 澄清│
        └───────┬─────────┘                          └─────────┬──────────┘
                └──────────────────┬───────────────────────────┘
                                   ▼
                     会话历史 JSON / 调试面板 / 评估产物
```

离线部分：

```text
docx
  → data_parper.py
  → data/output/questions.json   （结构化题目：题干、选项、答案、题型、来源）
  → data/output/statements.json  （检索陈述：题干 + 正确答案 + 来源元数据）
  → ingest_test.py
      ├→ chroma_db/              （向量索引）
      └→ bm25_index.pkl          （BM25 索引）
```

---

## 3. 分层模块地图

| 层 | 文件 | 职责 |
|---|---|---|
| 数据入库 | `data_parper.py` | 解析 docx、切题、生成 `questions.json` / `statements.json` |
| 数据入库 | `ingest_test.py` | 校验陈述、向量化写入 Chroma、构建 BM25 |
| 检索层 | `rrf.py` | 向量召回、BM25 召回、RRF 融合、去重 |
| 检索层 | `reranker.py` | `bge-reranker-v2-m3` CrossEncoder 精排 |
| 检索层 | `pipeline.py` | 编排召回 → RRF → 精排，对外只暴露 `search()` |
| 生成层 | `webui/llm_client.py` | Ollama OpenAI 兼容客户端，流式生成、ping |
| 生成层 | `webui/prompts.py` | 答案锁定 prompt、解析 prompt、改写 prompt、闲聊 prompt |
| 生成层 | `webui/answering.py` | 纯函数：答案解析、字段回填、答案校验、是否调用 LLM |
| 生成层 | `webui/citations.py` | 确定性引用生成、历史引用清理 |
| 业务层 | `webui/variants.py` | 同题多版本归并、答案文本指纹、一致性判断 |
| Agent 层 | `webui/agent/router.py` | 规则路由：direct / research / clarify / refuse；问候识别 |
| Agent 层 | `webui/agent/planner.py` | 把意图展开成 1～5 步工具计划 |
| Agent 层 | `webui/agent/tools.py` | 8 个只读工具执行器、参数校验、错误映射 |
| Agent 层 | `webui/agent/contracts.py` | Pydantic v2 契约、工具 schema、trace schema |
| Agent 层 | `webui/agent/runner.py` | 有界循环、动态补工具、综合、校验、回退 |
| Agent 层 | `webui/agent/synth.py` | 确定性答案组织 |
| Agent 层 | `webui/agent/verifier.py` | 答案、题号、引用、冲突校验 |
| Agent 层 | `webui/agent/trace.py` | 路由、工具、校验、综合、回退全链路 trace |
| Agent 层 | `webui/agent/formatting.py` | Agent 结果、引用、trace 渲染 |
| Agent 层 | `webui/agent/summary.py` | Qwen 解读生成 + 解读校验 |
| 界面层 | `webui/app.py` | Gradio 页面、两种模式、历史持久化、调试面板、闲聊/拒答分支 |
| 评估层 | `evaluate*.py` | 检索评估、答案级评估、路由评估、Agent 设计与泛化评估 |
| 测试层 | `tests/` | 216 项契约/工具/路由/计划/循环/页面/泛化测试 |

依赖方向：

```text
app → pipeline / agent
agent → tools → pipeline
agent 核心不依赖 Gradio
检索层不知道 Agent 和 UI 的存在
```

可测试性设计：

- 检索管线、Qwen 客户端、题库数据均可注入假实现；
- 大部分测试不需要加载 embedding / reranker；
- Agent 工具可用假 pipeline 做端到端测试。

---

## 4. 数据模型

系统有两份核心数据。

### 4.1 `questions.json`：面向精确回答

```json
{
  "question_id": "p1_076",
  "query": "新增监控模板时不支持哪些协议？",
  "options": {"A": "FTP", "B": "TFTP"},
  "answer": "BC",
  "question_type": "multiple",
  "source_locator": "page:1,q:76"
}
```

用途：

- 取整题；
- 展示选项；
- 校验答案；
- 同题版本比较。

### 4.2 `statements.json`：面向检索

```json
{
  "record_id": "p1_076_k",
  "content": "多选题「新增监控模板时不支持哪些协议？」正确答案是：B.TFTP；C....",
  "source_file": "100题的测试集.docx",
  "source_locator": "page:1,q:76"
}
```

用途：

- 向量检索的文档单元；
- BM25 的文档单元；
- 引用来源。

### 4.3 对应关系

```text
p1_076  ↔  p1_076_k
qid        record_id = qid + "_k"
```

为什么分两份：

- 检索需要自然语言陈述；
- 回答和校验需要结构化字段；
- 两份分开后，检索索引可以重建而不影响答案结构。

> 已知 trade-off：当前 statement 只有“题干 + 正确答案”，没有写入干扰项。这会让“关于终端设备 / 终端管理 / 带内管理，哪个说法错误”这类题干相似、只有选项不同的题在向量空间里很接近。这是当前检索的已知盲区，也是后续索引 A/B 的方向。

---

## 5. 三条主要链路

### 5.1 离线入库

```text
docx
 → 按分页符和空行切块
 → 用“(N分)”和选项/答案锚点识别题目
 → 生成 questions.json（98 题）
 → 生成 statements.json（98 条，1:1 对应）
 → 校验：必填字段、最小长度、record_id 去重
 → SentenceTransformer 编码 → Chroma
 → jieba 分词 → BM25Okapi → bm25_index.pkl
```

特点：

- 离线执行，不进入在线请求；
- 索引只需构建一次；
- 重建索引不涉及在线服务代码；
- 题目和陈述 1:1，引用可以直接从 `record_id` 回溯到页码/题号。

### 5.2 快速模式（单跳 RAG）

```text
用户输入
 → 空输入检查
 → 问候/闲聊？ → Qwen 简短回复（失败用确定性文案）
 → 有历史且开启 Qwen → 追问改写
 → SearchPipeline.search()
     ├ 向量召回 20 条
     ├ BM25 召回 20 条
     ├ RRF 融合保留 20 条
     └ bge-reranker 精排取 Top-5
 → 空召回 / Top-1 < 0.5 → 确定性拒答
 → 同题版本归并 + 答案冲突检测 + top1/top2 margin
 → 冲突或低置信 → 跳过 LLM，题库直出
 → 否则把 Top-1 题目拼成答案锁定 prompt，Qwen 流式生成
 → 生成后处理：
     题干/选项回填题库原文
     答案字母校验
     确定性追加引用
     可选生成“模型解析（仅供参考）”
 → 保存历史 → 更新调试面板
```

关键点：

- 只把 **Top-1 一道题**给 LLM；
- Top-2 不是给模型看的，而是用来算 margin、判断候选是否接近；
- 低分/空召回不猜；
- 同题冲突不让模型做选择；
- 引用不经过模型。

### 5.3 Agent 模式

```text
用户输入
 → 问候/闲聊？ → Qwen / 确定性回复，不检索
 → route()
     ├ 空问题 / 提示词注入 / 超范围 → refuse
     ├ 多题号取舍 / 歧义 → clarify
     ├ 多题号 / 对比 / 统计 → research
     └ 其他 → direct
 → build_plan()
     ├ direct        → search_bank
     ├ comparison    → find_variants + get_question × N + compare_answers
     ├ aggregation   → bank_stats / list_variant_groups
     ├ conflict      → find_variants / compare_answers
     ├ conflict_list → list_variant_groups(only_conflicts=True)
     ├ clarify       → search_bank / find_variants + ask_user
     └ refuse        → 无工具
 → ToolExecutor 执行（最多 8 步）
     ├ 参数 Pydantic 校验
     ├ 只读工具
     ├ 错误统一映射
     └ trace 记录
 → 动态补 get_question（Top-1 题号）
 → 如果 search_bank 返回 EMPTY_RESULT → plan_kind = not_found，确定性拒答
 → synth 确定性综合
 → verify 校验题号、答案、引用、冲突
 → 校验失败且允许回退 → 一次有界回退
 → 格式化答案 + trace + 澄清选项
 → Qwen 可选生成解读/解析，解读再校验
```

Agent 的 4 类意图：

| 意图 | 含义 | 典型问题 |
|---|---|---|
| `direct` | 单题检索 | “POP3 默认端口是多少？” |
| `research` | 多步/对比/统计 | “类型1相关有几道？” |
| `clarify` | 歧义，需要用户选择 | “绑定怎么配置？” |
| `refuse` | 超范围/注入/空问题 | “明天天气怎么样？” |

Agent 计划类型：

```text
direct / comparison / conflict / conflict_list
aggregation_stats / aggregation_variants
clarify / refuse / not_found / chitchat
```

其中 `not_found` 和 `chitchat` 是运行时分支，不写入设计评估集。

---

## 6. 8 个只读工具

| 工具 | 作用 |
|---|---|
| `search_bank` | 混合检索题库，过滤低分候选 |
| `get_question` | 按题号取整题 |
| `find_variants` | 查某题的同题版本组 |
| `compare_answers` | 比较 2～5 道题的答案指纹 |
| `get_citation` | 按 record_id 生成引用 |
| `bank_stats` | 按关键词/题型统计 |
| `list_variant_groups` | 全库同题版本盘点 |
| `ask_user` | 歧义澄清，不替用户决定 |

安全设计：

- 全部只读，没有写库/删库/执行命令工具；
- Pydantic v2 契约，`extra="forbid"`；
- 错误统一为 `INVALID_ARGUMENT / NOT_FOUND / EMPTY_RESULT / UPSTREAM_ERROR / TIMEOUT`；
- `EMPTY_RESULT` 不可重试，直接触发无知识拒答；
- 所有调用写入 trace。

---

## 7. 关键设计决策

### 7.1 确定性优先，LLM 最后

- 检索、选路、取题、统计、校验、引用都是确定性代码；
- Qwen 只做：
  - 追问改写；
  - 结果解读/解析；
  - 问候闲聊；
  - 答案格式化（快速模式）。
- 答案事实来自题库，不来自模型。

### 7.2 答案锁定 + 生成后校验

- prompt 注入标准答案，禁止改选；
- 生成后回填题库题干/选项；
- 解析答案字母，与题库比较；
- 不一致时告警；
- 同题冲突时直接跳过模型。

### 7.3 混合检索 + 精排

- 向量：语义召回；
- BM25：专有名词、型号、缩写精确匹配；
- RRF：只依赖排名，不用分数归一化；
- CrossEncoder：query-doc 联合编码，做最终精排。

### 7.4 Top-1 出答案，Top-K 做决策

- Top-1 是“一道题”，不是“一个选项”；
- 单选、多选、判断都走 Top-1 题目；
- Top-2 用于 margin；
- 同题组用于冲突检测；
- 低分/空召回用于拒答；
- 不把 Top-K 塞给 LLM，避免串题、混选项。

### 7.5 同题多版本处理

- 题干归一化 + 模糊相似度；
- 选项集合 Jaccard；
- 答案比较用“正确选项文本指纹”，不用字母；
- 多选答案按集合处理；
- 3 组同题，1 组答案冲突；
- 冲突时跳过 LLM，提示人工核对。

### 7.6 拒答优先于猜测

- Top-1 < 0.5 → 题库无此知识；
- 空召回 → 题库无此知识；
- 提示词注入/超范围 → 直接拒绝；
- 不展示低分 Top-1，不让模型续写。

### 7.7 Agent 有界、只读、可解释

- 最多 8 步；
- 工具只读；
- 计划确定性生成；
- 每步 trace；
- 澄清交还用户；
- 回退有界。

### 7.8 规则路由而不是 LLM function calling

原因：

- 题库意图类型有限；
- 规则可解释、零额外延迟、稳定；
- 错误容易定位；
- 避免模型选错工具。

代价：

- 词表泛化有限；
- 换领域要补规则；
- 这是已知瓶颈，后续可以加实体抽取或“低置信度 direct 交给 LLM 出计划，再由 Verifier 校验”。

---

## 8. 评估与测试架构

### 8.1 检索评估

`evaluate.py`：

- 98 题逐一走真实检索；
- 指标：Recall@5、MRR；
- 结果：RRF Recall@5 100%、MRR 0.985。

> 注意：这里的 query 是原题干，偏乐观，不能证明改写泛化。

### 8.2 答案级评估

`evaluate_answers.py`：

- 98 题走真实检索 + prompt + Qwen；
- 比较“正确选项文本指纹”；
- 指标：
  - Retrieval Hit@1 96.9%（95/98）
  - System Answer Acc 98.9%（94/95，剔除 3 道源数据缺陷）
  - Citation Coverage 100%
  - LLM Matches Bank 100%（93/93 可评估生成）

### 8.3 Agent 评估

- `evaluate_agent_router.py`：24 条设计集意图路由，24/24；
- `evaluate_agent_phase2.py`：24 条设计集端到端，24/24；
- `evaluate_agent_baseline.py` + `evaluate_agent_generalization.py`：
  - 24 条改写泛化集；
  - Agent 24/24 vs 单跳基线 8/24（+66.7pp）；
  - 意图、工具覆盖、校验全部 100%。

### 8.4 测试

- `pytest tests -q` → **216 passed**；
- 覆盖：
  - 工具契约；
  - 路由；
  - Planner；
  - Runner；
  - Synth/Verifier；
  - 页面格式化；
  - 闲聊/无知识分支；
  - 泛化集结构。

---

## 9. 失败处理与可观测性

| 失败场景 | 处理 |
|---|---|
| 检索异常 | 页面提示失败，不崩溃 |
| 空召回 | 确定性“题库无此知识” |
| Top-1 低分 | 确定性拒答 |
| 同题冲突 | 跳过 LLM，展示冲突提示 |
| LLM 不可用/超时 | 回退题库直出 |
| LLM 返回空 | 回退题库直出 |
| 模型改答案 | 答案校验 + 告警 |
| 工具参数错误 | `INVALID_ARGUMENT` |
| 题号不存在 | `NOT_FOUND` |
| 工具上游异常 | `UPSTREAM_ERROR`，可重试 |
| 用户歧义 | 澄清选项 + 回填继续 |

可观测性：

- trace 记录 `route / tool_call / verify / synthesize / fallback / clarify`；
- 每条 trace 有耗时、参数摘要、错误码；
- `show_agent_trace.py` 可读 JSONL trace；
- 调试面板展示 Top-3、分数、改写后问题、历史轮数。

---

## 10. 已知边界与扩展方向

面试时主动说边界：

1. **题库规模小**：98 题，指标不能直接外推到大规模；
2. **检索评估偏简单**：原题当 query，改写集只有 24 条；
3. **statement 只含题干+正确答案**：负向题、相似题干区分不足；
4. **路由是规则词表**：换领域要补规则；
5. **Agent 是有界单轮任务**：不是开放式多步规划；
6. **本地单用户演示**：没有做并发、限流、分布式部署。

扩展方向：

- 题库扩大：chunk + metadata + ES/OpenSearch + 分片；
- 检索升级：BGE-M3 / bge-large-zh；
- 索引 A/B：题干 + 选项 + 答案；
- 评估升级：独立标注集、低关键词重合改写、人工评估；
- Agent 升级：LLM 出计划 + 确定性校验；
- 工程化：缓存、队列、监控、权限、审计。

---

## 11. 面试速记

### 30 秒版

> 这是一个本地企业安全题库 RAG 系统。离线把 docx 转成结构化题目和检索陈述，建向量和 BM25 双索引；在线用混合召回 + RRF + bge-reranker 精排，Top-1 题目交给 Qwen 做答案锁定生成，生成后回填题库字段、校验答案、确定性追加引用。题库没有的直接拒答。另有一个只读 Agent 层，支持对比、统计、冲突盘点和歧义澄清，Qwen 只做改写和解读。98 题上答案准确率 98.9%，引用覆盖率 100%，Agent 改写泛化集 24/24。

### 2 分钟版

> 我把它分成五层：数据层、检索层、生成层、Agent 层、界面和评估层。
>
> 数据层把 docx 解析成 `questions.json` 和 `statements.json`，前者是结构化题目，后者是检索陈述，1:1 对应。
>
> 检索层是向量 + BM25 双路召回，RRF 融合，再用 CrossEncoder 精排。向量负责语义，BM25 负责专有名词，RRF 解决分数量纲问题，reranker 做最终排序。
>
> 生成层的核心原则是“答案由题库决定，模型只负责组织”。prompt 里锁定标准答案，生成后回填题干和选项，再校验答案字母，引用完全确定性生成。Top-1 分数低或空召回就直接拒答；同题版本答案冲突就跳过模型。
>
> Agent 层是规则路由 + Planner + 8 个只读工具 + 确定性综合/校验/回退。它处理单题、对比、统计、冲突、澄清五类任务，最多 8 步，全程 trace。Qwen 只做追问改写、解读和闲聊，不参与选题和答案事实。
>
> 评估上我做了检索、答案级和 Agent 三层，98 题系统答案准确率 98.9%，引用覆盖率 100%，泛化集 24/24 对比基线 8/24。测试 216 项。
>
> 最大的不足是题库小、评估集偏简单、路由是规则词表；下一步会补独立评估集、做索引内容 A/B，再考虑换检索专用 embedding。

---

## 12. 常见追问与简短答法

### Q1：为什么不用 LangChain / LlamaIndex？

> 这个项目的链路是固定的五段，自己写更容易控制 prompt、答案校验、引用和 trace。引入框架会增加抽象层，但对当前需求没有明显收益；我更需要的是可验证的行为，而不是更快的搭建速度。

### Q2：为什么规则路由，不用 LLM function calling？

> 题库意图类型有限，规则路由可解释、稳定、零额外延迟；LLM 只放在它擅长的改写和解读上。代价是词表泛化有限，这是已知瓶颈。后续可以让 LLM 出计划，但计划必须过确定性 Verifier。

### Q3：怎么防幻觉？

> 四层：prompt 锁定题库答案；生成后回填题库题干/选项；答案字母校验；题库无匹配直接拒答。Agent 模式下答案完全是确定性组织，LLM 连答案都不生成。

### Q4：为什么只给 LLM Top-1？

> Top-1 是“一道题”，不是“一个选项”。题库答案是原子的，给 Top-K 会让 7B 模型串题、混选项。Top-K 用来做 margin、同题冲突和拒答决策，不交给模型自由选择。

### Q5：怎么评估？

> 检索层看 Recall@5 / MRR；答案层看 Hit@1、答案准确率、引用覆盖率、LLM 是否遵守题库；Agent 层看任务成功率、意图准确率、工具覆盖、校验通过率和回退次数。泛化集用与设计集不重复的改写，并与单跳基线对比。

### Q6：如果题库扩到 10 万题怎么办？

> 入库改 chunk + metadata，检索换 HNSW / Elasticsearch，召回 Top-50 再精排；答案聚合和引用按 chunk 粒度处理；评估扩成独立标注集和线上反馈回流。当前 98 题规模刻意保持简单。

### Q7：这个项目最大的不足？

> 题库规模小、评估集自建、路由是规则词表、statement 没有包含干扰项、Agent 是单轮有界流程。这些我都写进了项目报告和 README，下一步优先补独立评估集和索引 A/B。
