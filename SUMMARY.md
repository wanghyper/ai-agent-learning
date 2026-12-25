# 30 天总结

## 交付概览

| 周 | 交付物 | 核心能力 |
|---|---|---|
| 1 | P1 CLI Agent | 手写 ReAct 循环 / tool calling / 结构化输出 / 上下文压缩 |
| 2 | P2 文档 RAG | 结构感知切分 / 混合检索 RRF / 接地引用 / 增量索引 |
| 3 | P3 审批流 Agent | 自建 MCP server / LangGraph 编排 / interrupt 人工审批 / 跨进程恢复 |
| 4 | P4 工程化 | 评估框架 / tracing / 成本分析 / FastAPI / SSE / 健壮性 / 分层回归 |

代码量：27 个每日实验 + 4 个交付物 + 6 个可复用模块（向量库、检索、评估、tracing、重试、MCP server）。

## 关键实验结论

| 实验 | 结论 |
|---|---|
| D8 语义 vs 关键词 | 语义检索胜口语问句，关键词胜错误码精确匹配 → 混合检索的动机 |
| D11 混合检索 | 纯向量漏召回 ERR-4032，BM25+RRF 修复；rerank 修正排序 |
| D12→D14 评估闭环 | 评估定位真实幻觉（忠实度 6/7），结构感知切分修复后 7/7 |
| D22 框架化对照 | 切分修复后 hybrid 已满分，rerank 无增益 → 不为无效精排买单 |
| D24 成本分析 | 生成占总延迟 ~90%；输出 token 单价更高，控制回答长度是省钱第一招 |
| D29 分层回归 | 离线 9 项 + 集成 5 项全过；评估层按需触发 |

## 方法论沉淀

1. **评估驱动**：黄金集人来定，指标涨才合入；要点覆盖与忠实度分开测；裁判要人工抽检。
2. **接地生成**：只依据检索资料、编号引用、资料没有就明说——幻觉防线靠 prompt 纪律 + 切分质量双保险。
3. **危险操作审批**：名单路由 + interrupt 暂停 + 检查点落盘；拒绝也要回填配对 ToolMessage；危险操作不盲目重试。
4. **先埋点后优化**：span 树 + token 账本 + 评估报告联动，质量-成本一起做决策。
5. **分层回归**：离线秒级必跑，集成动服务时跑，评估改检索/prompt 时跑。

## 踩坑清单（复用价值最高）

- langchain 消息与 OpenAI SDK 对象互不兼容：进 SDK 前 `convert_to_openai_messages`，进 `add_messages` 前转 dict。
- mcp 2.x：`FastMCP` 更名 `MCPServer`，字段全 snake_case（`input_schema`/`server_info`）。
- Starlette 同步生成器逐次进不同线程上下文：ContextVar token 跨上下文 reset 抛错 → SSE 用 async 生成器。
- 评估标注口径必须与被评系统对齐（doc_id 文件名 vs stem），否则指标假阴。
- 固定切分会把相邻主题切进同一 chunk 造成张冠李戴；短语料评估要细切分才有区分度。
- 工具描述会引导模型行为："应先人工审批"让模型自行文字确认，改为"审批由系统拦截"后直接调工具。

## 后续方向

- 检索：生产级 cross-encoder rerank 模型替换 LLM 精排；更大语料验证切分策略。
- 可观测：JSONL 升级 OpenTelemetry，接入 LangSmith 类平台。
- 编排：多 Agent 协作（supervisor 模式）、审批流接真实工单系统。
- 部署：容器化 + 鉴权 + 限流，SSE 服务上线。