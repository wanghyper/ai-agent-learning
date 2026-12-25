# AI Agent 30 天学习项目

主语言 TypeScript，模型服务走通义 DashScope（OpenAI 兼容协议）。

对外作品集介绍见 [PORTFOLIO.md](PORTFOLIO.md)，30 天复盘见 [SUMMARY.md](SUMMARY.md)。

## 运行

```bash
cp .env.example .env   # 填入 DASHSCOPE_API_KEY
npm run d01            # D1 流式多轮对话（TypeScript）
npm run d01:py         # D1 同上（Python 版，带学习注释）
npm run d02            # D2 tool calling 完整回路（Python，带协议日志）
npm run d03            # D3 ReAct Agent loop（Python，带 Step 级轨迹）
npm run d04            # D4 结构化输出 + 工具报错重试（Python，非交互 demo）
npm run d05            # D5 上下文工程：截断 vs 摘要压缩对照实验（Python）
npm run d08            # D8 embedding 与向量检索：语义 vs 关键词对照（Python）
npm run d09            # D9 完整 RAG 回路：切分/检索/接地生成/引用溯源（Python）
npm run d10            # D10 向量库：多文档/持久化/增量索引/元数据过滤（Python）
npm run d11            # D11 混合检索：BM25+向量 RRF 融合 / LLM rerank（Python）
npm run d12            # D12 RAG 评估：黄金集 / Hit@3 / MRR / LLM 裁判忠实度（Python）
npm run d14            # D14 切分修复闭环：结构感知 vs 固定切分对照评估（Python）
npm run d15            # D15 LangGraph 基础：State/reducer/条件边/循环（draft→critique→revise）
npm run d16            # D16 LangGraph 版 ReAct：agent/tools 节点 + 条件路由
npm run d17            # D17 人工审批流：interrupt 暂停 / Command(resume) 恢复
npm run d18            # D18 MCP client：stdio 握手 / list_tools / call_tool / 资源与提示词
npm run d19            # D19 MCP × LangGraph：MCP 工具桥接进 async 审批图
npm run d21            # D21 提交进程：退款申请暂停于 interrupt，检查点落盘后退出
npm run d21:resume -- y  # D21 审批进程：跨进程恢复（y 批准 / n 拒绝，--thread 换会话）
npm run d22            # D22 通用评估框架：P2 管线 hybrid vs +rerank 同卷考试
npm run d23            # D23 轻量 tracing：P2 链路 span 树 / token 用量 / 异常记录
npm run d24            # D24 trace 分析：延迟拆解 / token 成本 / 质量-成本对照（离线）
npm run d25            # D25 FastAPI 服务：POST /ask 问答（curl 示例见源码头部注释）
npm run d26            # D26 SSE 流式问答 + Web UI：浏览器打开 http://localhost:8001
npm run d27            # D27 健壮性：指数退避重试 / 超时 / pydantic 输出校验
npm run d29            # D29 回归（离线层，零 API）；d29:api 加集成层；d29:evals 再加黄金集
npm run p1             # P1 交付物：模块化 CLI Agent（D1-D5 能力集成）
npm run p2             # P2 交付物：文档 RAG 问答 CLI（D8-D12 能力集成，可传文档目录 / --rerank）
npm run p3             # P3 交付物：MCP 工具 + LangGraph 审批流 CLI（退款需 y/n 审批）
```

Python 环境初始化（仅首次）：

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 项目主线

- P1（第 1 周）：裸写 tool-calling CLI Agent，无框架
- P2（第 2 周）：文档 RAG 问答
- P3（第 3 周）：LangGraph 审批流 Agent + 自建 MCP server
- P4（第 4 周）：evals + tracing + 部署 + 作品集

## 进度

- [x] D1 LLM API 基础：messages 结构 / streaming / temperature / token 用量 → `src/d01-stream-chat.ts`、`src/d01_stream_chat.py`
- [x] D2 Tool calling 协议：function schema、tool result 回填 → `src/d02_tool_calling.py`
- [x] D3 ReAct 与 Agent loop：手写 while 循环（P1 核心）→ `src/d03_react_agent.py`
- [x] D4 Structured output + 工具报错重试 → `src/d04_structured_output.py`
- [x] D5 Context Engineering：历史截断/摘要 → `src/d05_context_engineering.py`
- [x] D6-7 P1 收尾 + HF Agents Course 理论 → `src/p1_agent/`（config/tools/context/agent/main 五模块）
- [x] D8 Embedding 与向量检索：text-embedding-v4 / 余弦相似度 / 语义 vs 关键词对照 → `src/d08_embeddings.py`
- [x] D9 完整 RAG 回路：chunking + overlap / top-k 拼 prompt / 拒答接地 / 向量缓存 → `src/d09_rag_qa.py`
- [x] D10 可复用向量库：多文档 upsert / JSON 持久化 / 哈希增量索引 / doc_id 过滤 → `src/rag_store.py`、`src/d10_vector_store.py`
- [x] D11 混合检索与重排：BM25 / RRF 融合 / LLM rerank（bi-encoder vs cross-encoder）→ `src/rag_retrieval.py`、`src/d11_hybrid_rerank.py`
- [x] D12 RAG 评估：黄金测试集 / Hit@3+MRR 检索对比 / LLM-as-judge 要点覆盖与忠实度 → `src/d12_rag_evals.py`
- [x] D13 P2 交付物：文档 RAG 问答 CLI（目录建库/混合检索/可选 rerank/接地引用）→ `src/p2_rag/`（config/ingest/retrieve/answer/main 五模块）、`docs/`
- [x] D14 P2 收尾：结构感知切分修复 D12 幻觉，评估闭环验证（忠实度 6/7→7/7）→ `src/d14_chunking_eval.py`
- [x] D15 LangGraph 基础：TypedDict State / reducer 合并 / 条件边 / 循环与 recursion_limit → `src/d15_langgraph_basics.py`
- [x] D16 LangGraph 版 ReAct：agent/tools 节点、消息格式转换（langchain ↔ OpenAI SDK）→ `src/d16_langgraph_react.py`
- [x] D17 人工审批流：interrupt() 暂停 / MemorySaver 检查点 / Command(resume) 恢复 / 拒绝回填 → `src/d17_approval_flow.py`
- [x] D18 自建 MCP server + client：stdio JSON-RPC / tools/resources/prompts 三原语 → `src/p3_mcp/server.py`、`src/d18_mcp_client.py`
- [x] D19 MCP × LangGraph：input_schema→OpenAI function 桥接、全链路 async 图 → `src/d19_mcp_agent.py`
- [x] D20 P3 交付物：MCP 工具 + 审批流 CLI（危险工具名单路由 / 多轮 interrupt 恢复 / y-n 人工审批）→ `src/p3_agent/`（config/graph/main）
- [x] D21 P3 收尾：SqliteSaver 跨进程审批（提交进程退出后，审批进程凭磁盘检查点 + thread_id 恢复）→ `src/d21_sqlite_approval.py`
- [x] D22 通用评估框架：管线解耦（注入 retrieve/answer）/ 三层指标 / 报告落盘；结论：本语料 rerank 无增益 → `src/evals.py`、`src/d22_eval_framework.py`
- [x] D23 轻量 tracing：contextvars 父子 span / JSONL 落盘 / token 用量 / 异常不吞 → `src/tracing.py`、`src/d23_tracing.py`
- [x] D24 trace 分析：延迟拆解 / P95 / token 成本估算 / 错误率 / 质量-成本对照 → `src/d24_trace_analysis.py`
- [x] D25 服务化：FastAPI + lifespan 建库 / pydantic 边界校验 / 每请求 run_id 埋点 → `src/d25_api_service.py`
- [x] D26 SSE 流式 + Web UI：async 生成器避开线程上下文坑 / sources-delta-done 事件协议 → `src/d26_stream_service.py`
- [x] D27 健壮性：指数退避+抖动重试 / 超时上限 / 模型输出 schema 校验；危险操作不盲目重试 → `src/resilience.py`、`src/d27_robustness.py`
- [x] D28 作品集：四个交付物 + 数据支撑的技术亮点 + 快速开始 → `PORTFOLIO.md`
- [x] D29 分层回归：离线单元 9 项 + 集成 5 项（MCP/审批/跨进程/HTTP/SSE）+ 可选评估层，14/14 通过 → `src/d29_regression.py`
- [x] D30 收尾：30 天复盘（实验结论/方法论/踩坑清单/后续方向）→ `SUMMARY.md`

30 天计划全部完成。