# AI Agent 工程实践作品集

30 天系统构建的四个递进交付物：裸写 Agent → RAG 问答 → 审批流 Agent → 评估/可观测/服务化。全部代码可本地运行，模型服务走通义 DashScope（OpenAI 兼容协议）。

## 交付物

| 项目 | 能力 | 运行 |
|---|---|---|
| P1 CLI Agent | 手写 ReAct 循环、tool calling、结构化输出、上下文压缩，无框架 | `npm run p1` |
| P2 文档 RAG | 结构感知切分、向量+BM25 混合检索（RRF）、可选 LLM 重排、接地引用、增量索引 | `npm run p2` |
| P3 审批流 Agent | 自建 MCP server、LangGraph 编排、危险操作 interrupt 人工审批、SqliteSaver 跨进程恢复 | `npm run p3` |
| P4 工程化 | 通用评估框架、JSONL tracing、成本分析、FastAPI 服务、SSE 流式 Web UI、重试/超时/校验 | `npm run d22`–`d27` |

## 技术亮点（均有实验数据支撑）

**评估驱动开发。** 黄金测试集 + Hit@3/MRR 检索指标 + LLM-as-judge 要点覆盖与忠实度分离评估。评估曾定位真实幻觉：固定切分把相邻主题切进同一 chunk 导致张冠李戴（忠实度 6/7）；改结构感知切分后回归验证 7/7。评估框架与管线解耦，注入 retrieve/answer 即可复用；对照实验证明本语料下 rerank 无增益，避免无效成本。

**检索质量。** 向量（text-embedding-v4，512 维）与 BM25 双路召回，RRF 融合消除量纲差异；修复纯向量对错误码类查询（ERR-4032）的召回失败。向量库支持 upsert、哈希增量索引（未变更文档零 embedding 调用）、元数据过滤。

**安全与审批。** 危险工具名单路由至审批节点，LangGraph interrupt 暂停等待人工决定，拒绝时回填配对 ToolMessage 保证协议完整；SqliteSaver 将检查点落盘，提交进程退出后审批进程凭 thread_id 跨进程恢复。模型输出经 pydantic schema 校验后才进入业务逻辑；危险操作不盲目重试。

**可观测与服务化。** 手写 contextvars 父子 span tracing，JSONL 落盘，离线分析延迟拆解/P95/token 成本/错误率，与评估报告联动做质量-成本决策。FastAPI 服务启动期建库、请求级 run_id 埋点；SSE 流式输出（async 生成器规避线程上下文问题），前端 ReadableStream 逐字渲染。

## 快速开始

```bash
cp .env.example .env        # 填入 DASHSCOPE_API_KEY
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
npm run p2                  # 文档 RAG 问答
npm run p3                  # 审批流 Agent（退款需 y/n 审批）
npm run d26                 # 流式 Web UI：http://localhost:8001
```

Python ≥ 3.12；TypeScript 版 D1 另需 `npm install`。

## 结构

```
src/
  p1_agent/        P1：config/tools/context/agent/main
  p2_rag/          P2：config/ingest/retrieve/answer/main
  p3_mcp/          MCP server（tools/resources/prompts）
  p3_agent/        P3：审批流图 + CLI
  rag_store.py     向量库（切分/持久化/增量）
  rag_retrieval.py BM25 / RRF / LLM rerank
  evals.py         通用评估框架
  tracing.py       轻量 tracing
  resilience.py    重试工具
  d01–d27          每日实验（含对照实验与冒烟）
docs/              RAG 语料（虚构公司制度文档）
```

学习日志与每日进度见 [README.md](README.md)。