# AI Agent 30 天学习项目

主语言 TypeScript，模型服务走通义 DashScope（OpenAI 兼容协议）。

## 运行

```bash
cp .env.example .env   # 填入 DASHSCOPE_API_KEY
npm run d01            # D1 流式多轮对话（TypeScript）
npm run d01:py         # D1 同上（Python 版，带学习注释）
npm run d02            # D2 tool calling 完整回路（Python，带协议日志）
npm run d03            # D3 ReAct Agent loop（Python，带 Step 级轨迹）
npm run d04            # D4 结构化输出 + 工具报错重试（Python，非交互 demo）
npm run d05            # D5 上下文工程：截断 vs 摘要压缩对照实验（Python）
npm run p1             # P1 交付物：模块化 CLI Agent（D1-D5 能力集成）
```

Python 环境初始化（仅首次）：

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 项目主线

- P1（第 1 周）：裸写 tool-calling CLI Agent，无框架
- P2（第 2 周）：交易域文档 RAG 问答
- P3（第 3 周）：LangGraph 审批流 Agent + 自建 MCP server
- P4（第 4 周）：evals + tracing + 部署 + 作品集

## 进度

- [x] D1 LLM API 基础：messages 结构 / streaming / temperature / token 用量 → `src/d01-stream-chat.ts`、`src/d01_stream_chat.py`
- [x] D2 Tool calling 协议：function schema、tool result 回填 → `src/d02_tool_calling.py`
- [x] D3 ReAct 与 Agent loop：手写 while 循环（P1 核心）→ `src/d03_react_agent.py`
- [x] D4 Structured output + 工具报错重试 → `src/d04_structured_output.py`
- [x] D5 Context Engineering：历史截断/摘要 → `src/d05_context_engineering.py`
- [x] D6-7 P1 收尾 + HF Agents Course 理论 → `src/p1_agent/`（config/tools/context/agent/main 五模块）