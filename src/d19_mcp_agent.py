# D19 MCP × LangGraph 集成（Python 版）—— 工具供给层与编排层解耦
# 运行：.venv/bin/python -m src.d19_mcp_agent
#
# D16 的 Agent 工具是进程内 import 的；今天换成从 MCP server 远程供给：
#   - 编排层（LangGraph）只认 OpenAI function schema + 一个"执行函数"
#   - 工具层（MCP server）独立进程，可独立部署/复用/换实现
#   两层之间唯一的桥是 schema 转换：
#     MCP tool.input_schema  ==  OpenAI function.parameters（同构！）
#   所以接入成本几乎为零：list_tools → 包一层 function 外壳 → 喂模型；
#   模型点名后 call_tool → 结果回填 ToolMessage。Agent 不关心工具在哪。
#
# 这就是 MCP 的价值主张：工具写一次，任何编排框架/客户端都能用；
# 换框架不用重写工具，换工具不用改框架。
#
# 异步说明：MCP client 是 async API，LangGraph 节点也支持 async，
# 全链路 async（AsyncOpenAI + ainvoke），正好练 Python 的 async/await
# （心智模型同 JS：await 让出事件循环，不阻塞线程）。

import asyncio
import json
import os
import sys
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import ToolMessage, convert_to_openai_messages
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import AsyncOpenAI

load_dotenv(".env")

api_key = os.environ.get("DASHSCOPE_API_KEY")
if not api_key:
    sys.exit("缺少 DASHSCOPE_API_KEY")

client = AsyncOpenAI(
    api_key=api_key,
    base_url=os.environ.get(
        "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
    ),
)
MODEL = os.environ.get("MODEL", "qwen4-max")


class State(TypedDict):
    messages: Annotated[list, add_messages]


def mcp_to_openai_tools(mcp_tools) -> list[dict]:
    """MCP schema → OpenAI function schema：parameters 直接复用 input_schema。"""
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.input_schema,
            },
        }
        for t in mcp_tools
    ]


async def main() -> None:
    params = StdioServerParameters(command=sys.executable, args=["-m", "src.p3_mcp.server"])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = mcp_to_openai_tools((await session.list_tools()).tools)
            print(f"[集成] 从 MCP server 接入 {len(tools)} 个工具：{[t['function']['name'] for t in tools]}\n")

            async def agent_node(state: State) -> dict:
                resp = await client.chat.completions.create(
                    model=MODEL, messages=convert_to_openai_messages(state["messages"]), tools=tools
                )
                msg = resp.choices[0].message
                if msg.tool_calls:
                    print(f"  [agent] 点名工具：{[tc.function.name for tc in msg.tool_calls]}")
                    out = {
                        "role": "assistant", "content": msg.content or "",
                        "tool_calls": [
                            {"id": tc.id, "type": "function",
                             "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                            for tc in msg.tool_calls
                        ],
                    }
                else:
                    out = {"role": "assistant", "content": msg.content}
                return {"messages": [out]}

            async def tools_node(state: State) -> dict:
                results = []
                for tc in state["messages"][-1].tool_calls:
                    # 跨进程调用：JSON-RPC 到 MCP server 子进程执行
                    outcome = await session.call_tool(tc["name"], tc["args"])
                    text = outcome.content[0].text
                    print(f"  [mcp] {tc['name']} → {text[:60]}")
                    results.append(ToolMessage(content=text, tool_call_id=tc["id"]))
                return {"messages": results}

            def route(state: State) -> str:
                return "tools" if state["messages"][-1].tool_calls else END

            builder = StateGraph(State)
            builder.add_node("agent", agent_node)
            builder.add_node("tools", tools_node)
            builder.add_edge(START, "agent")
            builder.add_conditional_edges("agent", route, {"tools": "tools", END: END})
            builder.add_edge("tools", "agent")
            graph = builder.compile()

            question = "北京人口是杭州的几倍？保留一位小数。"
            print(f"问题：{question}")
            result = await graph.ainvoke(
                {"messages": [
                    {"role": "system", "content": "你是简洁的中文助手，善用工具，50 字内回答。"},
                    {"role": "user", "content": question},
                ]},
                config={"recursion_limit": 16},
            )
            print(f"\nAI> {result['messages'][-1].content}")
    print("\n对照 D16：图结构一字未改，只换了工具供给方式——解耦的收益。")


if __name__ == "__main__":
    asyncio.run(main())