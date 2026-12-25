# P3 入口：交互 CLI。危险操作暂停等人在终端批 y/n，其余自动执行。
# 用法：python -m src.p3_agent

import asyncio
import json
import sys

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .graph import build_graph


async def main() -> None:
    params = StdioServerParameters(command=sys.executable, args=["-m", "src.p3_mcp.server"])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            mcp_tools = (await session.list_tools()).tools
            graph = build_graph(session, mcp_tools, MemorySaver())
            config = {"configurable": {"thread_id": "p3-cli"}, "recursion_limit": 16}
            print(f"MCP 工具：{[t.name for t in mcp_tools]}（issue_refund 需人工审批）")
            print("试试：北京人口是杭州的几倍？ / 订单 A1024 退 200 元（输入 exit 退出）")

            while True:
                print("\n你> ", end="", flush=True)
                line = sys.stdin.readline()
                if not line:
                    break
                question = line.strip()
                if question == "exit":
                    break
                if not question:
                    continue
                result = await graph.ainvoke(
                    {"messages": [
                        {"role": "system",
                         "content": "你是客服 Agent，50 字内回复。需要退款时直接调用 issue_refund，"
                                    "人工审批由系统负责，不要自行向用户询问确认。"},
                        {"role": "user", "content": question},
                    ]}, config
                )
                # 可能多次暂停（多轮危险操作），循环恢复直到跑完
                while "__interrupt__" in result:
                    payload = result["__interrupt__"][0].value
                    print(f"  [审批] {json.dumps(payload, ensure_ascii=False)}")
                    print("  批准? (y/n) > ", end="", flush=True)
                    decision = sys.stdin.readline().strip().lower() == "y"
                    result = await graph.ainvoke(Command(resume=decision), config)
                print(f"AI> {result['messages'][-1].content}")


if __name__ == "__main__":
    asyncio.run(main())