# D18 MCP 客户端演示（Python 版）—— 拉起自建 server 并走完协议握手
# 运行：.venv/bin/python -m src.d18_mcp_client
#
# 流程（MCP 标准生命周期）：
#   1. stdio_client 把 server 当子进程拉起（stdin/stdout 传 JSON-RPC）
#   2. initialize 握手：交换协议版本与能力（capabilities）
#   3. list_tools / list_resources / list_prompts：发现能力
#   4. call_tool / read_resource / get_prompt：使用能力
#
# 观察重点：list_tools 返回的 inputSchema 是 FastMCP 从类型注解
# 自动生成的——和 D2 手写的 schema 同构，但零手工维护。
# 这就是"协议标准化 + SDK 自动化"对 ACI 设计的意义。

import asyncio
import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main() -> None:
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "src.p3_mcp.server"]
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            print(f"[握手] server: {init.server_info.name}，协议版本 {init.protocol_version}\n")

            tools = await session.list_tools()
            print("[发现工具]")
            for t in tools.tools:
                print(f"  {t.name}: {t.description}")
                print(f"    inputSchema: {json.dumps(t.input_schema, ensure_ascii=False)}")

            result = await session.call_tool("calculate", {"expression": "2185.8 / 1252.2"})
            print(f"\n[调用 calculate] {result.content[0].text}")
            result = await session.call_tool("get_population", {"city": "杭州"})
            print(f"[调用 get_population] {result.content[0].text}")

            resources = await session.list_resources()
            print(f"\n[发现资源] {[str(r.uri) for r in resources.resources]}")
            content = await session.read_resource("docs://handbook")
            print(f"[读资源] 前 40 字：{content.contents[0].text[:40]}…")

            prompts = await session.list_prompts()
            print(f"\n[发现提示词] {[p.name for p in prompts.prompts]}")
            got = await session.get_prompt(
                "review_answer", {"question": "退款多久到账", "answer": "一般 1-7 个工作日"}
            )
            print(f"[取提示词] {got.messages[0].content.text[:50]}…")

    print("\nserver 子进程随连接关闭而退出。D19 把这些工具接进 LangGraph Agent。")


if __name__ == "__main__":
    asyncio.run(main())