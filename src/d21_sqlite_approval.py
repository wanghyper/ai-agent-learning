# D21：SqliteSaver 跨进程审批（P3 收尾）
#
# D17/D20 用的 MemorySaver 把检查点放在进程内存里：进程一退出，暂停的审批就丢了。
# SqliteSaver 把每个超步（super-step）的状态写进 SQLite 文件，于是可以：
#   进程 A（提交）：跑到 interrupt 暂停 → 检查点落盘 → 进程退出
#   进程 B（审批）：读同一个 db + 同一个 thread_id → Command(resume) 接着跑
# 这就是真实系统里"用户提交申请、审批人稍后在另一台机器上批"的最小模型。
#
# 用法（两条命令，各自独立进程）：
#   python -m src.d21_sqlite_approval submit              # 提交退款，暂停后退出
#   python -m src.d21_sqlite_approval resume y            # 另一个进程批准
#   python -m src.d21_sqlite_approval resume n --thread d21-reject   # 或拒绝

import argparse
import asyncio
import json
import sys

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .p3_agent.graph import build_graph

DB_PATH = ".cache/d21_approval.db"  # 检查点库：两个进程靠这个文件交接状态

SYSTEM = ("你是客服 Agent，50 字内回复。需要退款时直接调用 issue_refund，"
          "人工审批由系统负责，不要自行向用户询问确认。")


async def run(mode: str, decision: bool | None, thread: str) -> None:
    # 审批进程也要重新连 MCP：图结构在内存里重建，但"跑到哪一步"从磁盘恢复
    params = StdioServerParameters(command=sys.executable, args=["-m", "src.p3_mcp.server"])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            mcp_tools = (await session.list_tools()).tools
            # from_conn_string 是异步上下文管理器：退出时自动关连接
            async with AsyncSqliteSaver.from_conn_string(DB_PATH) as saver:
                graph = build_graph(session, mcp_tools, saver)
                config = {"configurable": {"thread_id": thread}, "recursion_limit": 16}

                if mode == "submit":
                    result = await graph.ainvoke(
                        {"messages": [
                            {"role": "system", "content": SYSTEM},
                            {"role": "user", "content": "订单 C4096 没收到货，退 88 元"},
                        ]}, config
                    )
                    if "__interrupt__" in result:
                        payload = result["__interrupt__"][0].value
                        print(f"[提交进程] 暂停待审批：{json.dumps(payload, ensure_ascii=False)}")
                        print(f"[提交进程] 检查点已写入 {DB_PATH}（thread={thread}），本进程退出。")
                    else:
                        print(f"[提交进程] 未触发审批：{result['messages'][-1].content}")
                    return

                # resume：先读磁盘状态，证明"暂停现场"确实跨进程活下来了
                state = await graph.aget_state(config)
                print(f"[审批进程] 从磁盘恢复：下一步节点={state.next}")
                result = await graph.ainvoke(Command(resume=decision), config)
                while "__interrupt__" in result:  # 与 D20 相同的多轮暂停兜底
                    payload = result["__interrupt__"][0].value
                    print(f"[审批进程] 再次暂停：{json.dumps(payload, ensure_ascii=False)}")
                    result = await graph.ainvoke(Command(resume=decision), config)
                print(f"[审批进程] 最终回复：{result['messages'][-1].content}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SqliteSaver 跨进程审批 demo")
    parser.add_argument("mode", choices=["submit", "resume"])
    parser.add_argument("decision", nargs="?", choices=["y", "n"], help="resume 时的审批决定")
    parser.add_argument("--thread", default="d21-refund", help="thread_id：同一条审批会话的钥匙")
    args = parser.parse_args()
    if args.mode == "resume" and args.decision is None:
        parser.error("resume 需要 y 或 n")
    asyncio.run(run(args.mode, args.decision == "y" if args.decision else None, args.thread))