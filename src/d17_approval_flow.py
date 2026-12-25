# D17 人工审批流（Python 版）—— interrupt + checkpoint，LangGraph 的杀手锏
# 运行：.venv/bin/python -m src.d17_approval_flow
#
# 场景：Agent 要执行危险操作（退款），不能让它自己说了算——
# 执行前暂停，等人批准/拒绝，再恢复执行。手写 while 循环做这个
# 要自己序列化全部状态、管理恢复入口；LangGraph 两个原语搞定：
#
#   interrupt(payload)：节点里调用即【暂停整张图】，payload 带给外部；
#     当前 state 由 checkpointer 自动存档（这里用 MemorySaver 内存版，
#     生产换 SqliteSaver/PostgresSaver 就能跨进程恢复）。
#   Command(resume=值)：恢复执行，interrupt() 的返回值就是这个值。
#   thread_id：一次会话的存档钥匙，同 thread 才能续上。
#
# 图结构：
#   agent ──要调工具──> approval（interrupt 暂停）
#     批准 ──> tools 执行 ──> agent 收尾
#     拒绝 ──> 回填"审批拒绝"工具结果 ──> agent 致歉收尾
#   拒绝也要回填 ToolMessage：tool_calls 必须配对结果（D2 协议红线）。
#
# 本 demo 非交互：代码扮演审批人，分别演示批准/拒绝两条恢复路径。

import json
import os
import sys
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import ToolMessage, convert_to_openai_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from openai import OpenAI

load_dotenv(".env")

api_key = os.environ.get("DASHSCOPE_API_KEY")
if not api_key:
    sys.exit("缺少 DASHSCOPE_API_KEY")

client = OpenAI(
    api_key=api_key,
    base_url=os.environ.get(
        "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
    ),
)
MODEL = os.environ.get("MODEL", "qwen4-max")

REFUND_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "为订单发起退款。危险操作，会真实退钱。",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "amount": {"type": "number", "description": "退款金额（元）"},
                },
                "required": ["order_id", "amount"],
            },
        },
    }
]


def issue_refund(order_id: str, amount: float) -> dict:
    """模拟退款执行（真实系统这里是支付网关调用）。"""
    return {"ok": True, "order_id": order_id, "refunded": amount}


class State(TypedDict):
    messages: Annotated[list, add_messages]


def agent_node(state: State) -> dict:
    resp = client.chat.completions.create(
        model=MODEL, messages=convert_to_openai_messages(state["messages"]), tools=REFUND_TOOLS
    )
    msg = resp.choices[0].message
    if msg.tool_calls:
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


def approval_node(state: State) -> dict:
    """暂停点：把待执行操作展示给审批人，等 Command(resume=...) 恢复。"""
    calls = state["messages"][-1].tool_calls
    decision = interrupt(
        {"action": "退款审批", "calls": [{"name": tc["name"], "args": tc["args"]} for tc in calls]}
    )
    if decision:
        return {}  # 批准：什么都不改，条件边送去 tools 执行
    # 拒绝：给每个 tool_call 配对回填拒绝结果，让模型知道并收尾
    return {
        "messages": [
            ToolMessage(content=json.dumps({"error": "人工审批拒绝，未执行"}, ensure_ascii=False),
                        tool_call_id=tc["id"])
            for tc in calls
        ]
    }


def tools_node(state: State) -> dict:
    results = []
    for tc in state["messages"][-1].tool_calls:
        outcome = issue_refund(**tc["args"])
        print(f"  [tools] 执行退款：{outcome}")
        results.append(ToolMessage(content=json.dumps(outcome, ensure_ascii=False), tool_call_id=tc["id"]))
    return {"messages": results}


def route_agent(state: State) -> str:
    return "approval" if state["messages"][-1].tool_calls else END


def route_approval(state: State) -> str:
    # 拒绝时 approval 节点已回填 ToolMessage（最后一条是 tool），批准时最后一条仍是 AI
    return "agent" if state["messages"][-1].type == "tool" else "tools"


def build_graph():
    builder = StateGraph(State)
    builder.add_node("agent", agent_node)
    builder.add_node("approval", approval_node)
    builder.add_node("tools", tools_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_agent, {"approval": "approval", END: END})
    builder.add_conditional_edges("approval", route_approval, {"tools": "tools", "agent": "agent"})
    builder.add_edge("tools", "agent")
    # checkpointer 是 interrupt 的前提：没有存档就没法恢复
    return builder.compile(checkpointer=MemorySaver())


def run_case(graph, thread_id: str, approve: bool) -> None:
    config = {"configurable": {"thread_id": thread_id}}
    print(f"--- 审批人决策：{'批准' if approve else '拒绝'}（thread={thread_id}）---")
    result = graph.invoke(
        {"messages": [
            {"role": "system", "content": "你是客服 Agent，用户要求退款时调用 issue_refund，50 字内回复。"},
            {"role": "user", "content": "订单 A1024 没收到货，帮我退 200 元。"},
        ]},
        config,
    )
    # 第一次 invoke 停在 interrupt：结果里带 __interrupt__
    payload = result["__interrupt__"][0].value
    print(f"  [暂停] 待审批：{json.dumps(payload, ensure_ascii=False)}")
    final = graph.invoke(Command(resume=approve), config)
    print(f"  [恢复] AI> {final['messages'][-1].content}\n")


def main() -> None:
    graph = build_graph()
    run_case(graph, "case-approve", True)
    run_case(graph, "case-reject", False)
    print("要点：interrupt 暂停时 state 已存档；Command(resume) 从断点续跑，")
    print("agent 之前的推理不重算。换持久化 checkpointer 即可跨进程/跨天审批。")


if __name__ == "__main__":
    main()