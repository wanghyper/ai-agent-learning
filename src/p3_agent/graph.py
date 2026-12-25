# P3 图：MCP 工具供给 + 危险操作人工审批（D16+D17+D19 合体）
#
#   agent ──无工具──> END
#     ├──普通工具──> tools（MCP 跨进程执行）──> agent
#     └──危险工具──> approval（interrupt 暂停等审批）
#           批准 ──> tools ──> agent
#           拒绝 ──> 回填拒绝结果 ──> agent 致歉收尾

import json
from typing import Annotated, TypedDict

from langchain_core.messages import ToolMessage, convert_to_openai_messages
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from .config import DANGEROUS_TOOLS, MODEL, client


class State(TypedDict):
    messages: Annotated[list, add_messages]


def mcp_to_openai_tools(mcp_tools) -> list[dict]:
    return [
        {"type": "function",
         "function": {"name": t.name, "description": t.description or "", "parameters": t.input_schema}}
        for t in mcp_tools
    ]


def build_graph(session, mcp_tools, checkpointer):
    tools = mcp_to_openai_tools(mcp_tools)

    async def agent_node(state: State) -> dict:
        resp = await client.chat.completions.create(
            model=MODEL, messages=convert_to_openai_messages(state["messages"]), tools=tools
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

    async def tools_node(state: State) -> dict:
        results = []
        for tc in state["messages"][-1].tool_calls:
            outcome = await session.call_tool(tc["name"], tc["args"])
            results.append(ToolMessage(content=outcome.content[0].text, tool_call_id=tc["id"]))
        return {"messages": results}

    def approval_node(state: State) -> dict:
        calls = state["messages"][-1].tool_calls
        decision = interrupt(
            {"action": "危险操作审批",
             "calls": [{"name": tc["name"], "args": tc["args"]} for tc in calls]}
        )
        if decision:
            return {}
        return {"messages": [
            ToolMessage(content=json.dumps({"error": "人工审批拒绝，未执行"}, ensure_ascii=False),
                        tool_call_id=tc["id"])
            for tc in calls
        ]}

    def route_agent(state: State) -> str:
        last = state["messages"][-1]
        if not last.tool_calls:
            return END
        if any(tc["name"] in DANGEROUS_TOOLS for tc in last.tool_calls):
            return "approval"
        return "tools"

    def route_approval(state: State) -> str:
        return "agent" if state["messages"][-1].type == "tool" else "tools"

    builder = StateGraph(State)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_node("approval", approval_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_agent,
                                  {"approval": "approval", "tools": "tools", END: END})
    builder.add_conditional_edges("approval", route_approval, {"tools": "tools", "agent": "agent"})
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=checkpointer)