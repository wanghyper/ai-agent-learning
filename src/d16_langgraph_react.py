# D16 LangGraph 条件边与循环（Python 版）—— 用状态图重写 D3 的 ReAct
# 运行：.venv/bin/python -m src.d16_langgraph_react
#
# D3 的 while 循环：模型要调工具就执行、回填、再问；不要了就结束。
# 翻译成图语言只有三个元素：
#
#   agent 节点 ──条件边──> tools 节点 ──固定边──> agent（循环！）
#        └──条件边──> END（模型不再调工具时）
#
#   条件边（add_conditional_edges）：路由函数看 state 返回下一个节点名。
#   循环就是"边指回上游节点"，不需要 while——运行时负责反复执行。
#   防死循环：invoke 的 recursion_limit（对应 D3 的 MAX_STEPS），
#   超了抛 GraphRecursionError，生产要捕获并兜底回复。
#
# 消息 reducer：add_messages 是 LangGraph 内置的"按 id 合并消息列表"，
# 节点只需返回新增消息，历史自动累积——D3 里手动 append 的活没了。
#
# 工具直接复用 P1 的 tools 模块（ACI 设计 + 错误分类重试都是现成的），
# 体会模块化复利：D2-D5 的积累在 P3 直接变积木。

import json
import os
import sys
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import ToolMessage, convert_to_openai_messages
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from openai import OpenAI

from src.p1_agent.tools import TOOLS, call_tool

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
MAX_STEPS = 8  # 与 D3 一致：recursion_limit 按"超步"计，一轮 agent+tools 算 2


class State(TypedDict):
    messages: Annotated[list, add_messages]


def agent_node(state: State) -> dict:
    # add_messages 存的是 langchain 消息对象，喂 OpenAI SDK 前要转回协议格式
    resp = client.chat.completions.create(
        model=MODEL, messages=convert_to_openai_messages(state["messages"]), tools=TOOLS
    )
    msg = resp.choices[0].message
    if msg.tool_calls:
        print(f"  [agent] 决定调工具：{[tc.function.name for tc in msg.tool_calls]}")
        # SDK 对象 → OpenAI 协议 dict，add_messages 才认（它负责转成 langchain 消息）
        out = {
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ],
        }
    else:
        print(f"  [agent] 给出最终回答")
        out = {"role": "assistant", "content": msg.content}
    return {"messages": [out]}


def tools_node(state: State) -> dict:
    """执行最后一条 AI 消息里的所有 tool_calls，结果按 id 配对回填。
    （生产可用 langgraph.prebuilt.ToolNode 一行替代，这里手写看清协议）"""
    results = []
    # 经 add_messages 合并后是 langchain AIMessage，tool_calls 为 dict 列表
    for tc in state["messages"][-1].tool_calls:
        outcome = call_tool(tc["name"], json.dumps(tc["args"], ensure_ascii=False))
        print(f"  [tools] {tc['name']} → {json.dumps(outcome, ensure_ascii=False)[:60]}")
        results.append(
            ToolMessage(content=json.dumps(outcome, ensure_ascii=False), tool_call_id=tc["id"])
        )
    return {"messages": results}


def route(state: State) -> str:
    """条件边的路由函数：有 tool_calls 去 tools，否则结束。"""
    return "tools" if state["messages"][-1].tool_calls else END


def main() -> None:
    builder = StateGraph(State)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")  # 循环边：工具结果回去再推理
    graph = builder.compile()

    question = "北京人口是杭州的几倍？保留一位小数。"
    print(f"问题：{question}\n")
    result = graph.invoke(
        {
            "messages": [
                {"role": "system", "content": "你是简洁的中文助手，善用工具，回答控制在 50 字内。"},
                {"role": "user", "content": question},
            ]
        },
        config={"recursion_limit": MAX_STEPS * 2},
    )
    print(f"\nAI> {result['messages'][-1].content}")
    print(f"消息总数：{len(result['messages'])}（system+user+AI/tool 交替）")
    print("\n对照 D3：while/append/配对回填全被图运行时接管；")
    print("下一步 D17 给这张图加 checkpoint + interrupt，实现人工审批。")


if __name__ == "__main__":
    main()