# D15 LangGraph 入门（Python 版）—— 从手写 while 循环到声明式状态图
# 运行：.venv/bin/python -m src.d15_langgraph_basics
#
# D3 我们手写过 ReAct 的 while 循环：能跑，但状态散落在局部变量里，
# 想加"暂停等人审批""断点恢复""并行分支"就得自己造轮子。
# LangGraph 把 Agent 建模成【状态图】，运行时替你管状态流转：
#
#   State（状态）：一个 TypedDict，全图共享的数据结构。
#     字段可以配 reducer（归并函数）：节点返回的局部更新怎么合进全局。
#     默认覆盖；配了 operator.add 就是追加——下面 trace 字段演示。
#   Node（节点）：普通函数，入参是当前 state，返回"要更新的字段"字典。
#     节点不直接改 state，只声明增量，合并由运行时做（和 Redux 同思想）。
#   Edge（边）：节点间的固定路由。条件边（D16）才做分支/循环。
#   compile()：把图编译成可执行对象；invoke() 跑一遍。
#
# 本 demo 建一条三节点流水线：起草 → 批评 → 修订，
# 体验 state 流转、reducer 追加、节点间数据传递。
# 为什么值得学：招聘 JD 里 LangGraph 是高频词，它的 checkpoint/interrupt
# 机制（D17 审批流）是手写循环很难做对的部分。

import operator
import os
import sys
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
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


def llm(system: str, user: str) -> str:
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0.3,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    return resp.choices[0].message.content


# ---- State：全图共享数据结构 ----
class State(TypedDict):
    question: str
    draft: str
    critique: str
    final: str
    # reducer=operator.add：各节点返回的 trace 列表会被【追加】而非覆盖。
    # 没有 reducer 的字段默认"后写覆盖"，trace 若不加 reducer 只剩最后一节点的
    trace: Annotated[list[str], operator.add]


# ---- Node：入参当前 state，返回增量更新 ----
def draft_node(state: State) -> dict:
    answer = llm("你是客服文案助手，50 字内回答。", state["question"])
    print(f"  [draft] 起草完成：{answer}")
    return {"draft": answer, "trace": ["draft"]}


def critique_node(state: State) -> dict:
    critique = llm(
        "你是严格的文案审稿人。指出回答的一处最大问题，30 字内，没有问题就说'无'。",
        f"问题：{state['question']}\n回答：{state['draft']}",
    )
    print(f"  [critique] 批评：{critique}")
    return {"critique": critique, "trace": ["critique"]}


def revise_node(state: State) -> dict:
    final = llm(
        "根据审稿意见修订回答，50 字内，直接输出修订稿。",
        f"问题：{state['question']}\n原稿：{state['draft']}\n审稿意见：{state['critique']}",
    )
    print(f"  [revise] 修订完成：{final}")
    return {"final": final, "trace": ["revise"]}


def main() -> None:
    # ---- 建图：加节点、连边、编译 ----
    builder = StateGraph(State)
    builder.add_node("draft", draft_node)
    builder.add_node("critique", critique_node)
    builder.add_node("revise", revise_node)
    builder.add_edge(START, "draft")
    builder.add_edge("draft", "critique")
    builder.add_edge("critique", "revise")
    builder.add_edge("revise", END)
    graph = builder.compile()

    print(f"图节点：{list(graph.get_graph().nodes)}\n")
    question = "用户问：订单退款多久到账？请给出安抚性答复。"
    print(f"输入：{question}")
    result = graph.invoke({"question": question, "trace": []})

    print(f"\n最终回答：{result['final']}")
    print(f"trace（reducer 追加的证据）：{result['trace']}")
    print("\n对照 D3：while 循环里这些状态是局部变量；这里状态是图的公民，")
    print("后续 checkpoint 持久化、interrupt 暂停、stream 逐节点输出都建立在它上面。")


if __name__ == "__main__":
    main()