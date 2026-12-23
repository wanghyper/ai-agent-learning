# Agent 循环本体（D3）：Thought -> Action -> Observation，模型决定路径。
# 框架（LangGraph 等）只是在这之上加持久化/并行/审批/UI，核心就是这个循环。

import json

from .config import MAX_STEPS, client, model
from .tools import TOOLS, call_tool

SYSTEM = {
    "role": "system",
    "content": (
        "你是一个能使用工具的中文助手。解决需要数据的问题时："
        "先用工具取数，再用 calculate 做计算，最后基于工具结果回答。"
        "不要编造数据，不要心算。回答简洁。"
    ),
}


def run_agent(history: list, summary: str) -> str:
    """history 会被原地追加（assistant 意图 + tool 结果 + 最终回答）。"""
    for step in range(1, MAX_STEPS + 1):
        send = [SYSTEM]
        if summary:
            send.append({"role": "system", "content": f"早前对话摘要：{summary}"})
        send += history

        resp = client.chat.completions.create(
            model=model, messages=send, tools=TOOLS, temperature=0,
        )
        msg = resp.choices[0].message

        # 终止条件：模型不再请求工具 = 任务完成
        if not msg.tool_calls:
            history.append({"role": "assistant", "content": msg.content})
            return msg.content or ""

        if msg.content:
            print(f"  [Step {step}] Thought: {msg.content}")
        history.append(msg)  # 回填调用意图，漏了它 tool 结果就成无主数据

        for tc in msg.tool_calls:
            print(f"  [Step {step}] Action: {tc.function.name}({tc.function.arguments})")
            result = call_tool(tc.function.name, tc.function.arguments)
            result_str = json.dumps(result, ensure_ascii=False)
            print(f"  [Step {step}] Observation: {result_str}")
            history.append({"role": "tool", "tool_call_id": tc.id, "content": result_str})

    return f"[已达最大步数 {MAX_STEPS}，强制终止]"