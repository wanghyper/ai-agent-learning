# D3 ReAct Agent（P1 核心）—— 手写完整 Agent 循环，不用任何框架
# 运行：.venv/bin/python src/d03_react_agent.py
#
# 理论依据：Anthropic《Building Effective Agents》
# https://www.anthropic.com/research/building-effective-agents
#
# 文章核心论断：
#   "Agent 通常只是 LLM 在循环中基于环境反馈使用工具。"
#   （Agents are typically just LLMs using tools based on environmental
#     feedback in a loop.）
#
# ReAct = Reason + Act：
#   Thought（推理）-> Action（调工具）-> Observation（看结果）-> 再 Thought...
#   在 OpenAI 协议里，Thought 是 assistant 消息的 content，
#   Action 是 tool_calls，Observation 是 role="tool" 消息。
#   协议本身没有"ReAct"字段——ReAct 是这个循环呈现出的行为模式。
#
# 与 D2 的区别：D2 只有一个工具、一步就完；
# D3 有三个工具，问题需要"查数据 -> 拿结果再计算"的多步链条，
# 模型必须自己规划步骤顺序——这才是 Agent（模型决定路径），
# 而不是 Workflow（代码写死路径）。
#
# 文章三原则在本文件的落地：
#   1. 简单：整个 Agent 就是下面一个 while 循环，没有框架
#   2. 透明：每一步打印 [Step N] Thought/Action/Observation
#   3. ACI（工具接口设计）：description 写给模型看，像给初级工程师写文档；
#      参数防呆（poka-yoke），让模型难以犯错

import ast
import json
import operator
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(".env")

api_key = os.environ.get("DASHSCOPE_API_KEY")
if not api_key:
    sys.exit("缺少 DASHSCOPE_API_KEY：请 cp .env.example .env 并填入 Key")

client = OpenAI(
    api_key=api_key,
    base_url=os.environ.get(
        "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
    ),
)
model = os.environ.get("MODEL", "qwen4-max")

MAX_STEPS = 8  # 文章强调的 stopping condition：自主性必须有上限


# ---------------------------------------------------------------------------
# 工具实现（本地 mock，重点是协议和循环）
# ---------------------------------------------------------------------------

def get_weather(city: str) -> dict:
    fake_db = {
        "北京": {"weather": "晴", "temp_c": 3},
        "杭州": {"weather": "小雨", "temp_c": 9},
        "广州": {"weather": "多云", "temp_c": 18},
    }
    return {"city": city, **fake_db[city]} if city in fake_db else {
        "error": f"不支持的城市: {city}，支持: {list(fake_db)}"
    }


def get_population(city: str) -> dict:
    fake_db = {"北京": 2185.8, "杭州": 1252.2, "广州": 1882.7}  # 万人
    return {"city": city, "population_wan": fake_db[city]} if city in fake_db else {
        "error": f"不支持的城市: {city}，支持: {list(fake_db)}"
    }


# 安全计算器：绝不能用 eval() 执行模型生成的表达式！
# 模型输出是不可信输入（可能被 prompt injection 操纵），
# eval("__import__('os').system('rm -rf ~')") 就是真实攻击。
# 正确做法：解析成 AST，只放行白名单节点（数字 + 四则运算）。
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_safe_eval(node.operand)
    raise ValueError(f"不允许的表达式节点: {type(node).__name__}")


def calculate(expression: str) -> dict:
    try:
        tree = ast.parse(expression, mode="eval")
        return {"expression": expression, "result": _safe_eval(tree)}
    except (ValueError, SyntaxError, ZeroDivisionError) as e:
        return {"error": f"计算失败: {e}"}


# ---------------------------------------------------------------------------
# 工具说明书（ACI：Agent-Computer Interface）
# ---------------------------------------------------------------------------
# 文章附录2：给工具写文档的投入应该不亚于写 prompt。
# 注意 description 里的"何时用/何时不用"和边界说明——
# 模型选错工具、传错参数，多半是说明书写得含糊。
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询城市当前天气（天气现象和摄氏温度）。支持：北京、杭州、广州。",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "城市名，如：北京"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_population",
            "description": "查询城市常住人口，单位：万人。支持：北京、杭州、广州。需要比较或计算人口时先用本工具取数。",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "城市名，如：杭州"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算四则运算表达式，支持 + - * / 和括号。做数值比较、求倍数、求差值时必须用本工具，不要心算。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "表达式字符串，如：2185.8 / 1252.2",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]

TOOL_IMPLS = {"get_weather": get_weather, "get_population": get_population, "calculate": calculate}


# ---------------------------------------------------------------------------
# Agent 循环本体：这就是全部。框架只是在这之上加持久化/并行/UI。
# ---------------------------------------------------------------------------

def run_agent(messages: list) -> str:
    for step in range(1, MAX_STEPS + 1):
        resp = client.chat.completions.create(
            model=model, messages=messages, tools=TOOLS, temperature=0,
        )
        msg = resp.choices[0].message

        # 终止条件：模型不再请求工具 = 它认为任务完成，给出最终回答
        if not msg.tool_calls:
            messages.append({"role": "assistant", "content": msg.content})
            return msg.content or ""

        # 透明性：把模型的"思考"显式打出来。
        # 模型有时会在 content 里先写计划再调工具，这就是 Thought。
        if msg.content:
            print(f"  [Step {step}] Thought: {msg.content}")

        messages.append(msg)  # 回填调用意图（D2 讲过的关键步骤）

        for tc in msg.tool_calls:
            print(f"  [Step {step}] Action: {tc.function.name}({tc.function.arguments})")
            impl = TOOL_IMPLS.get(tc.function.name)
            try:
                args = json.loads(tc.function.arguments)
                result = impl(**args) if impl else {"error": f"未知工具: {tc.function.name}"}
            except (json.JSONDecodeError, TypeError) as e:
                # 错误也是 Observation：回给模型让它自我纠正，而不是崩溃
                result = {"error": f"工具调用失败: {e}"}
            result_str = json.dumps(result, ensure_ascii=False)
            print(f"  [Step {step}] Observation: {result_str}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result_str})
        # 带着 Observation 进入下一轮：模型自己决定继续调工具还是收尾

    return f"[已达最大步数 {MAX_STEPS}，强制终止——这就是为什么需要 stopping condition]"


def main() -> None:
    messages = [
        {
            "role": "system",
            "content": (
                "你是一个能使用工具的中文助手。解决需要数据的问题时："
                "先用工具取数，再用 calculate 做计算，最后基于工具结果回答。"
                "不要编造数据，不要心算。回答简洁。"
            ),
        },
    ]
    print(f"模型: {model}（输入 exit 退出）")
    print("试试：北京人口是杭州的几倍？ / 广州比北京热多少度？ / 你好")
    while True:
        print("\n你> ", end="", flush=True)
        line = sys.stdin.readline()
        if not line:
            break
        user_input = line.strip()
        if user_input == "exit":
            break
        if not user_input:
            continue
        messages.append({"role": "user", "content": user_input})
        answer = run_agent(messages)
        print(f"AI> {answer}")
        print(f"  [状态] 历史消息数={len(messages)}")


if __name__ == "__main__":
    main()