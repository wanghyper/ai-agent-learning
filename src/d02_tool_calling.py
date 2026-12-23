# D2 Tool Calling（Python 版）—— 在 D1 基础上加第一个工具
# 运行：.venv/bin/python src/d02_tool_calling.py
#
# 核心认知：模型不会"执行"任何工具。
# 它只是输出一段结构化 JSON 说"我想调 get_weather，参数是北京"，
# 真正执行函数的是你的代码。完整回路是：
#
#   你: messages + tools(函数说明书) ──> 模型
#   模型: finish_reason="tool_calls" + 函数名 + JSON参数 ──> 你
#   你: 本地执行函数，把结果作为 role="tool" 消息回填 ──> 模型
#   模型: 基于工具结果生成最终回答 ──> 你
#
# 对照 D1：D1 的消息只有 system/user/assistant 三种 role，
# D2 新增两种消息形态：带 tool_calls 的 assistant 消息、role="tool" 的结果消息。

import json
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
model = os.environ.get("MODEL", "qwen-plus")


# ---------------------------------------------------------------------------
# 第一步：工具的"说明书"（JSON Schema）
# ---------------------------------------------------------------------------
# 这段描述会随每次请求发给模型，是模型决定"要不要调、怎么传参"的唯一依据。
# description 写得好坏直接决定调用准确率——这就是"给模型写文档"。
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市今天的天气。仅在用户询问天气时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名，例如：北京、杭州",
                    },
                },
                "required": ["city"],
            },
        },
    },
]


def get_weather(city: str) -> dict:
    """工具的本地实现。这里用假数据，重点是协议而不是天气本身。
    真实项目里这就是一个 HTTP 请求 / 数据库查询。"""
    fake_db = {
        "北京": {"weather": "晴", "temp_c": 3, "wind": "西北风3级"},
        "杭州": {"weather": "小雨", "temp_c": 9, "wind": "东风2级"},
        "广州": {"weather": "多云", "temp_c": 18, "wind": "微风"},
    }
    data = fake_db.get(city)
    if data is None:
        # 工具失败也要把错误信息回给模型，让它自己决定怎么向用户解释，
        # 而不是直接抛异常中断对话（D4 会专门练错误处理）
        return {"error": f"暂不支持查询城市：{city}"}
    return {"city": city, **data}


# 名字 -> 实现 的分发表。模型只认识名字字符串，映射到代码靠这张表。
TOOL_IMPLS = {"get_weather": get_weather}


def run_tool_loop(messages: list) -> str:
    """带工具的对话循环：模型要调工具就执行并回填，直到它给出最终回答。
    这个 while 就是 D3 手写 Agent loop 的雏形。"""
    for step in range(5):  # 上限保护：防止模型陷入无限调用
        # 注意：这里用 stream=False。
        # 流式下 tool_calls 的参数是分片推送的，需要手动拼装，
        # D2 先看清协议全貌，流式工具调用留到后面。
        # temperature=0：工具调用要的是稳定的参数格式，不是发散创意。
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            temperature=0,
        )
        msg = resp.choices[0].message
        finish_reason = resp.choices[0].finish_reason

        # 分支一：模型不需要工具，直接回答（比如用户只是打招呼）
        if finish_reason != "tool_calls":
            messages.append({"role": "assistant", "content": msg.content})
            return msg.content or ""

        # 分支二：模型发起工具调用。
        # msg.tool_calls 是一个数组，模型可能一次要求并行调多个工具。
        print(f"\n  [协议] 模型请求调用 {len(msg.tool_calls)} 个工具:")
        for tc in msg.tool_calls:
            # arguments 是 JSON 字符串而不是 dict！必须 json.loads。
            # 模型偶尔会生成不合法 JSON，所以解析要容错（见下）。
            print(f"    -> {tc.function.name}({tc.function.arguments})  id={tc.id}")

        # 关键回填 1：把模型的"调用意图"原样写回历史。
        # 这条 assistant 消息 content 为空、带着 tool_calls，
        # 漏掉它，下一轮的 tool 结果消息就成了无主数据，API 会直接报错。
        messages.append(msg)

        # 关键回填 2：逐个执行工具，每个结果一条 role="tool" 消息，
        # 用 tool_call_id 和上面的调用一一对应。
        for tc in msg.tool_calls:
            impl = TOOL_IMPLS.get(tc.function.name)
            try:
                args = json.loads(tc.function.arguments)
                result = impl(**args) if impl else {"error": f"未知工具: {tc.function.name}"}
            except (json.JSONDecodeError, TypeError) as e:
                # 模型编错了参数：把错误回给它，模型通常能自我纠正重试
                result = {"error": f"参数错误: {e}"}
            result_str = json.dumps(result, ensure_ascii=False)
            print(f"  [协议] 工具结果回填: {result_str}")
            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": result_str}
            )
        # 循环回到开头：带着工具结果再次请求模型，
        # 模型可能继续调别的工具，也可能给出最终回答。

    return "[达到最大工具调用轮数，终止]"


def main() -> None:
    messages = [
        {"role": "system", "content": "你是一个简洁的中文助手。能查天气，其他问题直接回答。"},
    ]
    print(f"模型: {model}（输入 exit 退出）")
    print("试试：北京天气怎么样？ / 杭州和广州哪个更暖和？ / 你好")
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
        print("AI> ", end="", flush=True)
        answer = run_tool_loop(messages)
        print(answer)
        print(f"  [状态] 历史消息数={len(messages)}")


if __name__ == "__main__":
    main()