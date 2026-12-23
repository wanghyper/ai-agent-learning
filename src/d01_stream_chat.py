# D1 流式多轮对话（Python 版）—— 与 d01-stream-chat.ts 逻辑完全对照
# 运行：.venv/bin/python src/d01_stream_chat.py
#
# 核心认知：LLM API 是"无状态"的。
# 服务端不记得上一轮说过什么，所谓"多轮对话"，
# 是客户端每次把完整历史（messages 数组）重新发过去。

import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

# 从项目根目录的 .env 读取环境变量（DASHSCOPE_API_KEY / MODEL）
# Python 不像 Node 24 有 --env-file 启动参数，惯例用 python-dotenv 库
load_dotenv()

api_key = os.environ.get("DASHSCOPE_API_KEY")
if not api_key:
    sys.exit("缺少 DASHSCOPE_API_KEY：请 cp .env.example .env 并填入 Key")

# OpenAI SDK 可以指向任何"OpenAI 兼容"服务：
# 百炼/DashScope 实现了同样的 HTTP 协议，所以只需换 base_url，SDK 照用。
# 这就是"OpenAI 兼容协议"成为行业事实标准的原因。
# base_url 可用 DASHSCOPE_BASE_URL 覆盖：百炼现在推荐"业务空间专属域名"
# （ws-xxx.cn-beijing.maas.aliyuncs.com），老 dashscope 域名仍兼容。
client = OpenAI(
    api_key=api_key,
    base_url=os.environ.get(
        "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
    ),
)
model = os.environ.get("MODEL", "qwen-plus")

# messages 是整个对话的唯一事实来源（single source of truth）。
# 每条消息有 role：
#   system    —— 给模型的全局指令，放最前面，优先级最高
#   user      —— 用户说的话
#   assistant —— 模型之前的回复（必须手动回填，否则模型"失忆"）
messages = [
    {"role": "system", "content": "你是一个简洁的中文助手，回答控制在 200 字以内。"},
]


def chat(user_input: str) -> None:
    """发送一轮对话：追加用户消息 -> 流式收回复 -> 回填 assistant 消息。"""
    messages.append({"role": "user", "content": user_input})

    # stream=True 时返回的是迭代器，服务端用 SSE 逐块推送。
    # 每个 chunk 只含增量文本（delta），不是完整回复——这点和前端流式渲染同理。
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        # temperature 控制随机性：0 最确定（适合工具调用/抽取），越高越发散。
        # 聊天用 0.7 左右；D2 做 tool calling 时会调低。
        temperature=0.7,
        stream=True,
        # 默认流式响应不带 token 用量，加这个选项后最后一个 chunk 会携带 usage
        stream_options={"include_usage": True},
    )

    reply_parts = []
    usage = None
    for chunk in stream:
        # 最后一个统计 chunk 的 choices 是空数组，所以要先判空再取 [0]
        if chunk.choices:
            delta = chunk.choices[0].delta.content
            if delta:
                reply_parts.append(delta)
                # end="" 不换行，flush=True 立即刷出——否则看不到"逐字打出"效果
                print(delta, end="", flush=True)
        if chunk.usage:
            usage = chunk.usage
    print()

    # 关键一步：把模型回复写回历史。
    # 删掉这行再跑，第二轮模型就不知道自己叫什么了（可以亲手试试）。
    messages.append({"role": "assistant", "content": "".join(reply_parts)})

    if usage:
        # 观察点：随着轮数增加，prompt_tokens 会越来越大——
        # 因为每轮都要重发全部历史。这就是 D5 上下文管理要解决的成本问题。
        print(
            f"[tokens] prompt={usage.prompt_tokens} "
            f"completion={usage.completion_tokens} total={usage.total_tokens} "
            f"| 历史消息数={len(messages)}"
        )


def main() -> None:
    print(f"模型: {model}（输入 exit 退出）")
    # 直接迭代 stdin：交互终端和管道输入（echo xx | python）都适用，
    # EOF（Ctrl-D 或管道结束）时循环自然退出，不会抛异常。
    while True:
        print("\n你> ", end="", flush=True)
        line = sys.stdin.readline()
        if not line:  # EOF
            break
        user_input = line.strip()
        if user_input == "exit":
            break
        if not user_input:
            continue
        print("AI> ", end="", flush=True)
        chat(user_input)


if __name__ == "__main__":
    main()