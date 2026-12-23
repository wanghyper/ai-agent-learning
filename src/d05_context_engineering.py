# D5 Context Engineering（Python 版）—— 历史截断与摘要压缩
# 运行：.venv/bin/python src/d05_context_engineering.py
#
# 问题回顾（D1 就埋下的伏笔）：
#   LLM 无状态，多轮对话 = 每次重发完整历史。
#   于是 prompt tokens 随轮数线性增长：成本线性涨、延迟涨，
#   最终撞上上下文窗口上限；而且长上下文中间部分的注意力会衰减
#   （"lost in the middle"），塞得越多不等于记得越好。
#
# 两种主流解法，本文件做对照实验：
#   策略B 滑动窗口截断：只保留最近 N 条消息。便宜，但早期信息直接丢失。
#   策略C 摘要压缩（compaction）：被挤出窗口的旧对话先让模型压成摘要，
#         摘要 + 最近几轮原文一起发。早期事实得以保留，token 可控。
#         ——你在 Qoder/Claude Code 长会话里看到的"上下文已压缩"就是这个。
#
# 实验设计：对话前半段埋入关键事实（姓名/项目/截止日期/喜好），
# 中间插几轮闲聊把历史撑大，最后提问早期事实。
# 对比三种策略的回答正确性和 prompt token 总成本。
#
# 截断的工程红线（本 demo 无工具所以没踩，但必须知道）：
#   带 tool_calls 的 assistant 消息和 role="tool" 结果消息是配对的，
#   截断时绝不能把它们拆散，否则 API 直接报错（D2 讲过的"无主数据"）。
#   生产级截断要按"完整回合"为单位切，而不是按消息条数。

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

SYSTEM = {"role": "system", "content": "你是简洁的中文助手，回答控制在 50 字以内。"}

# 前 4 轮埋事实，中间闲聊撑历史，最后一问考早期记忆
TURNS = [
    "记住：我叫张敏，是高德的前端工程师。",
    "我在做的项目代号凤凰，是订单列表重构。",
    "凤凰项目的截止日期是 2027-01-15，记一下。",
    "对了，我最爱喝的饮品是桂花拿铁。",
    "用一句话讲个程序员笑话。",
    "推荐一道杭州菜，一句话。",
    "2+2 等于几？只回答数字。",
]
FINAL_QUESTION = "我叫什么？项目代号和截止日期是？我最爱喝什么？"

WINDOW = 4  # 策略B/C 保留的最近消息条数（2 轮对话）


def call(messages: list) -> tuple:
    """发一次请求，返回 (回复文本, prompt_tokens)。"""
    resp = client.chat.completions.create(
        model=model, messages=messages, temperature=0,
    )
    return resp.choices[0].message.content, resp.usage.prompt_tokens


def summarize(old_text: str, prev_summary: str) -> str:
    """把旧对话（含上一版摘要）压成短摘要。
    增量式：摘要本身也会随对话变长，所以每次是"旧摘要+新淘汰内容"再压一次，
    这就是 recursive summarization。摘要是有损压缩，细节会丢，只保关键事实。"""
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "把对话压缩成 100 字以内的摘要，务必保留人名、项目名、日期、偏好等关键事实。只输出摘要本身。"},
            {"role": "user", "content": f"已有摘要：{prev_summary or '（无）'}\n\n新增对话：\n{old_text}"},
        ],
        temperature=0,
    )
    return resp.choices[0].message.content


def run_strategy(name: str, keep_window: bool, use_summary: bool) -> None:
    print("=" * 60)
    print(f"策略{name}")
    history = []          # 完整对话流水（user/assistant 交替）
    summary = ""          # 策略C：被淘汰部分的摘要
    total_prompt_tokens = 0

    for i, text in enumerate(TURNS + [FINAL_QUESTION]):
        history.append({"role": "user", "content": text})

        if not keep_window:
            # 策略A：全量历史，什么都不做
            send = [SYSTEM] + history
        else:
            recent = history[-WINDOW:]
            if use_summary and len(history) > WINDOW:
                # 策略C：窗口装不下的部分，先压进摘要再丢弃原文
                evicted = history[:-WINDOW]
                old_text = "\n".join(f"{m['role']}: {m['content']}" for m in evicted)
                summary = summarize(old_text, summary)
                send = [SYSTEM, {"role": "system", "content": f"早前对话摘要：{summary}"}] + recent
            else:
                # 策略B：直接截断，早期信息永久丢失
                send = [SYSTEM] + recent

        answer, pt = call(send)
        total_prompt_tokens += pt
        history.append({"role": "assistant", "content": answer})
        print(f"  [轮{i + 1}] prompt_tokens={pt:>4}  问: {text[:22]}...")

    print(f"  [最终回答] {history[-1]['content']}")
    print(f"  [成本] 全程 prompt_tokens 合计 = {total_prompt_tokens}\n")


def main() -> None:
    print(f"模型: {model}（同一对话跑三种策略，对比记忆与成本）\n")
    run_strategy("A：全量历史（基线）", keep_window=False, use_summary=False)
    run_strategy("B：滑动窗口截断", keep_window=True, use_summary=False)
    run_strategy("C：窗口 + 摘要压缩", keep_window=True, use_summary=True)
    print("结论：B 省 token 但失忆；C 用少量摘要成本保住关键事实；")
    print("A 最准但成本随轮数线性涨。生产 Agent 通常是 C + 按完整回合截断。")


if __name__ == "__main__":
    main()