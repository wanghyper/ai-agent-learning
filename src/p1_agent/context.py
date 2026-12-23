# 上下文层：按"完整回合"截断 + 摘要压缩（D5 策略C 的工程化）。
#
# 为什么按回合而不是按消息条数：
#   一个回合 = user 消息 + 其后的 assistant/tool 消息（含 tool_calls 配对）。
#   按条数切可能把 tool_calls 和 role="tool" 拆散，API 直接报错。
#   按回合切天然保证配对完整。
#
# 压缩是增量的：被淘汰回合压进摘要后从历史中删除，
# 摘要随后续淘汰不断"旧摘要+新内容"再压（recursive summarization）。

from .config import client, model


def split_turns(history: list) -> list:
    """把历史切成回合：每条 user 消息开启一个新回合。"""
    turns, current = [], []
    for m in history:
        role = m["role"] if isinstance(m, dict) else m.role
        if role == "user" and current:
            turns.append(current)
            current = []
        current.append(m)
    if current:
        turns.append(current)
    return turns


def _render(turns: list) -> str:
    lines = []
    for turn in turns:
        for m in turn:
            if isinstance(m, dict):
                role, content = m["role"], m.get("content") or ""
            else:
                role, content = m.role, m.content or ""
            if content:
                lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _summarize(old_text: str, prev_summary: str) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "把对话压缩成 100 字以内的摘要，务必保留人名、项目名、日期、偏好等关键事实。只输出摘要本身。"},
            {"role": "user", "content": f"已有摘要：{prev_summary or '（无）'}\n\n新增对话：\n{old_text}"},
        ],
        temperature=0,
    )
    return resp.choices[0].message.content


def compact(history: list, summary: str, keep_turns: int) -> tuple:
    """返回 (新历史, 新摘要, 是否发生压缩)。只在回合边界调用，绝不在工具链中途调。"""
    turns = split_turns(history)
    if len(turns) <= keep_turns:
        return history, summary, False
    evicted = turns[:-keep_turns]
    summary = _summarize(_render(evicted), summary)
    recent = [m for t in turns[-keep_turns:] for m in t]
    return recent, summary, True