# P2 生成：接地回答（D9 三件套）+ 引用溯源。
# D12 的教训写进规矩：资料可能混着相邻主题（chunk 边界切割），
# 所以强调"流程/数字必须确认归属"，压制张冠李戴式幻觉。

from src.tracing import trace_chat

from .config import CHAT_MODEL, client

SYSTEM = (
    "你是文档问答助手。只依据用户消息中提供的资料回答，禁止使用资料之外的知识。"
    "注意资料可能由多个文档片段拼接，引用流程、数字、条件时必须确认其所属主题，"
    "不得把甲主题的规定安到乙主题上。资料中没有的信息就明确说“资料中没有提到”。"
    "回答简洁，末尾用 [资料N] 标注依据。"
)


def answer(question: str, hits: list[dict], tracer=None) -> str:
    if not hits:
        return "知识库为空，请先放入文档。"
    context = "\n\n".join(
        f"[资料{i + 1}]（出处：{h['doc_id']}）\n{h['text']}" for i, h in enumerate(hits)
    )
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{context}\n\n问题：{question}"},
    ]
    # 传了 tracer 就走埋点包装（记录耗时/token），否则原样直调
    if tracer is not None:
        resp = trace_chat(tracer, client, CHAT_MODEL, messages, temperature=0.1)
    else:
        resp = client.chat.completions.create(
            model=CHAT_MODEL, temperature=0.1, messages=messages
        )
    return resp.choices[0].message.content