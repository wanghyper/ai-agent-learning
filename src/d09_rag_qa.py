# D9 完整 RAG 回路（Python 版）—— 切分 → 检索 → 增强生成
# 运行：.venv/bin/python src/d09_rag_qa.py
#
# D8 只做了"检索"，今天补上"生成"，凑齐 RAG 全链路：
#
#   离线（建库）：长文档 → 切成 chunk → embedding → 存起来
#   在线（问答）：问题 → embedding → 余弦 top-k → 拼进 prompt → LLM 作答
#
# 两个新知识点：
#
# 1. 为什么要切分（chunking）？
#    - 检索粒度：整篇文档一个向量，主题被"平均"掉，查具体问题命中率差；
#      切小后每个向量只代表一个主题，检索更准。
#    - prompt 预算：不能把整篇文档塞进 prompt（贵 + lost in the middle），
#      只塞最相关的几个 chunk。
#    - chunk 太大 → 噪音多；太小 → 上下文断裂。常见 200~500 字起步。
#    - 相邻 chunk 要【重叠（overlap）】一部分：防止关键句恰好被切在
#      边界上，两边各留半句，哪个 chunk 都检索不到完整事实。
#    - 生产会优先按结构切（markdown 标题/段落），固定字数是兜底策略。
#
# 2. 怎么让模型"看着资料回答"而不是自由发挥？
#    - system prompt 立规矩：只依据给定资料，资料没有就明说不知道，
#      并标注引用来源编号（可溯源是 RAG 相对微调的核心优势）。
#    - temperature 调低：检索问答要的是忠实转述，不是创造性。
#    - 对照组：同一个问题不给资料直接问，看模型如何"编"或拒答。
#
# 工程点：chunk 向量算一次就缓存到本地 JSON（模拟向量数据库的持久化），
# 第二次运行直接加载，不再花 embedding 的钱——离线/在线分离。

import hashlib
import json
import math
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
CHAT_MODEL = os.environ.get("MODEL", "qwen4-max")
EMBED_MODEL = "text-embedding-v4"
DIMENSIONS = 512

CHUNK_SIZE = 200   # 每个 chunk 的目标字数
OVERLAP = 50       # 相邻 chunk 重叠字数
TOP_K = 3          # 检索取前 3 个 chunk 拼 prompt
CACHE_PATH = ".cache/d09_vectors.json"

# 虚构的公司手册。里面的具体数字（15 天年假、500 元上限、40% 补贴）
# 都是模型训练数据里不可能有的"私有知识"——答对了只能是检索的功劳。
DOC = """星舟科技员工手册（2026 版）

第一章 考勤。公司实行弹性工作制，核心工作时间为上午十点到下午四点。
每月允许三次迟到豁免，超出部分按事假半天处理。居家办公需提前一天在
考勤系统报备，每周最多两天。

第二章 休假。转正员工每年享有十五天带薪年假，入职每满一年额外增加
一天，上限二十天。年假申请需提前三个工作日在 OA 系统提交，由直属
主管审批。病假需提供二级以上医院证明，全年带薪病假上限十天。

第三章 报销。出差住宿报销标准为每晚不超过五百元，一线城市上浮至
六百元，需提供发票原件。市内交通费实报实销，单日上限八十元。报销
单据须在费用发生后三十天内提交财务系统，逾期不予受理。

第四章 设备。新员工入职配发笔记本电脑一台，使用满三年可申请换新。
外设（键盘、显示器）可在两千元额度内自行选购后报销。设备人为损坏
需按折旧价赔偿，遗失须二十四小时内报备 IT 部门。

第五章 培训。每位员工每年有三天带薪学习假和一千五百元培训基金，
可用于购买课程、书籍或参加行业会议。内部技术分享每次计入半天学习
假额度，鼓励知识沉淀。"""

QUESTIONS = [
    "年假有多少天？怎么申请？",
    "出差住宿一晚最多能报多少钱？",
    "公司提供健身房补贴吗？",  # 资料里没有 → 考察"知之为知之"
]


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """固定字数滑窗切分：步长 = size - overlap，窗口间重叠 overlap 字。

    例：size=200, overlap=50 → 第 1 块 [0:200]，第 2 块 [150:350]…
    重叠保证跨边界的关键句至少完整出现在某一个 chunk 里。
    """
    step = size - overlap
    chunks = []
    start = 0
    while start < len(text):
        piece = text[start : start + size].strip()
        if piece:
            chunks.append(piece)
        start += step
    return chunks


def embed(texts: list[str]) -> list[list[float]]:
    """批量 embedding。text-embedding-v4 单次请求最多 10 条，
    超过就要分批——这是 D8 没踩到的真实接口约束。"""
    vectors = []
    for i in range(0, len(texts), 10):
        batch = texts[i : i + 10]
        resp = client.embeddings.create(
            model=EMBED_MODEL, input=batch, dimensions=DIMENSIONS, encoding_format="float"
        )
        vectors.extend(item.embedding for item in resp.data)
    return vectors


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b)))


def build_index(chunks: list[str]) -> list[list[float]]:
    """离线建库：有缓存直接读，没有才算 embedding 并落盘。

    缓存键 = 文档内容 + 模型 + 维度 的哈希：任何一个变了都必须重算，
    否则会拿旧向量空间的查询向量去比新文档向量（D8 讲过的混用陷阱）。
    """
    key = hashlib.md5(f"{DOC}|{EMBED_MODEL}|{DIMENSIONS}".encode()).hexdigest()
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH) as f:
            cache = json.load(f)
        if cache.get("key") == key:
            print(f"[建库] 命中缓存 {CACHE_PATH}，跳过 embedding")
            return cache["vectors"]

    vectors = embed(chunks)
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "w") as f:
        json.dump({"key": key, "vectors": vectors}, f)
    print(f"[建库] 已算 {len(vectors)} 个 chunk 向量并写入 {CACHE_PATH}")
    return vectors


def retrieve(question: str, chunks: list[str], doc_vecs: list[list[float]]) -> list[tuple[int, float]]:
    """在线检索：问题向量化 → 和全部 chunk 向量算余弦 → 降序取 top-k。"""
    qv = embed([question])[0]
    scored = [(i, cosine(qv, dv)) for i, dv in enumerate(doc_vecs)]
    return sorted(scored, key=lambda p: p[1], reverse=True)[:TOP_K]


def answer_with_rag(question: str, chunks: list[str], hits: list[tuple[int, float]]) -> str:
    """增强生成：把 top-k chunk 编号后拼进 prompt，让模型带引用作答。"""
    # 拼资料块：编号引用让答案可溯源，"资料N"是给模型的锚点
    context = "\n\n".join(f"[资料{i + 1}] {chunks[idx]}" for i, (idx, _) in enumerate(hits))
    messages = [
        {
            "role": "system",
            "content": (
                "你是公司制度问答助手。只依据用户消息中提供的资料回答，"
                "禁止使用资料之外的知识或猜测。资料中没有的信息就明确说"
                "“资料中没有提到”。回答末尾用 [资料N] 标注依据。"
            ),
        },
        {"role": "user", "content": f"{context}\n\n问题：{question}"},
    ]
    resp = client.chat.completions.create(
        model=CHAT_MODEL, messages=messages, temperature=0.1  # 忠实转述，压低随机性
    )
    return resp.choices[0].message.content


def answer_without_rag(question: str) -> str:
    """对照组：不给资料直接问私有知识，看模型编造还是拒答。"""
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": question}],
        temperature=0.1,
    )
    return resp.choices[0].message.content


def main() -> None:
    # ---- 离线：切分 + 建库 ----
    chunks = chunk_text(DOC, CHUNK_SIZE, OVERLAP)
    print(f"文档 {len(DOC)} 字 → {len(chunks)} 个 chunk（size={CHUNK_SIZE}, overlap={OVERLAP}）")
    doc_vecs = build_index(chunks)
    print()

    # ---- 对照实验只做一次：私有知识不给资料，模型只能瞎猜或拒答 ----
    print(f"问题：{QUESTIONS[0]}")
    print(f"  [无 RAG] {answer_without_rag(QUESTIONS[0])}\n")

    # ---- 在线：检索 + 增强生成 ----
    for question in QUESTIONS:
        hits = retrieve(question, chunks, doc_vecs)
        print(f"问题：{question}")
        print("  [检索命中]")
        for idx, score in hits:
            # 只展示 chunk 首行，完整内容太长
            preview = chunks[idx].replace("\n", " ")[:40]
            print(f"    {score:.3f}  chunk#{idx}  {preview}…")
        print(f"  [RAG 回答] {answer_with_rag(question, chunks, hits)}\n")

    print("观察：15 天年假、500/600 元上限这些私有数字答对，靠的是检索；")
    print("资料没提的健身房补贴，模型按规矩拒答而不是编造——这就是接地（grounding）。")


if __name__ == "__main__":
    main()