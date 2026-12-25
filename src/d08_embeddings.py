# D8 Embedding 与向量检索（Python 版）—— RAG 的地基
# 运行：.venv/bin/python src/d08_embeddings.py
#
# 为什么需要 RAG（Retrieval-Augmented Generation，检索增强生成）：
#   LLM 只知道训练数据里的公开知识，不知道你的私有文档（内部 wiki、
#   产品手册、代码库）。把知识"教"给模型有两条路：
#     微调（fine-tuning）：改模型权重。贵、慢、知识更新要重训。
#     RAG：不改模型，提问前先从文档库里"检索"出相关片段，
#          拼进 prompt 让模型"看着资料回答"。便宜、实时、可溯源。
#   RAG = 检索（今天 D8）+ 生成（D9 拼 prompt 回答）。
#
# 检索怎么做到"语义匹配"而不是关键词匹配？靠 embedding：
#   embedding 模型把一段文本压成一个浮点数向量（几百~几千维），
#   语义相近的文本 → 向量方向相近。"请假流程"和"年假怎么申请"
#   几乎没有共同关键词，但向量夹角很小。
#   相似度通常用余弦相似度（cosine similarity）衡量：
#     cos = (a·b) / (|a|·|b|)，取值 [-1, 1]，越接近 1 越相关。
#   只看方向不看长度——文本长短不影响语义方向。
#
# 本文件做一个最小检索器：
#   1. 离线：把 8 条文档批量转成向量（生产中这一步存入向量数据库）
#   2. 在线：把用户问题转成向量，和所有文档向量算余弦，取 top-k
#   3. 对照：同一问题用"关键词重合度"检索，看语义检索赢在哪
#
# 工程要点：
#   - 文档和查询必须用【同一个】embedding 模型，不同模型的向量空间
#     互不兼容，混用等于拿中文拼音查英文字典。
#   - 这里暴力遍历算相似度，O(N)，8 条文档毫无压力；百万级文档要用
#     向量数据库/ANN 索引（FAISS、pgvector、Milvus），D10 再上。
#   - embedding 比 chat 便宜一个数量级，文档向量算一次可永久复用，
#     每次提问只花 1 次查询向量的钱。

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

# embedding 用专用模型，不是对话模型。text-embedding-v4 支持自定义维度
# （dimensions 参数），维度越小存储/计算越省，精度略降——512 是常用折中。
EMBED_MODEL = "text-embedding-v4"
DIMENSIONS = 512

# 模拟一个"公司员工手册"文档库。每条是一个 chunk（片段）——
# 真实 RAG 要先把长文档切成 chunk（D9 讲切分策略），这里直接给短条目。
DOCS = [
    "新员工入职当天到前台领取工卡和电脑，并在内网完成账号激活。",
    "年假申请需提前三个工作日在 OA 系统提交，由直属主管审批。",
    "出差住宿报销标准为每晚不超过 500 元，需提供发票原件。",
    "办公区无线网络名称是 Staff-WiFi，密码每月一号自动更换。",
    "公司每年十月组织全员体检，可在健康平台自选套餐。",
    "每周三、周五支持居家办公，需提前一天在考勤系统报备。",
    "会议室通过内网日历预订，超过 15 分钟未签到自动释放。",
    "工资每月 10 日发放，工资条可在人事自助平台查询下载。",
]

# 三个查询刻意避开文档原词，专考"语义"而不是"字面"：
#   Q1 "休假" vs 文档里的"年假"；Q2 "无线网" vs "WiFi"；Q3 "薪酬" vs "工资"
QUERIES = [
    "我想休假几天，要走什么手续？",
    "办公室连无线网用什么密码？",
    "薪酬什么时候到账，明细去哪看？",
]

TOP_K = 3  # 检索返回前 3 条，供后续（D9）拼进 prompt


def embed(texts: list[str]) -> list[list[float]]:
    """批量把文本转成向量。input 传列表即可一次转多条（省请求次数）。

    返回顺序和输入顺序一一对应（靠响应里的 index 字段保证，
    这里 SDK 已按序排好）。每条向量是 DIMENSIONS 个浮点数。
    """
    resp = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts,
        dimensions=DIMENSIONS,
        encoding_format="float",  # 另一种是 base64，传输更省但要先解码
    )
    return [item.embedding for item in resp.data]


def cosine(a: list[float], b: list[float]) -> float:
    """余弦相似度：点积 / 两向量模长之积。纯 Python 手写一遍帮助理解，
    生产里用 numpy 一行搞定：a @ b / (norm(a) * norm(b))。"""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    return dot / (norm_a * norm_b)


def vector_search(query_vec: list[float], doc_vecs: list[list[float]]) -> list[tuple[int, float]]:
    """暴力检索：和每条文档向量算余弦，按分数降序返回 (文档下标, 分数)。"""
    scored = [(i, cosine(query_vec, dv)) for i, dv in enumerate(doc_vecs)]
    return sorted(scored, key=lambda pair: pair[1], reverse=True)


def keyword_search(query: str) -> list[tuple[int, float]]:
    """对照组：最朴素的关键词检索——按"字符二元组重合数"打分。
    中文没有空格分词，用 bigram（相邻两字）近似关键词，
    例如"休假手续"→{休假, 假手, 手续}。这是传统搜索引擎的思路。"""
    q_grams = {query[i : i + 2] for i in range(len(query) - 1)}
    scored = []
    for i, doc in enumerate(DOCS):
        d_grams = {doc[j : j + 2] for j in range(len(doc) - 1)}
        scored.append((i, float(len(q_grams & d_grams))))  # 交集大小当分数
    return sorted(scored, key=lambda pair: pair[1], reverse=True)


def main() -> None:
    print(f"embedding 模型: {EMBED_MODEL}（{DIMENSIONS} 维）")

    # ---- 第 1 步（离线）：文档向量化。生产中结果持久化，不必每次重算 ----
    doc_vecs = embed(DOCS)
    v = doc_vecs[0]
    print(f"已向量化 {len(doc_vecs)} 条文档，每条 {len(v)} 维")
    print(f"向量长这样（前 5 个数）: {[round(x, 4) for x in v[:5]]}\n")

    # ---- 第 2 步（在线）：查询向量化 + 相似度排序，并与关键词检索对照 ----
    query_vecs = embed(QUERIES)  # 查询也批量转，一次请求
    for query, qv in zip(QUERIES, query_vecs):
        print(f"问题：{query}")

        kw_top = keyword_search(query)[0]
        print(f"  [关键词检索 top1] ({kw_top[1]:.0f} 个重合词) {DOCS[kw_top[0]]}")

        print(f"  [向量检索 top{TOP_K}]")
        for idx, score in vector_search(qv, doc_vecs)[:TOP_K]:
            print(f"    {score:.3f}  {DOCS[idx]}")
        print()

    print("观察：关键词检索靠字面重合，遇到同义改写就抓瞎；")
    print("向量检索理解语义，'休假'能找到'年假'，'薪酬'能找到'工资'。")
    print("下一步（D9）：把 top-k 文档拼进 prompt，让 LLM 看着资料回答。")


if __name__ == "__main__":
    main()