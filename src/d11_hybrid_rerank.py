# D11 混合检索 + 重排演示（Python 版）
# 运行：.venv/bin/python -m src.d11_hybrid_rerank
#
# 三个实验，对应检索漏斗的三层：
#   实验1 精确记号问题（错误码）→ 看向量路的短板、BM25 路的补位
#   实验2 语义改写问题（无共同关键词）→ 看 BM25 的短板、向量路的补位
#   实验3 混合召回 top5 → LLM rerank 精排 → 看排序质量再上一层
#
# 结论预告：两路互补，RRF 融合后两类问题都稳；rerank 负责把
# "主题相关但答非所问"的候选压下去，把"直接回答"的顶上来。

import math
import os
import sys
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

from src.rag_retrieval import BM25Index, llm_rerank, rrf_fuse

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

# IT 服务台 FAQ。故意放三条句式几乎一样、只有错误码不同的条目——
# 这是 embedding 的"语义均值"最容易翻车的地形。
DOCS = [
    "错误码 ERR-4032：VPN 证书已过期。请到软件中心重新下载并安装证书，然后重新连接。",
    "错误码 ERR-5011：账号因密码错误次数过多被锁定。请拨打 IT 服务台 4001 解锁。",
    "错误码 ERR-7008：磁盘空间不足。请清理临时文件，或在软件中心申请磁盘扩容。",
    "远程办公访问内网需安装公司 VPN 客户端，在软件中心下载，使用工号登录。",
    "会议室投影仪用 HDMI 线连接，无线投屏需输入屏幕上显示的投屏码。",
    "邮箱签名模板在内网品牌页下载，须包含姓名、职位和联系方式。",
    "新员工邮箱账号在入职当天自动开通，初始密码通过短信发送到本人手机。",
    "笔记本电脑蓝屏先尝试强制重启，反复出现请备份数据后送 IT 检修。",
]


def embed(texts: list[str]) -> list[list[float]]:
    resp = client.embeddings.create(
        model=EMBED_MODEL, input=texts, dimensions=DIMENSIONS, encoding_format="float"
    )
    return [item.embedding for item in resp.data]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b)))


def vector_rank(qv: list[float], doc_vecs: list[list[float]], top_k: int) -> list[int]:
    scored = sorted(
        range(len(doc_vecs)), key=lambda i: cosine(qv, doc_vecs[i]), reverse=True
    )
    return scored[:top_k]


def show(title: str, indices: list[int], scores: Optional[list[float]] = None) -> None:
    print(f"  {title}")
    for j, i in enumerate(indices):
        s = f"{scores[j]:.2f}  " if scores else ""
        print(f"    {s}#{i} {DOCS[i][:38]}…")


def compare(query: str, qv: list[float], doc_vecs: list[list[float]], bm25: BM25Index) -> list[int]:
    """跑三路检索并打印对照，返回 RRF 融合后的下标排名。"""
    print(f"问题：{query}")
    v_rank = vector_rank(qv, doc_vecs, 3)
    show("[向量 top3]", v_rank)

    b_hits = bm25.search(query, top_k=3)
    show("[BM25 top3]", [i for i, _ in b_hits], [s for _, s in b_hits])

    # 融合用更长的候选列表（top5），给"两路都中游"的文档留翻盘空间
    fused = rrf_fuse([vector_rank(qv, doc_vecs, 5), [i for i, _ in bm25.search(query, 5)]])
    fused_rank = [i for i, _ in fused]
    show("[RRF 融合 top3]", fused_rank[:3])
    print()
    return fused_rank


def main() -> None:
    doc_vecs = embed(DOCS)
    bm25 = BM25Index(DOCS)
    print(f"语料 {len(DOCS)} 条，向量 {DIMENSIONS} 维，BM25 词表 {len(bm25.df)} 个 token\n")

    # ---- 实验1：精确记号。三条错误码条目句式雷同，向量难分伯仲；
    #      BM25 里 "err-4032" 是完整 token 且 IDF 极高，一击命中 ----
    q1 = "ERR-4032 怎么处理？"
    # ---- 实验2：语义改写。和正确条目几乎无字面重合，BM25 抓瞎 ----
    q2 = "在家办公连不上公司内部系统怎么办？"
    q1_vec, q2_vec = embed([q1, q2])
    compare(q1, q1_vec, doc_vecs, bm25)
    compare(q2, q2_vec, doc_vecs, bm25)

    # ---- 实验3：rerank。混合召回 top5 交给 LLM 精排 ----
    q3 = "VPN 证书过期了怎么解决？"
    fused = compare(q3, embed([q3])[0], doc_vecs, bm25)
    top5 = fused[:5]
    reranked = llm_rerank(client, CHAT_MODEL, q3, [DOCS[i] for i in top5], top_k=3)
    print("  [LLM rerank top3]（0~10 相关分）")
    for local_idx, score in reranked:
        print(f"    {score:.0f}分  #{top5[local_idx]} {DOCS[top5[local_idx]][:38]}…")
    print()
    print("观察：错误码问题 BM25 补位，语义改写问题向量补位，RRF 两头通吃；")
    print("rerank 用联合注意力把'直接回答'的条目顶到第一，压掉'主题相关'的陪跑。")


if __name__ == "__main__":
    main()