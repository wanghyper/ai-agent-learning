# D11 检索质量模块 —— 混合检索 + 重排（P2 交付物会 import）
#
# 纯向量检索的短板（D8 只秀了长处，今天补全认知）：
#   embedding 把文本压成"语义均值"，对【精确记号】不敏感——
#   错误码 ERR-4032 和 ERR-5011、型号 M403dn 和 M405d，
#   句子结构一样，向量几乎重合，检索会张冠李戴。
#   而这恰恰是关键词检索的强项：记号精确命中，一字不差。
#
# 所以生产 RAG 标配是【混合检索（hybrid search）】：
#   向量路：语义泛化（"休假"→"年假"）
#   关键词路（BM25）：精确记号、专有名词、低频词
#   两路各出一个排名，再融合成一个。
#
# 融合用 RRF（Reciprocal Rank Fusion，倒数排名融合）：
#   score(d) = Σ 1/(k + rank_i(d))，k 常取 60
#   只用【排名】不用原始分数——BM25 分数无上界、余弦在 [-1,1]，
#   量纲完全不同没法直接加权求和；排名是无量纲的，天然可比。
#
# 融合之后还可选【重排（rerank）】：
#   检索用的 embedding 是 bi-encoder：query 和 doc 各自独立编码，
#   快（doc 向量可预计算）但粗——两者没发生过交互。
#   rerank 是 cross-encoder：query+doc 拼一起过模型做联合注意力，
#   精度高一截，但每个候选都要现算，贵，只配给 top 10~50 用。
#   生产用专用重排模型（gte-rerank、bge-reranker、Cohere Rerank）；
#   这里用 LLM 打分代替——零额外设施，学习/低 QPS 场景够用，
#   顺带复用 D4 的结构化输出。
#
# 完整漏斗：全库 --向量+BM25--> topN --RRF--> topM --rerank--> topK --> prompt

import json
import math
import re
from collections import Counter, defaultdict


def tokenize(text: str) -> list[str]:
    """中英混合分词（无第三方依赖的够用版）：
    - 英文/数字/连字符串整体保留并转小写 → "ERR-4032" 是一个完整 token，
      这是关键词路能精确命中错误码的关键
    - 中文按相邻两字（bigram）切，同 D8 的朴素近似
    生产中文会用 jieba 等分词器，BM25 公式不变。"""
    tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", text)]
    zh = re.sub(r"[^一-鿿]", "", text)
    tokens.extend(zh[i : i + 2] for i in range(len(zh) - 1))
    return tokens


class BM25Index:
    """BM25：TF-IDF 的工业标准升级版（Elasticsearch 默认打分就是它）。
    相比朴素"重合词计数"（D8 对照组），多了两个饱和修正：
    - 词频饱和：一个词出现 10 次不该比 1 次相关 10 倍（k1 控制）
    - 长度归一：长文档天然词多，要按长度打折（b 控制）
    - IDF：稀有词权重高——"ERR-4032" 只在 1 篇出现，命中即强信号；
      "的"到处都有，命中了也不值钱
    """

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.doc_tokens = [tokenize(d) for d in docs]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avgdl = sum(self.doc_len) / self.n
        self.tf = [Counter(t) for t in self.doc_tokens]  # 每篇的词频表
        df: Counter = Counter()
        for t in self.doc_tokens:
            df.update(set(t))  # 文档频率：多少篇文档含这个词（每篇只计 1 次）
        self.df = df

    def _idf(self, term: str) -> float:
        # +0.5 是平滑项，防止 df=0 或 df=N 时取到无穷/负数
        df = self.df.get(term, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """返回 [(文档下标, BM25 分数)] 降序。分数无上界，只用于排序。"""
        q_terms = tokenize(query)
        scores = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for term in q_terms:
                if term not in tf:
                    continue
                freq = tf[term]
                # 词频饱和 + 长度归一后的加权得分
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                s += self._idf(term) * freq * (self.k1 + 1) / (freq + norm)
            scores.append((i, s))
        return sorted(scores, key=lambda p: p[1], reverse=True)[:top_k]


def rrf_fuse(rank_lists: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """RRF 融合多路排名。入参是若干"文档下标按相关性降序"的列表。
    k=60 是论文默认值：压平头部差距，第 1 名和第 3 名分差不悬殊，
    让"两路都靠前"的文档稳赢"单路第一"的文档。"""
    scores: dict[int, float] = defaultdict(float)
    for ranks in rank_lists:
        for rank, idx in enumerate(ranks, start=1):
            scores[idx] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda p: p[1], reverse=True)


def llm_rerank(
    client, model: str, query: str, passages: list[str], top_k: int = 3
) -> list[tuple[int, float]]:
    """LLM 当 cross-encoder 用：query 和每个候选在同一次注意力里被
    联合审视，输出 0~10 相关分。返回 [(候选下标, 分数)] 降序 top_k。
    复用 D4 的 JSON mode 保证输出可解析。"""
    numbered = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages))
    resp = client.chat.completions.create(
        model=model,
        temperature=0,  # 打分要稳定可复现
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "你是检索重排器。给每个候选段落相对用户问题的相关性打分："
                    "10=直接回答问题，5=主题相关但答非所问，0=完全无关。"
                    '只输出 JSON：{"results": [{"index": 段落编号, "score": 分数}, ...]}'
                ),
            },
            {"role": "user", "content": f"问题：{query}\n\n候选段落：\n{numbered}"},
        ],
    )
    results = json.loads(resp.choices[0].message.content)["results"]
    ranked = sorted(results, key=lambda r: r["score"], reverse=True)
    return [(r["index"], float(r["score"])) for r in ranked[:top_k]]