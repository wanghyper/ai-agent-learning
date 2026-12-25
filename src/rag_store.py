# D10 可复用向量库模块 —— P2 的地基（会被后续 RAG 交付物直接 import）
#
# D9 的建库/检索是写死在脚本里的一次性流程，今天抽成 VectorStore 类，
# 补上生产向量库的四个基本能力：
#
#   1. 多文档管理：add_document / delete_document，按 doc_id 隔离
#   2. 持久化：整个库落盘 JSON，进程重启不丢（D9 只缓存了单文档向量）
#   3. 增量索引：按 chunk 内容哈希判断新旧，只对新/变更的 chunk 调
#      embedding，没变的直接复用旧向量——省钱的关键工程手段
#   4. 元数据过滤：search 可按 doc_id 缩小范围（先过滤再算分，
#      生产向量库的 metadata filter 就是这个思路）
#
# 规模边界（为什么这样写够用，什么时候要换）：
#   检索是暴力 O(N) 余弦。1 万 chunk × 512 维在纯 Python 里也就是
#   毫秒~几十毫秒级，学习/小项目完全够。百万级才需要 ANN 近似索引
#   （HNSW/IVF：牺牲一点召回率换几个数量级的速度），届时换
#   FAISS / pgvector / Milvus，本类的接口可以原样保留只换实现。

import hashlib
import json
import math
import os
import re
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

CHUNK_SIZE = 200
OVERLAP = 50
EMBED_MODEL = "text-embedding-v4"
DIMENSIONS = 512


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """固定字数滑窗切分（同 D9）：步长 size-overlap，重叠防边界切断关键句。"""
    step = size - overlap
    chunks = []
    start = 0
    while start < len(text):
        piece = text[start : start + size].strip()
        if piece:
            chunks.append(piece)
        start += step
    return chunks


def chunk_markdown(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """结构感知切分：按 markdown 标题切section，chunk 带上标题路径前缀。
    修复 D12 抓到的幻觉：固定字数切分会把"年假流程"和"病假规定"切进
    同一 chunk，模型张冠李戴。按标题切保证一个 chunk 不跨主题，
    标题前缀（如"员工手册 > 休假"）又给模型提供了归属锚点。
    section 超长时内部退回滑窗切分兜底。"""
    sections: list[tuple[list[str], str]] = []
    path: list[str] = []
    buf: list[str] = []
    for line in text.split("\n"):
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            if any(l.strip() for l in buf):
                sections.append((list(path), "\n".join(buf).strip()))
            level = len(m.group(1))
            path = path[: level - 1] + [m.group(2)]  # 维护标题层级栈
            buf = []
        else:
            buf.append(line)
    if any(l.strip() for l in buf):
        sections.append((list(path), "\n".join(buf).strip()))

    chunks = []
    for headings, body in sections:
        prefix = " > ".join(headings)
        pieces = [body] if len(body) <= size else chunk_text(body, size, overlap)
        for piece in pieces:
            chunks.append(f"{prefix}\n{piece}" if prefix else piece)
    return chunks


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b)))


class VectorStore:
    """JSON 持久化的迷你向量库。records 每条 = 一个 chunk：
    {doc_id, chunk_idx, text, hash, vector}"""

    def __init__(self, path: str):
        load_dotenv(".env")
        api_key = os.environ.get("DASHSCOPE_API_KEY")
        if not api_key:
            raise RuntimeError("缺少 DASHSCOPE_API_KEY")
        self._client = OpenAI(
            api_key=api_key,
            base_url=os.environ.get(
                "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
            ),
        )
        self._path = path
        self._records: list[dict] = []
        if os.path.exists(path):
            with open(path) as f:
                self._records = json.load(f)["records"]

    # ---------- 内部工具 ----------

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """批量 embedding，单请求上限 10 条自动分批。"""
        vectors = []
        for i in range(0, len(texts), 10):
            resp = self._client.embeddings.create(
                model=EMBED_MODEL,
                input=texts[i : i + 10],
                dimensions=DIMENSIONS,
                encoding_format="float",
            )
            vectors.extend(item.embedding for item in resp.data)
        return vectors

    @staticmethod
    def _hash(doc_id: str, idx: int, text: str) -> str:
        # chunk 指纹：文档内位置 + 内容 + 模型 + 维度。任何一项变了
        # 指纹就变，旧向量作废（不同模型的向量空间不可混比）。
        return hashlib.md5(f"{doc_id}|{idx}|{text}|{EMBED_MODEL}|{DIMENSIONS}".encode()).hexdigest()

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self._path) or ".", exist_ok=True)
        with open(self._path, "w") as f:
            json.dump({"records": self._records}, f, ensure_ascii=False)

    # ---------- 对外接口 ----------

    def add_document(self, doc_id: str, text: str, chunker=None) -> tuple[int, int]:
        """upsert 一篇文档：先删旧 chunk 再写入新 chunk。
        哈希相同的 chunk 复用旧向量，只对新增/变更的调 embedding。
        chunker 可换切分策略（如 chunk_markdown），换策略后哈希全变、
        自动全量重算——指纹机制天然保证不会混用新旧切分的向量。
        返回 (复用数, 新算数)，方便观察增量索引省了多少。"""
        old = {r["hash"]: r["vector"] for r in self._records if r["doc_id"] == doc_id}
        self._records = [r for r in self._records if r["doc_id"] != doc_id]

        chunks = (chunker or chunk_text)(text)
        reused, pending = [], []  # pending: (新 record, 文本)
        for idx, chunk in enumerate(chunks):
            h = self._hash(doc_id, idx, chunk)
            record = {"doc_id": doc_id, "chunk_idx": idx, "text": chunk, "hash": h}
            if h in old:
                record["vector"] = old[h]
                reused.append(record)
            else:
                pending.append(record)

        for record, vec in zip(pending, self._embed([r["text"] for r in pending])):
            record["vector"] = vec

        self._records.extend(reused + pending)
        self._save()
        return len(reused), len(pending)

    def delete_document(self, doc_id: str) -> int:
        """按 doc_id 整篇删除，返回删掉的 chunk 数。"""
        before = len(self._records)
        self._records = [r for r in self._records if r["doc_id"] != doc_id]
        self._save()
        return before - len(self._records)

    def search(
        self, query: str, top_k: int = 3, doc_id: Optional[str] = None
    ) -> list[dict]:
        """语义检索。doc_id 不为空则先过滤再算分（元数据过滤）。
        返回 [{doc_id, chunk_idx, text, score}]，按分数降序。"""
        candidates = self._records
        if doc_id is not None:
            candidates = [r for r in candidates if r["doc_id"] == doc_id]
        if not candidates:
            return []
        qv = self._embed([query])[0]
        scored = [
            {
                "doc_id": r["doc_id"],
                "chunk_idx": r["chunk_idx"],
                "text": r["text"],
                "score": cosine(qv, r["vector"]),
            }
            for r in candidates
        ]
        return sorted(scored, key=lambda hit: hit["score"], reverse=True)[:top_k]

    def chunks(self) -> list[dict]:
        """返回不含向量的 chunk 元数据，供外部建 BM25 索引/对齐排名。"""
        return [
            {"doc_id": r["doc_id"], "chunk_idx": r["chunk_idx"], "text": r["text"]}
            for r in self._records
        ]

    def stats(self) -> dict:
        docs = sorted({r["doc_id"] for r in self._records})
        return {"documents": docs, "chunks": len(self._records)}