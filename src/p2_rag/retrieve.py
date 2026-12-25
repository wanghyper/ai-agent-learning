# P2 检索：向量 + BM25 双路召回 → RRF 融合 → 可选 LLM rerank（D11 漏斗）。
#
# 对齐问题：向量路在 VectorStore 里（返回 doc_id+chunk_idx），
# BM25 路在 chunk 列表上（返回下标）。用 (doc_id, chunk_idx) → 位置
# 的映射把两路统一到同一坐标系，才能喂给 RRF。

from src.rag_retrieval import BM25Index, llm_rerank, rrf_fuse
from src.rag_store import VectorStore

from .config import CANDIDATES, CHAT_MODEL, TOP_K, client


class HybridRetriever:
    def __init__(self, store: VectorStore):
        self._store = store
        self._chunks = store.chunks()
        # 空库时 BM25 不建（avgdl 会除零），search 直接返回空
        self._bm25 = BM25Index([c["text"] for c in self._chunks]) if self._chunks else None
        self._pos = {(c["doc_id"], c["chunk_idx"]): i for i, c in enumerate(self._chunks)}

    def search(self, query: str, rerank: bool = False) -> list[dict]:
        if not self._chunks:
            return []
        v_hits = self._store.search(query, top_k=CANDIDATES)
        v_rank = [self._pos[(h["doc_id"], h["chunk_idx"])] for h in v_hits]
        b_rank = [i for i, _ in self._bm25.search(query, top_k=CANDIDATES)]
        fused = [i for i, _ in rrf_fuse([v_rank, b_rank])]

        if rerank:
            # 融合 top5 交给 cross-encoder 精排回 top3
            passages = [self._chunks[i]["text"] for i in fused[:CANDIDATES]]
            order = llm_rerank(client, CHAT_MODEL, query, passages, top_k=TOP_K)
            fused = [fused[j] for j, _ in order]
        return [self._chunks[i] for i in fused[:TOP_K]]