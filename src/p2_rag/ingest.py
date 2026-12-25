# P2 建库：扫描文档目录 → 增量同步进向量库。
# doc_id 用相对路径，天然唯一且能当引用出处展示。

import sys
from pathlib import Path

from src.rag_store import VectorStore, chunk_markdown

SUFFIXES = {".md", ".txt"}


def sync_store(store: VectorStore, docs_dir: str) -> None:
    """把目录下所有 md/txt 同步进库。add_document 是 upsert + 哈希增量：
    没改过的文件零 embedding 调用，改过的只重算变更 chunk（D10 机制）。"""
    root = Path(docs_dir)
    if not root.is_dir():
        sys.exit(f"文档目录不存在：{docs_dir}")
    paths = sorted(p for p in root.rglob("*") if p.suffix in SUFFIXES)
    if not paths:
        sys.exit(f"{docs_dir} 下没有 .md/.txt 文件")
    for p in paths:
        doc_id = str(p.relative_to(root))
        # md 用结构感知切分（D14 修复），txt 退回固定滑窗
        chunker = chunk_markdown if p.suffix == ".md" else None
        reused, embedded = store.add_document(
            doc_id, p.read_text(encoding="utf-8"), chunker=chunker
        )
        print(f"  [建库] {doc_id}: 复用 {reused} chunk，新算 {embedded} chunk")