# P2 入口：建库 + 交互问答。
# 用法：python -m src.p2_rag [文档目录] [--rerank]
#   文档目录默认 docs/；--rerank 开启 LLM 精排（更准但每问多一次调用）

import argparse
import sys

from src.rag_store import VectorStore

from .answer import answer
from .config import DEFAULT_DOCS_DIR, STORE_PATH
from .ingest import sync_store
from .retrieve import HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="文档 RAG 问答 CLI")
    parser.add_argument("docs_dir", nargs="?", default=DEFAULT_DOCS_DIR)
    parser.add_argument("--rerank", action="store_true", help="开启 LLM 重排")
    args = parser.parse_args()

    store = VectorStore(STORE_PATH)
    print(f"文档目录：{args.docs_dir}（rerank={'开' if args.rerank else '关'}）")
    sync_store(store, args.docs_dir)
    retriever = HybridRetriever(store)
    print(f"库状态：{store.stats()}")
    print("输入问题开始问答，exit 退出")

    while True:
        print("\n你> ", end="", flush=True)
        line = sys.stdin.readline()
        if not line:
            break
        question = line.strip()
        if question == "exit":
            break
        if not question:
            continue
        hits = retriever.search(question, rerank=args.rerank)
        print(f"AI> {answer(question, hits)}")
        # 溯源面板：答案之外永远展示原始出处，方便人工核对（D12 习惯）
        for i, h in enumerate(hits):
            preview = h["text"][:30].replace("\n", " ")
            print(f"  [资料{i + 1}] {h['doc_id']}#{h['chunk_idx']}  {preview}…")


if __name__ == "__main__":
    main()