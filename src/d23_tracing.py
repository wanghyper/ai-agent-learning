# D23 demo：给 P2 问答链路埋点，看 span 树
# 运行：.venv/bin/python -m src.d23_tracing
#
# 埋点三层：rag.query（根）→ retrieve.hybrid / generate → llm.chat（带 token）。
# 外加一条故意失败的 span：验证"记录异常但不吞异常"。
# 产出的 .cache/traces.jsonl 是 D24 成本/延迟分析的原料。

from src.p2_rag.answer import answer
from src.p2_rag.config import DEFAULT_DOCS_DIR, STORE_PATH
from src.p2_rag.ingest import sync_store
from src.p2_rag.retrieve import HybridRetriever
from src.rag_store import VectorStore
from src.tracing import Tracer, load_spans, print_tree


def main() -> None:
    store = VectorStore(STORE_PATH)
    sync_store(store, DEFAULT_DOCS_DIR)
    retriever = HybridRetriever(store)

    runs = []
    for i, q in enumerate(["年假最多能休多少天？", "公司有健身房补贴吗？"], 1):
        run_id = f"d23-q{i}"
        tracer = Tracer(run_id)
        with tracer.span("rag.query", question=q):
            with tracer.span("retrieve.hybrid", top_k=3):
                hits = retriever.search(q)
            with tracer.span("generate"):
                ans = answer(q, hits, tracer=tracer)  # 内部 llm.chat 自动挂到 generate 下
        print(f"Q: {q}\nA: {ans}\n")
        runs.append(run_id)

    # 异常 span：错误记进 JSONL 后原样抛出，业务侧该捕获捕获
    tracer = Tracer("d23-err")
    try:
        with tracer.span("tool.demo", args={"x": 1}):
            raise ValueError("演示异常：工具执行失败")
    except ValueError:
        pass
    runs.append("d23-err")

    spans = load_spans()
    for run_id in runs:
        print_tree(spans, run_id)
    print("\n原始 span 已追加 .cache/traces.jsonl（一行一条，可 jq 分析）")


if __name__ == "__main__":
    main()