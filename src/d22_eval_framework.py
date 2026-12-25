# D22 demo：通用评估框架给 P2 管线"同卷考试"
# 运行：.venv/bin/python -m src.d22_eval_framework
#
# D12 的评估和管线写死在一起；今天换用 src/evals.py 框架：
# P2 只需交出 retrieve/answer 两个函数，框架负责跑题、算分、出报告。
# 对照两套配置：hybrid vs hybrid+rerank —— rerank 多花一次 LLM 调用，
# 指标到底涨没涨？让数据决定要不要为精排买单（评估驱动决策）。

from src.d12_rag_evals import TESTSET  # 黄金集复用：尺子必须稳定，不能每次换题
from src.evals import EvalCase, render, run_eval, save_reports
from src.p2_rag.answer import answer
from src.p2_rag.config import CHAT_MODEL, DEFAULT_DOCS_DIR, STORE_PATH, client
from src.p2_rag.ingest import sync_store
from src.p2_rag.retrieve import HybridRetriever
from src.rag_store import VectorStore

REPORT_PATH = ".cache/d22_report.json"


def main() -> None:
    store = VectorStore(STORE_PATH)
    sync_store(store, DEFAULT_DOCS_DIR)  # 哈希增量：没改过的文档零 embedding 调用
    retriever = HybridRetriever(store)
    # D12 的 dict 测试集展开成 EvalCase。注意 doc_id 口径：
    # P2 建库用文件名（handbook.md），黄金集标注用 stem（handbook），
    # 适配层负责对齐——标注口径和被评系统不一致是评估框架最常见的暗坑。
    cases = [
        EvalCase(**{**item,
                    "expect_doc": f"{item['expect_doc']}.md" if item["expect_doc"] else None})
        for item in TESTSET
    ]
    print(f"测试集 {len(cases)} 题（含 1 负例），管线：P2 RAG\n")

    reports = []
    for name, rerank in [("hybrid", False), ("hybrid+rerank", True)]:
        report = run_eval(
            name, cases,
            # 默认参数固化本轮 rerank，避免闭包引用循环变量的经典坑
            lambda q, r=rerank: retriever.search(q, rerank=r),
            answer, client, CHAT_MODEL,
        )
        render(report)
        reports.append(report)

    save_reports(reports, REPORT_PATH)
    a, b = (r.summary() for r in reports)
    print(f"结论：rerank 后 Hit@k {a['hit@k']:.0%}→{b['hit@k']:.0%}，"
          f"MRR {a['mrr@k']:.3f}→{b['mrr@k']:.3f}，忠实 {a['faithful']}→{b['faithful']}")
    print(f"报告已存 {REPORT_PATH}（D24 趋势分析 / 回归基线）")


if __name__ == "__main__":
    main()