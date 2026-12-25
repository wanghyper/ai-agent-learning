# D14 P2 收尾（Python 版）—— 评估发现问题 → 修复 → 指标验证的闭环
# 运行：.venv/bin/python -m src.d14_chunking_eval
#
# D12 的评估抓到一个真实幻觉：固定字数切分把"年假审批流程"和
# "病假规定"切进同一 chunk，模型把年假流程安到病假头上。
# 今天落实修复并验证：
#
#   修复：结构感知切分（chunk_markdown）——按 markdown 标题切 section，
#         chunk 带标题路径前缀（"员工手册 > 休假"），一个 chunk 不跨主题
#   验证：同一黄金测试集（复用 D12 的 TESTSET/裁判），两套切分同卷考试，
#         对比检索指标 + 生成忠实度，重点看病假题是否翻案
#
# 这就是评估驱动开发的完整闭环：不是"感觉修好了"，是指标说话。
# P2 交付物的 ingest 已同步切换：md 走结构感知，txt 退回滑窗。

from pathlib import Path

from src.d12_rag_evals import TESTSET, embed, generate, is_hit, judge
from src.rag_retrieval import BM25Index, rrf_fuse
from src.rag_store import chunk_markdown, chunk_text, cosine

DOCS_DIR = Path("docs")
TOP_K = 3


def build(chunks: list[dict]):
    vecs = embed([c["text"] for c in chunks])
    bm25 = BM25Index([c["text"] for c in chunks])
    return vecs, bm25


def retrieve(question, chunks, vecs, bm25) -> list[int]:
    qv = embed([question])[0]
    v_rank = sorted(range(len(vecs)), key=lambda i: cosine(qv, vecs[i]), reverse=True)[:5]
    b_rank = [i for i, _ in bm25.search(question, top_k=5)]
    return [i for i, _ in rrf_fuse([v_rank, b_rank])][:TOP_K]


def eval_chunking(name: str, chunks: list[dict]) -> None:
    vecs, bm25 = build(chunks)
    print(f"== {name}：{len(chunks)} chunk ==")

    hits, rr, n = 0, 0.0, 0
    for item in TESTSET:
        if item["expect_doc"] is None:
            continue
        n += 1
        rank = is_hit(chunks, retrieve(item["question"], chunks, vecs, bm25), item)
        hits += rank > 0
        rr += 1 / rank if rank else 0
    print(f"  检索：Hit@3 = {hits}/{n}，MRR@3 = {rr / n:.3f}")

    covered_total, points_total, faithful_n, judged_n = 0, 0, 0, 0
    for item in TESTSET:
        indices = retrieve(item["question"], chunks, vecs, bm25)
        context = "\n".join(chunks[i]["text"] for i in indices)
        answer = generate(item["question"], chunks, indices)
        verdict = judge(item, context, answer)
        if item["expect_doc"] is None:
            print(f"  负例拒答：{'正确' if verdict['refused'] else '失败'}")
            continue
        judged_n += 1
        covered_total += len(verdict["covered"])
        points_total += len(item["key_points"])
        faithful_n += verdict["faithful"]
        if not verdict["faithful"]:
            print(f"  [幻觉] {item['question']}：{verdict['reason']}")
        if "病假" in item["question"]:
            mark = "忠实" if verdict["faithful"] else "仍有幻觉"
            print(f"  病假题（D12 失败案例）：要点 {len(verdict['covered'])}/{len(item['key_points'])}，{mark}")
    print(f"  生成：要点覆盖 {covered_total}/{points_total}，忠实度 {faithful_n}/{judged_n}\n")


def main() -> None:
    # doc_id 用文件名去后缀，与 D12 TESTSET 的 expect_doc 对齐
    texts = {p.stem: p.read_text(encoding="utf-8") for p in sorted(DOCS_DIR.glob("*.md"))}

    fixed, structured = [], []
    for name, text in texts.items():
        # 对照组严格复现 D12 的切分参数（100/20），否则边界不同不可比
        for piece in chunk_text(text, size=100, overlap=20):
            fixed.append({"doc_id": name, "text": piece})
        for piece in chunk_markdown(text):
            structured.append({"doc_id": name, "text": piece})

    print("同一黄金集，两套切分同卷考试（混合检索 + 接地生成 + LLM 裁判）\n")
    eval_chunking("固定字数切分（修复前）", fixed)
    eval_chunking("结构感知切分（修复后）", structured)
    print("闭环完成：D12 发现幻觉 → chunk_markdown 修复 → 本脚本指标验证。")


if __name__ == "__main__":
    main()