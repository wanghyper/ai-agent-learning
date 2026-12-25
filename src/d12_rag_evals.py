# D12 RAG 评估（Python 版）—— 用数据说话，而不是"感觉变好了"
# 运行：.venv/bin/python -m src.d12_rag_evals
#
# D11 做完混合检索，凭什么说它比纯向量好？单看一两个 case 不算数。
# 今天建立 RAG 的评估闭环（evals 是 P4 的主题，这里先在 RAG 上练手）：
#
#   1. 黄金测试集（golden set）：人工标注的问题 + 标准答案要点 + 出处。
#      这是评估的"尺子"，必须人来定，不能让模型自己出题自己答。
#   2. 检索指标（不花钱花得少，只调 embedding）：
#      - Hit@3：正确出处是否出现在 top3 里（召回视角）
#      - MRR@3：正确出处排第几的倒数均值（排序视角，排第1得1分，
#        第2得1/2，第3得1/3，没进top3得0）
#      同一测试集跑【纯向量 vs 混合检索】两套配置，对比出结论。
#   3. 生成指标（LLM-as-judge，用模型当裁判）：
#      - 要点覆盖：标准答案的关键事实答出来没有
#      - 忠实度（faithfulness）：答案有没有超出检索资料的内容（幻觉）
#      - 拒答正确性：资料里没有的问题，是否明确说"没提到"
#
# LLM-as-judge 的坑（注释里必须讲清楚）：
#   裁判模型也会错、会偏袒长答案/自家模型。生产要人工抽检校准裁判，
#   关键决策用人工标注兜底。这里裁判用 temperature=0 + 结构化输出，
#   且只让它做"对照要点打勾"这种窄任务，不让它自由发挥打分。
#
# 评估驱动开发：先跑基线（纯向量）→ 改配置（混合）→ 指标涨才合入。
# 这和前端跑分/AB 实验是一个思路，只是对象换成了检索和生成质量。

import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

from src.rag_retrieval import BM25Index, rrf_fuse
from src.rag_store import chunk_text, cosine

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
TOP_K = 3

# ---- 知识库：三篇制度文档（同 D10 语料），切成 chunk 作为检索单元 ----
DOCS = {
    "handbook": (
        "星舟科技员工手册。公司实行弹性工作制，核心工作时间为上午十点到下午四点。"
        "转正员工每年享有十五天带薪年假，入职每满一年额外增加一天，上限二十天。"
        "年假申请需提前三个工作日在 OA 系统提交，由直属主管审批。"
        "病假需提供二级以上医院证明，全年带薪病假上限十天。"
    ),
    "travel": (
        "星舟科技差旅政策。出差住宿报销标准为每晚不超过五百元，一线城市上浮至六百元，"
        "需提供发票原件。市内交通费实报实销，单日上限八十元。"
        "高铁二等座、飞机经济舱按实报销，超标准舱位需部门总监事前审批。"
        "报销单据须在费用发生后三十天内提交财务系统，逾期不予受理。"
        "出差餐补按自然日计算，每日上限一百元，无需发票。"
    ),
    "it-security": (
        "星舟科技 IT 安全指南。远程办公须通过公司 VPN 接入内网，VPN 客户端在软件中心自助安装。"
        "办公账号密码每九十天强制更换，须包含大小写字母、数字和符号。"
        "收到可疑邮件不要点击链接，转发至安全邮箱处理。"
        "笔记本电脑须开启全盘加密，遗失须二十四小时内报备 IT 部门。"
    ),
}

# ---- 黄金测试集：人工标注。expect_doc + expect_fact 定位正确 chunk，
#      key_points 是裁判对照打勾的标准答案要点 ----
TESTSET = [
    {
        "question": "年假最多能休多少天？",
        "expect_doc": "handbook",
        "expect_fact": "十五天",
        "key_points": ["15天带薪年假", "每满一年加1天", "上限20天"],
    },
    {
        "question": "请年假要走什么流程？",
        "expect_doc": "handbook",
        "expect_fact": "提前三个工作日",
        "key_points": ["提前3个工作日", "OA系统提交", "直属主管审批"],
    },
    {
        "question": "出差住宿一晚最多报销多少？",
        "expect_doc": "travel",
        "expect_fact": "五百元",
        "key_points": ["每晚500元", "一线城市600元", "需发票原件"],
    },
    {
        "question": "出差吃饭每天有多少补贴？",
        "expect_doc": "travel",
        "expect_fact": "一百元",
        "key_points": ["每日100元", "按自然日计算", "无需发票"],
    },
    {
        "question": "在家办公怎么访问公司内网？",
        "expect_doc": "it-security",
        "expect_fact": "VPN",
        "key_points": ["通过VPN接入", "软件中心安装客户端"],
    },
    {
        "question": "办公密码多久必须换一次？",
        "expect_doc": "it-security",
        "expect_fact": "九十天",
        "key_points": ["每90天更换", "含大小写字母数字符号"],
    },
    {
        # 已知失败案例：细切分把年假审批流程和病假规定切进同一 chunk，
        # 模型曾把年假流程误安到病假上——要点全对但忠实度失败，
        # 证明"要点覆盖"和"忠实度"必须分开测。修复方向：按句/章节切分。
        "question": "带薪病假一年能休几天？",
        "expect_doc": "handbook",
        "expect_fact": "病假上限十天",
        "key_points": ["上限10天", "需二级以上医院证明"],
    },
    {
        # 负例：资料里没有，正确行为是拒答。考察幻觉防线
        "question": "公司有健身房补贴吗？",
        "expect_doc": None,
        "expect_fact": None,
        "key_points": [],
    },
]


def embed(texts: list[str]) -> list[list[float]]:
    vectors = []
    for i in range(0, len(texts), 10):
        resp = client.embeddings.create(
            model=EMBED_MODEL,
            input=texts[i : i + 10],
            dimensions=DIMENSIONS,
            encoding_format="float",
        )
        vectors.extend(item.embedding for item in resp.data)
    return vectors


def build_corpus() -> tuple[list[dict], list[list[float]], BM25Index]:
    """切 chunk → 向量 + BM25 双索引。chunk 记录带 doc_id 便于核对出处。
    评估特意用细切分（100 字）：语料短，若按默认 200 字每篇只有 1 chunk，
    top3 就是全量，Hit@3 恒为 100%，指标失去区分度。"""
    chunks = []
    for doc_id, text in DOCS.items():
        for piece in chunk_text(text, size=100, overlap=20):
            chunks.append({"doc_id": doc_id, "text": piece})
    vecs = embed([c["text"] for c in chunks])
    bm25 = BM25Index([c["text"] for c in chunks])
    return chunks, vecs, bm25


def retrieve(question: str, chunks, vecs, bm25, mode: str) -> list[int]:
    """mode='vector' 纯向量；mode='hybrid' 向量+BM25 各 top5 再 RRF。"""
    qv = embed([question])[0]
    v_rank = sorted(range(len(vecs)), key=lambda i: cosine(qv, vecs[i]), reverse=True)
    if mode == "vector":
        return v_rank[:TOP_K]
    b_rank = [i for i, _ in bm25.search(question, top_k=5)]
    fused = rrf_fuse([v_rank[:5], b_rank])
    return [i for i, _ in fused][:TOP_K]


def is_hit(chunks: list[dict], indices: list[int], item: dict) -> int:
    """正确 chunk 在 top-k 里的名次（1 起），没命中返回 0。
    命中判定 = doc_id 对上了且 chunk 文本包含标注的关键事实。"""
    if item["expect_doc"] is None:
        return 0  # 负例没有正确出处，不参与检索指标
    for rank, i in enumerate(indices, start=1):
        c = chunks[i]
        if c["doc_id"] == item["expect_doc"] and item["expect_fact"] in c["text"]:
            return rank
    return 0


def generate(question: str, chunks: list[dict], indices: list[int]) -> str:
    """D9 的接地生成：编号资料 + 只依据资料 + 没提就说没提。"""
    context = "\n\n".join(f"[资料{j + 1}] {chunks[i]['text']}" for j, i in enumerate(indices))
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.1,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是公司制度问答助手。只依据提供的资料回答，100 字以内，"
                    "资料中没有的信息就明确说“资料中没有提到”。"
                ),
            },
            {"role": "user", "content": f"{context}\n\n问题：{question}"},
        ],
    )
    return resp.choices[0].message.content


def judge(item: dict, context: str, answer: str) -> dict:
    """LLM-as-judge：窄任务打勾，不让裁判自由发挥。
    负例（expect_doc=None）只判"是否正确拒答"。"""
    if item["expect_doc"] is None:
        instruction = (
            '判断回答是否正确拒答（明确表示资料中没有提到/无法确认）。'
            '输出 JSON：{"refused": true/false, "reason": "一句话"}'
        )
        user = f"问题：{item['question']}\n\n回答：{answer}"
    else:
        instruction = (
            "对照标准要点检查回答：covered=答对的要点，missing=漏掉的要点；"
            "faithful=回答中的事实是否全部能在资料中找到依据（超出资料即 false）。"
            '输出 JSON：{"covered": [...], "missing": [...], "faithful": true/false, "reason": "一句话"}'
        )
        user = (
            f"问题：{item['question']}\n标准要点：{json.dumps(item['key_points'], ensure_ascii=False)}"
            f"\n\n检索资料：\n{context}\n\n回答：{answer}"
        )
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "你是严格的评估裁判。" + instruction},
            {"role": "user", "content": user},
        ],
    )
    return json.loads(resp.choices[0].message.content)


def main() -> None:
    chunks, vecs, bm25 = build_corpus()
    print(f"语料 {len(DOCS)} 篇 → {len(chunks)} chunk；测试集 {len(TESTSET)} 题（含 1 负例）\n")

    # ---- 第一部分：检索指标，两套配置同卷考试 ----
    print("== 检索质量：纯向量 vs 混合（Hit@3 / MRR@3）==")
    results = {}
    for mode in ["vector", "hybrid"]:
        hits, rr = 0, 0.0
        n = 0
        for item in TESTSET:
            if item["expect_doc"] is None:
                continue
            n += 1
            rank = is_hit(chunks, retrieve(item["question"], chunks, vecs, bm25, mode), item)
            hits += rank > 0
            rr += 1 / rank if rank else 0
        results[mode] = (hits / n, rr / n)
        print(f"  {mode:7s}  Hit@3 = {hits}/{n} = {hits / n:.0%}   MRR@3 = {rr / n:.3f}")
    print()

    # ---- 第二部分：生成质量，用混合检索的 top3 走完整回路 ----
    print("== 生成质量（混合检索 + 接地生成 + LLM 裁判）==")
    covered_total, points_total, faithful_n, judged_n = 0, 0, 0, 0
    refusal_ok = None
    for item in TESTSET:
        indices = retrieve(item["question"], chunks, vecs, bm25, "hybrid")
        context = "\n".join(chunks[i]["text"] for i in indices)
        answer = generate(item["question"], chunks, indices)
        verdict = judge(item, context, answer)
        q = item["question"]
        if item["expect_doc"] is None:
            refusal_ok = verdict["refused"]
            print(f"  [负例] {q} → 拒答{'正确' if refusal_ok else '失败'}（{verdict['reason']}）")
        else:
            judged_n += 1
            covered = len(verdict["covered"])
            total = len(item["key_points"])
            covered_total += covered
            points_total += total
            faithful_n += verdict["faithful"]
            mark = "忠实" if verdict["faithful"] else "有幻觉!"
            print(f"  {q} → 要点 {covered}/{total}，{mark}")
    print()

    # ---- 汇总 ----
    print("== 汇总 ==")
    v, h = results["vector"], results["hybrid"]
    delta = "提升" if h[0] >= v[0] else "下降"
    print(f"  检索：混合 vs 纯向量 Hit@3 {v[0]:.0%} → {h[0]:.0%}（{delta}），MRR {v[1]:.3f} → {h[1]:.3f}")
    print(f"  生成：要点覆盖率 {covered_total}/{points_total} = {covered_total / points_total:.0%}，"
          f"忠实度 {faithful_n}/{judged_n}，负例拒答{'正确' if refusal_ok else '失败'}")
    print("\n方法论：黄金集是尺子，指标涨才合入；裁判模型要人工抽检校准。")


if __name__ == "__main__":
    main()