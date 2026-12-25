# D22：通用评估框架 —— 把 D12 的"尺子"抽成可复用模块
#
# D12 的评估逻辑和 RAG 管线写死在一起，换个管线就得复制粘贴。
# 这里把"评估"与"被评估的系统"解耦：任何管线只要交出两个函数——
#   retrieve(question) -> list[hit]   （hit 是带 doc_id/text 的 dict）
#   answer(question, hits) -> str
# 框架负责跑测试集、算指标、调裁判、出报告。管线随便换，尺子不变。
#
# 三层指标（沿用 D12 方法论）：
#   检索层  Hit@k / MRR@k：正确出处进没进 top-k、排第几（不依赖裁判，便宜）
#   生成层  要点覆盖率 / 忠实度：LLM 裁判对照要点窄任务打勾
#   防线层  负例拒答：资料里没有的问题是否诚实说"没提到"
#
# 老规矩：黄金集人来定；裁判要人工抽检；指标涨才合入。

import json
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class EvalCase:
    """一道考题。expect_doc=None 表示负例（正确行为是拒答）。"""
    question: str
    key_points: list[str] = field(default_factory=list)
    expect_doc: str | None = None
    expect_fact: str | None = None

    @property
    def is_negative(self) -> bool:
        return self.expect_doc is None


@dataclass
class CaseResult:
    case: EvalCase
    hits: list[dict]
    answer: str
    verdict: dict
    rank: int  # 正确 chunk 的名次（1 起），0=未命中；负例恒 0


@dataclass
class Report:
    name: str
    results: list[CaseResult]

    def summary(self) -> dict:
        """汇总成可对比的指标 dict。负例不参与检索/要点统计，单独计拒答。"""
        pos = [r for r in self.results if not r.case.is_negative]
        neg = [r for r in self.results if r.case.is_negative]
        hits = sum(r.rank > 0 for r in pos)
        rr = sum(1 / r.rank for r in pos if r.rank)
        covered = sum(len(r.verdict.get("covered", [])) for r in pos)
        total = sum(len(r.case.key_points) for r in pos)
        faithful = sum(bool(r.verdict.get("faithful")) for r in pos)
        refused = sum(bool(r.verdict.get("refused")) for r in neg)
        n = len(pos) or 1  # 防全负例时除零
        return {
            "hit@k": hits / n,
            "mrr@k": rr / n,
            "coverage": covered / (total or 1),
            "faithful": f"{faithful}/{len(pos)}",
            "refusal": f"{refused}/{len(neg)}",
        }


def hit_rank(hits: list[dict], case: EvalCase) -> int:
    """命中判定 = doc_id 对上且 chunk 文本包含标注事实（同 D12）。"""
    if case.is_negative:
        return 0
    for rank, h in enumerate(hits, start=1):
        if h["doc_id"] == case.expect_doc and case.expect_fact in h["text"]:
            return rank
    return 0


def llm_judge(client, model: str, case: EvalCase, context: str, answer: str) -> dict:
    """LLM-as-judge：temperature=0 + JSON 模式 + 窄任务打勾（D12 的防偏袒三件套）。"""
    if case.is_negative:
        instruction = (
            '判断回答是否正确拒答（明确表示资料中没有提到/无法确认）。'
            '输出 JSON：{"refused": true/false, "reason": "一句话"}'
        )
        user = f"问题：{case.question}\n\n回答：{answer}"
    else:
        instruction = (
            "对照标准要点检查回答：covered=答对的要点，missing=漏掉的要点；"
            "faithful=回答中的事实是否全部能在资料中找到依据（超出资料即 false）。"
            '输出 JSON：{"covered": [...], "missing": [...], "faithful": true/false, "reason": "一句话"}'
        )
        user = (
            f"问题：{case.question}\n标准要点：{json.dumps(case.key_points, ensure_ascii=False)}"
            f"\n\n检索资料：\n{context}\n\n回答：{answer}"
        )
    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "你是严格的评估裁判。" + instruction},
            {"role": "user", "content": user},
        ],
    )
    return json.loads(resp.choices[0].message.content)


def run_eval(
    name: str,
    cases: list[EvalCase],
    retrieve: Callable[[str], list[dict]],
    answer: Callable[[str, list[dict]], str],
    client,
    model: str,
) -> Report:
    """跑一遍测试集。retrieve/answer 由被评估管线注入，框架不关心其内部实现。"""
    results = []
    for case in cases:
        hits = retrieve(case.question)
        context = "\n".join(h["text"] for h in hits)
        ans = answer(case.question, hits)
        verdict = llm_judge(client, model, case, context, ans)
        results.append(CaseResult(case, hits, ans, verdict, hit_rank(hits, case)))
    return Report(name, results)


def render(report: Report) -> None:
    print(f"== {report.name} ==")
    for r in report.results:
        if r.case.is_negative:
            ok = "正确" if r.verdict.get("refused") else "失败!"
            print(f"  [负例] {r.case.question} → 拒答{ok}")
        else:
            mark = "忠实" if r.verdict.get("faithful") else "有幻觉!"
            cov = f"{len(r.verdict.get('covered', []))}/{len(r.case.key_points)}"
            print(f"  {r.case.question} → 要点 {cov}，{mark}，检索名次 {r.rank or '未命中'}")
    s = report.summary()
    print(f"  汇总：Hit@k={s['hit@k']:.0%}  MRR={s['mrr@k']:.3f}  "
          f"要点覆盖={s['coverage']:.0%}  忠实={s['faithful']}  拒答={s['refusal']}\n")


def save_reports(reports: list[Report], path: str) -> None:
    """报告落 JSON：留给 D24 做趋势分析，也是回归基线（指标跌了能查哪道题）。"""
    data = [
        {"name": r.name, "summary": r.summary(),
         "cases": [
             {"question": c.case.question, "rank": c.rank, "answer": c.answer, "verdict": c.verdict}
             for c in r.results
         ]}
        for r in reports
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)