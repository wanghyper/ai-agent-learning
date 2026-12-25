# D24：trace 分析 —— 把 JSONL 变成决策依据
# 运行：.venv/bin/python -m src.d24_trace_analysis
#
# D23 记了账，今天算账。纯离线，不调模型：
#   1. 延迟拆解：一次请求的时间花在哪一步（检索 vs 生成）
#   2. 成本估算：token 用量 × 单价表（单价是示例值，按真实账单校准）
#   3. 质量-成本对照：结合 D22 评估报告，回答"多花的钱买到了什么"
#
# 这就是 Agent 版的性能/成本报表：先有埋点（D23），才有分析（今天），
# 再有优化决策（该砍 rerank 还是该换小模型）。

import json
from collections import defaultdict
from pathlib import Path

from src.tracing import DEFAULT_PATH, load_spans

# 示例单价（元/千 token）：仅演示算法，上线前按 DashScope 实际账单校准
PRICE_PER_1K = {"qwen4-max": {"input": 0.002, "output": 0.006}}
REPORT_PATH = ".cache/d22_report.json"


def analyze(spans: list[dict]) -> None:
    runs: dict[str, list[dict]] = defaultdict(list)
    for s in spans:
        runs[s["run_id"]].append(s)

    print(f"== 延迟拆解（{len(runs)} 条链路，{len(spans)} 个 span）==")
    latencies = []
    for run_id, group in runs.items():
        root = next(s for s in group if s["parent_id"] is None)
        latencies.append(root["duration_ms"])
        parts = "  ".join(
            f"{s['name']}={s['duration_ms']:.0f}ms"
            for s in sorted(group, key=lambda x: -x["duration_ms"])[:3]
        )
        print(f"  {run_id:10s} 总 {root['duration_ms']:7.0f}ms | {parts}")
    if latencies:
        latencies.sort()
        p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))]
        print(f"  均值 {sum(latencies) / len(latencies):.0f}ms，"
              f"最大 {latencies[-1]:.0f}ms，P95 {p95:.0f}ms")

    print("\n== token 与成本（单价为示例值）==")
    total_in = total_out = 0
    cost = 0.0
    for s in spans:
        a = s["attrs"]
        if "prompt_tokens" not in a:
            continue
        tin, tout = a["prompt_tokens"], a["completion_tokens"]
        total_in += tin
        total_out += tout
        price = PRICE_PER_1K.get(a.get("model", ""), {"input": 0, "output": 0})
        cost += tin / 1000 * price["input"] + tout / 1000 * price["output"]
    print(f"  输入 {total_in} token + 输出 {total_out} token，估算 ¥{cost:.4f}")
    if total_in + total_out:
        print(f"  输出占比 {total_out / (total_in + total_out):.0%}"
              "（输出单价通常更高，控制回答长度是省钱第一招）")

    errors = [s for s in spans if "error" in s]
    print(f"\n== 可靠性 ==\n  错误 span {len(errors)} 个")
    for s in errors:
        print(f"  {s['run_id']}/{s['name']}: {s['error']}")

    # 质量-成本对照：D22 报告在就拼起来看
    if Path(REPORT_PATH).exists():
        reports = json.loads(Path(REPORT_PATH).read_text(encoding="utf-8"))
        print("\n== 质量-成本对照（D22 报告）==")
        for r in reports:
            s = r["summary"]
            print(f"  {r['name']:15s} Hit@k={s['hit@k']:.0%} 忠实={s['faithful']} "
                  f"拒答={s['refusal']}")
        print("  两套配置质量持平时，选便宜的那套——评估+trace 合起来才能做这个决策。")


if __name__ == "__main__":
    spans = load_spans(DEFAULT_PATH)
    if not spans:
        raise SystemExit("没有 trace 数据，先跑 npm run d23")
    analyze(spans)