# D29：回归测试 —— 改动之后，凭什么说没改坏？
# 运行：.venv/bin/python -m src.d29_regression          # 离线层：单元检查，零 API 调用
#       .venv/bin/python -m src.d29_regression --api    # 加集成层：MCP/审批/跨进程/HTTP/SSE
#       .venv/bin/python -m src.d29_regression --evals  # 再加评估层：重跑黄金集（费 token）
#
# 分层回归是成本与信心的平衡：
#   离线层每次必跑（秒级、免费）；集成层动服务/进程时跑；
#   评估层只在改检索/切分/prompt 时跑（D12/D14/D22 的尺子）。
# 前端类比：单测 → 集成测试 → 跑分回归。

import importlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PY = sys.executable
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str):
    """装饰器：捕获断言异常，记一条通过/失败，不让单点失败中断整轮。"""
    def deco(fn):
        try:
            fn()
            RESULTS.append((name, True, ""))
        except Exception as e:
            RESULTS.append((name, False, f"{type(e).__name__}: {e}"))
        return fn
    return deco


def run_module(mod: str, stdin: str | None = None, timeout: int = 240) -> str:
    proc = subprocess.run([PY, "-m", mod], input=stdin, capture_output=True,
                          text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"{mod} 退出码 {proc.returncode}: {proc.stderr[-300:]}")
    return proc.stdout


# ================= 离线层 =================

@check("导入全部入口模块")
def _imports():
    mods = ["src.d01_stream_chat", "src.d02_tool_calling", "src.d03_react_agent",
            "src.d04_structured_output", "src.d05_context_engineering",
            "src.d08_embeddings", "src.d09_rag_qa", "src.d10_vector_store",
            "src.d11_hybrid_rerank", "src.d12_rag_evals", "src.d14_chunking_eval",
            "src.d15_langgraph_basics", "src.d16_langgraph_react", "src.d17_approval_flow",
            "src.d18_mcp_client", "src.d19_mcp_agent", "src.d21_sqlite_approval",
            "src.d22_eval_framework", "src.d23_tracing", "src.d24_trace_analysis",
            "src.d25_api_service", "src.d26_stream_service", "src.d27_robustness",
            "src.p1_agent.main", "src.p2_rag.main", "src.p3_agent.main", "src.p3_mcp.server"]
    for m in mods:
        importlib.import_module(m)


@check("切分：固定窗口 overlap / markdown 标题路径")
def _chunking():
    from src.rag_store import chunk_markdown, chunk_text
    text = "abcdefghij" * 10  # 100 字符
    pieces = chunk_text(text, size=30, overlap=10)
    assert len(pieces) > 1 and pieces[1][:10] == pieces[0][-10:], "overlap 未对齐"
    md = "# 手册\n\n## 休假\n\n年假十五天。"
    chunks = chunk_markdown(md, size=200, overlap=50)
    assert any("手册 > 休假" in c for c in chunks), "标题路径缺失"


@check("余弦相似度边界值")
def _cosine():
    from src.rag_store import cosine
    assert abs(cosine([1, 0], [1, 0]) - 1) < 1e-9
    assert abs(cosine([1, 0], [0, 1])) < 1e-9


@check("BM25 错误码召回（D11 修复点）")
def _bm25():
    from src.rag_retrieval import BM25Index
    docs = ["ERR-4032 表示鉴权失败，请检查 token。", "年假申请需提前三个工作日。", "出差住宿每晚五百元。"]
    top = BM25Index(docs).search("ERR-4032 怎么处理", top_k=1)
    assert top and top[0][0] == 0, f"错误码查询召回错误：{top}"


@check("RRF 融合：双路第一名为总冠军")
def _rrf():
    from src.rag_retrieval import rrf_fuse
    fused = rrf_fuse([[2, 0, 1], [2, 1, 0]])
    assert fused[0][0] == 2


@check("评估框架：命中判定与汇总")
def _evals():
    from src.evals import CaseResult, EvalCase, Report, hit_rank
    case = EvalCase("q", ["要点"], "doc", "事实")
    hits = [{"doc_id": "doc", "text": "包含事实的片段"}]
    assert hit_rank(hits, case) == 1
    assert hit_rank([{"doc_id": "other", "text": "事实"}], case) == 0
    neg = EvalCase("负例", expect_doc=None)
    r = Report("t", [
        CaseResult(case, hits, "a", {"covered": ["要点"], "faithful": True}, 1),
        CaseResult(neg, [], "资料中没有提到", {"refused": True}, 0),
    ])
    s = r.summary()
    assert s["hit@k"] == 1.0 and s["faithful"] == "1/1" and s["refusal"] == "1/1"


@check("重试：第三次成功 / 超限抛出")
def _retry():
    from src.resilience import with_retry
    n = {"i": 0}

    def flaky():
        n["i"] += 1
        if n["i"] < 3:
            raise ConnectionError("抖")
        return "ok"

    assert with_retry(flaky, attempts=3, base_delay=0.01, retry_on=(ConnectionError,)) == "ok"
    try:
        with_retry(lambda: (_ for _ in ()).throw(ConnectionError("一直抖")),
                   attempts=2, base_delay=0.01, retry_on=(ConnectionError,))
        raise AssertionError("超限未抛出")
    except ConnectionError:
        pass


@check("tracing：父子关系与异常记录")
def _tracing():
    from src.tracing import Tracer, load_spans
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "t.jsonl")
        tracer = Tracer("reg", path)
        with tracer.span("root"):
            with tracer.span("child"):
                pass
        try:
            with tracer.span("boom"):
                raise ValueError("x")
        except ValueError:
            pass
        spans = load_spans(path)
        root = next(s for s in spans if s["name"] == "root")
        child = next(s for s in spans if s["name"] == "child")
        assert child["parent_id"] == root["span_id"]
        assert "error" in next(s for s in spans if s["name"] == "boom")


@check("输出校验：非法退款意图被拦截")
def _validation():
    from pydantic import ValidationError
    from src.d27_robustness import RefundIntent
    try:
        RefundIntent.model_validate_json('{"order_id": "A1024", "amount": -5}')
        raise AssertionError("负金额未拦截")
    except ValidationError:
        pass


# ================= 集成层（--api） =================

def api_checks():
    @check("MCP 握手与工具发现（d18）")
    def _mcp():
        out = run_module("src.d18_mcp_client")
        assert "issue_refund" in out and "calculate" in out

    @check("P3 审批：批准+拒绝双路径")
    def _p3():
        out = run_module("src.p3_agent", stdin="订单 A1024 没收到货，退 200 元\ny\n订单 B2048 退 50 元\nn\nexit\n")
        assert out.count("[审批]") == 2, "审批暂停次数不对"
        assert "A1024" in out and "B2048" in out

    @check("D21 跨进程审批恢复")
    def _d21():
        proc = subprocess.run([PY, "-m", "src.d21_sqlite_approval", "submit", "--thread", "d29-reg"],
                              capture_output=True, text=True, timeout=240)
        assert "暂停待审批" in proc.stdout, proc.stderr[-300:]
        proc = subprocess.run([PY, "-m", "src.d21_sqlite_approval", "resume", "y", "--thread", "d29-reg"],
                              capture_output=True, text=True, timeout=240)
        assert "从磁盘恢复" in proc.stdout and "approval" in proc.stdout

    @check("D25 HTTP 服务：health/问答/422")
    def _d25():
        import urllib.request
        proc = subprocess.Popen([PY, "-m", "uvicorn", "src.d25_api_service:app", "--port", "8002"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(30):
                try:
                    urllib.request.urlopen("http://localhost:8002/health", timeout=2)
                    break
                except Exception:
                    time.sleep(1)
            req = urllib.request.Request(
                "http://localhost:8002/ask",
                data=json.dumps({"question": "年假最多能休多少天？"}).encode(),
                headers={"Content-Type": "application/json"})
            body = json.loads(urllib.request.urlopen(req, timeout=120).read())
            assert "二十天" in body["answer"] or "20" in body["answer"]
            bad = urllib.request.Request(
                "http://localhost:8002/ask", data=json.dumps({"question": ""}).encode(),
                headers={"Content-Type": "application/json"})
            try:
                urllib.request.urlopen(bad, timeout=10)
                raise AssertionError("空问题未返回 422")
            except urllib.error.HTTPError as e:
                assert e.code == 422
        finally:
            proc.terminate()
            proc.wait(timeout=10)

    @check("D26 SSE：delta 帧 + done 帧")
    def _d26():
        import urllib.request
        proc = subprocess.Popen([PY, "-m", "uvicorn", "src.d26_stream_service:app", "--port", "8003"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(30):
                try:
                    urllib.request.urlopen("http://localhost:8003/", timeout=2)
                    break
                except Exception:
                    time.sleep(1)
            req = urllib.request.Request(
                "http://localhost:8003/ask/stream",
                data=json.dumps({"question": "办公密码多久必须换一次？"}).encode(),
                headers={"Content-Type": "application/json"})
            text = urllib.request.urlopen(req, timeout=120).read().decode()
            assert '"type": "delta"' in text and '"type": "done"' in text
        finally:
            proc.terminate()
            proc.wait(timeout=10)


# ================= 评估层（--evals） =================

def eval_checks():
    @check("D22 黄金集回归（hybrid 满分基线）")
    def _d22():
        out = run_module("src.d22_eval_framework", timeout=900)
        assert "Hit@k=100%" in out, "检索指标跌破基线"
        assert "忠实=7/7" in out, "忠实度跌破基线"


if __name__ == "__main__":
    if "--api" in sys.argv:
        api_checks()
    if "--evals" in sys.argv:
        eval_checks()
    print("== 回归结果 ==")
    failed = 0
    for name, ok, err in RESULTS:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  → {err}" if err else ""))
        failed += not ok
    print(f"\n{len(RESULTS) - failed}/{len(RESULTS)} 通过")
    sys.exit(1 if failed else 0)