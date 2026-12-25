# D23：轻量 tracing —— 给 Agent 装"行车记录仪"
#
# 前端有 Performance 面板，Agent 也要可观测：一次请求经过哪些步骤、
# 每步耗时多少、烧了多少 token、在哪一步报错。生产用 LangSmith/OpenTelemetry，
# 这里手写最小实现看清原理：
#
#   span（跨度）= 一段有名字、有起止时间、有属性的操作记录
#   trace（链路）= 同一次请求的所有 span，靠 run_id 归组、parent_id 连成树
#   落地格式 JSONL：一行一个 span，追加写，grep/jq 就能分析（D24 的原料）
#
# contextvars 存"当前 span"：嵌套 with 自动认父节点，
# 类似 React 的 Context，但协程安全（asyncio 每个任务独立副本）。

import json
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_current_span: ContextVar[str | None] = ContextVar("current_span", default=None)

DEFAULT_PATH = ".cache/traces.jsonl"


class Tracer:
    def __init__(self, run_id: str, path: str = DEFAULT_PATH):
        self.run_id = run_id
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def span(self, name: str, **attrs):
        """with tracer.span("retrieve", top_k=3) as rec: ...
        异常会记进 span 再原样抛出——记录仪不吞错误。
        rec 可在 with 体内补属性（如 token 用量）。"""
        span_id = uuid.uuid4().hex[:8]
        rec = {
            "run_id": self.run_id,
            "span_id": span_id,
            "parent_id": _current_span.get(),  # None = 根 span
            "name": name,
            "attrs": attrs,
            "start": time.time(),
        }
        token = _current_span.set(span_id)
        t0 = time.perf_counter()
        try:
            yield rec
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            rec["duration_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            _current_span.reset(token)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def trace_chat(tracer: Tracer, client, model: str, messages: list, **kwargs):
    """包一层 chat.completions.create：自动记录模型名与 token 用量。
    返回原始 resp，调用方无感知——埋点不改变业务语义。"""
    with tracer.span("llm.chat", model=model) as rec:
        resp = client.chat.completions.create(model=model, messages=messages, **kwargs)
        if resp.usage:
            rec["attrs"]["prompt_tokens"] = resp.usage.prompt_tokens
            rec["attrs"]["completion_tokens"] = resp.usage.completion_tokens
        return resp


def load_spans(path: str = DEFAULT_PATH) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def print_tree(spans: list[dict], run_id: str) -> None:
    """按 parent_id 还原 span 树，缩进打印耗时与 token。"""
    mine = [s for s in spans if s["run_id"] == run_id]
    children: dict = {}
    for s in mine:
        children.setdefault(s["parent_id"], []).append(s)

    def walk(parent, depth):
        for s in children.get(parent, []):
            a = s["attrs"]
            toks = (f"  tokens={a.get('prompt_tokens', 0)}+{a.get('completion_tokens', 0)}"
                    if "prompt_tokens" in a else "")
            err = f"  [错误] {s['error']}" if "error" in s else ""
            print(f"{'  ' * depth}{s['name']}  {s['duration_ms']}ms{toks}{err}")
            walk(s["span_id"], depth + 1)

    print(f"-- run {run_id} --")
    walk(None, 0)