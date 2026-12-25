# D25：服务化 —— 把 P2 RAG 包成 HTTP API
# 运行：npm run d25（即 uvicorn src.d25_api_service:app --port 8000）
#
# CLI 玩具 → 服务的关键三件事：
#   1. 生命周期：向量库在启动时建好（lifespan），请求里只做检索，不重复建库
#   2. 边界校验：pydantic 模型挡掉空问题/超长输入（422 自动返回）
#   3. 可观测：每个请求一个 run_id，D23 的埋点直接复用，响应带回 run_id 便于查账
#
# 试试：
#   curl localhost:8000/health
#   curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
#        -d '{"question": "年假最多能休多少天？"}'

import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.p2_rag.answer import answer
from src.p2_rag.config import DEFAULT_DOCS_DIR, STORE_PATH
from src.p2_rag.ingest import sync_store
from src.p2_rag.retrieve import HybridRetriever
from src.rag_store import VectorStore
from src.tracing import Tracer

# 进程级单例：lifespan 里初始化，请求处理函数只读
_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    store = VectorStore(STORE_PATH)
    sync_store(store, DEFAULT_DOCS_DIR)  # 哈希增量：重启不重算没变的文档
    _state["store"] = store
    _state["retriever"] = HybridRetriever(store)
    yield
    _state.clear()


app = FastAPI(title="P2 RAG Service", lifespan=lifespan)


class AskRequest(BaseModel):
    # Field 约束就是边界校验：空串/超 500 字直接 422，不进业务逻辑
    question: str = Field(min_length=1, max_length=500)
    rerank: bool = False


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]
    run_id: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", **_state["store"].stats()}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    run_id = uuid.uuid4().hex[:8]
    tracer = Tracer(run_id)
    retriever = _state["retriever"]
    with tracer.span("http.ask", question=req.question, rerank=req.rerank):
        with tracer.span("retrieve.hybrid"):
            hits = retriever.search(req.question, rerank=req.rerank)
        with tracer.span("generate"):
            ans = answer(req.question, hits, tracer=tracer)
    return AskResponse(answer=ans, sources=hits, run_id=run_id)