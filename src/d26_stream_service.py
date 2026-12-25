# D26：流式输出 —— SSE + 极简 Web UI
# 运行：npm run d26（uvicorn src.d26_stream_service:app --port 8001）
# 浏览器打开 http://localhost:8001 即可打字问问题，看回答逐字蹦出来。
#
# D1 玩过 streaming，今天把它接进 HTTP 服务：
#   1. 模型侧 stream=True：SDK 返回增量 chunk 迭代器
#   2. 服务侧 SSE（Server-Sent Events）：每个增量包成 "data: {json}\n\n"
#      用 StreamingResponse 边生成边发，不等全文
#   3. 前端侧 fetch + ReadableStream：POST 也能读流（EventSource 只支持 GET）
#
# 事件协议（自定义 JSON 信封）：
#   {"type":"sources",...}  检索完成，先给出处（用户先看到依据）
#   {"type":"delta","text"} 增量文本
#   {"type":"done"}         结束

import json
import os
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from src.p2_rag.answer import SYSTEM
from src.p2_rag.config import CHAT_MODEL, DEFAULT_DOCS_DIR, STORE_PATH
from src.p2_rag.ingest import sync_store
from src.p2_rag.retrieve import HybridRetriever
from src.rag_store import VectorStore
from src.tracing import Tracer

_state: dict = {}

# 流式走 async 客户端：同步生成器会被 Starlette 逐次丢进不同线程上下文，
# tracer 的 ContextVar token 跨上下文 reset 会炸；async 生成器全程在同一任务上下文里
_aclient = AsyncOpenAI(
    api_key=os.environ["DASHSCOPE_API_KEY"],
    base_url=os.environ.get("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    store = VectorStore(STORE_PATH)
    sync_store(store, DEFAULT_DOCS_DIR)
    _state["retriever"] = HybridRetriever(store)
    yield
    _state.clear()


app = FastAPI(title="P2 RAG Streaming", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def stream_generate(question: str, hits: list[dict], tracer: Tracer):
    """接地生成的流式版：prompt 与 P2 answer 完全一致，只是逐块 yield。"""
    context = "\n\n".join(
        f"[资料{i + 1}]（出处：{h['doc_id']}）\n{h['text']}" for i, h in enumerate(hits)
    )
    with tracer.span("llm.chat.stream", model=CHAT_MODEL) as rec:
        stream = await _aclient.chat.completions.create(
            model=CHAT_MODEL,
            temperature=0.1,
            stream=True,
            stream_options={"include_usage": True},  # 末尾 chunk 带 usage，埋点不缺账
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"{context}\n\n问题：{question}"},
            ],
        )
        async for chunk in stream:
            if chunk.usage:
                rec["attrs"]["prompt_tokens"] = chunk.usage.prompt_tokens
                rec["attrs"]["completion_tokens"] = chunk.usage.completion_tokens
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


@app.post("/ask/stream")
async def ask_stream(req: AskRequest):
    run_id = uuid.uuid4().hex[:8]
    tracer = Tracer(run_id)
    retriever = _state["retriever"]

    async def gen():
        with tracer.span("http.ask.stream", question=req.question):
            with tracer.span("retrieve.hybrid"):
                hits = retriever.search(req.question)
            yield sse({"type": "sources", "run_id": run_id,
                       "sources": [{"doc_id": h["doc_id"], "chunk_idx": h["chunk_idx"]} for h in hits]})
            with tracer.span("generate.stream"):
                async for piece in stream_generate(req.question, hits, tracer):
                    yield sse({"type": "delta", "text": piece})
            yield sse({"type": "done"})

    return StreamingResponse(gen(), media_type="text/event-stream")


PAGE = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>P2 RAG 流式问答</title>
<style>
 body{font-family:system-ui;max-width:720px;margin:40px auto;padding:0 16px}
 #out{white-space:pre-wrap;background:#f6f6f6;padding:16px;border-radius:8px;min-height:80px}
 #src{color:#888;font-size:13px;margin-top:8px}
 input{width:70%;padding:8px}button{padding:8px 16px}
</style></head><body>
<h3>P2 RAG 流式问答（D26）</h3>
<p><input id="q" placeholder="年假最多能休多少天？">
<button onclick="ask()">问</button></p>
<div id="out"></div><div id="src"></div>
<script>
async function ask(){
  const out=document.getElementById('out'), src=document.getElementById('src');
  out.textContent=''; src.textContent='';
  const resp=await fetch('/ask/stream',{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({question:document.getElementById('q').value})});
  // POST 的流式响应：手动读 ReadableStream，按 SSE 空行分帧
  const reader=resp.body.getReader(), dec=new TextDecoder();
  let buf='';
  while(true){
    const {done,value}=await reader.read();
    if(done)break;
    buf+=dec.decode(value,{stream:true});
    const frames=buf.split('\\n\\n'); buf=frames.pop();
    for(const f of frames){
      if(!f.startsWith('data: '))continue;
      const ev=JSON.parse(f.slice(6));
      if(ev.type==='delta')out.textContent+=ev.text;
      if(ev.type==='sources')src.textContent='出处：'+ev.sources.map(s=>s.doc_id+'#'+s.chunk_idx).join('，')+'（run '+ev.run_id+'）';
    }
  }
}
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return PAGE