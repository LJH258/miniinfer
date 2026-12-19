""" 
	FastAPI app + 路由
"""
"""serve.py —— OpenAI 兼容的 HTTP 服务

跑法：python serve.py
或者：uvicorn serve:app --port 8001
"""
import asyncio
import json
import os
import time
import uuid
from contextlib import asynccontextmanager

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from miniinfer import Engine
from miniinfer.sequence import Sequence
from miniinfer.service import RequestBridge, EngineLoop

MODEL_DIR = "./models/Qwen3-0.6B"
MODEL_NAME = "qwen3-0.6b"
MAX_LEN = int(os.environ.get("MINIINFER_MAX_LEN", "1024"))
MAX_NUM_SEQS = int(os.environ.get("MINIINFER_MAX_SEQS", "8"))
PREFIX_CACHE = os.environ.get("MINIINFER_PREFIX_CACHE", "0") == "1"
PREFILL_CHUNK = int(os.environ.get("MINIINFER_PREFILL_CHUNK", "256"))
# cuda 时默认用 bf16：指数范围和 fp32 一样，不会像 fp16 那样溢出；Ampere(sm_86) 原生支持
DEVICE = os.environ.get("MINIINFER_DEVICE", "cpu")
DTYPE = torch.bfloat16 if DEVICE.startswith("cuda") else torch.float32
CUDA_GRAPH = os.environ.get("MINIINFER_CUDA_GRAPH", "0") == "1"
QUEUE_MAX = 512          # 单个请求最多堆多少 token，防止慢客户端撑爆内存

state = {}


@asynccontextmanager
async def lifespan(app):
    # ---------- 启动 ----------
    llm = Engine(MODEL_DIR, max_len=MAX_LEN, kv_backend="paged", block_size=16,
                 prefix_cache=PREFIX_CACHE, prefill_chunk=PREFILL_CHUNK,
                 dtype=DTYPE, device=DEVICE, use_cuda_graph=CUDA_GRAPH)
    llm.scheduler.max_num_seqs = MAX_NUM_SEQS     # 由环境变量控制，方便扫参

    bridge = RequestBridge()
    bridge.loop = asyncio.get_running_loop()      # 必须在事件循环里拿

    # 预热：第一次前向要初始化 kernel/分配内存，不能算进任何请求的 TTFT
    with torch.no_grad():
        ids = torch.tensor([[llm.tok.eos_token_id]])
        llm.model.forward(ids, torch.arange(1))
    llm.cache.reset()                             # 清掉预热写进去的东西

    loop_thread = EngineLoop(llm, bridge, llm.scheduler)
    loop_thread.start()

    state.update(llm=llm, bridge=bridge, loop_thread=loop_thread)
    print(f"[serve] ready: {MODEL_NAME}, blocks={llm.cache.block_manager.num_blocks}, "
          f"max_num_seqs={llm.scheduler.max_num_seqs}, "
          f"device={DEVICE}, dtype={str(DTYPE).split('.')[-1]}, "
          f"cuda_graph={CUDA_GRAPH}")

    yield

    # ---------- 关闭 ----------
    loop_thread.stop()
    print("[serve] stopped")


app = FastAPI(lifespan=lifespan)


# ============================================================
# 工具
# ============================================================
def _chunk(rid, created, delta, finish_reason):
    payload = {
        "id": rid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": MODEL_NAME,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


# ============================================================
# 路由
# ============================================================
@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{"id": MODEL_NAME, "object": "model", "created": 0, "owned_by": "miniinfer"}],
    }


@app.get("/stats")
async def stats():
    """给验收用：确认断开后块有没有回池"""
    llm = state["llm"]
    m = llm.cache.block_manager
    return {
        "num_free": m.num_free,
        "num_blocks": m.num_blocks,
        "num_seqs": m.num_seqs,
        "waiting": len(llm.scheduler.waiting),
        "running": len(llm.scheduler.running),
        "preemptions": llm.num_preemptions,
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: Request):
    body = await req.json()
    llm = state["llm"]
    bridge = state["bridge"]

    # 采样器现在只有贪心，非 0 温度直接拒绝（静默忽略会让压测结果无法解释）
    temp = body.get("temperature", 0)
    if temp not in (0, 0.0):
        return JSONResponse(
            {"error": {"message": f"只支持 temperature=0，收到 {temp}", "type": "invalid_request"}},
            status_code=400,
        )

    messages = body.get("messages", [])
    max_tokens = int(body.get("max_tokens", 64))
    stream = bool(body.get("stream", False))
    # 默认关掉思考：开启后模型会先吐一大段推理过程，max_tokens 被吃掉且长度不可控，
    # 压测时 token 计数和延迟都无法比较
    enable_thinking = bool(body.get("enable_thinking", False))

    prompt = llm.tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    ids = llm.tok(prompt, return_tensors="pt").input_ids[0].tolist()

    seq = Sequence(llm._get_sid(), ids, max_tokens)
    q = asyncio.Queue(maxsize=QUEUE_MAX)
    bridge.register(seq.seq_id, q)
    llm.scheduler.add(seq)

    rid = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    created = int(time.time())

    # ---------------- 非流式 ----------------
    if not stream:
        toks = []
        try:
            while True:
                item = await q.get()
                if item is None:
                    break
                toks.append(item)
                if await req.is_disconnected():
                    seq.finish("client_disconnect")
                    break
        finally:
            bridge.finish(seq.seq_id)          # 幂等：已经 finish 过就是 no-op
        text = llm.tok.decode(toks, skip_special_tokens=True)
        return {
            "id": rid,
            "object": "chat.completion",
            "created": created,
            "model": MODEL_NAME,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": seq.finish_reason or "stop",
            }],
            "usage": {
                "prompt_tokens": len(ids),
                "completion_tokens": len(toks),
                "total_tokens": len(ids) + len(toks),
            },
        }

    # ---------------- 流式 ----------------
    async def event_stream():
        toks = []
        sent = ""                    # 已经发出去的文本
        try:
            yield _chunk(rid, created, {"role": "assistant", "content": ""}, None)
            while True:
                item = await q.get()
                if item is None:
                    break
                toks.append(item)
                # 关键：整体解码后再取"增量"。
                # 单独 decode 一个 token 可能得到半个 UTF-8 字符（中文常见），会吐乱码。
                full = llm.tok.decode(toks, skip_special_tokens=True)
                if len(full) > len(sent):
                    delta = full[len(sent):]
                    sent = full
                    yield _chunk(rid, created, {"content": delta}, None)
            yield _chunk(rid, created, {"content": ""}, seq.finish_reason or "stop")
            yield "data: [DONE]\n\n"
        finally:
            # 客户端中途断开时也会走到这里：让引擎别白算
            if not seq.is_finished:
                seq.finish("client_disconnect")
            bridge.finish(seq.seq_id)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001, log_level="info")
