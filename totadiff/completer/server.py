import os
import time
import uuid
import json
from typing import Optional, List, Union, Tuple
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .engine import Completer


app = FastAPI(
    title="TotaDiff Autocompletion Server",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_completer: Optional[Completer] = None
_metrics = {
    "requests_total": 0,
    "requests_confident": 0,
    "total_latency_ms": 0.0,
    "tokens_generated": 0,
    "start_time": time.time(),
}

STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "playground", "static")
if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def get_completer() -> Completer:
    global _completer
    if _completer is None:
        model_path = os.environ.get("TOTADIFF_MODEL_PATH")
        if not model_path:
            for candidate in ["checkpoints/best_model.pt", "checkpoints/final_model.pt", "checkpoints/totadiff.tota"]:
                if os.path.exists(candidate):
                    model_path = candidate
                    break
        _completer = Completer(checkpoint_path=model_path)
    return _completer


@app.get("/", include_in_schema=False)
def index_page():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"status": "ok", "message": "server active"}


class CompletionRequest(BaseModel):
    prefix: str
    suffix: str = ""
    max_tokens: int = Field(24, ge=1, le=128)
    num_steps: int = Field(4, ge=1, le=16)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    min_confidence: float = Field(0.50, ge=0.0, le=1.0)
    return_trajectory: bool = False
    stop_at_newline: bool = False
    stream: bool = False
    repetition_penalty: float = Field(1.25, ge=1.0, le=2.5)
    top_k: int = Field(50, ge=0, le=200)
    top_p: float = Field(0.9, ge=0.0, le=1.0)


class CompletionResponse(BaseModel):
    completion: str
    raw_completion: str
    confidence: float
    is_confident: bool
    latency_ms: float
    tokens_per_sec: float
    num_tokens: int
    num_steps: int
    trajectory: Optional[List[str]] = None


class SmartComposeRequest(BaseModel):
    prefix: str
    suffix: str = ""
    max_tokens: int = Field(16, ge=1, le=64)
    num_steps: int = Field(4, ge=1, le=16)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    stop_at_sentence: bool = True


class FillBlanksRequest(BaseModel):
    template: str
    blank_marker: str = "[MASK]"
    tokens_per_blank: int = Field(8, ge=1, le=48)
    num_steps: int = Field(4, ge=1, le=16)
    temperature: float = Field(0.0, ge=0.0, le=2.0)


class DenoiseRequest(BaseModel):
    text: str
    num_steps: int = Field(4, ge=1, le=16)
    temperature: float = Field(0.0, ge=0.0, le=2.0)


class OpenAICompletionRequest(BaseModel):
    model: Optional[str] = "totadiff"
    prompt: Optional[Union[str, List[str]]] = ""
    suffix: Optional[str] = ""
    max_tokens: Optional[int] = 32
    temperature: Optional[float] = 0.0
    top_p: Optional[float] = 1.0
    n: Optional[int] = 1
    stream: Optional[bool] = False
    stop: Optional[Union[str, List[str]]] = None
    repetition_penalty: Optional[float] = 1.25
    top_k: Optional[int] = 50


def parse_fim_prompt(prompt: str, explicit_suffix: str = "") -> Tuple[str, str]:
    if "<fim_prefix>" in prompt and "<fim_suffix>" in prompt:
        parts = prompt.split("<fim_suffix>")
        prefix = parts[0].replace("<fim_prefix>", "")
        rem = parts[1]
        suffix = rem.split("<fim_middle>")[0] if "<fim_middle>" in rem else rem
        return prefix, suffix
    elif "<PRE>" in prompt and "<SUF>" in prompt:
        parts = prompt.split("<SUF>")
        prefix = parts[0].replace("<PRE>", "")
        rem = parts[1]
        suffix = rem.split("<MID>")[0] if "<MID>" in rem else rem
        return prefix, suffix
    return prompt, explicit_suffix


@app.get("/health")
def health_check():
    completer = get_completer()
    info = completer.get_model_info()
    return {
        "status": "healthy",
        "device": info["device"],
        "checkpoint": info["checkpoint"],
        "is_quantized": info["is_quantized"],
        "parameters": info["parameters_total"],
        "vocab_size": completer.tokenizer.vocab_size,
        "model_config": info["config"],
    }


@app.get("/metrics")
def metrics_endpoint():
    uptime = time.time() - _metrics["start_time"]
    reqs = _metrics["requests_total"]
    avg_latency = (_metrics["total_latency_ms"] / max(1, reqs)) if reqs > 0 else 0.0
    tps = (_metrics["tokens_generated"] / max(0.001, _metrics["total_latency_ms"] / 1000.0))
    return {
        "uptime_seconds": round(uptime, 1),
        "requests_total": reqs,
        "requests_confident": _metrics["requests_confident"],
        "confidence_rate": round((_metrics["requests_confident"] / max(1, reqs)) * 100, 1),
        "avg_latency_ms": round(avg_latency, 2),
        "tokens_generated": _metrics["tokens_generated"],
        "avg_tokens_per_sec": round(tps, 1),
    }


@app.get("/api/model/info")
def model_info():
    completer = get_completer()
    return completer.get_model_info()


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "totadiff",
                "object": "model",
                "created": int(_metrics["start_time"]),
                "owned_by": "totadiff",
            },
            {
                "id": "totadiff-base",
                "object": "model",
                "created": int(_metrics["start_time"]),
                "owned_by": "totadiff",
            },
        ],
    }


@app.post("/complete", response_model=CompletionResponse)
@app.post("/api/complete", response_model=CompletionResponse)
def complete_endpoint(req: CompletionRequest):
    completer = get_completer()
    try:
        res = completer.complete(
            prefix=req.prefix,
            suffix=req.suffix,
            max_tokens=req.max_tokens,
            num_steps=req.num_steps,
            temperature=req.temperature,
            min_confidence=req.min_confidence,
            return_trajectory=req.return_trajectory,
            stop_at_newline=req.stop_at_newline,
            repetition_penalty=req.repetition_penalty,
            top_k=req.top_k,
            top_p=req.top_p,
        )
        _metrics["requests_total"] += 1
        if res["is_confident"]:
            _metrics["requests_confident"] += 1
        _metrics["total_latency_ms"] += res["latency_ms"]
        _metrics["tokens_generated"] += req.max_tokens
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/smart_compose")
def smart_compose_endpoint(req: SmartComposeRequest):
    completer = get_completer()
    try:
        res = completer.smart_compose(
            prefix=req.prefix,
            suffix=req.suffix,
            max_tokens=req.max_tokens,
            num_steps=req.num_steps,
            temperature=req.temperature,
            stop_at_sentence=req.stop_at_sentence,
        )
        _metrics["requests_total"] += 1
        _metrics["total_latency_ms"] += res["latency_ms"]
        _metrics["tokens_generated"] += req.max_tokens
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/fill_blanks")
def fill_blanks_endpoint(req: FillBlanksRequest):
    completer = get_completer()
    try:
        return completer.fill_blanks(
            template=req.template,
            blank_marker=req.blank_marker,
            tokens_per_blank=req.tokens_per_blank,
            num_steps=req.num_steps,
            temperature=req.temperature,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/denoise")
def denoise_endpoint(req: DenoiseRequest):
    completer = get_completer()
    try:
        return completer.denoise_text(
            text=req.text,
            num_steps=req.num_steps,
            temperature=req.temperature,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/completions")
def openai_completions(req: OpenAICompletionRequest):
    completer = get_completer()
    raw_prompt = req.prompt if isinstance(req.prompt, str) else ("\n".join(req.prompt) if req.prompt else "")
    prefix, suffix = parse_fim_prompt(raw_prompt, req.suffix or "")

    max_tokens = min(req.max_tokens or 24, 64)
    temperature = req.temperature or 0.0

    cmpl_id = f"cmpl-{uuid.uuid4().hex[:12]}"
    created_ts = int(time.time())

    if req.stream:
        def sse_generator():
            res = completer.complete(
                prefix=prefix,
                suffix=suffix,
                max_tokens=max_tokens,
                num_steps=4,
                temperature=temperature,
                repetition_penalty=req.repetition_penalty or 1.25,
                top_k=req.top_k or 50,
                return_trajectory=True,
            )
            chunk = {
                "id": cmpl_id,
                "object": "text_completion",
                "created": created_ts,
                "model": req.model or "totadiff",
                "choices": [
                    {
                        "text": res["completion"],
                        "index": 0,
                        "logprobs": None,
                        "finish_reason": "stop",
                    }
                ],
            }
            yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse_generator(), media_type="text/event-stream")

    res = completer.complete(
        prefix=prefix,
        suffix=suffix,
        max_tokens=max_tokens,
        num_steps=4,
        temperature=temperature,
        repetition_penalty=req.repetition_penalty or 1.25,
        top_k=req.top_k or 50,
    )

    _metrics["requests_total"] += 1
    if res["is_confident"]:
        _metrics["requests_confident"] += 1
    _metrics["total_latency_ms"] += res["latency_ms"]
    _metrics["tokens_generated"] += max_tokens

    completion_text = res["completion"]
    if req.stop:
        stops = [req.stop] if isinstance(req.stop, str) else req.stop
        for s in stops:
            if s in completion_text:
                completion_text = completion_text.split(s, 1)[0]

    return {
        "id": cmpl_id,
        "object": "text_completion",
        "created": created_ts,
        "model": req.model or "totadiff",
        "choices": [
            {
                "text": completion_text,
                "index": 0,
                "logprobs": None,
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": len(completer.tokenizer.encode(prefix)) + len(completer.tokenizer.encode(suffix)),
            "completion_tokens": max_tokens,
            "total_tokens": len(completer.tokenizer.encode(prefix)) + len(completer.tokenizer.encode(suffix)) + max_tokens,
        },
        "totadiff_meta": {
            "confidence": res["confidence"],
            "latency_ms": res["latency_ms"],
            "tokens_per_sec": res["tokens_per_sec"],
        },
    }
