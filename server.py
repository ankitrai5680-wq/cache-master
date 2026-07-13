"""
Cache-Master :: HTTP Middleware Layer (optional)
=================================================

Exposes the optimization engine as a FastAPI service, so non-Python stacks
(Node, Go, Ruby, ...) can route their Claude payloads through Cache-Master
before hitting the API.

Run it:

    uvicorn server:app --reload --port 8135

Endpoints
---------
POST /v1/optimize   Restructure a payload for optimal caching. Returns the
                    ready-to-send Anthropic payload plus the decision report.
                    Side-effect free — your own client sends the request.

POST /v1/messages   Full simulation loop: optimize the payload, execute it
                    against the offline mock Anthropic API (with a live
                    simulated prompt cache + TTL), record metrics, and return
                    the response, usage, report, and running ROI.

GET  /v1/metrics    Cumulative cache-performance + ROI snapshot for all
                    traffic served through POST /v1/messages.

POST /v1/metrics/reset   Clear accumulated metrics (handy between demos).

Interactive docs at http://127.0.0.1:8135/docs once running.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from cache_master_proxy import DEFAULT_MODEL, CacheMasterProxy
from metrics import CacheMetrics
from mock_anthropic_client import MockAnthropicClient, TooManyBreakpointsError

app = FastAPI(
    title="Cache-Master",
    description=(
        "Automated prompt-caching middleware for Claude APIs: separates static "
        "from dynamic prompt content, applies ephemeral cache_control markers "
        "at optimal breakpoints, and tracks the financial ROI."
    ),
    version="1.0.0",
)

# One shared simulated backend so the cache warms across requests, exactly
# like production traffic hitting the same Anthropic org.
_mock_client = MockAnthropicClient()
_metrics_by_model: dict[str, CacheMetrics] = {}


def _metrics_for(model: str) -> CacheMetrics:
    if model not in _metrics_by_model:
        _metrics_by_model[model] = CacheMetrics(model=model)
    return _metrics_by_model[model]


class OptimizeRequest(BaseModel):
    """A standard Messages API payload, pre-optimization."""

    model: str = Field(default=DEFAULT_MODEL)
    system: Any = Field(
        default=None,
        description="System prompt: a string or a list of content blocks.",
    )
    static_documents: Optional[list[Any]] = Field(
        default=None,
        description=(
            "Large stable context (knowledge bases, extracted PDFs) as "
            '[{"title": ..., "text": ...}] or plain strings. Injected into '
            "the cached static prefix."
        ),
    )
    tools: Optional[list[dict[str, Any]]] = Field(default=None)
    messages: list[dict[str, Any]] = Field(
        description="Rolling conversation history, oldest first."
    )
    max_tokens: int = Field(default=1024, ge=1)
    conversation_caching: bool = Field(
        default=True,
        description="Also cache the conversation incrementally (multi-turn).",
    )
    cache_ttl: str = Field(default="5m", pattern="^(5m|1h)$")


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "cache-master",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": ["/v1/optimize", "/v1/messages", "/v1/metrics"],
    }


@app.post("/v1/optimize")
def optimize(request: OptimizeRequest) -> dict[str, Any]:
    proxy = CacheMasterProxy(
        model=request.model,
        conversation_caching=request.conversation_caching,
        cache_ttl=request.cache_ttl,
    )
    payload, report = proxy.optimize(
        messages=request.messages,
        system=request.system,
        static_documents=request.static_documents,
        tools=request.tools,
        max_tokens=request.max_tokens,
    )
    return {"payload": payload, "report": report.to_dict()}


@app.post("/v1/messages")
def create_message(request: OptimizeRequest) -> dict[str, Any]:
    proxy = CacheMasterProxy(
        model=request.model,
        conversation_caching=request.conversation_caching,
        cache_ttl=request.cache_ttl,
    )
    payload, report = proxy.optimize(
        messages=request.messages,
        system=request.system,
        static_documents=request.static_documents,
        tools=request.tools,
        max_tokens=request.max_tokens,
    )
    try:
        response = _mock_client.messages.create(**payload)
    except TooManyBreakpointsError as exc:  # defense in depth; proxy caps at 4
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    metrics = _metrics_for(request.model)
    metrics.record(response.usage, report=report)

    return {
        "response": {
            "id": response.id,
            "type": response.type,
            "role": response.role,
            "model": response.model,
            "stop_reason": response.stop_reason,
            "content": [asdict(block) for block in response.content],
            "usage": response.usage.to_dict(),
        },
        "cache_debug": response.cache_debug,
        "report": report.to_dict(),
        "metrics": metrics.to_dict(),
    }


@app.get("/v1/metrics")
def get_metrics(model: Optional[str] = None) -> dict[str, Any]:
    if model is not None:
        if model not in _metrics_by_model:
            raise HTTPException(
                status_code=404, detail=f"No traffic recorded for model {model!r}."
            )
        return _metrics_by_model[model].to_dict()
    return {m: metrics.to_dict() for m, metrics in _metrics_by_model.items()}


@app.post("/v1/metrics/reset")
def reset_metrics() -> dict[str, str]:
    _metrics_by_model.clear()
    return {"status": "metrics cleared"}
