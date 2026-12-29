import asyncio
import json
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
import ollama
import requests
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from src.agent.agent import get_agent
from src.api.auth import (
    ApiPrincipal,
    optional_tools_key_valid,
    require_api_principal,
    require_tools_principal,
)
from src.api.schemas import ChatCompletionRequest, ChatRequest, ToolInvokeRequest
from src.core.config import get_agent_config, get_llm_config, load_config
from src.memory.manager import ConversationMemory
from src.tools.registry import registry

logger = logging.getLogger(__name__)
router = APIRouter()

_UPSTREAM_TIMEOUT_ERRORS = (httpx.TimeoutException, requests.Timeout, TimeoutError)
_UPSTREAM_TRANSPORT_ERRORS = (
    httpx.HTTPError,
    ollama.ResponseError,
    ollama.RequestError,
    requests.RequestException,
    ConnectionError,
    OSError,
)


def _create_default_memory() -> ConversationMemory:
    db_path = os.getenv("OPENCLAW_MEMORY_DB", "").strip() or None
    if db_path is None:
        try:
            mem_cfg = load_config().get("memory", {})
            if isinstance(mem_cfg, dict) and isinstance(mem_cfg.get("db_path"), str) and mem_cfg["db_path"].strip():
                db_path = mem_cfg["db_path"].strip()
        except (OSError, ValueError):
            db_path = None
    return ConversationMemory(db_path=db_path)


memory = _create_default_memory()

_HEALTH_CACHE_TTL_SECONDS = 5.0
_health_cache: dict[tuple[str, str | None], tuple[float, dict[str, Any]]] = {}


def _chat_tools_allowed(tools_key_valid: bool) -> bool:
    """Gate tool execution in chat endpoints behind explicit authorization."""
    if tools_key_valid:
        return True
    env_opt_in = os.getenv("OPENCLAW_ALLOW_CHAT_TOOLS", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if env_opt_in:
        return bool(get_agent_config().get("enable_tools", False))
    return False


def _raise_mapped_chat_error(exc: BaseException, context: str) -> HTTPException:
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, _UPSTREAM_TIMEOUT_ERRORS):
        logger.warning("%s timed out talking to upstream model service: %s", context, type(exc).__name__)
        return HTTPException(status_code=504, detail="Upstream model service timed out")
    if isinstance(exc, _UPSTREAM_TRANSPORT_ERRORS):
        logger.warning("%s failed talking to upstream model service: %s", context, type(exc).__name__)
        return HTTPException(status_code=502, detail="Upstream model service unavailable")
    logger.exception("%s unexpected internal failure", context)
    return HTTPException(status_code=500, detail="Internal server error")


def _resolve_completion_cfg(req: ChatCompletionRequest) -> tuple[str, dict[str, Any] | None]:
    base_llm_cfg = dict(get_llm_config())
    default_model = str(base_llm_cfg.get("model") or "qwen2.5")
    requested_model = (req.model or "").strip() or default_model
    has_override = (
        requested_model != default_model
        or req.temperature is not None
        or req.max_tokens is not None
    )
    if not has_override:
        return requested_model, None
    merged_llm = dict(base_llm_cfg)
    merged_llm["model"] = requested_model
    if req.temperature is not None:
        merged_llm["temperature"] = req.temperature
    if req.max_tokens is not None:
        merged_llm["max_tokens"] = req.max_tokens
    return requested_model, {"llm": merged_llm, "agent": dict(get_agent_config())}


async def _prime_stream(stream: AsyncIterator[str], context: str) -> tuple[str | None, AsyncIterator[str]]:
    """Pull the first non-empty token before sending HTTP 200 SSE headers."""
    iterator = aiter(stream)
    try:
        while True:
            first = await anext(iterator)
            if first:
                return first, iterator
    except StopAsyncIteration:
        return None, iterator
    except Exception as exc:  # noqa: BLE001
        raise _raise_mapped_chat_error(exc, context) from exc


def _openai_chunk_sse(chunk_id: str, created: int, model: str, delta: dict[str, Any], finish_reason: str | None) -> str:
    payload = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


@router.get("/health")
async def health():
    """Cheap cached public health check (never leaks internal error details)."""
    llm_cfg = get_llm_config()
    base_url = llm_cfg.get("base_url", "http://localhost:11434")
    model = llm_cfg.get("model")
    cache_key = (base_url, model)
    now = time.monotonic()
    cached = _health_cache.get(cache_key)
    if cached is not None and (now - cached[0]) < _HEALTH_CACHE_TTL_SECONDS:
        return dict(cached[1])

    try:
        resp = await asyncio.to_thread(
            requests.get, f"{base_url}/api/tags", timeout=5
        )
        connected = resp.status_code == 200
        result = {
            "status": "ok" if connected else "degraded",
            "model": model,
            "ollama": "connected" if connected else "disconnected",
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("Health probe to Ollama failed: %s", type(exc).__name__)
        result = {
            "status": "degraded",
            "model": model,
            "ollama": "disconnected",
        }
    _health_cache[cache_key] = (now, result)
    return dict(result)


@router.get("/models")
async def list_models(
    _principal: ApiPrincipal = Depends(require_api_principal),
):
    llm_cfg = get_llm_config()
    base_url = llm_cfg.get("base_url", "http://localhost:11434")
    try:
        resp = await asyncio.to_thread(
            requests.get, f"{base_url}/api/tags", timeout=5
        )
    except _UPSTREAM_TIMEOUT_ERRORS as exc:
        logger.warning("Timed out fetching models from Ollama: %s", type(exc).__name__)
        raise HTTPException(status_code=504, detail="Upstream model service timed out") from exc
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to fetch models from Ollama: %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="Upstream model service unavailable") from exc

    if resp.status_code != 200:
        logger.warning("Ollama /api/tags returned non-200 status: %s", resp.status_code)
        raise HTTPException(
            status_code=502,
            detail=f"Upstream model service returned status {resp.status_code}",
        )
    try:
        return resp.json()
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="Invalid JSON from upstream model service") from exc


@router.post("/chat")
async def chat(
    req: ChatRequest,
    principal: ApiPrincipal = Depends(require_api_principal),
    tools_key_valid: bool = Depends(optional_tools_key_valid),
):
    agent = get_agent(enable_tools=_chat_tools_allowed(tools_key_valid))
    lock = memory.session_lock(principal.owner_id, req.session_id)
    async with lock:
        history = memory.get_history(principal.owner_id, req.session_id)
        try:
            reply = await agent.achat(req.message, history)
        except Exception as exc:  # noqa: BLE001
            raise _raise_mapped_chat_error(exc, "POST /chat") from exc

        memory.add_message(principal.owner_id, req.session_id, "user", req.message)
        memory.add_message(principal.owner_id, req.session_id, "assistant", reply)

    return {
        "status": "ok",
        "session_id": req.session_id,
        "response": reply,
        "model": get_llm_config().get("model"),
    }


@router.post("/chat/stream")
async def chat_stream(
    req: ChatRequest,
    principal: ApiPrincipal = Depends(require_api_principal),
    tools_key_valid: bool = Depends(optional_tools_key_valid),
):
    agent = get_agent(enable_tools=_chat_tools_allowed(tools_key_valid))
    lock = memory.session_lock(principal.owner_id, req.session_id)
    await lock.acquire()
    try:
        history = memory.get_history(principal.owner_id, req.session_id)
        first_chunk, iterator = await _prime_stream(agent.astream(req.message, history), "POST /chat/stream")
    except BaseException:
        lock.release()
        raise

    async def generate() -> AsyncIterator[str]:
        parts: list[str] = []
        completed = False
        try:
            if first_chunk:
                parts.append(first_chunk)
                yield "data: " + json.dumps({"content": first_chunk}, ensure_ascii=False) + "\n\n"
            async for chunk in iterator:
                if chunk:
                    parts.append(chunk)
                    yield "data: " + json.dumps({"content": chunk}, ensure_ascii=False) + "\n\n"
            completed = True
            yield "data: [DONE]\n\n"
        except _UPSTREAM_TIMEOUT_ERRORS:
            logger.warning("POST /chat/stream timed out mid-stream")
            yield "data: " + json.dumps({"error": "Upstream model service timed out"}) + "\n\n"
        except _UPSTREAM_TRANSPORT_ERRORS:
            logger.warning("POST /chat/stream disconnected mid-stream")
            yield "data: " + json.dumps({"error": "Upstream model service disconnected"}) + "\n\n"
        finally:
            try:
                if completed:
                    memory.add_message(principal.owner_id, req.session_id, "user", req.message)
                    memory.add_message(principal.owner_id, req.session_id, "assistant", "".join(parts))
            finally:
                lock.release()

    return StreamingResponse(generate(), media_type="text/event-stream")


@router.post("/v1/chat/completions")
async def chat_completions(
    req: ChatCompletionRequest,
    _principal: ApiPrincipal = Depends(require_api_principal),
    tools_key_valid: bool = Depends(optional_tools_key_valid),
):
    effective_model, override_cfg = _resolve_completion_cfg(req)
    tools_enabled = _chat_tools_allowed(tools_key_valid)
    agent = (
        get_agent(override_cfg, enable_tools=tools_enabled)
        if override_cfg is not None
        else get_agent(enable_tools=tools_enabled)
    )
    conversation = [{"role": m.role, "content": m.content} for m in req.messages]

    if req.stream:
        first_chunk, iterator = await _prime_stream(
            agent.astream(conversation, None),
            "POST /v1/chat/completions (stream)",
        )
        chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        async def generate() -> AsyncIterator[str]:
            try:
                if first_chunk is not None:
                    yield _openai_chunk_sse(
                        chunk_id,
                        created,
                        effective_model,
                        {"role": "assistant", "content": first_chunk},
                        None,
                    )
                else:
                    yield _openai_chunk_sse(chunk_id, created, effective_model, {"role": "assistant"}, None)
                async for chunk in iterator:
                    if chunk:
                        yield _openai_chunk_sse(chunk_id, created, effective_model, {"content": chunk}, None)
                yield _openai_chunk_sse(chunk_id, created, effective_model, {}, "stop")
                yield "data: [DONE]\n\n"
            except (_UPSTREAM_TIMEOUT_ERRORS, _UPSTREAM_TRANSPORT_ERRORS) as exc:
                logger.warning("Mid-stream interruption in /v1/chat/completions: %s", type(exc).__name__)
                yield "data: " + json.dumps({"error": {"message": "Upstream stream interrupted"}}) + "\n\n"

        return StreamingResponse(generate(), media_type="text/event-stream")

    try:
        reply = await agent.achat(conversation, None)
    except Exception as exc:  # noqa: BLE001
        raise _raise_mapped_chat_error(exc, "POST /v1/chat/completions") from exc

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "model": effective_model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
        "created": int(time.time()),
    }


@router.get("/tools")
async def list_tools(
    _principal: ApiPrincipal = Depends(require_tools_principal),
):
    tools = registry.list_tools()
    return {"tools": tools, "count": len(tools)}


@router.post("/tools/{name}/invoke")
async def invoke_tool(
    name: str,
    req: ToolInvokeRequest,
    _principal: ApiPrincipal = Depends(require_tools_principal),
):
    tool = registry.get(name)
    if not tool:
        raise HTTPException(status_code=404, detail=f"Tool '{name}' not found")
    try:
        result = await asyncio.to_thread(tool.run, **req.arguments)
        return {"status": "ok", "tool": name, "result": result}
    except Exception:  # noqa: BLE001
        logger.exception("Tool '%s' execution failed", name)
        raise HTTPException(status_code=500, detail="Tool execution failed") from None


@router.get("/sessions")
async def list_sessions(
    principal: ApiPrincipal = Depends(require_api_principal),
):
    sessions = memory.list_sessions(principal.owner_id)
    return {"sessions": sessions, "count": len(sessions)}


@router.delete("/sessions/{session_id}")
async def clear_session(
    session_id: str,
    principal: ApiPrincipal = Depends(require_api_principal),
):
    memory.clear(principal.owner_id, session_id)
    return {"status": "ok", "session_id": session_id}


@router.api_route(
    "/{full_path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    include_in_schema=False,
)
async def friendly_404(full_path: str, request: Request):
    return JSONResponse(
        status_code=404,
        content={
            "error": "Not Found",
            "path": request.url.path,
            "hint": "Unknown endpoint. See GET / for service info.",
        },
    )
