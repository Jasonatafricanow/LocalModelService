from collections import OrderedDict
from typing import Any

from langchain_ollama import ChatOllama

from src.core.config import get_llm_config

_MAX_CACHED_LLMS = 16
_llm_instance: ChatOllama | None = None
_llm_cache: OrderedDict[tuple[Any, ...], ChatOllama] = OrderedDict()


def llm_cache_key(llm_cfg: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(llm_cfg.get("model", "qwen2.5")),
        str(llm_cfg.get("base_url", "http://localhost:11434")),
        float(llm_cfg.get("temperature", 0.7)),
        float(llm_cfg.get("top_p", 0.9)),
        int(llm_cfg.get("num_ctx", 4096)),
        int(llm_cfg.get("max_tokens", 4096)),
        float(llm_cfg.get("timeout", 600)),
        llm_cfg.get("keep_alive", -1),
    )


def reset_llm_cache() -> None:
    global _llm_instance
    _llm_instance = None
    _llm_cache.clear()


def get_llm(cfg: dict[str, Any] | None = None) -> ChatOllama:
    global _llm_instance
    llm_cfg = get_llm_config(cfg)
    key = llm_cache_key(llm_cfg)
    cached = _llm_cache.get(key)
    if cached is not None:
        _llm_cache.move_to_end(key)
        if cfg is None:
            _llm_instance = cached
        return cached

    timeout_seconds = float(llm_cfg.get("timeout", 600))
    instance = ChatOllama(
        model=llm_cfg.get("model", "qwen2.5"),
        base_url=llm_cfg.get("base_url", "http://localhost:11434"),
        temperature=llm_cfg.get("temperature", 0.7),
        top_p=llm_cfg.get("top_p", 0.9),
        num_ctx=llm_cfg.get("num_ctx", 4096),
        num_predict=llm_cfg.get("max_tokens", 4096),
        keep_alive=llm_cfg.get("keep_alive", -1),
        client_kwargs={"timeout": timeout_seconds},
    )
    while len(_llm_cache) >= _MAX_CACHED_LLMS:
        _llm_cache.popitem(last=False)
    _llm_cache[key] = instance
    if cfg is None or _llm_instance is None:
        _llm_instance = instance
    return instance
