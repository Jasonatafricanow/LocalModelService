"""Model recommendation, selection, and download manager.

Built on top of the GPU detector and Ollama API to provide:
1. Model recommendation based on GPU profile
2. Interactive model selection
3. Model download with progress
4. Auto-configuration of agent_llm_config.json
"""
from collections.abc import Callable
from dataclasses import dataclass
import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any

from . import ollama as ollama_mod

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_FILE = _PROJECT_ROOT / "config" / "agent_llm_config.json"


@dataclass(frozen=True)
class ModelSpec:
    """Single source of truth for a model's size, Q4 peak VRAM, and FP16 KV footprint."""

    params: str
    ram_min: int
    disk_gb: float
    vram_gb: float
    kv_per_1k_gb: float | None = None


@dataclass(frozen=True)
class TierSpec:
    """Single source of truth for a hardware tier's UI copy and chat/vision pair."""

    label: str
    note: str
    chat: str
    vision: str | None


# VL VRAM entries reflect PEAK VRAM (including vision encoder compute buffers
# during image processing), which is the worst case for VRAM planning.
# KV cache entries are conservative FP16 GB per 1 024 tokens (Qwen uses GQA).
MODEL_SPECS: dict[str, ModelSpec] = {
    "qwen2.5:0.5b":     ModelSpec("0.5B",     2,  0.5,  0.5),
    "qwen2.5:1.5b":     ModelSpec("1.5B",     4,  1.0,  1.0),
    "qwen2.5:3b":       ModelSpec("3B",       4,  2.0,  2.0, 0.06),
    "qwen2.5:7b":       ModelSpec("7B",       8,  4.5,  4.5, 0.12),
    "qwen2.5:14b":      ModelSpec("14B",     16,  9.0,  9.0, 0.20),
    "qwen2.5:32b":      ModelSpec("32B",     24, 20.0, 19.0, 0.22),
    "qwen2.5:72b":      ModelSpec("72B",     48, 45.0, 43.0),
    "qwen2.5vl:3b":     ModelSpec("3B (VL)",  4,  2.0,  4.0, 0.08),
    "qwen2.5vl:7b":     ModelSpec("7B (VL)",  8,  4.5,  7.5, 0.14),
    "qwen2.5vl:14b":    ModelSpec("14B (VL)", 12, 9.0, 11.0, 0.22),
    "qwen2.5vl:32b":    ModelSpec("32B (VL)", 20, 19.0, 21.0, 0.25),
    "qwen2.5vl:72b":    ModelSpec("72B (VL)", 40, 43.0, 45.0, 0.30),
    "nomic-embed-text": ModelSpec("embed",    2,  0.3,  0.3),
    "llama3.2:3b":      ModelSpec("3B",       4,  2.0,  2.0),
    "llama3.2:1b":      ModelSpec("1B",       4,  1.0,  1.0),
}

# On 8 GB cards the 7B chat + 7B vision pair cannot stay resident simultaneously,
# so write_config uses a finite keep_alive to let Ollama swap models on demand.
TIER_SPECS: dict[str, TierSpec] = {
    "cpu": TierSpec(
        label="CPU (no GPU)",
        note="Qwen2.5 3B for daily use; can also pull qwen2.5vl:3b for vision testing (slow but works)",
        chat="qwen2.5:3b",
        vision=None,
    ),
    "nvidia_8gb": TierSpec(
        label="NVIDIA ~8 GB (e.g. RTX 4060)",
        note="Qwen2.5 7B chat + 7B VL — fits with model swapping on 8 GB cards",
        chat="qwen2.5:7b",
        vision="qwen2.5vl:7b",
    ),
    "nvidia_16gb": TierSpec(
        label="NVIDIA ~16 GB (e.g. RTX 4070+)",
        note="Multimodal (VL) — 14B Q4 (~9 GB) with GPU headroom",
        chat="qwen2.5:14b",
        vision="qwen2.5vl:7b",
    ),
    "amd_16gb": TierSpec(
        label="AMD ~16 GB (e.g. RX 9070 XT)",
        note="Multimodal (VL) — ROCm verified, 14B Q4 fits",
        chat="qwen2.5:14b",
        vision="qwen2.5vl:7b",
    ),
    "high": TierSpec(
        label="High-end (24GB+)",
        note="Multimodal (VL) — 32B Q4 for production quality",
        chat="qwen2.5:32b",
        vision="qwen2.5vl:7b",
    ),
}

# Derived compatibility views backed by MODEL_SPECS / TIER_SPECS.
MODEL_SIZES = {k: {"params": s.params, "ram_min": s.ram_min, "disk": s.disk_gb} for k, s in MODEL_SPECS.items()}
MODEL_VRAM_GB = {k: s.vram_gb for k, s in MODEL_SPECS.items()}
KV_CACHE_PER_1K_TOKENS_GB = {k: s.kv_per_1k_gb for k, s in MODEL_SPECS.items() if s.kv_per_1k_gb is not None}
TIER_META = {k: {"label": t.label, "note": t.note} for k, t in TIER_SPECS.items()}
TIER_MODELS = {k: {"chat": t.chat, "vision": t.vision} for k, t in TIER_SPECS.items()}

OLLAMA_OVERHEAD_GB = 0.3  # Minimal Ollama + CUDA context overhead
SAFETY_MARGIN_GB = 0.3    # Small headroom


def _resolve_tier(gpu_type: str, vram: float) -> str:
    if gpu_type in ("nvidia", "amd") and vram >= 24:
        return "high"
    if gpu_type == "nvidia":
        return "nvidia_16gb" if vram >= 14 else "nvidia_8gb"
    if gpu_type == "amd":
        return "amd_16gb"
    return "cpu"


def get_recommendation_from_gpu(gpu_info: dict[str, Any]) -> dict[str, Any]:
    """Map GPU detection result to a model recommendation set.

    Model names are read directly from *gpu_info* (which comes from
    :func:`gpu_detector.detect_gpu`), keeping model selection centralised.
    """
    gpu_type = gpu_info.get("type", "cpu")
    vram = gpu_info.get("vram_gb", 0)
    tier = _resolve_tier(gpu_type, vram)
    spec = TIER_SPECS.get(tier, TIER_SPECS["cpu"])

    alt_tiers = ["cpu"]
    if tier in ("nvidia_8gb", "cpu"):
        alt_tiers.append("nvidia_16gb")
    if tier != "high":
        alt_tiers.append("high")

    return {
        "tier": tier,
        "vram_gb": vram,
        "label": spec.label,
        "chat": gpu_info.get("recommended_model", "qwen2.5:3b"),
        "vision": gpu_info.get("recommended_vision_model"),
        "embed": "nomic-embed-text",
        "note": spec.note,
        "alternatives": [
            {
                "label": TIER_SPECS[t].label,
                "note": TIER_SPECS[t].note,
                "chat": TIER_SPECS[t].chat,
                "vision": TIER_SPECS[t].vision,
            }
            for t in alt_tiers if t != tier
        ],
    }


_VISION_MODEL_TOKENS = (
    "vl",
    "llava",
    "bakllava",
    "moondream",
    "minicpm-v",
    "pixtral",
    "vision",
)


def canonical_model_tag(model_name: str) -> str:
    stripped = model_name.strip()
    if not stripped:
        return ""
    return stripped if ":" in stripped else f"{stripped}:latest"


def model_names_match(requested: str, installed: str) -> bool:
    if not requested.strip() or not installed.strip():
        return False
    return canonical_model_tag(requested) == canonical_model_tag(installed)


def is_vision_model(model_name: str) -> bool:
    """Return True when *model_name* is a multimodal vision model."""
    lowered = model_name.strip().lower()
    if not lowered:
        return False
    spec = _find_model_spec(lowered)
    if spec is not None and "(vl)" in spec.params.lower():
        return True
    base = lowered.partition(":")[0]
    return any(tok in base for tok in _VISION_MODEL_TOKENS)


def _find_model_spec(model_name: str) -> ModelSpec | None:
    if not model_name:
        return None
    exact = MODEL_SPECS.get(model_name)
    if exact is not None:
        return exact
    for key in sorted(MODEL_SPECS, key=len, reverse=True):
        if model_name.startswith(key):
            return MODEL_SPECS[key]
    base = model_name.partition(":")[0]
    for key, spec in MODEL_SPECS.items():
        if key.startswith(f"{base}:") or key == base:
            return spec
    return None


def get_model_size_info(model_name: str) -> dict[str, Any]:
    """Return size info for a known model, or a best-guess."""
    spec = _find_model_spec(model_name)
    if spec is not None:
        return {"params": spec.params, "ram_min": spec.ram_min, "disk": spec.disk_gb}
    return {"params": "?", "ram_min": 8, "disk": 5.0}


def _find_model_vram(model_name: str) -> float:
    """Estimate VRAM footprint for *model_name* in GB."""
    spec = _find_model_spec(model_name)
    return spec.vram_gb if spec is not None else 8.0


def _find_kv_cache_gb_per_1k(model_name: str) -> float:
    """Estimate KV cache footprint per 1 024 tokens in GB."""
    spec = _find_model_spec(model_name)
    return spec.kv_per_1k_gb if spec is not None and spec.kv_per_1k_gb is not None else 0.20


def calc_remaining_vram(gpu_vram_gb: float, chat_model: str) -> dict[str, Any]:
    """Calculate how much VRAM is left after loading *chat_model*."""
    model_gb = _find_model_vram(chat_model)
    overhead_gb = OLLAMA_OVERHEAD_GB + SAFETY_MARGIN_GB
    remaining_gb = gpu_vram_gb - model_gb - overhead_gb

    return {
        "total_gb": gpu_vram_gb,
        "model_gb": round(model_gb, 1),
        "overhead_gb": round(overhead_gb, 1),
        "remaining_gb": round(max(remaining_gb, 0), 1),
        "detail": (
            f"{gpu_vram_gb} GB VRAM | model ~{model_gb:.1f} GB"
            f" | overhead ~{overhead_gb:.1f} GB"
            f" | free ~{max(remaining_gb, 0):.1f} GB"
        ),
    }


def recommend_num_ctx(gpu_vram_gb: float, chat_model: str) -> int:
    """Recommend a safe ``num_ctx`` (context window) for *chat_model*.

    Ollama pre-allocates KV cache for the full context window, so this
    value directly determines VRAM usage.  Clamped to common tiers.
    """
    remaining_gb = calc_remaining_vram(gpu_vram_gb, chat_model)["remaining_gb"]
    kv_per_1k = _find_kv_cache_gb_per_1k(chat_model)

    if kv_per_1k <= 0 or remaining_gb <= 0:
        return 512

    max_tokens = int(remaining_gb / kv_per_1k) * 1024
    for tier in (32768, 16384, 8192, 4096, 2048, 1024, 512, 256):
        if max_tokens >= tier:
            return tier
    return 256


def pull_model(
    model_name: str,
    on_progress: Callable | None = None,
    timeout: int = 1800,
) -> dict[str, Any]:
    """Pull an Ollama model, optionally reporting progress lines."""
    logger.info("Pulling model: %s", model_name)

    try:
        process = subprocess.Popen(
            ["ollama", "pull", model_name],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        start = time.time()
        for line in iter(process.stdout.readline, ""):
            line = line.strip()
            if line and on_progress:
                on_progress(model_name, line)

            if time.time() - start > timeout:
                process.kill()
                process.wait()
                return {
                    "ok": False,
                    "name": model_name,
                    "detail": "",
                    "error": f"Download timed out after {timeout}s",
                }

        process.wait()

        if process.returncode == 0:
            available = ollama_mod.list_models()
            pulled = any(model_names_match(model_name, str(m.get("name", ""))) for m in available)
            return {
                "ok": pulled,
                "name": model_name,
                "detail": f"Downloaded {model_name}" if pulled else "Model not found after pull",
                "error": "" if pulled else "Ollama reports model missing after pull",
            }
        return {
            "ok": False,
            "name": model_name,
            "detail": "",
            "error": f"ollama pull returned exit code {process.returncode}",
        }

    except FileNotFoundError:
        return {
            "ok": False,
            "name": model_name,
            "detail": "",
            "error": "Ollama binary not found. Install Ollama first.",
        }
    except Exception as e:
        return {
            "ok": False,
            "name": model_name,
            "detail": "",
            "error": str(e),
        }


def write_config(
    chat_model: str,
    vision_model: str | None = None,
    embed_model: str = "nomic-embed-text",
    server_port: int = 5000,
    gpu_vram_gb: float = 0,
) -> dict[str, Any]:
    """Write the selected models into ``config/agent_llm_config.json``.

    When *gpu_vram_gb* is > 0, ``num_ctx`` is auto-tuned to the largest safe
    value for the available VRAM.
    """
    num_ctx = 4096
    max_tokens = 2048  # output cap (does not affect KV cache pre-allocation)
    vram_report = ""
    if gpu_vram_gb > 0:
        vram = calc_remaining_vram(gpu_vram_gb, chat_model)
        num_ctx = recommend_num_ctx(gpu_vram_gb, chat_model)
        vram_report = f" | {vram['detail']} → num_ctx={num_ctx}"

    # Pin chat model resident (-1) unless a tight card (<16 GB) must swap with a separate vision model.
    keep_alive = 300 if (vision_model and 0 < gpu_vram_gb < 16) else -1

    config = {
        "llm": {
            "provider": "ollama",
            "model": chat_model,
            "vision_model": vision_model,
            "base_url": "http://localhost:11434",
            "temperature": 0.7,
            "top_p": 0.9,
            "num_ctx": num_ctx,
            "max_tokens": max_tokens,
            "timeout": 600,
            "keep_alive": keep_alive,
        },
        "agent": {
            "system_prompt": "你是一个智能助手，基于本地大模型运行。你可以帮助用户解答问题、提供信息和完成各种任务。请用中文回答用户的问题，保持友好和专业的态度。",
            "max_history": 40,
            "enable_tools": False,
        },
        "server": {
            "host": "127.0.0.1",
            "port": server_port,
        },
        "business": {
            "enabled": False,
            "base_url": "",
            "timeout": 8,
            "auth": {"scheme": "bearer", "token_env": "STORE_API_TOKEN"},
            "endpoints": {
                "stock": "/stock/{code}",
                "order": "/orders/{order_id}",
                "products": "/products",
            },
        },
    }

    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    detail = f"model={chat_model}"
    if vision_model:
        detail += f", vision={vision_model}"
    detail += f", num_ctx={num_ctx}, keep_alive={keep_alive}{vram_report}"
    return {"ok": True, "detail": detail, "path": str(CONFIG_FILE)}
