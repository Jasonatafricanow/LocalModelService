"""Main message handler for the WhatsApp Customer Service module.

Orchestrates the full message processing pipeline with lazy initialization:

  1. Vision analysis (if image is present and a vision model is available)
  2. Intent classification via :mod:`intents`
  3. Business-logic lookup via :mod:`business_ops`
  4. Response generation (localized template fill or LLM fallback)
  5. Message dispatch via :class:`whatsapp_bridge.WhatsAppBridge`
"""
import logging
import os
import threading
from typing import Any

import requests

from src.core.config import get_llm_config
from src.i18n import LangManager, LangSession
from src.install import gpu_detector
from src.install.models import is_vision_model

from . import business_ops, intents, knowledge_base, vision
from .whatsapp_bridge import WhatsAppBridge

logger = logging.getLogger(__name__)

_HERE = os.path.dirname(os.path.abspath(__file__))
_TEMPLATE_DIR = os.path.join(_HERE, "templates")
_DEFAULT_KB_DIR = os.path.join(_HERE, "knowledge")

_lang = LangManager(template_dir=_TEMPLATE_DIR, default_lang="pt")
_session = LangSession(_lang, default_lang="pt", window_size=3)

_INIT_LOCK = threading.RLock()
_KB_INITIALIZED = False
_MODELS_RESOLVED = False

OLLAMA_BASE_URL = os.getenv("OLLAMA_HOST", "") or "http://localhost:11434"
LLM_MODEL: str = "qwen2.5:7b"
VISION_MODEL: str | None = None

HIGH_FREQUENCY_INTENTS = {"greeting", "goodbye", "stock_check", "order_status"}

_FALLBACK_SYSTEM_PROMPT = (
    "You are a helpful customer service assistant for LojaTech, "
    "an electronics store.\n"
    "Customer intent: {intent}\n"
    "{lang_instruction}\n\n"
    "Keep responses concise (under 200 characters) and helpful.\n"
    "Do not use markdown formatting.\n"
    "Respond directly to the customer — no introductory phrases."
)

_ORDER_STATUS_PT = {
    "pending": "pendente",
    "paid": "pago",
    "processing": "em processamento",
    "shipped": "enviado",
    "delivered": "entregue",
    "cancelled": "cancelado",
}


def _resolve_knowledge_dir() -> str:
    obsidian_vault = os.getenv(
        "OBSIDIAN_VAULT",
        os.path.join(_HERE, "..", "..", "..", "whatsapp-cs-kb"),
    )
    if os.path.isdir(os.path.join(obsidian_vault, "话术库")):
        return obsidian_vault
    return _DEFAULT_KB_DIR


def _resolve_runtime_settings() -> tuple[str, str, str | None, float]:
    base_url = os.getenv("OLLAMA_HOST", "").strip()
    chat_model: str | None = None
    vision_model: str | None = None
    timeout_s = 15.0
    try:
        llm_cfg = get_llm_config()
        if not base_url:
            base_url = str(llm_cfg.get("base_url") or "").strip()
        chat_model = llm_cfg.get("model") or None
        vision_model = llm_cfg.get("vision_model") or None
        raw_timeout = llm_cfg.get("timeout")
        if isinstance(raw_timeout, int | float) and raw_timeout > 0:
            timeout_s = min(float(raw_timeout), 15.0)
    except (OSError, ValueError) as exc:
        logger.warning("Could not load LLM config, falling back to defaults: %s", exc)

    if not chat_model:
        gpu = gpu_detector.detect_gpu()
        chat_model = str(gpu.get("recommended_model") or "qwen2.5:3b")
        if not vision_model:
            vision_model = gpu.get("recommended_vision_model")
    if not vision_model and chat_model and is_vision_model(chat_model):
        vision_model = chat_model

    return (base_url or "http://localhost:11434").rstrip("/"), chat_model, vision_model, timeout_s


def ensure_initialized(*, force: bool = False) -> tuple[str, str, str | None, float]:
    """Lazily resolve models, Ollama URL, and knowledge base on first real message."""
    global _KB_INITIALIZED, _MODELS_RESOLVED, LLM_MODEL, OLLAMA_BASE_URL, VISION_MODEL
    with _INIT_LOCK:
        base_url, chat_model, vision_model, timeout_s = _resolve_runtime_settings()
        OLLAMA_BASE_URL = base_url
        if force or not _MODELS_RESOLVED:
            LLM_MODEL = chat_model
            VISION_MODEL = vision_model
            _MODELS_RESOLVED = True
        if force or not _KB_INITIALIZED:
            knowledge_base.load_knowledge(_resolve_knowledge_dir(), ollama_base_url=OLLAMA_BASE_URL)
            _KB_INITIALIZED = True
        return OLLAMA_BASE_URL, LLM_MODEL, VISION_MODEL, timeout_s


def _is_ollama_reachable(base_url: str, timeout_s: float) -> bool:
    probe_timeout = max(0.5, min(timeout_s, 2.0))
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=probe_timeout)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def _heuristic_offline_intent(text: str) -> str:
    lowered = text.strip().lower()
    if not lowered:
        return "unknown"
    if _find_order_id(text) or any(w in lowered for w in ("pedido", "order", "entrega", "delivery")):
        return "order_status"
    stock_terms = ("estoque", "stock", "disponível", "disponivel", "custa", "price")
    if _find_product_in_text(text) or any(w in lowered for w in stock_terms):
        return "stock_check"
    if any(w in lowered for w in ("olá", "ola", "bom dia", "boa tarde", "boa noite", "hello", "hi ")):
        return "greeting"
    if any(w in lowered for w in ("tchau", "obrigado", "obrigada", "bye", "thanks")):
        return "goodbye"
    return "unknown"


def _build_vision_context(vision_info: dict[str, Any] | None) -> str:
    if not vision_info or not vision_info.get("product_model"):
        return ""
    return (
        f"\nThe customer sent an image showing:\n"
        f"  Product: {vision_info['product_model']}\n"
        f"  Quantity: {vision_info.get('quantity', 'unknown')}\n"
        f"  Serial numbers: {vision_info.get('serial_numbers', [])}\n"
    )


def _llm_fallback(
    message: str,
    intent: str,
    lang: str,
    vision_info: dict[str, Any] | None = None,
    locked: bool = False,
    *,
    base_url: str | None = None,
    model: str | None = None,
    timeout_s: float = 15.0,
) -> str:
    """Generate a natural-language response via Ollama for non-templated intents."""
    lang_instruction = (
        _lang.get_lock_instruction(lang) if locked else _lang.get_llm_instruction(lang)
    )
    vision_context = _build_vision_context(vision_info)
    user_message = f"{vision_context}\nCustomer message: {message}" if vision_context else message

    system_prompt = _FALLBACK_SYSTEM_PROMPT.format(
        intent=intent,
        lang_instruction=lang_instruction,
    )
    knowledge_context = knowledge_base.retrieve(message)
    if knowledge_context:
        system_prompt += f"\n\nRelevant knowledge base context:\n{knowledge_context}"

    payload = {
        "model": model or LLM_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 256},
    }

    try:
        resp = requests.post(
            f"{base_url or OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=timeout_s,
        )
        resp.raise_for_status()
        result = resp.json()
        return str(result.get("message", {}).get("content", "")).strip()
    except requests.RequestException as exc:
        logger.error("LLM fallback failed: %s", exc)
        if intent == "unknown":
            return _lang.t("unknown", lang, default="Sorry, I did not understand that.")
        return _lang.t("error", lang, default="Sorry, an error occurred.")


def _find_product_in_text(text: str) -> str | None:
    """Scan *text* for a known product model identifier."""
    known = business_ops.get_known_products()
    upper_set = {p.upper(): p for p in known}

    for word in text.upper().split():
        cleaned = word.strip(".,!?[]():;\"'")
        if cleaned in upper_set:
            return upper_set[cleaned]
    return None


def _find_order_id(text: str) -> str | None:
    """Extract a numeric order ID (4+ digits, e.g. ``#12345`` or ``12345``) without regex."""
    run: list[str] = []
    for ch in text:
        if ch.isascii() and ch.isdigit():
            run.append(ch)
        else:
            if len(run) >= 4:
                return "".join(run)
            run.clear()
    if len(run) >= 4:
        return "".join(run)
    return None


def _template_lang(lang: str) -> str:
    """Resolve effective template language supported by whatsapp_cs (pt / en)."""
    return "en" if lang == "en" else "pt"


def _format_stock_reply(product: str | None, lang: str) -> str:
    eff_lang = _template_lang(lang)
    if not product:
        detail_prompt = (
            "Informe o modelo do produto que deseja consultar (ex.: X200)."
            if eff_lang == "pt"
            else "Please specify which product model you would like to check (e.g., X200)."
        )
        return _lang.t(
            "need_more_info",
            eff_lang,
            default=f"Please tell me which product you would like to check. {detail_prompt}",
            details=detail_prompt,
        )

    info = business_ops.check_stock(product)
    in_stock = bool(info.get("in_stock"))
    qty = info.get("quantity", 0)
    price = info.get("price")
    if eff_lang == "pt":
        status_label = "em estoque" if in_stock else "sem estoque"
        if in_stock and isinstance(price, int | float):
            details = f"Temos {qty} unidade(s) disponíveis por R$ {price:.2f} cada."
        elif in_stock:
            details = f"Temos {qty} unidade(s) disponíveis."
        else:
            details = "No momento este item está indisponível para pronta entrega."
    else:
        status_label = "in stock" if in_stock else "out of stock"
        details = str(info.get("message") or "")

    return _lang.t(
        "stock_check_result",
        eff_lang,
        default="Product {{product}}: {{details}}",
        product=info["product"],
        status=status_label,
        details=details,
    )


def _format_order_reply(order_id: str | None, sender: str, lang: str) -> str:
    eff_lang = _template_lang(lang)
    if not order_id:
        detail_prompt = (
            "Informe o número do pedido (ex.: #12345)."
            if eff_lang == "pt"
            else "Please provide your order number (e.g., #12345)."
        )
        return _lang.t(
            "need_more_info",
            eff_lang,
            default=f"Please provide your order number. {detail_prompt}",
            details=detail_prompt,
        )

    info = business_ops.get_order_status(order_id, requester_phone=sender)
    if not info.get("found"):
        return _lang.t(
            "order_not_found",
            eff_lang,
            default="I couldn't find order #{{order_id}} for this number.",
            order_id=info["order_id"],
        )

    raw_status = str(info.get("status") or "")
    delivery = info.get("estimated_delivery") or ("N/D" if eff_lang == "pt" else "N/A")
    if eff_lang == "pt":
        status_label = _ORDER_STATUS_PT.get(raw_status.lower(), raw_status)
        details = f"Previsão de entrega: {delivery}"
    else:
        status_label = raw_status
        details = f"Estimated delivery: {delivery}"

    return _lang.t(
        "order_status",
        eff_lang,
        default="Order #{{order_id}}: {{status}}",
        order_id=info["order_id"],
        status=status_label,
        details=details,
    )


def _enrich_with_vision(
    sender: str,
    message_text: str | None,
    image_data: bytes | None,
    base_url: str,
    vision_model: str | None,
    ollama_online: bool,
) -> tuple[str, dict[str, Any] | None]:
    text = message_text or ""
    if not image_data or not vision_model or not ollama_online:
        return text, None
    logger.debug("Analyzing image from %s (%d bytes)", sender, len(image_data))
    vision_info = vision.analyze_image(image_data, base_url, vision_model)
    if vision_info and vision_info.get("product_model"):
        enriched = (
            f"[Image shows product: {vision_info['product_model']}"
            f" qty: {vision_info.get('quantity', '?')}]"
        )
        return f"{text} {enriched}".strip(), vision_info
    logger.warning("Vision analysis returned no product info")
    return text, vision_info


def handle_message(
    bridge: WhatsAppBridge,
    sender: str,
    message_text: str | None = None,
    image_data: bytes | None = None,
) -> str:
    """Process an incoming WhatsApp message and dispatch a localized reply."""
    base_url, chat_model, vision_model, timeout_s = ensure_initialized()
    lang, locked = _session.advance(sender, message_text or "")
    ollama_online = _is_ollama_reachable(base_url, timeout_s)

    enriched_text, vision_info = _enrich_with_vision(
        sender,
        message_text,
        image_data,
        base_url,
        vision_model,
        ollama_online,
    )

    if ollama_online:
        intent = intents.classify_intent(enriched_text, base_url, chat_model, timeout=timeout_s)
    else:
        intent = _heuristic_offline_intent(enriched_text)
    logger.debug("Intent for %s: '%s' (ollama_online=%s)", sender, intent, ollama_online)

    if intent == "greeting":
        reply = _lang.t("greeting", lang, default="Hello!")
    elif intent == "goodbye":
        reply = _lang.t("goodbye", lang, default="Goodbye!")
    elif intent == "stock_check":
        product = (
            vision_info.get("product_model")
            if vision_info and vision_info.get("product_model")
            else _find_product_in_text(enriched_text)
        )
        reply = _format_stock_reply(product, lang)
    elif intent == "order_status":
        reply = _format_order_reply(_find_order_id(enriched_text), sender, lang)
    elif intent == "unknown" or not ollama_online:
        reply = _lang.t("unknown", lang, default="Sorry, I did not understand that.")
    else:
        reply = _llm_fallback(
            enriched_text,
            intent,
            lang,
            vision_info,
            locked=locked,
            base_url=base_url,
            model=chat_model,
            timeout_s=timeout_s,
        )

    if not reply:
        reply = _lang.t("error", lang, default="Sorry, an error occurred.")

    bridge.send_message(sender, reply)
    logger.debug("Reply to %s: %.120s", sender, reply)
    return reply
