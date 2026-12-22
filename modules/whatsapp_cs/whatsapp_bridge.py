"""WhatsApp Business API HTTP client.

Handles sending/receiving messages via the WhatsApp Business Cloud API.
Supports HTTP/SOCKS proxy for regions where WhatsApp API is blocked
(e.g. mainland China via VPN).

Proxy configuration (priority order):
  1. ``proxies`` argument passed to the constructor
  2. ``HTTPS_PROXY`` environment variable
  3. ``ALL_PROXY`` environment variable
  4. Direct connection (no proxy)
"""
import hmac
import logging
import os
import re
from typing import Optional
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)

WHATSAPP_API_VERSION = "v21.0"
WHATSAPP_API_BASE = "https://graph.facebook.com"
MAX_MEDIA_BYTES = 16 * 1024 * 1024  # 16 MiB streaming cap
_MEDIA_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_ALLOWED_MEDIA_HOST_SUFFIXES = (".fbcdn.net", ".fbsbx.com", ".whatsapp.net")
_ALLOWED_MEDIA_EXACT_HOSTS = frozenset({"lookaside.fbsbx.com"})


def _is_valid_media_id(media_id: str) -> bool:
    return isinstance(media_id, str) and bool(_MEDIA_ID_RE.fullmatch(media_id))


def _is_allowed_media_url(url: str) -> bool:
    """Allow only HTTPS URLs on trusted Meta/WhatsApp CDN hosts."""
    if not isinstance(url, str) or not url.strip():
        return False
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if parsed.port not in (None, 443):
        return False
    host = (parsed.hostname or "").rstrip(".").lower()
    if not host:
        return False
    if host in _ALLOWED_MEDIA_EXACT_HOSTS:
        return True
    return any(
        host.endswith(suffix) and len(host) > len(suffix)
        for suffix in _ALLOWED_MEDIA_HOST_SUFFIXES
    )


def _resolve_proxy(proxies: Optional[dict] = None) -> Optional[dict]:
    """Resolve proxy settings from argument or environment."""
    if proxies is not None:
        return proxies
    env_proxy = os.getenv("HTTPS_PROXY") or os.getenv("ALL_PROXY")
    if env_proxy:
        return {"https": env_proxy, "http": env_proxy}
    return None


class WhatsAppBridge:
    """Client for WhatsApp Business Cloud API."""

    def __init__(
        self,
        phone_number_id: str = "",
        access_token: str = "",
        proxies: Optional[dict] = None,
    ):
        self._configured = bool(phone_number_id and access_token)
        self.proxies = _resolve_proxy(proxies)
        if self._configured:
            self.base_url = (
                f"{WHATSAPP_API_BASE}/{WHATSAPP_API_VERSION}"
                f"/{phone_number_id}"
            )
            self.headers = {
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "application/json",
            }
            proxy_msg = f" (proxy: {self.proxies['https']})" if self.proxies else ""
            logger.info(
                "WhatsApp bridge configured%s", proxy_msg,
            )
        else:
            logger.info(
                "WhatsApp bridge not configured — running in mock mode"
            )

    def is_configured(self) -> bool:
        return self._configured

    def send_message(self, to: str, text: str) -> dict:
        """Send a text message to a WhatsApp user."""
        if not self._configured:
            logger.info("[MOCK WhatsApp] To: %s | Text: %s", to, text[:200])
            return {"status": "mock_sent", "to": to}

        payload = {
            "messaging_product": "whatsapp",
            "to": to,
            "type": "text",
            "text": {"body": text},
        }
        try:
            resp = requests.post(
                f"{self.base_url}/messages",
                headers=self.headers,
                json=payload,
                timeout=10,
                proxies=self.proxies,
            )
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            logger.error("Failed to send message to %s: %s", to, e)
            return {"status": "error", "error": str(e)}

    def mark_as_read(self, message_id: str) -> dict:
        """Mark a message as read."""
        if not self._configured:
            logger.info("[MOCK WhatsApp] Mark as read: %s", message_id)
            return {"status": "mock_sent"}

        payload = {
            "messaging_product": "whatsapp",
            "status": "read",
            "message_id": message_id,
        }
        try:
            resp = requests.post(
                f"{self.base_url}/messages",
                headers=self.headers,
                json=payload,
                timeout=10,
                proxies=self.proxies,
            )
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            logger.error("Failed to mark message %s as read: %s", message_id, e)
            return {"status": "error", "error": str(e)}

    def download_media(self, media_id: str) -> Optional[bytes]:
        """Download media (image, etc.) from WhatsApp servers by media ID."""
        if not self._configured:
            logger.warning("Cannot download media: bridge not configured")
            return None

        if not _is_valid_media_id(media_id):
            logger.warning("Rejected invalid media_id")
            return None

        try:
            # Step 1: get media URL (no redirects to avoid leaking Bearer token)
            media_resp = requests.get(
                f"{WHATSAPP_API_BASE}/{WHATSAPP_API_VERSION}/{media_id}",
                headers=self.headers,
                timeout=10,
                proxies=self.proxies,
                allow_redirects=False,
            )
            if 300 <= media_resp.status_code < 400:
                logger.warning("Rejected redirect (%s) fetching media metadata for %s", media_resp.status_code, media_id)
                return None
            media_resp.raise_for_status()
            media_url = media_resp.json().get("url")
            if not media_url:
                logger.error("No URL returned for media %s", media_id)
                return None

            if not _is_allowed_media_url(media_url):
                logger.warning("Rejected untrusted media_url for media %s", media_id)
                return None

            # Step 2: download binary with no redirects and bounded streaming cap
            with requests.get(
                media_url,
                headers=self.headers,
                timeout=30,
                proxies=self.proxies,
                allow_redirects=False,
                stream=True,
            ) as dl_resp:
                if 300 <= dl_resp.status_code < 400:
                    logger.warning("Rejected redirect (%s) downloading media %s", dl_resp.status_code, media_id)
                    return None
                dl_resp.raise_for_status()

                content_length = dl_resp.headers.get("Content-Length")
                if content_length is not None:
                    try:
                        if int(content_length) > MAX_MEDIA_BYTES:
                            logger.warning("Media %s exceeds max size (%s bytes)", media_id, content_length)
                            return None
                    except ValueError:
                        pass

                buf = bytearray()
                for chunk in dl_resp.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    buf.extend(chunk)
                    if len(buf) > MAX_MEDIA_BYTES:
                        logger.warning("Media %s stream exceeded max size (%d bytes)", media_id, MAX_MEDIA_BYTES)
                        return None
                return bytes(buf)
        except (requests.RequestException, ValueError) as e:
            logger.error("Failed to download media %s: %s", media_id, e)
            return None

    def verify_webhook(
        self,
        mode: str,
        token: str,
        challenge: str,
        verify_token: str,
    ) -> Optional[str]:
        """Handle WhatsApp webhook verification (GET request)."""
        if not isinstance(verify_token, str) or not verify_token:
            logger.warning("Webhook verification rejected: verify_token is empty")
            return None
        if not isinstance(token, str) or not token:
            logger.warning("Webhook verification failed: missing token")
            return None
        token_ok = hmac.compare_digest(
            token.encode("utf-8"),
            verify_token.encode("utf-8"),
        )
        if mode == "subscribe" and token_ok:
            return challenge
        logger.warning(
            "Webhook verification failed (mode=%s, token_mismatch=%s)",
            mode,
            not token_ok,
        )
        return None
