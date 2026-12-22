"""Security regression tests for P1-35, P1-36, P2-28, P2-29, P2-30, and P3."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import requests
from fastapi.testclient import TestClient

from modules.whatsapp_cs import business_ops, store_api, whatsapp_bridge
from src.install import models as models_mod
from src.install import ollama as ollama_mod
from src.memory.manager import ConversationMemory


# --- P1-35: Fail-closed IDOR in get_order_status ---


def test_get_order_status_fails_closed_when_store_order_has_no_owner_phone():
    record = {"id": "555", "status": "paid", "total": 120.0}  # no phone field
    with patch.multiple(
        business_ops.store_api,
        is_enabled=lambda: True,
        fetch_order=lambda oid: {"data": record},
    ):
        info = business_ops.get_order_status("555", requester_phone="5511987654321")
    assert info["found"] is False
    assert info["status"] == "not_found"
    assert info["total"] is None


def test_get_order_status_fails_closed_when_mock_order_has_no_owner_phone():
    created = business_ops.create_order({"name": "Anonymous"}, [])
    oid = created["order_id"]
    info = business_ops.get_order_status(oid, requester_phone="5511987654321")
    assert info["found"] is False
    assert info["status"] == "not_found"


# --- P1-36: Ollama systemd service binds loopback only ---


def test_ollama_systemd_service_binds_loopback_not_all_interfaces():
    source = Path(ollama_mod.__file__).read_text(encoding="utf-8")
    assert 'OLLAMA_HOST=127.0.0.1:11434' in source
    assert 'OLLAMA_HOST=0.0.0.0' not in source


# --- P2-28: WhatsAppBridge SSRF, token leak, OOM & webhook verify ---


class _FakeResp:
    def __init__(self, status_code=200, json_data=None, chunks=None, headers=None):
        self.status_code = status_code
        self._json = json_data or {}
        self._chunks = chunks or []
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._json

    def iter_content(self, chunk_size=65536):
        yield from self._chunks

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.mark.parametrize("bad_id", ["", "../secret", "abc/def", "a?x=1", "a" * 129, "id with space"])
def test_whatsapp_download_media_rejects_invalid_media_id(bad_id):
    bridge = whatsapp_bridge.WhatsAppBridge(phone_number_id="12345", access_token="secret-tok")
    with patch("modules.whatsapp_cs.whatsapp_bridge.requests.get") as mock_get:
        assert bridge.download_media(bad_id) is None
        mock_get.assert_not_called()


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://lookaside.fbsbx.com/media/1",
        "https://169.254.169.254/latest/meta-data/",
        "https://127.0.0.1/internal",
        "https://evil-fbcdn.net/media",
        "https://lookaside.fbsbx.com.evil.example/media",
        "https://user:pass@lookaside.fbsbx.com/media",
        "https://lookaside.fbsbx.com:8443/media",
    ],
)
def test_whatsapp_download_media_rejects_ssrf_urls(bad_url):
    bridge = whatsapp_bridge.WhatsAppBridge(phone_number_id="12345", access_token="secret-tok")
    meta_resp = _FakeResp(200, json_data={"url": bad_url})
    with patch("modules.whatsapp_cs.whatsapp_bridge.requests.get", return_value=meta_resp) as mock_get:
        assert bridge.download_media("media_12345") is None
        assert mock_get.call_count == 1  # never hit untrusted step-2 URL


def test_whatsapp_download_media_disables_redirects_and_caps_size(monkeypatch):
    monkeypatch.setattr(whatsapp_bridge, "MAX_MEDIA_BYTES", 1024)
    bridge = whatsapp_bridge.WhatsAppBridge(phone_number_id="12345", access_token="secret-tok")
    good_url = "https://lookaside.fbsbx.com/whatsapp_business/attachments/?mid=123"

    # Redirect on step 2 must be rejected
    with patch(
        "modules.whatsapp_cs.whatsapp_bridge.requests.get",
        side_effect=[_FakeResp(200, json_data={"url": good_url}), _FakeResp(302)],
    ) as mock_get:
        assert bridge.download_media("media_123") is None
        assert mock_get.call_args_list[0].kwargs["allow_redirects"] is False
        assert mock_get.call_args_list[1].kwargs["allow_redirects"] is False

    # Oversized stream must abort and return None
    with patch(
        "modules.whatsapp_cs.whatsapp_bridge.requests.get",
        side_effect=[
            _FakeResp(200, json_data={"url": good_url}),
            _FakeResp(200, chunks=[b"x" * 600, b"y" * 600]),
        ],
    ):
        assert bridge.download_media("media_123") is None

    # Valid small payload succeeds
    with patch(
        "modules.whatsapp_cs.whatsapp_bridge.requests.get",
        side_effect=[
            _FakeResp(200, json_data={"url": good_url}),
            _FakeResp(200, chunks=[b"hello", b"-img"], headers={"Content-Length": "9"}),
        ],
    ):
        assert bridge.download_media("media_123") == b"hello-img"


def test_whatsapp_verify_webhook_rejects_empty_verify_token():
    bridge = whatsapp_bridge.WhatsAppBridge()
    assert bridge.verify_webhook("subscribe", "", "challenge-123", "") is None
    assert bridge.verify_webhook("subscribe", "wrong", "challenge-123", "expected-secret") is None
    assert bridge.verify_webhook("subscribe", "expected-secret", "challenge-123", "expected-secret") == "challenge-123"


# --- P2-29: Chat-vs-tools privilege boundary ---


def test_default_configs_disable_tools(tmp_path, monkeypatch):
    example_path = Path(__file__).resolve().parent.parent / "config" / "agent_llm_config.example.json"
    example_cfg = json.loads(example_path.read_text(encoding="utf-8"))
    assert example_cfg["agent"]["enable_tools"] is False

    tmp_root = tmp_path / "proj"
    tmp_root.mkdir()
    monkeypatch.setattr(models_mod, "_PROJECT_ROOT", tmp_root)
    monkeypatch.setattr(models_mod, "CONFIG_FILE", tmp_root / "config" / "agent_llm_config.json")
    models_mod.write_config(chat_model="qwen2.5:3b")
    generated = json.loads(models_mod.CONFIG_FILE.read_text(encoding="utf-8"))
    assert generated["agent"]["enable_tools"] is False


def test_chat_endpoints_gate_tools_behind_tools_key_or_explicit_opt_in(monkeypatch):
    from src.api import routes
    from src.server import app

    monkeypatch.setenv("OPENCLAW_API_KEY", "chat-key-123")
    monkeypatch.setenv("OPENCLAW_TOOLS_API_KEY", "tools-key-456")
    monkeypatch.delenv("OPENCLAW_ALLOW_CHAT_TOOLS", raising=False)

    seen_flags: list[bool | None] = []
    fake_agent = MagicMock()
    fake_agent.achat = AsyncMock(return_value="ok")

    def fake_get_agent(cfg=None, *, enable_tools=None):
        seen_flags.append(enable_tools)
        return fake_agent

    monkeypatch.setattr(routes, "get_agent", fake_get_agent)
    monkeypatch.setattr(routes, "get_agent_config", lambda: {"enable_tools": True})
    client = TestClient(app)

    # Standard API key alone must NEVER enable tools even if config has enable_tools=True
    r1 = client.post("/chat", headers={"Authorization": "Bearer chat-key-123"}, json={"message": "hi"})
    assert r1.status_code == 200
    assert seen_flags[-1] is False

    # Invalid X-OpenClaw-Tools-Key is rejected with 401
    r2 = client.post(
        "/chat",
        headers={"Authorization": "Bearer chat-key-123", "X-OpenClaw-Tools-Key": "bad"},
        json={"message": "hi"},
    )
    assert r2.status_code == 401

    # Valid X-OpenClaw-Tools-Key enables tools for the request
    r3 = client.post(
        "/chat",
        headers={"Authorization": "Bearer chat-key-123", "X-OpenClaw-Tools-Key": "tools-key-456"},
        json={"message": "hi"},
    )
    assert r3.status_code == 200
    assert seen_flags[-1] is True

    # Explicit server opt-in env flag + config enable_tools=True also enables tools
    monkeypatch.setenv("OPENCLAW_ALLOW_CHAT_TOOLS", "true")
    r4 = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer chat-key-123"},
        json={"model": "qwen2.5", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r4.status_code == 200
    assert seen_flags[-1] is True


# --- P2-30: Ollama remote script SHA-256 verification ---


def test_ollama_install_script_requires_sha256_verification(monkeypatch):
    monkeypatch.delenv("OLLAMA_INSTALL_SCRIPT_SHA256", raising=False)
    with patch("src.install.ollama.subprocess.run") as mock_run:
        with pytest.raises(RuntimeError, match="OLLAMA_INSTALL_SCRIPT_SHA256"):
            ollama_mod._run(["curl", "-fsSL", "https://ollama.com/install.sh"])
        mock_run.assert_not_called()


def test_ollama_install_script_rejects_mismatched_sha256_and_accepts_valid(monkeypatch):
    script_bytes = b"#!/bin/sh\necho ok\n"
    good_sha = hashlib.sha256(script_bytes).hexdigest()
    bad_sha = "0" * 64

    with patch("requests.get", return_value=_FakeResp(200, chunks=[script_bytes])):
        with patch("src.install.ollama.subprocess.run") as mock_run:
            with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
                ollama_mod._run(["curl", "-fsSL", "https://ollama.com/install.sh"], script_sha256=bad_sha)
            mock_run.assert_not_called()

    completed = MagicMock(returncode=0, stdout="ok", stderr="")
    with patch("requests.get", return_value=_FakeResp(200, chunks=[script_bytes])):
        with patch("src.install.ollama.subprocess.run", return_value=completed) as mock_run:
            res = ollama_mod._run(["curl", "-fsSL", "https://ollama.com/install.sh"], script_sha256=good_sha)
            assert res.returncode == 0
            mock_run.assert_called_once()


# --- P3: Bounded LRU/TTL ConversationMemory, cached /health, sanitized 500/502, store_api validation ---


def test_conversation_memory_enforces_lru_ttl_and_per_session_bounds():
    now = [100.0]
    cm = ConversationMemory(max_sessions=2, max_messages_per_session=3, ttl_seconds=10.0, clock=lambda: now[0])

    cm.add_message("u1", "s1", "user", "a")
    cm.add_message("u1", "s2", "user", "b")
    # Touch s1 so s2 becomes least recently used
    assert cm.get_history("u1", "s1") == [{"role": "user", "content": "a"}]
    cm.add_message("u1", "s3", "user", "c")
    assert set(cm.list_sessions("u1")) == {"s1", "s3"}

    # Missing session lookup must not allocate a store entry
    assert cm.get_history("u1", "never-existed") == []
    assert ("u1", "never-existed") not in cm._store

    # Per-session message cap
    for i in range(5):
        cm.add_message("u1", "s1", "user", f"m{i}")
    assert [m["content"] for m in cm.get_history("u1", "s1")] == ["m2", "m3", "m4"]

    # TTL expiry
    now[0] += 15.0
    assert cm.list_sessions("u1") == []
    assert cm.get_history("u1", "s1") == []


def test_health_is_cached_and_errors_are_sanitized(monkeypatch):
    from src.api import routes
    from src.server import app

    monkeypatch.setenv("OPENCLAW_API_KEY", "chat-key-123")
    monkeypatch.setenv("OPENCLAW_TOOLS_API_KEY", "tools-key-456")
    routes._health_cache.clear()
    client = TestClient(app)

    # /health caches upstream probe and hides raw exception string
    with patch("src.api.routes.requests.get", side_effect=RuntimeError("SECRET_INTERNAL_URL_123")) as mock_get:
        r1 = client.get("/health")
        r2 = client.get("/health")
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert mock_get.call_count == 1
    assert "SECRET_INTERNAL_URL_123" not in r1.text
    assert "error" not in r1.json()

    # /models 502 hides raw exception string
    with patch("src.api.routes.requests.get", side_effect=RuntimeError("SENSITIVE_SOCKET_INFO")):
        rm = client.get("/models", headers={"Authorization": "Bearer chat-key-123"})
    assert rm.status_code == 502
    assert "SENSITIVE_SOCKET_INFO" not in rm.text

    # /chat 500 hides raw exception string
    broken_agent = MagicMock()
    broken_agent.achat = AsyncMock(side_effect=RuntimeError("SENSITIVE_TRACE_DETAIL"))
    monkeypatch.setattr(routes, "get_agent", lambda *a, **k: broken_agent)
    rc = client.post("/chat", headers={"Authorization": "Bearer chat-key-123"}, json={"message": "hi"})
    assert rc.status_code == 500
    assert "SENSITIVE_TRACE_DETAIL" not in rc.text


@pytest.mark.parametrize("bad_model", [".", "..", "../admin", "X200/../../etc", "a\\b", "X200?a=1", "X200#x", ""])
def test_store_api_rejects_path_traversal_in_product_model_and_order_id(bad_model):
    with patch("modules.whatsapp_cs.store_api.requests.get") as mock_get:
        with pytest.raises(ValueError):
            store_api.fetch_stock(bad_model)
        with pytest.raises(ValueError):
            store_api.fetch_order(bad_model)
        mock_get.assert_not_called()
