"""Comprehensive regression tests for LMS-A1..A5, LMS-B1, and LMS-C1."""

from __future__ import annotations

import asyncio
import importlib
import json
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from modules.whatsapp_cs import handler as wa_handler
from src.agent.agent import Agent
from src.api import routes
from src.core import llm as llm_mod
from src.install import cli as install_cli
from src.install import models as models_mod
from src.memory.manager import ConversationMemory
from src.server import app
from src.tools.registry import BaseTool, registry

API_HEADERS = {"Authorization": "Bearer test-api-key"}
TOOLS_HEADERS = {"Authorization": "Bearer test-tools-key"}


def test_lms_a1_chat_ollama_timeout_propagates_to_httpx_and_caches_by_config():
    llm_mod.reset_llm_cache()
    try:
        m_fast = llm_mod.get_llm({"llm": {"model": "qwen2.5:3b", "timeout": 2, "temperature": 0.2}})
        m_other = llm_mod.get_llm({"llm": {"model": "qwen2.5:14b", "timeout": 5, "temperature": 0.8}})
        m_fast_again = llm_mod.get_llm({"llm": {"model": "qwen2.5:3b", "timeout": 2, "temperature": 0.2}})

        assert m_fast is m_fast_again
        assert m_fast is not m_other
        assert m_fast.model == "qwen2.5:3b"
        assert m_other.model == "qwen2.5:14b"

        sync_timeout = m_fast._client._client.timeout
        async_timeout = m_fast._async_client._client.timeout
        assert sync_timeout.connect == 2.0
        assert async_timeout.connect == 2.0
    finally:
        llm_mod.reset_llm_cache()


def test_lms_a4_extract_output_never_leaks_tool_or_human_messages():
    # Tool loop ending in empty AIMessage must NOT return raw ToolMessage
    res_with_tool = {
        "messages": [
            HumanMessage(content="secret user prompt"),
            AIMessage(content="", tool_calls=[{"id": "c1", "name": "db_lookup", "args": {}}]),
            ToolMessage(content="RAW_INTERNAL_TOOL_JSON", tool_call_id="c1"),
            AIMessage(content=""),
        ]
    }
    assert Agent._extract_output(res_with_tool) == ""

    # Empty AIMessage without tools must NOT echo HumanMessage
    res_echo = {
        "messages": [
            HumanMessage(content="do not echo me"),
            AIMessage(content=""),
        ]
    }
    assert Agent._extract_output(res_echo) == ""

    # Valid earlier AIMessage before trailing ToolMessage returns the AIMessage
    res_valid = {
        "messages": [
            HumanMessage(content="question"),
            AIMessage(content="final assistant reply"),
            ToolMessage(content="RAW_TOOL_PAYLOAD", tool_call_id="c2"),
        ]
    }
    assert Agent._extract_output(res_valid) == "final assistant reply"


def test_lms_a2_and_a3_openai_contract_multimodal_streaming_and_upstream_errors(monkeypatch):
    monkeypatch.setenv("OPENCLAW_API_KEY", "test-api-key")
    monkeypatch.setenv("OPENCLAW_TOOLS_API_KEY", "test-tools-key")
    client = TestClient(app)

    # 1. Empty messages list rejected with 422
    r_empty = client.post(
        "/v1/chat/completions",
        headers=API_HEADERS,
        json={"model": "qwen2.5:7b", "messages": []},
    )
    assert r_empty.status_code == 422

    # 2. GET /models non-200 from upstream returns 502 (not fake 200)
    bad_tags = MagicMock(status_code=503)
    with patch("src.api.routes.requests.get", return_value=bad_tags):
        r_models = client.get("/models", headers=API_HEADERS)
    assert r_models.status_code == 502

    # 3. Preserve SystemMessage, multimodal content blocks, non-trailing user order, and per-request overrides
    captured: dict[str, object] = {}

    class _CapturingAgent:
        async def achat(self, message, history=None):
            captured["messages"] = message
            captured["history"] = history
            agent_probe = Agent.__new__(Agent)
            agent_probe.max_history = 40
            captured["lc_messages"] = agent_probe._build_messages(message, history)
            return "multimodal answer"

        async def astream(self, message, history=None):
            captured["stream_messages"] = message
            yield "Hello "
            yield "OpenAI!"

    def fake_get_agent(cfg=None, *, enable_tools=None):
        captured["cfg"] = cfg
        captured["enable_tools"] = enable_tools
        return _CapturingAgent()

    monkeypatch.setattr(routes, "get_agent", fake_get_agent)

    multimodal_content = [
        {"type": "text", "text": "What is in this photo?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
    ]
    r_mm = client.post(
        "/v1/chat/completions",
        headers=API_HEADERS,
        json={
            "model": "qwen2.5vl:7b",
            "temperature": 0.15,
            "max_tokens": 256,
            "messages": [
                {"role": "system", "content": "Always reply concisely."},
                {"role": "user", "content": multimodal_content},
                {"role": "assistant", "content": "Let me inspect."},
            ],
        },
    )
    assert r_mm.status_code == 200
    body = r_mm.json()
    assert body["model"] == "qwen2.5vl:7b"
    assert body["choices"][0]["message"]["content"] == "multimodal answer"
    assert captured["cfg"]["llm"]["model"] == "qwen2.5vl:7b"
    assert captured["cfg"]["llm"]["temperature"] == 0.15
    assert captured["cfg"]["llm"]["max_tokens"] == 256
    lc_msgs = captured["lc_messages"]
    assert len(lc_msgs) == 3
    assert isinstance(lc_msgs[0], SystemMessage)
    assert isinstance(lc_msgs[1], HumanMessage)
    assert isinstance(lc_msgs[2], AIMessage)
    assert lc_msgs[1].content == multimodal_content

    # 4. Streaming /v1/chat/completions emits standard OpenAI chat.completion.chunk frames + finish_reason="stop"
    r_stream = client.post(
        "/v1/chat/completions",
        headers=API_HEADERS,
        json={
            "model": "qwen2.5:7b",
            "stream": True,
            "messages": [{"role": "user", "content": "stream please"}],
        },
    )
    assert r_stream.status_code == 200
    data_lines = [
        line[len("data: ") :]
        for line in r_stream.text.splitlines()
        if line.startswith("data: ")
    ]
    assert data_lines[-1] == "[DONE]"
    chunks = [json.loads(item) for item in data_lines[:-1]]
    assert len(chunks) == 3
    for ch in chunks:
        assert ch["object"] == "chat.completion.chunk"
        assert ch["id"].startswith("chatcmpl-")
        assert ch["model"] == "qwen2.5:7b"
        assert isinstance(ch["created"], int)
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": "Hello "}
    assert chunks[1]["choices"][0]["delta"] == {"content": "OpenAI!"}
    assert chunks[2]["choices"][0]["finish_reason"] == "stop"


def test_lms_a2_upstream_error_mapping_and_thread_offloaded_tool_invoke(monkeypatch):
    monkeypatch.setenv("OPENCLAW_API_KEY", "test-api-key")
    monkeypatch.setenv("OPENCLAW_TOOLS_API_KEY", "test-tools-key")
    client = TestClient(app)

    # Pre-flight stream & non-stream upstream errors map to 502 (ConnectError) and 504 (TimeoutException)
    class _OfflineAgent:
        async def achat(self, message, history=None):
            raise httpx.ConnectError("Connection refused")

        async def astream(self, message, history=None):
            if False:
                yield ""
            raise httpx.ConnectError("Connection refused")

    class _TimeoutAgent:
        async def achat(self, message, history=None):
            raise httpx.ReadTimeout("Timed out")

        async def astream(self, message, history=None):
            if False:
                yield ""
            raise httpx.ReadTimeout("Timed out")

    monkeypatch.setattr(routes, "get_agent", lambda *a, **k: _OfflineAgent())
    assert client.post("/chat", headers=API_HEADERS, json={"message": "hi"}).status_code == 502
    assert client.post("/chat/stream", headers=API_HEADERS, json={"message": "hi"}).status_code == 502
    assert (
        client.post(
            "/v1/chat/completions",
            headers=API_HEADERS,
            json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
        ).status_code
        == 502
    )

    monkeypatch.setattr(routes, "get_agent", lambda *a, **k: _TimeoutAgent())
    assert client.post("/chat", headers=API_HEADERS, json={"message": "hi"}).status_code == 504
    assert (
        client.post(
            "/v1/chat/completions",
            headers=API_HEADERS,
            json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
        ).status_code
        == 504
    )

    # 6. invoke_tool executes synchronously on a worker thread (not the main event loop thread)
    seen_threads: list[int] = []

    class _ThreadProbeTool(BaseTool):
        name = "thread_probe_test"
        description = "Records caller thread id"

        def run(self, **kwargs) -> str:
            seen_threads.append(threading.get_ident())
            return "ran"

    registry.register(_ThreadProbeTool())
    try:
        r_tool = client.post(
            "/tools/thread_probe_test/invoke",
            headers=TOOLS_HEADERS,
            json={"arguments": {}},
        )
        assert r_tool.status_code == 200
        assert len(seen_threads) == 1
    finally:
        registry._tools.pop("thread_probe_test", None)


def test_lms_a5_conversation_memory_sqlite_persistence_and_async_lock(tmp_path: Path):
    db_file = tmp_path / "sessions.sqlite"
    cm1 = ConversationMemory(db_path=db_file)
    cm1.add_message("owner-1", "s-persist", "user", "remember me")
    cm1.add_message("owner-1", "s-persist", "assistant", "remembered")
    cm1.close()

    # Cold reopen reloads session history
    cm2 = ConversationMemory(db_path=db_file)
    try:
        assert cm2.list_sessions("owner-1") == ["s-persist"]
        assert cm2.get_history("owner-1", "s-persist") == [
            {"role": "user", "content": "remember me"},
            {"role": "assistant", "content": "remembered"},
        ]

        # Concurrent async turns serialized via session_lock never drop messages
        async def _concurrent_turns():
            async def _one_turn(idx: int):
                async with cm2.session_lock("owner-1", "s-concurrent"):
                    before = len(cm2.get_history("owner-1", "s-concurrent"))
                    await asyncio.sleep(0.01)
                    cm2.add_message("owner-1", "s-concurrent", "user", f"u{idx}")
                    cm2.add_message("owner-1", "s-concurrent", "assistant", f"a{idx}")
                    after = len(cm2.get_history("owner-1", "s-concurrent"))
                    assert after == before + 2

            await asyncio.gather(*(_one_turn(i) for i in range(5)))

        asyncio.run(_concurrent_turns())
        assert len(cm2.get_history("owner-1", "s-concurrent")) == 10
    finally:
        cm2.close()


def test_lms_b1_whatsapp_cs_lazy_import_portuguese_templates_and_offline_fast_fallback(monkeypatch):
    # Reloading handler must NOT trigger HTTP requests or GPU subprocesses at import time
    with (
        patch("requests.get", side_effect=AssertionError("import must not call requests.get")),
        patch("src.install.gpu_detector.detect_gpu", side_effect=AssertionError("import must not detect_gpu")),
    ):
        importlib.reload(wa_handler)

    sent: list[tuple[str, str]] = []
    bridge = MagicMock()
    bridge.send_message.side_effect = lambda to, msg: sent.append((to, msg))

    # Offline Ollama: single fast probe failure -> no bare {{details}}, clean localized replies
    with patch("modules.whatsapp_cs.handler._is_ollama_reachable", return_value=False):
        r_missing_prod = wa_handler.handle_message(bridge, "5511999990001", "Tem em estoque?")
        assert "{{details}}" not in r_missing_prod
        assert "X200" in r_missing_prod

        r_stock_pt = wa_handler.handle_message(bridge, "5511999990001", "Tem o X200 em estoque?")
        assert "{{details}}" not in r_stock_pt
        assert "in stock" not in r_stock_pt
        assert "em estoque" in r_stock_pt

        r_missing_order = wa_handler.handle_message(bridge, "5511999990001", "Onde está meu pedido?")
        assert "{{details}}" not in r_missing_order
        assert "#12345" in r_missing_order

        r_unknown = wa_handler.handle_message(bridge, "5511999990001", "Mensagem aleatória sem sentido")
        assert "{{details}}" not in r_unknown
        assert "Desculpe" in r_unknown

    assert len(sent) == 4


def test_lms_c1_vision_model_detection_and_pull_model_cleanup(monkeypatch, tmp_path: Path):
    for vm in ("qwen2.5vl:7b", "llava:7b", "minicpm-v:8b", "llama3.2-vision:11b", "pixtral:12b"):
        assert models_mod.is_vision_model(vm) is True, vm
    for cm in ("qwen2.5:7b", "llama3.2:3b", "nomic-embed-text"):
        assert models_mod.is_vision_model(cm) is False, cm

    assert models_mod.model_names_match("llava", "llava:latest") is True
    assert models_mod.model_names_match("nomic-embed-text", "nomic-embed-text:latest") is True

    # step_configure writes llava:7b to vision_model (not chat_model!)
    written: dict[str, object] = {}
    monkeypatch.setattr(
        models_mod,
        "write_config",
        lambda **kw: (written.update(kw) or {"ok": True, "detail": "ok"}),
    )
    assert install_cli.step_configure(["qwen2.5:7b", "llava:7b", "nomic-embed-text"], non_interactive=True) is True
    assert written["chat_model"] == "qwen2.5:7b"
    assert written["vision_model"] == "llava:7b"

    # pull_model timeout kills AND waits on the child process
    fake_proc = MagicMock()
    fake_proc.stdout.readline.side_effect = ["pulling manifest\n", "downloading...\n", ""]
    clock_vals = iter([0.0, 5.0, 20.0])
    with (
        patch("src.install.models.subprocess.Popen", return_value=fake_proc),
        patch("src.install.models.time.time", side_effect=lambda: next(clock_vals)),
    ):
        res = models_mod.pull_model("llava", timeout=10)
    assert res["ok"] is False
    fake_proc.kill.assert_called_once()
    fake_proc.wait.assert_called_once()

    # pull_model succeeds when Ollama reports :latest tag
    ok_proc = MagicMock(returncode=0)
    ok_proc.stdout.readline.side_effect = ["success\n", ""]
    with (
        patch("src.install.models.subprocess.Popen", return_value=ok_proc),
        patch("src.install.models.ollama_mod.list_models", return_value=[{"name": "llava:latest"}]),
    ):
        res_ok = models_mod.pull_model("llava", timeout=60)
    assert res_ok["ok"] is True
