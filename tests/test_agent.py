"""Tests for src/agent/agent.py"""
from collections.abc import Sequence
from typing import Any
from unittest.mock import patch

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from pydantic import PrivateAttr

from src.agent.agent import Agent
from src.tools.registry import BaseTool


class _FakeChatModel(GenericFakeChatModel):
    """Fake LLM boundary that records bound tools and returns canned replies."""

    _bound_tool_names: list[str] = PrivateAttr(default_factory=list)

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any):
        self._bound_tool_names = [getattr(t, "name", str(t)) for t in tools]
        return self


class _DummyTool(BaseTool):
    name = "dummy_tool"
    description = "Dummy tool for boundary test"

    def run(self, **kwargs) -> str:
        return "ok"


def _make_agent(
    cfg: dict | None = None,
    *,
    enable_tools: bool | None = None,
    replies: list[str] | None = None,
    tools: list[BaseTool] | None = None,
) -> tuple[Agent, _FakeChatModel]:
    fake_llm = _FakeChatModel(
        messages=iter([AIMessage(content=text) for text in (replies or ["Response text"])])
    )
    lc_tools = [t._to_langchain() for t in (tools or [])]
    with (
        patch("src.agent.agent.get_llm", return_value=fake_llm),
        patch("src.agent.agent.registry.to_langchain_tools", return_value=lc_tools),
    ):
        agent = Agent(cfg, enable_tools=enable_tools)
        _ = agent.graph
    return agent, fake_llm


def test_agent_init_defaults():
    """Agent initializes defaults from provided agent config."""
    cfg = {
        "agent": {
            "system_prompt": "You are a helpful assistant.",
            "max_history": 40,
            "enable_tools": True,
        }
    }
    agent, _ = _make_agent(cfg)
    assert agent.system_prompt == "You are a helpful assistant."
    assert agent.max_history == 40
    assert agent.enable_tools is True


def test_agent_init_custom_config():
    """Agent accepts custom config values and defaults enable_tools to False."""
    cfg = {
        "agent": {
            "system_prompt": "Custom prompt.",
            "max_history": 10,
        }
    }
    agent, _ = _make_agent(cfg)
    assert agent.system_prompt == "Custom prompt."
    assert agent.max_history == 10
    assert agent.enable_tools is False


def test_agent_build_messages_empty_history():
    agent, _ = _make_agent({"agent": {}})
    msgs = agent._build_messages("Hello", None)
    assert len(msgs) == 1
    assert msgs[0].content == "Hello"


def test_agent_build_messages_with_history():
    agent, _ = _make_agent({"agent": {}})
    history = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]
    msgs = agent._build_messages("How are you?", history)
    assert [m.content for m in msgs] == ["Hi", "Hello!", "How are you?"]


def test_agent_build_messages_truncates_history():
    agent, _ = _make_agent({"agent": {"max_history": 2}})
    history = [{"role": "user", "content": f"msg_{i}"} for i in range(10)]
    msgs = agent._build_messages("final", history)
    assert [m.content for m in msgs] == ["msg_8", "msg_9", "final"]


def test_agent_chat_extracts_output():
    """chat() executes through the real LangGraph agent and fake LLM boundary."""
    agent, _ = _make_agent({"agent": {}}, replies=["Response text"])
    assert agent.chat("Hello") == "Response text"


def test_agent_tool_boundary_respects_enable_tools():
    """Tools are bound only when enable_tools=True."""
    _, llm_disabled = _make_agent(
        {"agent": {"enable_tools": True}},
        enable_tools=False,
        tools=[_DummyTool()],
    )
    assert llm_disabled._bound_tool_names == []

    _, llm_enabled = _make_agent(
        {"agent": {"enable_tools": False}},
        enable_tools=True,
        tools=[_DummyTool()],
    )
    assert llm_enabled._bound_tool_names == ["dummy_tool"]
