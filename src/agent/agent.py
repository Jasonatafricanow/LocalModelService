from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool as LangChainTool
from langgraph.prebuilt import create_react_agent

from src.core.config import get_agent_config, get_llm_config
from src.core.llm import get_llm, llm_cache_key
from src.tools.registry import registry

_MAX_CACHED_CUSTOM_AGENTS = 16


def _extract_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


def _dict_to_langchain_message(msg: dict[str, Any]) -> BaseMessage | None:
    role = str(msg.get("role", "user")).strip().lower()
    content = msg.get("content", "")
    if role in ("system", "developer"):
        return SystemMessage(content=content)
    if role == "assistant":
        return AIMessage(content=content)
    if role == "user":
        return HumanMessage(content=content)
    return None


class Agent:
    def __init__(self, cfg: dict | None = None, *, enable_tools: bool | None = None):
        agent_cfg = get_agent_config(cfg)
        self.system_prompt = agent_cfg.get("system_prompt", "你是一个智能助手。")
        self.max_history = int(agent_cfg.get("max_history", 40))
        if enable_tools is None:
            self.enable_tools = bool(agent_cfg.get("enable_tools", False))
        else:
            self.enable_tools = bool(enable_tools)

        self.llm = get_llm(cfg)
        self._agent = None

    def _build_agent(self):
        tools: list[LangChainTool] = []
        if self.enable_tools:
            tools = registry.to_langchain_tools()

        return create_react_agent(
            model=self.llm,
            tools=tools,
            prompt=self.system_prompt,
        )

    @property
    def graph(self):
        if self._agent is None:
            self._agent = self._build_agent()
        return self._agent

    def _convert_history_slice(self, history: list[dict[str, Any]] | None) -> list[BaseMessage]:
        if not history:
            return []
        out: list[BaseMessage] = []
        for item in history[-self.max_history :]:
            converted = _dict_to_langchain_message(item)
            if converted is not None:
                out.append(converted)
        return out

    def _build_sequence_messages(self, items: list[dict[str, Any]]) -> list[BaseMessage]:
        window = items[-self.max_history :] if self.max_history > 0 and len(items) > self.max_history else items
        seq_msgs: list[BaseMessage] = []
        if items and window and items[0].get("role") in ("system", "developer") and window[0] is not items[0]:
            first_sys = _dict_to_langchain_message(items[0])
            if first_sys is not None:
                seq_msgs.append(first_sys)
        for item in window:
            converted = _dict_to_langchain_message(item)
            if converted is not None:
                seq_msgs.append(converted)
        return seq_msgs

    def _build_messages(
        self,
        message: str | list[dict[str, Any]] | Sequence[dict[str, Any]],
        history: list[dict[str, Any]] | None,
    ) -> list[BaseMessage]:
        if not isinstance(message, str):
            items = list(message)
            if items and isinstance(items[0], dict) and "role" not in items[0]:
                msgs = self._convert_history_slice(history)
                msgs.append(HumanMessage(content=items))
                return msgs
            return self._build_sequence_messages(items)

        msgs = self._convert_history_slice(history)
        msgs.append(HumanMessage(content=message))
        return msgs

    def chat(
        self,
        message: str | Sequence[dict[str, Any]],
        history: list[dict[str, Any]] | None = None,
    ) -> str:
        msgs = self._build_messages(message, history)
        result = self.graph.invoke({"messages": msgs})
        return self._extract_output(result)

    async def achat(
        self,
        message: str | Sequence[dict[str, Any]],
        history: list[dict[str, Any]] | None = None,
    ) -> str:
        msgs = self._build_messages(message, history)
        result = await self.graph.ainvoke({"messages": msgs})
        return self._extract_output(result)

    async def astream(
        self,
        message: str | Sequence[dict[str, Any]],
        history: list[dict[str, Any]] | None = None,
    ):
        msgs = self._build_messages(message, history)
        async for chunk, _ in self.graph.astream({"messages": msgs}, stream_mode="messages"):
            if isinstance(chunk, AIMessageChunk):
                text = _extract_content_text(chunk.content)
                if text:
                    yield text

    @staticmethod
    def _extract_output(result: dict[str, Any]) -> str:
        messages = result.get("messages", [])
        # Walk backwards strictly over AIMessage instances so a trailing empty AIMessage
        # never leaks raw ToolMessage payloads or echoes the user's HumanMessage.
        saw_ai = False
        for msg in reversed(messages):
            if isinstance(msg, AIMessage):
                saw_ai = True
                text = _extract_content_text(msg.content)
                if text:
                    return text
        if saw_ai:
            return ""
        return ""


_agent: Agent | None = None
_agents_by_tools: dict[bool, Agent] = {}
_custom_agents: OrderedDict[tuple[Any, ...], Agent] = OrderedDict()


def get_agent(cfg: dict | None = None, *, enable_tools: bool | None = None) -> Agent:
    global _agent
    if cfg is not None:
        agent_cfg = get_agent_config(cfg)
        eff_tools = bool(agent_cfg.get("enable_tools", False)) if enable_tools is None else bool(enable_tools)
        key = (
            llm_cache_key(get_llm_config(cfg)),
            str(agent_cfg.get("system_prompt", "你是一个智能助手。")),
            int(agent_cfg.get("max_history", 40)),
            eff_tools,
        )
        cached_custom = _custom_agents.get(key)
        if cached_custom is not None:
            _custom_agents.move_to_end(key)
            return cached_custom
        created = Agent(cfg, enable_tools=eff_tools)
        while len(_custom_agents) >= _MAX_CACHED_CUSTOM_AGENTS:
            _custom_agents.popitem(last=False)
        _custom_agents[key] = created
        return created
    if enable_tools is None:
        if _agent is None:
            _agent = Agent()
        return _agent
    flag = bool(enable_tools)
    cached = _agents_by_tools.get(flag)
    if cached is None:
        cached = Agent(enable_tools=flag)
        _agents_by_tools[flag] = cached
    return cached
