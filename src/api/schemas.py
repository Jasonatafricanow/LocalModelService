from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., description="用户消息")
    session_id: str = Field(default="default", description="会话 ID")


class ChatCompletionMessage(BaseModel):
    role: Literal["system", "user", "assistant", "developer", "tool"] = "user"
    content: str | list[dict[str, Any]]


class ChatCompletionRequest(BaseModel):
    model: str | None = Field(default=None, description="模型名称（省略时使用默认模型）")
    messages: list[ChatCompletionMessage] = Field(
        ...,
        min_length=1,
        description="消息列表（至少包含 1 条消息，支持文本与多模态内容块）",
    )
    stream: bool = Field(default=False, description="是否流式输出")
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)


class ToolInvokeRequest(BaseModel):
    arguments: dict[str, Any] = Field(default_factory=dict, description="工具参数")
