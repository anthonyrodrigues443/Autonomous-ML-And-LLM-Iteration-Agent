"""LLM interaction contracts.

Provider-agnostic message, tool, and response types that flow between the agent
and any LLM backend. The concrete client (``iterate.llm.openai_compatible``)
translates these to/from a vendor wire format; everything upstream — Proposer,
Researcher, discovery agent — speaks only these types, never a vendor SDK.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "user", "assistant", "tool"]


class ToolSpec(BaseModel):
    """A tool the agent exposes to the model (an OpenAI-style function schema)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema describing the tool's arguments


class ToolCall(BaseModel):
    """A tool invocation the model requested in its reply."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    """One conversation turn.

    ``content`` is optional because an assistant turn may carry only
    ``tool_calls``; ``tool_call_id`` is set on a ``tool``-role result turn.
    """

    model_config = ConfigDict(extra="forbid")

    role: Role
    content: str | None = None
    name: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None


class Usage(BaseModel):
    """Token accounting for one model call — feeds cost tracking."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    # What the provider bills these tokens at, against its standard price row.
    rate: float = 1.0
    # Of completion_tokens, the ones the model spent thinking, where the provider says.
    thinking_tokens: int = 0
    # Of prompt_tokens, the ones read from the provider's prompt cache, and the ones
    # written to it, which some providers bill above the input price.
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    # The price tier the reply says served it (OpenAI's service_tier), None where the
    # provider names none.
    tier: str | None = None


class ChatResponse(BaseModel):
    """A normalized reply from any LLM backend.

    ``content`` is ``None`` when the model replied purely with ``tool_calls``.
    ``thinking`` is the model's reasoning trace when thinking mode is on; backends
    that don't expose one (or runs with thinking off) leave it ``None``.
    """

    model_config = ConfigDict(extra="forbid")

    content: str | None = None
    thinking: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    model: str
    finish_reason: str | None = None
    # Set when the provider's safety check declined to answer: the category it named
    # (Claude's stop_details), "uncategorized" when it named none.
    refusal: str | None = None
    # The model thought before it answered, where the reply shows it some way: a count
    # of thinking tokens may read 0 on a provider that returns the thinking as text.
    thought: bool = False
    # The requests the key has left today, where the provider says so in a header
    # (Groq); None elsewhere.
    requests_left: int | None = None

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


__all__ = [
    "ChatResponse",
    "Message",
    "Role",
    "ToolCall",
    "ToolSpec",
    "Usage",
]
