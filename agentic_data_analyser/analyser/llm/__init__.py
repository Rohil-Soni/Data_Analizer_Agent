"""LLM access: the freellmapi client, a scripted fake for tests, and the payload protocol."""

from analyser.llm.client import LLMClient, LLMError, LLMResponse, LLMUnavailable, ToolCall
from analyser.llm.fake import FakeLLM

__all__ = ["FakeLLM", "LLMClient", "LLMError", "LLMResponse", "LLMUnavailable", "ToolCall"]
