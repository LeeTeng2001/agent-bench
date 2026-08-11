from __future__ import annotations

from ..models import ModelProfile, SdkName
from .base import SdkAdapter
from .claude_agent import ClaudeAgentAdapter
from .google_adk import GoogleADKAdapter
from .langgraph import LangGraphAdapter
from .openai_agents import OpenAIAgentsAdapter
from .pydantic_ai import PydanticAIAdapter
from .scripted import ScriptedAdapter

ADAPTERS: dict[SdkName, type[SdkAdapter]] = {
    SdkName.LANGGRAPH: LangGraphAdapter,
    SdkName.GOOGLE_ADK: GoogleADKAdapter,
    SdkName.PYDANTIC_AI: PydanticAIAdapter,
    SdkName.OPENAI_AGENTS: OpenAIAgentsAdapter,
    SdkName.CLAUDE_AGENT: ClaudeAgentAdapter,
    SdkName.SCRIPTED: ScriptedAdapter,
}


def make_adapter(name: SdkName, model: ModelProfile) -> SdkAdapter:
    return ADAPTERS[name](model)


__all__ = ["SdkAdapter", "make_adapter"]
