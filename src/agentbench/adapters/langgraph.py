from __future__ import annotations

from typing import Any, cast

from pydantic import SecretStr

from ..models import AgentOutcome, SdkName, Usage
from .base import AdapterContext, SdkAdapter, phase_system_prompt


class LangGraphAdapter(SdkAdapter):
    name = SdkName.LANGGRAPH

    async def run(self, prompt: str, context: AdapterContext) -> AgentOutcome:
        try:
            from langchain_mcp_adapters.client import MultiServerMCPClient
            from langchain_openai import ChatOpenAI
            from langgraph.prebuilt import create_react_agent
        except ImportError as exc:
            raise RuntimeError("install the langgraph optional dependency group") from exc

        model = ChatOpenAI(
            model=self.model.model,
            api_key=SecretStr(self.api_key()),
            base_url=self.model.base_url,
            temperature=0,
        )
        client = MultiServerMCPClient(
            cast(Any, {"workspace": {"transport": "stdio", **context.stdio_params()}})
        )
        tools = await client.get_tools()
        agent = create_react_agent(model, tools, prompt=phase_system_prompt(context.phase))
        result = await agent.ainvoke(
            {"messages": [("user", prompt)]},
            config={"recursion_limit": max(2, context.max_turns * 2)},
        )
        usage = Usage()
        messages = result.get("messages", [])
        for message in messages:
            metadata = getattr(message, "usage_metadata", None) or {}
            usage.input_tokens += int(metadata.get("input_tokens", 0))
            usage.output_tokens += int(metadata.get("output_tokens", 0))
            input_details = metadata.get("input_token_details") or {}
            usage.cache_read_tokens += int(input_details.get("cache_read", 0))
            usage.cache_write_tokens += int(input_details.get("cache_creation", 0))
            if getattr(message, "type", "") == "ai":
                usage.turns += 1
        summary = str(getattr(messages[-1], "content", "")) if messages else ""
        return AgentOutcome(summary=summary, usage=self.priced_usage(usage))
