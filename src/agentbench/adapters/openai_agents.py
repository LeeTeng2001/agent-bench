from __future__ import annotations

from typing import Any, cast

from ..models import AgentOutcome, SdkName, Usage
from .base import AdapterContext, SdkAdapter, phase_system_prompt


class OpenAIAgentsAdapter(SdkAdapter):
    name = SdkName.OPENAI_AGENTS

    async def run(self, prompt: str, context: AdapterContext) -> AgentOutcome:
        try:
            from agents import Agent, OpenAIChatCompletionsModel, Runner
            from agents.mcp import MCPServerStdio
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise RuntimeError("install the openai-agents optional dependency group") from exc

        client = AsyncOpenAI(api_key=self.api_key(), base_url=self.model.base_url)
        model = OpenAIChatCompletionsModel(model=self.model.model, openai_client=client)
        server = MCPServerStdio(params=cast(Any, context.stdio_params()), cache_tools_list=True)
        async with server:
            agent = Agent(
                name=f"agentbench_{context.phase.value}",
                instructions=phase_system_prompt(context.phase),
                model=model,
                mcp_servers=[server],
            )
            result = await Runner.run(agent, prompt, max_turns=context.max_turns)
        raw_usage = result.context_wrapper.usage
        input_details = getattr(raw_usage, "input_tokens_details", None)
        usage = Usage(
            input_tokens=int(getattr(raw_usage, "input_tokens", 0)),
            output_tokens=int(getattr(raw_usage, "output_tokens", 0)),
            cache_read_tokens=int(getattr(input_details, "cached_tokens", 0) or 0),
            cache_write_tokens=int(getattr(input_details, "cache_write_tokens", 0) or 0),
            turns=int(getattr(raw_usage, "requests", 0)),
        )
        return AgentOutcome(summary=str(result.final_output), usage=self.priced_usage(usage))
