from __future__ import annotations

from ..models import AgentOutcome, SdkName, Usage
from .base import AdapterContext, SdkAdapter, phase_system_prompt


class PydanticAIAdapter(SdkAdapter):
    name = SdkName.PYDANTIC_AI

    async def run(self, prompt: str, context: AdapterContext) -> AgentOutcome:
        try:
            from fastmcp.client.transports import StdioTransport
            from pydantic_ai import Agent
            from pydantic_ai.capabilities import MCP
            from pydantic_ai.models.openai import OpenAIChatModel
            from pydantic_ai.providers.openai import OpenAIProvider
        except ImportError as exc:
            raise RuntimeError("install the pydantic-ai optional dependency group") from exc

        provider = OpenAIProvider(base_url=self.model.base_url, api_key=self.api_key())
        model = OpenAIChatModel(self.model.model, provider=provider)
        params = context.stdio_params()
        transport = StdioTransport(params["command"], args=params["args"], env=params["env"])
        agent = Agent(
            model,
            instructions=phase_system_prompt(context.phase),
            capabilities=[MCP(local=transport, id="workspace")],
        )
        result = await agent.run(prompt)
        raw = result.usage
        usage = Usage(
            input_tokens=int(getattr(raw, "input_tokens", 0) or 0),
            output_tokens=int(getattr(raw, "output_tokens", 0) or 0),
            cache_read_tokens=int(getattr(raw, "cache_read_tokens", 0) or 0),
            cache_write_tokens=int(getattr(raw, "cache_write_tokens", 0) or 0),
            turns=int(getattr(raw, "requests", 0) or 0),
        )
        return AgentOutcome(summary=str(result.output), usage=self.priced_usage(usage))
