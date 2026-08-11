from __future__ import annotations

from ..models import AgentOutcome, SdkName, Usage
from .base import WORKSPACE_TOOL_NAMES, AdapterContext, SdkAdapter, phase_system_prompt


class ClaudeAgentAdapter(SdkAdapter):
    name = SdkName.CLAUDE_AGENT

    async def run(self, prompt: str, context: AdapterContext) -> AgentOutcome:
        try:
            from claude_agent_sdk import (
                AssistantMessage,
                ClaudeAgentOptions,
                ResultMessage,
                TextBlock,
                query,
            )
        except ImportError as exc:
            raise RuntimeError("install the claude-agent optional dependency group") from exc

        provider_env = {
            "ANTHROPIC_API_KEY": self.api_key(),
            "ANTHROPIC_MODEL": self.model.model,
        }
        if self.model.base_url:
            provider_env["ANTHROPIC_BASE_URL"] = self.model.base_url
        kwargs = {
            "cwd": str(context.workspace),
            "system_prompt": phase_system_prompt(context.phase),
            "model": self.model.model,
            "max_turns": context.max_turns,
            "mcp_servers": {"workspace": {"type": "stdio", **context.stdio_params()}},
            "allowed_tools": [f"mcp__workspace__{name}" for name in WORKSPACE_TOOL_NAMES],
            "env": provider_env,
        }
        if context.track == "controlled":
            kwargs["tools"] = []
        options = ClaudeAgentOptions(**kwargs)
        texts: list[str] = []
        usage = Usage()
        async for message in query(prompt=prompt, options=options):
            if isinstance(message, AssistantMessage):
                usage.turns += 1
                texts.extend(
                    block.text for block in message.content if isinstance(block, TextBlock)
                )
            if isinstance(message, ResultMessage):
                raw = message.usage or {}
                uncached_input = int(raw.get("input_tokens", usage.input_tokens))
                usage.output_tokens = int(raw.get("output_tokens", usage.output_tokens))
                usage.cache_read_tokens = int(raw.get("cache_read_input_tokens", 0))
                usage.cache_write_tokens = int(raw.get("cache_creation_input_tokens", 0))
                usage.input_tokens = (
                    uncached_input + usage.cache_read_tokens + usage.cache_write_tokens
                )
                usage.cost_usd = float(message.total_cost_usd or 0)
        return AgentOutcome(summary="\n".join(texts), usage=self.priced_usage(usage))
