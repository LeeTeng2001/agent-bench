from __future__ import annotations

from uuid import uuid4

from ..models import AgentOutcome, SdkName, Usage
from .base import AdapterContext, SdkAdapter, phase_system_prompt


class GoogleADKAdapter(SdkAdapter):
    name = SdkName.GOOGLE_ADK

    async def run(self, prompt: str, context: AdapterContext) -> AgentOutcome:
        try:
            from google.adk.agents import LlmAgent
            from google.adk.models.lite_llm import LiteLlm
            from google.adk.runners import Runner
            from google.adk.sessions import InMemorySessionService
            from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
            from google.genai import types
            from mcp import StdioServerParameters
        except ImportError as exc:
            raise RuntimeError("install the google-adk optional dependency group") from exc

        params = context.stdio_params()
        toolset = McpToolset(
            connection_params=StdioServerParameters(
                command=params["command"], args=params["args"], env=params["env"]
            )
        )
        model_name = self.model.model
        if self.model.protocol != "google" or self.model.base_url:
            model: object = LiteLlm(
                model=f"openai/{model_name}",
                api_base=self.model.base_url,
                api_key=self.api_key(),
            )
        else:
            model = model_name
        agent = LlmAgent(
            name=f"agentbench_{context.phase.value}",
            model=model,
            instruction=phase_system_prompt(context.phase),
            tools=[toolset],
        )
        sessions = InMemorySessionService()
        session_id = uuid4().hex
        await sessions.create_session(
            app_name="agentbench", user_id="benchmark", session_id=session_id
        )
        runner = Runner(agent=agent, app_name="agentbench", session_service=sessions)
        usage = Usage()
        summary = ""
        async for event in runner.run_async(
            user_id="benchmark",
            session_id=session_id,
            new_message=types.Content(role="user", parts=[types.Part(text=prompt)]),
        ):
            raw = getattr(event, "usage_metadata", None)
            if raw:
                usage.input_tokens += int(getattr(raw, "prompt_token_count", 0) or 0)
                usage.output_tokens += int(getattr(raw, "candidates_token_count", 0) or 0)
                usage.cache_read_tokens += int(getattr(raw, "cached_content_token_count", 0) or 0)
                usage.reasoning_tokens += int(getattr(raw, "thoughts_token_count", 0) or 0)
                usage.turns += 1
            if event.is_final_response() and event.content and event.content.parts:
                summary = "\n".join(part.text or "" for part in event.content.parts)
        await toolset.close()
        return AgentOutcome(summary=summary, usage=self.priced_usage(usage))
