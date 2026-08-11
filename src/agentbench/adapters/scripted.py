from __future__ import annotations

from ..models import AgentOutcome, SdkName
from .base import AdapterContext, SdkAdapter


class ScriptedAdapter(SdkAdapter):
    """Offline contract-test adapter; it deliberately performs no model calls."""

    name = SdkName.SCRIPTED

    async def run(self, prompt: str, context: AdapterContext) -> AgentOutcome:
        return AgentOutcome(summary=f"scripted {context.phase.value}: {prompt[:80]}")
