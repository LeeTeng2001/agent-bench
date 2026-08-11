from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


class SdkName(StrEnum):
    LANGGRAPH = "langgraph"
    GOOGLE_ADK = "google-adk"
    PYDANTIC_AI = "pydantic-ai"
    OPENAI_AGENTS = "openai-agents"
    CLAUDE_AGENT = "claude-agent"
    SCRIPTED = "scripted"


class Phase(StrEnum):
    ACQUIRE = "acquire"
    SETUP = "setup"
    BASELINE = "baseline"
    TEST = "test"
    PLAN = "plan"
    IMPLEMENT = "implement"
    VERIFY = "verify"
    EVALUATE = "evaluate"
    COMPLETE = "complete"


class TerminationReason(StrEnum):
    SUCCESS = "success"
    INVALID_GENERATED_TEST = "invalid_generated_test"
    BASELINE_FAILURE = "baseline_failure"
    BUDGET_EXHAUSTED = "budget_exhausted"
    TIMEOUT = "timeout"
    AGENT_FAILURE = "agent_failure"
    INFRASTRUCTURE_FAILURE = "infrastructure_failure"
    TEST_FAILURE = "test_failure"
    UNSUPPORTED_PROJECT = "unsupported_project"


class ModelProfile(BaseModel):
    name: str
    protocol: Literal["openai", "anthropic", "google"] = "openai"
    model: str
    base_url: str | None = None
    api_key_env: str | None = "OPENAI_API_KEY"
    input_cost_per_million: float | None = Field(default=None, ge=0)
    output_cost_per_million: float | None = Field(default=None, ge=0)
    cache_read_cost_per_million: float | None = Field(default=None, ge=0)
    cache_write_cost_per_million: float | None = Field(default=None, ge=0)


class Budget(BaseModel):
    max_iterations: int = Field(default=5, ge=1)
    max_turns_per_phase: int = Field(default=30, ge=1)
    max_wall_seconds: int = Field(default=3600, ge=1)
    max_cost_usd: float | None = Field(default=None, gt=0)
    command_timeout_seconds: int = Field(default=600, ge=1)


class CommandSpec(BaseModel):
    argv: list[str]
    timeout_seconds: int | None = Field(default=None, ge=1)
    network: bool = False

    @field_validator("argv")
    @classmethod
    def nonempty_argv(cls, value: list[str]) -> list[str]:
        if not value or not value[0].strip():
            raise ValueError("argv must not be empty")
        return value


class RunRequest(BaseModel):
    repo_url: str
    issue: int = Field(gt=0)
    sdk: SdkName
    model_profile: ModelProfile
    base_sha: str | None = None
    track: Literal["controlled", "native"] = "controlled"
    executor: Literal["docker", "local"] = "docker"
    docker_image: str = "auto"
    setup_commands: list[CommandSpec] = Field(default_factory=list)
    test_commands: list[CommandSpec] = Field(default_factory=list)
    budget: Budget = Field(default_factory=Budget)
    run_id: str = Field(default_factory=lambda: uuid4().hex)


class Issue(BaseModel):
    number: int
    title: str
    body: str
    html_url: str
    state: str


class Usage(BaseModel):
    """Normalized usage; cache token buckets are included in ``input_tokens``."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    turns: int = 0

    def add(self, other: Usage) -> None:
        for field in (
            "input_tokens",
            "output_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
            "reasoning_tokens",
            "turns",
        ):
            setattr(self, field, getattr(self, field) + getattr(other, field))
        self.cost_usd += other.cost_usd


class AgentOutcome(BaseModel):
    summary: str = ""
    usage: Usage = Field(default_factory=Usage)
    raw: dict[str, Any] = Field(default_factory=dict)


class CommandResult(BaseModel):
    argv: list[str]
    returncode: int
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool = False


class Event(BaseModel):
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    run_id: str
    phase: Phase
    kind: str
    sdk: SdkName | None = None
    iteration: int | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class RunResult(BaseModel):
    run_id: str
    sdk: SdkName
    repo_url: str
    issue: int
    base_sha: str
    termination_reason: TerminationReason
    success: bool
    generated_test_valid: bool = False
    regression_passed: bool = False
    hidden_tests_passed: bool | None = None
    usage: Usage = Field(default_factory=Usage)
    wall_seconds: float = 0.0
    tool_calls: int = 0
    failed_tool_calls: int = 0
    files_changed: int = 0
    lines_added: int = 0
    lines_deleted: int = 0
    iterations: int = 0
    artifact_dir: Path


class BenchmarkCase(BaseModel):
    id: str
    repo_url: str
    issue: int = Field(gt=0)
    base_sha: str
    setup_commands: list[CommandSpec]
    test_commands: list[CommandSpec]
    hidden_test_commands: list[CommandSpec] = Field(default_factory=list)
    hidden_tests_path: Path | None = None
    budget: Budget = Field(default_factory=Budget)


class BenchmarkSuite(BaseModel):
    name: str
    version: int = 1
    cases: list[BenchmarkCase]
