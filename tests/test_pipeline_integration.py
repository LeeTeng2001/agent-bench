from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
from pathlib import Path

from agentbench.adapters.base import AdapterContext, SdkAdapter
from agentbench.models import (
    AgentOutcome,
    CommandSpec,
    Issue,
    ModelProfile,
    Phase,
    RunRequest,
    SdkName,
    TerminationReason,
)
from agentbench.pipeline import PipelineRunner


async def test_acquisition_failure_cancels_clone(monkeypatch, tmp_path: Path) -> None:
    clone_started = asyncio.Event()
    clone_cancelled = asyncio.Event()

    async def failing_issue(repo_url: str, number: int) -> Issue:
        await clone_started.wait()
        raise RuntimeError("issue fetch failed")

    async def pending_clone(repo_url: str, destination: Path, base_sha: str | None) -> str:
        destination.mkdir()
        clone_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            clone_cancelled.set()
        return "unreachable"

    monkeypatch.setattr("agentbench.pipeline.fetch_issue", failing_issue)
    monkeypatch.setattr("agentbench.pipeline.clone_repository", pending_clone)
    request = RunRequest(
        repo_url="https://github.com/example/repo",
        issue=1,
        sdk=SdkName.SCRIPTED,
        model_profile=ModelProfile(name="fake", model="fake"),
    )

    result = await PipelineRunner(tmp_path / "runs").run(request)

    assert result.termination_reason == TerminationReason.INFRASTRUCTURE_FAILURE
    assert clone_cancelled.is_set()


class FixingAdapter(SdkAdapter):
    name = SdkName.SCRIPTED

    async def run(self, prompt: str, context: AdapterContext) -> AgentOutcome:
        if context.phase == Phase.TEST:
            target = context.workspace / "tests" / "test_issue.py"
            target.parent.mkdir()
            target.write_text(
                "from app import add\n\ndef test_issue():\n    assert add(1, 2) == 3\n"
            )
            return AgentOutcome(summary="added regression test")
        if context.phase == Phase.PLAN:
            return AgentOutcome(summary="Correct the addition implementation.")
        if context.phase == Phase.IMPLEMENT:
            (context.workspace / "app.py").write_text("def add(a, b):\n    return a + b\n")
            return AgentOutcome(summary="fixed addition")
        raise AssertionError(context.phase)


async def test_pipeline_test_first_loop(monkeypatch, tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "app.py").write_text("def add(a, b):\n    return a - b\n")
    (source / "test_smoke.py").write_text("def test_smoke():\n    assert True\n")
    subprocess.run(["git", "init", "-q"], cwd=source, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=source, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=source, check=True)
    subprocess.run(["git", "add", "."], cwd=source, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=source, check=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()

    async def fake_issue(repo_url: str, number: int) -> Issue:
        return Issue(
            number=number,
            title="addition is broken",
            body="add should add",
            html_url="https://github.com/example/repo/issues/1",
            state="open",
        )

    async def fake_clone(repo_url: str, destination: Path, base_sha: str | None) -> str:
        shutil.copytree(source, destination)
        return sha

    monkeypatch.setattr("agentbench.pipeline.fetch_issue", fake_issue)
    monkeypatch.setattr("agentbench.pipeline.clone_repository", fake_clone)
    monkeypatch.setattr("agentbench.pipeline.make_adapter", lambda sdk, model: FixingAdapter(model))
    request = RunRequest(
        repo_url="https://github.com/example/repo",
        issue=1,
        sdk=SdkName.SCRIPTED,
        model_profile=ModelProfile(name="fake", model="fake"),
        base_sha=sha,
        executor="local",
        test_commands=[
            CommandSpec(
                argv=[
                    sys.executable,
                    "-c",
                    (
                        "from pathlib import Path; from app import add; "
                        "raise SystemExit(0 if not Path('tests/test_issue.py').exists() "
                        "or add(1, 2) == 3 else 1)"
                    ),
                ]
            )
        ],
    )
    result = await PipelineRunner(tmp_path / "runs").run(request)
    assert result.termination_reason == TerminationReason.SUCCESS
    assert result.generated_test_valid
    assert result.regression_passed
    assert (result.artifact_dir / "generated-tests.patch").exists()
    assert (result.artifact_dir / "test-gate.json").exists()
    assert (result.artifact_dir / "final.patch").exists()
