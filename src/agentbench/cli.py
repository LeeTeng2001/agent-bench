from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.table import Table

from .config import load_model_profile, load_suite
from .models import ModelProfile, RunRequest, RunResult, SdkName
from .pipeline import PipelineRunner
from .scoring import Score, score_results

app = typer.Typer(no_args_is_help=True, help="Run and compare test-first coding-agent SDKs.")
console = Console()


def _profile(path: Path, name: str) -> ModelProfile:
    return load_model_profile(path, name)


def _profile_for_sdk(path: Path, specification: str, sdk: SdkName) -> ModelProfile:
    """Resolve either one shared profile or `sdk=profile` comma-separated mappings."""
    if "=" not in specification:
        return _profile(path, specification)
    mapping = dict(item.split("=", 1) for item in specification.split(",") if "=" in item)
    profile_name = mapping.get(sdk.value) or mapping.get("default")
    if not profile_name:
        raise typer.BadParameter(f"--model has no profile mapping for {sdk.value}")
    return _profile(path, profile_name)


def _sdks(value: str) -> list[SdkName]:
    if value == "all":
        return [sdk for sdk in SdkName if sdk != SdkName.SCRIPTED]
    try:
        return [SdkName(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _print_result(result: RunResult) -> None:
    table = Table(title=f"Run {result.run_id}")
    table.add_column("SDK")
    table.add_column("Result")
    table.add_column("Cost")
    table.add_column("Tokens")
    table.add_column("Turns")
    table.add_column("Tools")
    table.add_column("Wall")
    table.add_row(
        result.sdk.value,
        "PASS" if result.success else result.termination_reason.value,
        f"${result.usage.cost_usd:.4f}",
        str(result.usage.input_tokens + result.usage.output_tokens),
        str(result.usage.turns),
        str(result.tool_calls),
        f"{result.wall_seconds:.1f}s",
    )
    console.print(table)
    console.print(f"Artifacts: {result.artifact_dir}")


@app.command("run")
def run_command(
    repo: Annotated[str, typer.Option("--repo", help="Public GitHub repository URL")],
    issue: Annotated[int, typer.Option("--issue", min=1)],
    sdk: Annotated[SdkName, typer.Option("--sdk")],
    models: Annotated[Path, typer.Option("--models", exists=True, dir_okay=False)],
    model: Annotated[str, typer.Option("--model", help="Profile name in the models YAML")],
    base_sha: Annotated[str | None, typer.Option("--base-sha")] = None,
    track: Annotated[Literal["controlled", "native"], typer.Option("--track")] = "controlled",
    executor: Annotated[Literal["docker", "local"], typer.Option("--executor")] = "docker",
    unsafe_local: Annotated[bool, typer.Option("--unsafe-local")] = False,
    artifact_root: Annotated[Path, typer.Option("--artifact-root")] = Path(".agentbench/runs"),
) -> None:
    """Run one SDK against a GitHub issue."""
    if sdk == SdkName.SCRIPTED:
        raise typer.BadParameter("scripted is reserved for offline contract tests")
    if track not in {"controlled", "native"}:
        raise typer.BadParameter("track must be controlled or native")
    if executor == "local" and not unsafe_local:
        raise typer.BadParameter("local execution requires --unsafe-local")
    request = RunRequest(
        repo_url=repo,
        issue=issue,
        sdk=sdk,
        model_profile=_profile_for_sdk(models, model, sdk),
        base_sha=base_sha,
        track=track,
        executor=executor,
    )
    result = asyncio.run(PipelineRunner(artifact_root).run(request))
    _print_result(result)
    if not result.success:
        raise typer.Exit(1)


@app.command("benchmark")
def benchmark_command(
    suite_path: Annotated[Path, typer.Option("--suite", exists=True, dir_okay=False)],
    models: Annotated[Path, typer.Option("--models", exists=True, dir_okay=False)],
    model: Annotated[str, typer.Option("--model")],
    sdks: Annotated[str, typer.Option("--sdks")] = "all",
    track: Annotated[Literal["controlled", "native"], typer.Option("--track")] = "controlled",
    repetitions: Annotated[int, typer.Option("--repetitions", min=1)] = 1,
    executor: Annotated[Literal["docker", "local"], typer.Option("--executor")] = "docker",
    unsafe_local: Annotated[bool, typer.Option("--unsafe-local")] = False,
    artifact_root: Annotated[Path, typer.Option("--artifact-root")] = Path(".agentbench/runs"),
) -> None:
    """Run a versioned benchmark suite and calculate a scorecard."""
    if executor == "local" and not unsafe_local:
        raise typer.BadParameter("local execution requires --unsafe-local")
    if track not in {"controlled", "native"}:
        raise typer.BadParameter("track must be controlled or native")
    suite = load_suite(suite_path)

    async def execute() -> list[RunResult]:
        runner = PipelineRunner(artifact_root)
        results = []
        for case in suite.cases:
            for sdk_name in _sdks(sdks):
                for _ in range(repetitions):
                    request = RunRequest(
                        repo_url=case.repo_url,
                        issue=case.issue,
                        sdk=sdk_name,
                        model_profile=_profile_for_sdk(models, model, sdk_name),
                        base_sha=case.base_sha,
                        track=track,
                        executor=executor,
                        setup_commands=case.setup_commands,
                        test_commands=case.test_commands,
                        budget=case.budget,
                    )
                    hidden = case.hidden_tests_path
                    if hidden and not hidden.is_absolute():
                        hidden = suite_path.parent / hidden
                    result = await runner.run(
                        request,
                        hidden_tests_path=hidden,
                        hidden_test_commands=case.hidden_test_commands,
                    )
                    results.append(result)
                    _print_result(result)
        return results

    results = asyncio.run(execute())
    scores = score_results(results)
    destination = Path(".agentbench/benchmarks") / (
        datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + f"-{suite.name}"
    )
    destination.mkdir(parents=True, exist_ok=True)
    payload = {
        "suite": suite.model_dump(mode="json"),
        "track": track,
        "repetitions": repetitions,
        "results": [result.model_dump(mode="json") for result in results],
        "scores": [score.model_dump(mode="json") for score in scores],
    }
    (destination / "benchmark.json").write_text(json.dumps(payload, indent=2) + "\n")
    _print_scores(scores)
    console.print(f"Benchmark artifact: {destination / 'benchmark.json'}")


def _print_scores(scores: list[Score]) -> None:
    table = Table(title="SDK scorecard")
    for heading in ("Rank", "SDK", "Correctness /70", "Efficiency /20", "Reliability /10", "Total"):
        table.add_column(heading)
    for rank, score in enumerate(scores, 1):
        table.add_row(
            str(rank),
            score.sdk.value,
            f"{score.correctness:.1f}",
            f"{score.efficiency:.1f}",
            f"{score.reliability:.1f}",
            f"{score.total:.1f}",
        )
    console.print(table)


@app.command("report")
def report_command(
    run_dir: Annotated[Path, typer.Option("--run-dir", exists=True, file_okay=False)],
) -> None:
    """Print a result or benchmark artifact as a terminal scorecard."""
    benchmark = run_dir / "benchmark.json"
    result_path = run_dir / "result.json"
    if benchmark.exists():
        payload = json.loads(benchmark.read_text())
        _print_scores([Score.model_validate(item) for item in payload["scores"]])
    elif result_path.exists():
        _print_result(RunResult.model_validate_json(result_path.read_text()))
    else:
        raise typer.BadParameter("directory contains neither benchmark.json nor result.json")


@app.command("doctor")
def doctor() -> None:
    """Check local executors, SDK packages, credentials, and telemetry configuration."""
    package_names = {
        "langgraph": "langgraph",
        "google-adk": "google.adk",
        "pydantic-ai": "pydantic_ai",
        "openai-agents": "agents",
        "claude-agent": "claude_agent_sdk",
        "openlit": "openlit",
    }
    table = Table(title="agentbench doctor")
    table.add_column("Capability")
    table.add_column("Status")
    table.add_row("uv", shutil.which("uv") or "missing")
    table.add_row("docker", shutil.which("docker") or "missing")
    table.add_row("OTLP endpoint", os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "not configured"))
    table.add_row("GitHub token", "configured" if os.getenv("GITHUB_TOKEN") else "anonymous API")
    for label, module in package_names.items():
        table.add_row(label, "installed" if importlib.util.find_spec(module) else "not installed")
    console.print(table)


if __name__ == "__main__":
    app()
