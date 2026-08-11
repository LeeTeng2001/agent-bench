from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import shlex
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .config import load_model_profile, load_suite
from .models import CommandSpec, ModelProfile, RunRequest, RunResult, SdkName
from .pipeline import PipelineRunner
from .scoring import Score, score_results
from .telemetry import telemetry_disabled

app = typer.Typer(no_args_is_help=True, help="Run and compare test-first coding-agent SDKs.")
console = Console()


@app.callback()
def load_environment() -> None:
    """Load local configuration without replacing exported environment variables."""
    load_dotenv(Path.cwd() / ".env", override=False)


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


def _validate_profile(profile: ModelProfile) -> None:
    if profile.api_key_env and not os.getenv(profile.api_key_env):
        raise typer.BadParameter(
            f"model profile {profile.name!r} requires ${profile.api_key_env}, but it is not set. "
            f"Export {profile.api_key_env} or set api_key_env: null for an "
            "unauthenticated endpoint."
        )


def _read_stream_events(path: Path, offset: int) -> tuple[int, list[dict[str, Any]]]:
    if not path.exists():
        return offset, []
    with path.open("rb") as handle:
        handle.seek(offset)
        content = handle.read()
        new_offset = handle.tell()
    events = []
    for line in content.decode(errors="replace").splitlines():
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            events.append(payload)
    return new_offset, events


def _stream_timestamp(value: object) -> str:
    if isinstance(value, int | float):
        return datetime.fromtimestamp(value, UTC).strftime("%H:%M:%S")
    text = str(value or "")
    return text[11:19] if len(text) >= 19 else "--:--:--"


def _format_stream_event(event: dict[str, Any]) -> str | None:
    timestamp = _stream_timestamp(event.get("timestamp"))
    phase = str(event.get("phase") or "run")
    if tool := event.get("tool"):
        status = "ok" if event.get("ok") else "FAILED"
        detail = ""
        for key in ("path", "query", "argv"):
            if value := event.get(key):
                detail = f" {key}={value}"
                break
        duration = float(event.get("duration_seconds") or 0)
        return f"{timestamp} [{phase}] tool {tool} {status}{detail} ({duration:.2f}s)"

    kind = str(event.get("kind") or "")
    raw_data = event.get("data")
    data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}
    if kind == "command_started":
        argv = data.get("argv", [])
        command = shlex.join(str(item) for item in argv) if isinstance(argv, list) else str(argv)
        return f"{timestamp} [{phase}] command started: {command}"
    if kind == "command":
        code = data.get("returncode")
        duration = float(data.get("duration_seconds") or 0)
        return f"{timestamp} [{phase}] command finished: exit={code} ({duration:.2f}s)"
    if kind == "agent":
        raw_usage = data.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        tokens = int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0))
        return (
            f"{timestamp} [{phase}] agent finished: turns={usage.get('turns', 0)} "
            f"tokens={tokens} cost=${float(usage.get('cost_usd', 0)):.4f}"
        )
    if kind in {"gate_accepted", "gate_rejected"}:
        suffix = ""
        if reasons := data.get("reasons"):
            suffix = f" — {'; '.join(str(reason) for reason in reasons)}"
        return f"{timestamp} [{phase}] {kind.replace('_', ' ')}{suffix}"
    if kind in {"started", "completed", "exception"}:
        return f"{timestamp} [{phase}] {kind}"
    return None


async def _run_with_stream(
    runner: PipelineRunner, request: RunRequest, *, enabled: bool
) -> RunResult:
    if not enabled:
        return await runner.run(request)
    directory = (runner.artifact_root / request.run_id).resolve()
    paths = [directory / "events.jsonl", directory / "tool-events.jsonl"]
    offsets = {path: 0 for path in paths}
    task = asyncio.create_task(runner.run(request))
    while True:
        for path in paths:
            offsets[path], events = _read_stream_events(path, offsets[path])
            for event in events:
                if line := _format_stream_event(event):
                    console.print(line, markup=False)
        if task.done():
            break
        await asyncio.sleep(0.1)
    for path in paths:
        offsets[path], events = _read_stream_events(path, offsets[path])
        for event in events:
            if line := _format_stream_event(event):
                console.print(line, markup=False)
    return await task


def _failed_command(result: RunResult) -> tuple[Path, dict[str, object]] | None:
    candidates: list[tuple[Path, dict[str, object]]] = []
    for path in result.artifact_dir.glob("*.json"):
        if path.name in {
            "request.json",
            "effective-request.json",
            "issue.json",
            "result.json",
            "state.json",
            "frozen-tests.json",
        } or path.name.startswith("agent-"):
            continue
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and payload.get("returncode") not in {None, 0}:
            candidates.append((path, payload))
    return max(candidates, key=lambda item: item[0].stat().st_mtime) if candidates else None


def _test_gate_failure(result: RunResult) -> str | None:
    if result.termination_reason.value != "invalid_generated_test":
        return None
    gate_path = result.artifact_dir / "test-gate.json"
    reasons: list[str] = []
    if gate_path.exists():
        try:
            payload = json.loads(gate_path.read_text())
            reasons = [str(reason) for reason in payload.get("reasons", [])]
        except (OSError, json.JSONDecodeError, AttributeError):
            pass
    else:
        patch_path = result.artifact_dir / "generated-tests.patch"
        if patch_path.exists() and not patch_path.read_text().strip():
            reasons.append("The agent did not create or modify a recognized test file.")
        command_paths = sorted(result.artifact_dir.glob("generated-test-*.json"))
        returncodes = []
        for path in command_paths:
            try:
                returncodes.append(json.loads(path.read_text()).get("returncode"))
            except (OSError, json.JSONDecodeError, AttributeError):
                continue
        if returncodes and all(code == 0 for code in returncodes):
            reasons.append(
                "The test suite still passed; a regression test must fail before implementation."
            )

    failed_tools = []
    tool_path = result.artifact_dir / "tool-events.jsonl"
    if tool_path.exists():
        for line in tool_path.read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not event.get("ok", True):
                detail = f"{event.get('tool')}: {event.get('error', 'error')}"
                if event.get("message"):
                    detail += f" — {event['message']}"
                failed_tools.append(detail)

    body = "Stopped in: test validation\n"
    if reasons:
        body += "\nReasons:\n" + "\n".join(f"- {reason}" for reason in reasons)
    if failed_tools:
        body += "\n\nFailed tool calls:\n" + "\n".join(f"- {item}" for item in failed_tools[-10:])
    artifact = gate_path if gate_path.exists() else result.artifact_dir / "generated-tests.patch"
    return body + f"\n\nDiagnostic artifact: {artifact}"


def _print_failure(result: RunResult) -> None:
    if gate_failure := _test_gate_failure(result):
        console.print(Panel(gate_failure, title="Failure details", border_style="red"))
        return
    failed = _failed_command(result)
    if failed:
        path, payload = failed
        argv = payload.get("argv") or []
        command = shlex.join(str(item) for item in argv) if isinstance(argv, list) else str(argv)
        stderr = str(payload.get("stderr") or "").strip()
        stdout = str(payload.get("stdout") or "").strip()
        output = stderr or stdout or "(command produced no output)"
        if len(output) > 4000:
            output = "…\n" + output[-4000:]
        phase = path.stem.rsplit("-", 1)[0]
        body = (
            f"Stopped in: {phase}\n"
            f"Command: {command}\n"
            f"Exit code: {payload.get('returncode')}\n\n"
            f"{output}\n\n"
            f"Full command artifact: {path}"
        )
    else:
        error_path = result.artifact_dir / "error.txt"
        output = (
            error_path.read_text().strip() if error_path.exists() else "No command error recorded."
        )
        body = (
            f"Stopped with: {result.termination_reason.value}\n\n{output}\n\n"
            f"Event log: {result.artifact_dir / 'events.jsonl'}"
        )
    console.print(Panel(body, title="Failure details", border_style="red"))


def _print_result(result: RunResult) -> None:
    table = Table(title=f"Run {result.run_id}")
    table.add_column("SDK")
    table.add_column("Result")
    table.add_column("Cost")
    table.add_column("Tokens")
    table.add_column("Cache R")
    table.add_column("Cache W")
    table.add_column("Turns")
    table.add_column("Tools")
    table.add_column("Wall")
    table.add_row(
        result.sdk.value,
        "PASS" if result.success else result.termination_reason.value,
        f"${result.usage.cost_usd:.4f}",
        str(result.usage.input_tokens + result.usage.output_tokens),
        str(result.usage.cache_read_tokens),
        str(result.usage.cache_write_tokens),
        str(result.usage.turns),
        str(result.tool_calls),
        f"{result.wall_seconds:.1f}s",
    )
    console.print(table)
    console.print(f"Artifacts: {result.artifact_dir}")
    if not result.success:
        _print_failure(result)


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
    stream: Annotated[
        bool, typer.Option("--stream/--no-stream", help="Print live phase and tool progress")
    ] = True,
    docker_image: Annotated[str, typer.Option("--docker-image")] = "auto",
    setup_command: Annotated[
        list[str] | None, typer.Option("--setup-command", help="Repeatable shell-like argv string")
    ] = None,
    test_command: Annotated[
        list[str] | None, typer.Option("--test-command", help="Repeatable shell-like argv string")
    ] = None,
    artifact_root: Annotated[Path, typer.Option("--artifact-root")] = Path(".agentbench/runs"),
) -> None:
    """Run one SDK against a GitHub issue."""
    if sdk == SdkName.SCRIPTED:
        raise typer.BadParameter("scripted is reserved for offline contract tests")
    if track not in {"controlled", "native"}:
        raise typer.BadParameter("track must be controlled or native")
    if executor == "local" and not unsafe_local:
        raise typer.BadParameter("local execution requires --unsafe-local")
    profile = _profile_for_sdk(models, model, sdk)
    _validate_profile(profile)
    request = RunRequest(
        repo_url=repo,
        issue=issue,
        sdk=sdk,
        model_profile=profile,
        base_sha=base_sha,
        track=track,
        executor=executor,
        docker_image=docker_image,
        setup_commands=[
            CommandSpec(argv=shlex.split(command), network=True)
            for command in (setup_command or [])
        ],
        test_commands=[
            CommandSpec(argv=shlex.split(command), network=False)
            for command in (test_command or [])
        ],
    )
    runner = PipelineRunner(artifact_root)
    result = asyncio.run(_run_with_stream(runner, request, enabled=stream))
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
    sdk_names = _sdks(sdks)
    profiles = {sdk_name: _profile_for_sdk(models, model, sdk_name) for sdk_name in sdk_names}
    for profile in profiles.values():
        _validate_profile(profile)

    async def execute() -> list[RunResult]:
        runner = PipelineRunner(artifact_root)
        results = []
        for case in suite.cases:
            for sdk_name in sdk_names:
                for _ in range(repetitions):
                    request = RunRequest(
                        repo_url=case.repo_url,
                        issue=case.issue,
                        sdk=sdk_name,
                        model_profile=profiles[sdk_name],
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
    otel_status = (
        "disabled"
        if telemetry_disabled()
        else os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "not configured")
    )
    table.add_row("OpenTelemetry", otel_status)
    table.add_row("GitHub token", "configured" if os.getenv("GITHUB_TOKEN") else "anonymous API")
    for label, module in package_names.items():
        table.add_row(label, "installed" if importlib.util.find_spec(module) else "not installed")
    console.print(table)


if __name__ == "__main__":
    app()
